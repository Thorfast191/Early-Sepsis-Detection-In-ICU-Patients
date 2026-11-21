"""Error analysis (E1 to E7) of the best models, chosen on validation AUPRC (never on test).

Models: the best 2 ML and best 2 DL models (Track A / B, 24 h), each under BASE and NOVEL,
and the full OAC vs plain BCE models of the cost ablation (XGBoost and the DL model, 24 h).
Every alarm uses the 90%-specificity threshold found on the validation set of that model.
"""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm.auto import tqdm

from ablation import a02_train_eval, a03_stats
from cost import c01_ablation
from data_preprocessing import config, storage, utils
from dl_models import d04_ablation, d05_compare
from ml_models import m01_data, m02_default, m05_evaluate, m06_lime
from novel_preprocessing import common
from novel_preprocessing.n02_base_features import AGE_COLUMNS, ICU_COLUMNS

HORIZON = config.PRIMARY_HORIZON
GROUP_VARS = ["hospital", "icu_type", "age_group", "gender", "los_bucket"]
LOS_LABELS = ["<24h", "24-48h", "48-96h", "96-168h", ">168h"]
QUARTILES = ["Q1 (least measured)", "Q2", "Q3", "Q4 (most measured)"]
JOBS_DIRS = {"track_a": m02_default.JOBS_DIR, "track_b": d04_ablation.JOBS_DIR, "cost": c01_ablation.JOBS_DIR}
CONTEXT_PARQUET = os.path.join(config.ERROR_DIR, "context.parquet")
EDGES_JSON = os.path.join(config.ERROR_DIR, "lab_quartile_edges.json")
SELECTION_JSON = os.path.join(config.ERROR_DIR, "selection.json")
FIG = "error_analysis/"


def table_path(name):
    return os.path.join(config.ERROR_RESULTS_DIR, name + ".csv")


def done(name):
    return config.RESUME and os.path.exists(table_path(name))


def save_table(table, name):
    utils.save_csv(table, table_path(name), index=False)
    print(f"saved {name}.csv ({len(table)} rows)")


# ---- E6 input: observation intensity, from past data only ----

def lab_intensity(grid):
    """Labs measured per ICU hour so far: all lab measurements up to and including this hour,
    divided by ICULOS. Only the patient's earlier and current rows are used."""
    measured = grid[config.LABS].notna().sum(axis=1)
    so_far = measured.groupby(grid["patient_id"].to_numpy(), sort=False).cumsum()
    return so_far / grid["ICULOS"].astype("float64")


def quartile_edges(train_values):
    """Quartile cut-offs of the training rows only."""
    return [float(q) for q in np.quantile(np.asarray(train_values, dtype="float64"), [0.25, 0.5, 0.75])]


def assign_quartile(values, edges):
    return np.asarray(QUARTILES, dtype=object)[np.searchsorted(edges, np.asarray(values), side="right")]


def one_hot_name(frame, columns, prefix):
    names = frame[columns].idxmax(axis=1).str.replace(prefix, "", regex=False)
    return names.where(frame[columns].sum(axis=1) > 0, "unknown")


def build_context():
    """Per row of the labels table: hospital, ICU type, age group, gender, ICU length of stay
    bucket, lead time and the observation-intensity quartile."""
    if config.RESUME and os.path.exists(CONTEXT_PARQUET):
        return pd.read_parquet(CONTEXT_PARQUET)
    labels = utils.load(config.LABELS_PARQUET)
    base = utils.load(config.BASE_FEATURES_PARQUET)
    split = utils.load(config.MODEL_SPLIT_PARQUET).set_index("patient_id")["role"]
    ctx = labels[["patient_id", "ICULOS", "hospital", "onset_hour"]].copy()
    ctx["hospital"] = ctx["hospital"].astype(str)
    ctx["role"] = ctx["patient_id"].map(split)
    ctx["icu_type"] = one_hot_name(base, ICU_COLUMNS, "ICU_")
    ctx["age_group"] = one_hot_name(base, AGE_COLUMNS, "Age_")
    ctx["gender"] = base["Gender"].map({0.0: "female", 1.0: "male"}).fillna("unknown")
    # length of stay is only known at discharge: it is used to group the evaluation, never as a feature
    los = utils.load(config.NODUP_PARQUET, columns=["patient_id", "ICULOS"]).groupby("patient_id")["ICULOS"].max()
    ctx["los_hours"] = ctx["patient_id"].map(los).astype("float64")
    ctx["los_bucket"] = pd.cut(ctx["los_hours"], config.LOS_BINS, labels=LOS_LABELS).astype(str)
    grid = common.load_grid(config.LABS, ctx["patient_id"].unique())
    ctx["lab_intensity"] = lab_intensity(grid).loc[labels.index].to_numpy()
    edges = quartile_edges(ctx.loc[ctx["role"] == "train", "lab_intensity"])
    ctx["lab_quartile"] = assign_quartile(ctx["lab_intensity"], edges)
    utils.save_json({"edges": edges, "fitted_on": "training patients of the MODEL split"}, EDGES_JSON, indent=2)
    storage.save_parquet(ctx, CONTEXT_PARQUET, index=False)
    return ctx


# ---- which models ----

def select_models():
    """The models to analyse, chosen on validation AUPRC; saved so a rerun analyses the same ones."""
    if config.RESUME and os.path.exists(SELECTION_JSON):
        return storage.load_json(SELECTION_JSON)
    entries = []
    for track, csv, jobs in [("ML", config.ML_RESULTS_CSV, "track_a"), ("DL", config.DL_RESULTS_CSV, "track_b")]:
        picked = d05_compare.best_configs(pd.read_csv(csv), config.ERROR_N_MODELS, HORIZON)
        for rank, best in enumerate(picked, 1):
            for fs in m01_data.FEATURE_SETS:
                entries.append({"group": f"{track}-{rank}", "track": track, "model": best["model"],
                                "variant": best["variant"], "resampler": best["resampler"], "feature_set": fs,
                                "jobs": jobs, "selected_by_val_auprc": best["val_auprc"]})
    for model in c01_ablation.models():
        for loss in ["bce", "oac_full"]:
            for fs in m01_data.FEATURE_SETS:
                entries.append({"group": f"COST-{model}", "track": "COST", "model": model, "variant": loss,
                                "resampler": "none", "feature_set": fs, "jobs": "cost"})
    for e in entries:
        e["name"] = m02_default.job_name(e["feature_set"], m01_data.MODEL_KEY, HORIZON, e["model"], e["variant"],
                                         e["resampler"])
        e["id"] = f"{e['group']} {e['model']} {e['variant']}" + \
                  (f"/{e['resampler']}" if e["resampler"] != "none" else "") + f" {e['feature_set']}"
    utils.save_json(entries, SELECTION_JSON, indent=2)
    return entries


def load_predictions(entries, ctx):
    frames, thresholds = {}, {}
    keyed = ctx.set_index(["patient_id", "ICULOS"])
    for e in entries:
        jobs_dir = JOBS_DIRS[e["jobs"]]
        val = m05_evaluate.load_preds(jobs_dir, e["name"], "val")
        test = m05_evaluate.load_preds(jobs_dir, e["name"], "test")
        threshold = a02_train_eval.threshold_at_specificity(val["y"].to_numpy(), val["p"].to_numpy())
        test = test[["patient_id", "ICULOS", "y", "p"]].join(keyed, on=["patient_id", "ICULOS"])
        assert test["hospital"].notna().all(), f"{e['name']}: test rows without context"
        test["alarm"] = test["p"].to_numpy() > threshold
        test["lead"] = test["onset_hour"] - test["ICULOS"]
        frames[e["id"]], thresholds[e["id"]] = test, threshold
    return frames, thresholds


def ident(e):
    return {"model_id": e["id"], "group": e["group"], "track": e["track"], "model": e["model"],
            "variant": e["variant"], "resampler": e["resampler"], "feature_set": e["feature_set"]}


def headline(entries):
    """The models shown in the figures: best ML and best DL (BASE, NOVEL), XGBoost OAC vs BCE (NOVEL)."""
    keep = []
    for e in entries:
        if e["group"] in ["ML-1", "DL-1"]:
            keep.append(e["id"])
        elif e["group"] == "COST-XGBoost" and e["feature_set"] == "NOVEL":
            keep.append(e["id"])
    return keep


# ---- E1 lead time ----

def e1_lead_time(entries, frames):
    rows = []
    for e in entries:
        t = frames[e["id"]]
        for lo, hi in config.LEAD_BINS:
            sel = (t["lead"] > lo) & (t["lead"] <= hi)
            rows.append({**ident(e), "hours_before_onset": f"{lo}-{hi}", "rows": int(sel.sum()),
                         "patients": int(t.loc[sel, "patient_id"].nunique()),
                         "sensitivity": float(t.loc[sel, "alarm"].mean()) if sel.any() else np.nan})
    return pd.DataFrame(rows)


def plot_e1(table, entries):
    groups = list(dict.fromkeys(e["group"] for e in entries))
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.5), sharey=True)
    bins = [f"{lo}-{hi}" for lo, hi in config.LEAD_BINS]
    for ax, group in zip(np.atleast_1d(axes), groups):
        for model_id, rows in table[table["group"] == group].groupby("model_id"):
            rows = rows.set_index("hours_before_onset").reindex(bins)
            ax.plot(bins, rows["sensitivity"], marker="o", label=model_id.replace(group + " ", ""))
        ax.axvline(2.5, color="grey", ls=":", lw=1)
        ax.set_title(group)
        ax.set_xlabel("Hours before onset")
        ax.set_ylabel("Sensitivity at 90% specificity")
        ax.legend(fontsize=7)
    utils.finish_plot(f"E1: sensitivity vs lead time ({HORIZON} h models; rows beyond {HORIZON} h are early "
                      f"warnings outside the label window)", None, None, FIG + "E1_lead_time.png")


# ---- E2 false alarms ----

def alarm_episodes(frame):
    """Number of runs of consecutive alarm hours per patient."""
    f = frame.sort_values(["patient_id", "ICULOS"])
    same = (f["patient_id"].to_numpy()[1:] == f["patient_id"].to_numpy()[:-1]) & \
           (np.diff(f["ICULOS"].to_numpy()) == 1)
    alarm = f["alarm"].to_numpy()
    start = alarm.copy()
    start[1:] &= ~(alarm[:-1] & same)
    return pd.Series(start, index=f.index).groupby(f["patient_id"]).sum()


def e2_false_alarms(entries, frames):
    rows = []
    for e in entries:
        t = frames[e["id"]]
        negative = t[t["y"] == 0]
        never = t[t["onset_hour"].isna()]
        episodes = alarm_episodes(never)
        rows.append({**ident(e), "false_alarms_per_patient_day": negative["alarm"].sum() / (len(negative) / 24),
                     "alarm_episodes_per_non_septic_patient": float(episodes.mean()),
                     "non_septic_patients_with_alarm": float((episodes > 0).mean()),
                     "non_septic_patients": int(len(episodes))})
    return pd.DataFrame(rows)


def plot_e2(table, entries):
    keep = headline(entries)
    t = table[table["model_id"].isin(keep)].set_index("model_id").reindex(keep)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, col, label in zip(axes, ["false_alarms_per_patient_day", "alarm_episodes_per_non_septic_patient"],
                              ["False alarms per patient-day", "Alarm episodes per non-septic patient"]):
        ax.barh(t.index, t[col], color=["tab:red" if "NOVEL" in i else "tab:blue" for i in t.index])
        ax.set_title(label)
        ax.set_xlabel(label)
        ax.set_ylabel("Model")
    utils.finish_plot("E2: false alarms at the 90%-specificity threshold (test set)", None, None,
                      FIG + "E2_false_alarms.png")


# ---- E3 subgroups ----

def boot_metrics(frame, n_boot, rng):
    """AUROC, AUPRC, FNR and FPR with 95% patient-bootstrap intervals."""
    y = frame["y"].to_numpy()
    p = frame["p"].to_numpy(dtype="float64")
    alarm = frame["alarm"].to_numpy()
    pos, neg = y == 1, y == 0
    out = {"rows": len(y), "patients": int(frame["patient_id"].nunique()), "positive_rows": int(pos.sum()),
           "fnr": (pos & ~alarm).sum() / pos.sum() if pos.any() else np.nan,
           "fpr": (neg & alarm).sum() / neg.sum() if neg.any() else np.nan}
    both = pos.any() and neg.any()
    out["auroc"] = roc_auc_score(y, p) if both else np.nan
    out["auprc"] = average_precision_score(y, p) if both else np.nan
    if not both:
        return out
    codes, uniques = pd.factorize(frame["patient_id"])
    scores = a03_stats.SortedScores(y, p)
    reps = {k: [] for k in ["auroc", "auprc", "fnr", "fpr"]}
    for w in a03_stats.patient_weights(codes, len(uniques), rng, n_boot):
        m = scores.metrics(w)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps["auroc"].append(m["auroc"])
            reps["auprc"].append(m["auprc"])
            reps["fnr"].append((w * (pos & ~alarm)).sum(1) / (w * pos).sum(1))
            reps["fpr"].append((w * (neg & alarm)).sum(1) / (w * neg).sum(1))
    for k, v in reps.items():
        out[f"{k}_lo"], out[f"{k}_hi"] = a03_stats.ci(np.concatenate(v))
    return out


def e3_subgroups(entries, frames):
    rows = []
    rng = np.random.default_rng(config.RANDOM_STATE)
    for e in tqdm(entries, desc="E3 subgroups", unit="model"):
        t = frames[e["id"]]
        for var in GROUP_VARS:
            for value, part in t.groupby(var):
                rows.append({**ident(e), "subgroup": var, "value": value,
                             **boot_metrics(part, config.ERROR_BOOTSTRAP, rng)})
    return pd.DataFrame(rows)


def plot_e3(table, entries):
    keep = headline(entries)
    fig, axes = plt.subplots(len(GROUP_VARS), 1, figsize=(14, 3.6 * len(GROUP_VARS)))
    for ax, var in zip(axes, GROUP_VARS):
        t = table[(table["subgroup"] == var) & table["model_id"].isin(keep)]
        values = sorted(t["value"].unique())
        x = np.arange(len(values))
        width = 0.8 / max(1, len(keep))
        for i, model_id in enumerate(keep):
            rows = t[t["model_id"] == model_id].set_index("value").reindex(values)
            err = np.vstack([rows["auroc"] - rows["auroc_lo"], rows["auroc_hi"] - rows["auroc"]])
            ax.bar(x + (i - len(keep) / 2 + 0.5) * width, rows["auroc"], width, yerr=np.nan_to_num(err), capsize=2,
                   label=model_id)
        ax.set_xticks(x, values)
        ax.set_ylim(0.4, 1.0)
        ax.set_title(f"By {var}")
        ax.set_xlabel(var)
        ax.set_ylabel("Test AUROC (95% CI)")
    axes[0].legend(fontsize=7, ncol=3)
    utils.finish_plot("E3: subgroup AUROC with patient-bootstrap CIs (FNR, FPR and AUPRC in E3_subgroups.csv)",
                      None, None, FIG + "E3_subgroups.png")


# ---- E4 calibration ----

def reliability(y, p, bins=None):
    bins = config.ECE_BINS if bins is None else bins
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        sel = which == b
        if sel.any():
            rows.append({"bin": b, "mean_predicted": float(p[sel].mean()), "observed_rate": float(y[sel].mean()),
                         "rows": int(sel.sum())})
    curve = pd.DataFrame(rows)
    ece = float((curve["rows"] / len(y) * (curve["observed_rate"] - curve["mean_predicted"]).abs()).sum())
    return curve, ece


def e4_calibration(entries, frames):
    summary, curves = [], []
    for e in entries:
        t = frames[e["id"]]
        for scope, part in [("all", t)] + [(f"hospital {h}", g) for h, g in t.groupby("hospital")]:
            y, p = part["y"].to_numpy(), part["p"].to_numpy(dtype="float64")
            curve, ece = reliability(y, p)
            summary.append({**ident(e), "scope": scope, "ece": ece, "brier": float(((p - y) ** 2).mean()),
                            "mean_predicted": float(p.mean()), "observed_rate": float(y.mean())})
            curves.append(curve.assign(model_id=e["id"], scope=scope))
    return pd.DataFrame(summary), pd.concat(curves, ignore_index=True)


def plot_e4(curves, entries):
    keep = headline(entries)
    scopes = list(dict.fromkeys(curves["scope"]))
    fig, axes = plt.subplots(1, len(scopes), figsize=(6 * len(scopes), 5.5), sharey=True)
    for ax, scope in zip(np.atleast_1d(axes), scopes):
        for model_id in keep:
            c = curves[(curves["model_id"] == model_id) & (curves["scope"] == scope)]
            ax.plot(c["mean_predicted"], c["observed_rate"], marker="o", label=model_id)
        ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
        ax.set_title(scope)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive rate")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    utils.finish_plot("E4: reliability curves (10 equal-width bins; ECE in E4_calibration.csv)", None, None,
                      FIG + "E4_calibration.png")


# ---- E5 disagreement ----

def patient_outcomes(frame):
    """Per patient: septic (has a positive row), detected (an alarm on a positive row), any alarm."""
    g = frame.groupby("patient_id")
    out = pd.DataFrame({"septic": g["y"].max() == 1, "never_septic": g["onset_hour"].apply(lambda s: s.isna().all()),
                        "any_alarm": g["alarm"].any()})
    detected = frame[frame["y"] == 1].groupby("patient_id")["alarm"].any()
    out["detected"] = detected.reindex(out.index, fill_value=False).astype(bool)
    out = out.astype({"septic": bool, "never_septic": bool, "any_alarm": bool})
    out = out[out["septic"] | out["never_septic"]]
    out["correct"] = np.where(out["septic"], out["detected"], ~out["any_alarm"])
    return out


def mcnemar(a_correct, b_correct):
    b = int((a_correct & ~b_correct).sum())
    c = int((~a_correct & b_correct).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


def pairs(entries):
    by_id = {e["id"]: e for e in entries}
    find = {(e["group"], e["variant"], e["feature_set"]): e["id"] for e in entries}
    out = []
    for e in entries:
        if e["feature_set"] == "BASE":
            out.append(("BASE vs NOVEL", e["id"], find[(e["group"], e["variant"], "NOVEL")]))
    for fs in m01_data.FEATURE_SETS:
        ml = [e for e in entries if e["group"] == "ML-1" and e["feature_set"] == fs]
        dl = [e for e in entries if e["group"] == "DL-1" and e["feature_set"] == fs]
        if ml and dl:
            out.append(("ML vs DL", ml[0]["id"], dl[0]["id"]))
        for model in c01_ablation.models():
            key = (f"COST-{model}", "bce", fs), (f"COST-{model}", "oac_full", fs)
            if key[0] in find and key[1] in find:
                out.append(("OAC vs BCE", find[key[1]], find[key[0]]))
    return [(kind, by_id[a], by_id[b]) for kind, a, b in out]


def e5_disagreement(entries, frames):
    outcomes = {e["id"]: patient_outcomes(frames[e["id"]]) for e in entries}
    rows = []
    for kind, a, b in pairs(entries):
        oa, ob = outcomes[a["id"]], outcomes[b["id"]].reindex(outcomes[a["id"]].index)
        missed_a = set(oa.index[oa["septic"] & ~oa["detected"]])
        missed_b = set(ob.index[ob["septic"] & ~ob["detected"]])
        union = missed_a | missed_b
        b_count, c_count, p = mcnemar(oa["correct"].to_numpy(), ob["correct"].to_numpy())
        rows.append({"comparison": kind, "model_a": a["id"], "model_b": b["id"],
                     "septic_patients": int(oa["septic"].sum()), "missed_a": len(missed_a), "missed_b": len(missed_b),
                     "missed_both": len(missed_a & missed_b),
                     "jaccard_missed": len(missed_a & missed_b) / len(union) if union else np.nan,
                     "patients": len(oa), "only_a_correct": b_count, "only_b_correct": c_count, "mcnemar_p": p})
    return pd.DataFrame(rows)


def plot_e5(table):
    t = table.copy()
    t["pair"] = t["model_a"] + "  vs  " + t["model_b"]
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(t) + 2))
    colors = {"BASE vs NOVEL": "tab:purple", "ML vs DL": "tab:green", "OAC vs BCE": "tab:orange"}
    ax.barh(t["pair"], t["jaccard_missed"], color=[colors[k] for k in t["comparison"]])
    for i, (j, p) in enumerate(zip(t["jaccard_missed"], t["mcnemar_p"])):
        ax.text((0 if np.isnan(j) else j) + 0.01, i, f"McNemar p = {p:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.15)
    utils.finish_plot("E5: overlap of missed septic patients (Jaccard) and patient-level McNemar test",
                      "Jaccard index of the missed septic patients", "Model pair", FIG + "E5_disagreement.png")


# ---- E6 observation intensity ----

def e6_intensity(entries, frames):
    rows = []
    for e in entries:
        t = frames[e["id"]]
        for q in QUARTILES:
            part = t[t["lab_quartile"] == q]
            y, alarm = part["y"].to_numpy(), part["alarm"].to_numpy()
            pos, neg = y == 1, y == 0
            rows.append({**ident(e), "lab_quartile": q, "rows": len(part), "patients": int(part["patient_id"].nunique()),
                         "positive_rows": int(pos.sum()),
                         "fnr": (pos & ~alarm).sum() / pos.sum() if pos.any() else np.nan,
                         "fpr": (neg & alarm).sum() / neg.sum() if neg.any() else np.nan,
                         "auroc": roc_auc_score(y, part["p"]) if pos.any() and neg.any() else np.nan})
    return pd.DataFrame(rows)


def plot_e6(table, entries):
    keep = headline(entries)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for ax, metric in zip(axes, ["fnr", "fpr", "auroc"]):
        for model_id in keep:
            rows = table[table["model_id"] == model_id].set_index("lab_quartile").reindex(QUARTILES)
            ax.plot(["Q1", "Q2", "Q3", "Q4"], rows[metric], marker="o", label=model_id)
        ax.set_title(metric.upper())
        ax.set_xlabel("Labs measured per hour so far (quartile of training rows; Q1 = least measured)")
        ax.set_ylabel(metric.upper())
    axes[0].legend(fontsize=7)
    utils.finish_plot("E6: errors by observation intensity (computed from data before each prediction)", None, None,
                      FIG + "E6_observation_intensity.png")


# ---- E7 LIME on missed vs caught septic patients ----

def e7_lime(results, ctx, n_rows=None):
    """For the best ML model of each feature set (validation AUPRC): LIME on one positive row of
    missed septic patients and one of caught septic patients; which features differ."""
    n_rows = config.E7_ROWS_PER_GROUP if n_rows is None else n_rows
    out = []
    for fs in m01_data.FEATURE_SETS:
        cache = os.path.join(config.ERROR_DIR, f"E7_lime_rows_{fs}.parquet")
        if config.RESUME and os.path.exists(cache):
            out.append(pd.read_parquet(cache))
            continue
        sets = m01_data.load_sets(fs, m01_data.MODEL_KEY, HORIZON)
        best = m06_lime.select_best(results, fs, HORIZON)
        name = m02_default.job_name(fs, m01_data.MODEL_KEY, HORIZON, best["model"], best["variant"], best["resampler"])
        print(f"E7 {fs}: LIME for {name} (best validation AUPRC {best['val_auprc']:.4f})")
        model, _ = m06_lime.refit(fs, HORIZON, best, sets)
        p_val = m02_default.predict_proba(model, sets["X_val"])
        threshold = a02_train_eval.threshold_at_specificity(sets["y_val"], p_val)
        p_test = m02_default.predict_proba(model, sets["X_test"])
        test = sets["meta_test"].assign(y=sets["y_test"], p=p_test, alarm=p_test > threshold)
        detected = test[test["y"] == 1].groupby("patient_id")["alarm"].any()
        rng = np.random.default_rng(config.RANDOM_STATE)
        explainer = m06_lime.make_explainer(sets)

        def predict(X):
            p = m02_default.predict_proba(model, X.astype("float32"))
            return np.column_stack([1 - p, p])

        rows = []
        for group, patients in [("missed", detected.index[~detected]), ("caught", detected.index[detected])]:
            patients = rng.choice(np.asarray(patients), min(n_rows, len(patients)), replace=False)
            for pid in tqdm(patients, desc=f"E7 LIME {fs} {group}", unit="patient"):
                candidates = np.nonzero(((test["patient_id"] == pid) & (test["y"] == 1)).to_numpy())[0]
                row = int(rng.choice(candidates))
                exp = explainer.explain_instance(sets["X_test"][row], predict, num_features=m06_lime.TOP,
                                                 num_samples=m06_lime.LIME_SAMPLES)
                weights = np.zeros(len(sets["features"]))
                for j, w in exp.as_map()[1]:
                    weights[j] = w
                rows.append({"feature_set": fs, "model": name, "group": group, "patient_id": pid, "row": row,
                             "p": float(p_test[row]), **{f"w__{f}": w for f, w in zip(sets["features"], weights)},
                             **{f"x__{f}": float(v) for f, v in zip(sets["features"], sets["X_test"][row])}})
        frame = pd.DataFrame(rows)
        storage.save_parquet(frame, cache, index=False)
        out.append(frame)
        del sets
    return out


def e7_table(lime_frames):
    rows = []
    for frame in lime_frames:
        features = [c[3:] for c in frame.columns if c.startswith("w__")]
        g = frame.groupby("group")
        for f in features:
            w, x = g[f"w__{f}"].mean(), g[f"x__{f}"].mean()
            rows.append({"feature_set": frame["feature_set"].iloc[0], "model": frame["model"].iloc[0], "feature": f,
                         "lime_weight_missed": w.get("missed", np.nan), "lime_weight_caught": w.get("caught", np.nan),
                         "value_missed": x.get("missed", np.nan), "value_caught": x.get("caught", np.nan),
                         "patients_missed": int((frame["group"] == "missed").sum()),
                         "patients_caught": int((frame["group"] == "caught").sum())})
    table = pd.DataFrame(rows)
    table["weight_difference"] = table["lime_weight_missed"] - table["lime_weight_caught"]
    table["value_difference_sd"] = table["value_missed"] - table["value_caught"]
    table["abs_difference"] = table["weight_difference"].abs()
    return table.sort_values(["feature_set", "abs_difference"], ascending=[True, False])


def plot_e7(table):
    sets = list(table["feature_set"].unique())
    fig, axes = plt.subplots(1, len(sets), figsize=(9 * len(sets), 6.5))
    for ax, fs in zip(np.atleast_1d(axes), sets):
        t = table[table["feature_set"] == fs].head(m06_lime.TOP)[::-1]
        y = np.arange(len(t))
        ax.barh(y - 0.2, t["lime_weight_missed"], 0.4, label="missed septic patients", color="tab:red")
        ax.barh(y + 0.2, t["lime_weight_caught"], 0.4, label="caught septic patients", color="tab:green")
        ax.set_yticks(y, t["feature"])
        ax.axvline(0, color="grey", lw=1)
        ax.set_title(f"{fs}: {t['model'].iloc[0].split('__')[3]}")
        ax.set_xlabel("Mean LIME weight (towards sepsis)")
        ax.set_ylabel("Feature")
        ax.legend(fontsize=8)
    utils.finish_plot("E7: LIME on missed vs caught septic patients (features with the largest difference)",
                      None, None, FIG + "E7_lime_missed_vs_caught.png")


# ---- all ----

def run(force=False):
    os.makedirs(os.path.join(config.FIGURES_DIR, "error_analysis"), exist_ok=True)
    steps = ["E1_lead_time", "E2_false_alarms", "E3_subgroups", "E4_calibration", "E5_disagreement",
             "E6_observation_intensity", "E7_lime_missed_vs_caught"]
    storage.resume_summary("error analysis", {s: "done" if done(s) else "pending" for s in steps})
    ctx = build_context()
    entries = select_models()
    print("models (chosen on validation AUPRC):")
    utils.show(pd.DataFrame(entries)[["id", "group", "jobs", "name"]])
    frames, thresholds = load_predictions(entries, ctx)
    tables = {}
    for step, fn in [("E1_lead_time", e1_lead_time), ("E2_false_alarms", e2_false_alarms),
                     ("E3_subgroups", e3_subgroups), ("E5_disagreement", e5_disagreement),
                     ("E6_observation_intensity", e6_intensity)]:
        if done(step):
            tables[step] = pd.read_csv(table_path(step))
        else:
            tables[step] = fn(entries, frames)
            save_table(tables[step], step)
    if done("E4_calibration") and os.path.exists(table_path("E4_reliability_curves")):
        tables["E4_calibration"] = pd.read_csv(table_path("E4_calibration"))
        curves = pd.read_csv(table_path("E4_reliability_curves"))
    else:
        tables["E4_calibration"], curves = e4_calibration(entries, frames)
        save_table(curves, "E4_reliability_curves")
        save_table(tables["E4_calibration"], "E4_calibration")
    if done("E7_lime_missed_vs_caught"):
        tables["E7_lime_missed_vs_caught"] = pd.read_csv(table_path("E7_lime_missed_vs_caught"))
    else:
        tables["E7_lime_missed_vs_caught"] = e7_table(e7_lime(pd.read_csv(config.ML_RESULTS_CSV), ctx))
        save_table(tables["E7_lime_missed_vs_caught"], "E7_lime_missed_vs_caught")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plot_e1(tables["E1_lead_time"], entries)
        plot_e2(tables["E2_false_alarms"], entries)
        plot_e3(tables["E3_subgroups"], entries)
        plot_e4(curves, entries)
        plot_e5(tables["E5_disagreement"])
        plot_e6(tables["E6_observation_intensity"], entries)
        plot_e7(tables["E7_lime_missed_vs_caught"])
    return tables


if __name__ == "__main__":
    run()
