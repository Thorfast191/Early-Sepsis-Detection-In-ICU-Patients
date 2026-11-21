"""Cost-function ablation: plain BCE, class-weighted BCE, focal loss and the Onset-Aware Cost
(each part alone and all together), for XGBoost and the best recurrent DL model, BASE and NOVEL,
at the 24 h and 48 h horizons. Training uses the soft targets and weights; evaluation always
uses the ordinary hard labels and the same metrics as Track A and B.

XGBoost and the DL model use float targets and per-row weights. The sklearn models
(DT/RF/AdaBoost/SVM) could only take the OAC weights with hard labels (sample_weight),
so parts (a) and (c) but not (b); KNN takes no sample weights at all. They are therefore
not part of this ablation.
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from tqdm.auto import tqdm

from ablation import a02_train_eval
from cost import oac
from data_preprocessing import config, storage, utils
from dl_models import d01_sequences, d03_train, d04_ablation
from ml_models import m01_data, m02_default, m03_tuned, m05_evaluate

LOSSES = ["bce", "class_weighted_bce", "focal", "oac_a", "oac_b", "oac_c", "oac_full"]
JOBS_DIR = os.path.join(config.COST_DIR, "jobs")
CKPT_DIR = os.path.join(config.COST_DIR, "checkpoints")
REPORTS_DIR = os.path.join(config.COST_DIR, "reports")
DL_LOSS = {"bce": "bce", "class_weighted_bce": "weighted_bce", "focal": "focal"}


def models():
    return ["XGBoost", config.COST_DL_MODEL]


def job(fs, horizon, model, loss):
    return m02_default.job_name(fs, m01_data.MODEL_KEY, horizon, model, loss)


def planned_jobs():
    return [job(fs, h, m, loss) for h in config.COST_HORIZONS for fs in m01_data.FEATURE_SETS
            for m in models() for loss in LOSSES]


def status(name):
    s = m02_default.job_status(name, JOBS_DIR)
    if s == "pending" and os.path.exists(os.path.join(CKPT_DIR, name + ".pt")):
        return "partial"
    return s


def targets_and_weights(meta, horizon, loss):
    """Training target and weight per row (weights None when the loss has none)."""
    if loss in oac.PARTS:
        return oac.oac(meta, horizon, oac.PARTS[loss])
    d = oac.lead_hours(meta["onset_hour"], meta["ICULOS"])
    return oac.hard_labels(d, horizon), None


# ---- XGBoost ----

def focal_objective(gamma):
    """Focal loss (binary, hard labels) as an XGBoost objective; Hessian by central differences."""
    def grad(z, y):
        p = np.clip(1 / (1 + np.exp(-z)), 1e-7, 1 - 1e-7)
        g1 = gamma * p * (1 - p) ** gamma * np.log(p) - (1 - p) ** (gamma + 1)
        g0 = p ** (gamma + 1) - gamma * (1 - p) * p ** gamma * np.log(1 - p)
        return y * g1 + (1 - y) * g0

    def objective(margin, dtrain):
        y = dtrain.get_label()
        eps = 1e-3
        hess = (grad(margin + eps, y) - grad(margin - eps, y)) / (2 * eps)
        return grad(margin, y), np.maximum(hess, 1e-6)
    return objective


def xgb_params(fs):
    """Track A's tuned XGBoost parameters for this feature set (24 h), without its class weight."""
    best = m03_tuned.load_best()
    if fs not in best or "XGBoost" not in best[fs].get(str(config.PRIMARY_HORIZON), {}):
        raise RuntimeError("the cost ablation reuses Track A's tuned XGBoost: run section 4 (m03) first")
    tuned = dict(best[fs][str(config.PRIMARY_HORIZON)]["XGBoost"])
    rounds = int(tuned.pop("n_estimators", 300))
    tuned.pop("scale_pos_weight", None)
    params = {"tree_method": "hist", "device": a02_train_eval.xgb_device(), "seed": config.RANDOM_STATE,
              "nthread": os.cpu_count(), "max_depth": tuned["max_depth"], "eta": tuned["learning_rate"],
              "subsample": tuned["subsample"], "colsample_bytree": tuned["colsample_bytree"],
              "min_child_weight": tuned["min_child_weight"]}
    return params, rounds


def run_xgb(fs, horizon, loss, sets):
    name = job(fs, horizon, "XGBoost", loss)
    if m02_default.job_done(name, JOBS_DIR):
        return
    params, rounds = xgb_params(fs)
    meta = sets["meta_train_all"]
    target, weight = targets_and_weights(meta, horizon, loss)
    assert np.array_equal(target > 0.5, sets["y_train_all"] == 1) or loss in ["oac_b", "oac_full"]
    dtrain = xgb.DMatrix(sets["X_train_all"], label=target, weight=weight)
    obj = None
    if loss == "focal":
        obj = focal_objective(config.FOCAL_GAMMA)
    else:
        params["objective"] = "binary:logistic"
    if loss == "class_weighted_bce":
        y = sets["y_train_all"]
        params["scale_pos_weight"] = float((y == 0).sum() / max(1, (y == 1).sum()))
    start = time.time()
    booster = xgb.train(params, dtrain, num_boost_round=rounds, obj=obj)
    fit_seconds = time.time() - start

    def predict(X):
        margin = booster.predict(xgb.DMatrix(X), output_margin=True)
        return (1 / (1 + np.exp(-margin))).astype("float32")

    start = time.time()
    p_test = predict(sets["X_test"])
    predict_seconds = time.time() - start
    for part, p in [("test", p_test), ("val", predict(sets["X_val"])), ("train", predict(sets["X_train_all"]))]:
        key = "train_all" if part == "train" else part
        frame = sets[f"meta_{key}"][["patient_id", "ICULOS", "onset_hour", "SepsisLabel"]].copy()
        # evaluation always uses the hard labels
        frame["y"] = sets[f"y_{key}"]
        frame["p"] = p
        storage.save_parquet(frame, os.path.join(JOBS_DIR, f"{name}__{part}.parquet"))
    info = {"name": name, "model": "XGBoost", "loss": loss, "train_part": "train_all",
            "train_rows": len(target), "test_rows": len(sets["y_test"]), "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds, "rounds": rounds, "params": params,
            "weight_mean": None if weight is None else float(weight.mean()),
            "soft_rows": int(((target > 0) & (target < 1)).sum())}
    m02_default.finish_job(name, info, JOBS_DIR)
    print(f"{name}: fit {fit_seconds:.0f}s")


# ---- DL ----

def dl_config(fs):
    try:
        return d04_ablation.tuned_config(fs, config.PRIMARY_HORIZON, config.COST_DL_MODEL)
    except KeyError:
        raise RuntimeError(f"the cost ablation reuses Track B's tuned {config.COST_DL_MODEL}: "
                           f"run section 5 (d04) first")


def run_dl(fs, horizon, loss, arrays):
    kind = config.COST_DL_MODEL
    name = job(fs, horizon, kind, loss)
    if m02_default.job_done(name, JOBS_DIR):
        return
    cfg = dl_config(fs)
    targets = weights = None
    if loss in oac.PARTS:
        rows = arrays["rows"]["train"]
        target, weight = targets_and_weights(arrays["meta"].iloc[rows], horizon, loss)
        # full-length arrays; only the training rows are ever used for the loss
        targets = arrays["y"].astype("float32").copy()
        weights = np.ones(len(targets), dtype="float32")
        targets[rows], weights[rows] = target, weight
    dl_loss = DL_LOSS.get(loss, "oac")
    (model, state), used = d03_train.with_fallback(name, arrays, lambda a: d03_train.train(
        kind, cfg, a, config.SEQ_LEN, os.path.join(CKPT_DIR, name + ".pt"), loss=dl_loss, targets=targets,
        weights=weights, label=name))
    d04_ablation.save_job(name, model, state, used, config.SEQ_LEN, cfg, kind, JOBS_DIR,
                          {"loss": loss, "dl_loss": dl_loss})


# ---- evaluation ----

def bars(results, horizon):
    w = m05_evaluate.wide(results[results["horizon"] == horizon], ["auprc", "auprc_lo", "auprc_hi",
                                                                   "sensitivity_spec90"])
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for i, model in enumerate(models()):
        for j, metric in enumerate(["auprc", "sensitivity_spec90"]):
            ax = axes[i, j]
            x = np.arange(len(LOSSES))
            for k, (fs, color) in enumerate([("BASE", "tab:blue"), ("NOVEL", "tab:red")]):
                rows = w[(w["model"] == model) & (w["feature_set"] == fs)].set_index("variant").reindex(LOSSES)
                err = None
                if metric == "auprc":
                    err = np.vstack([rows["auprc"] - rows["auprc_lo"], rows["auprc_hi"] - rows["auprc"]])
                ax.bar(x + (k - 0.5) * 0.4, rows[metric], 0.4, yerr=err, capsize=2, color=color, label=fs)
            ax.set_xticks(x, LOSSES, rotation=25)
            ax.set_title(f"{model}: test {metric}")
            ax.set_xlabel("Training loss")
            ax.set_ylabel(metric)
            ax.legend()
    utils.finish_plot(f"Cost-function ablation, {horizon} h horizon (hard-label evaluation)", None, None,
                      f"cost/c01_losses_H{horizon}.png")


def evaluate():
    results = m05_evaluate.evaluate(JOBS_DIR, REPORTS_DIR)
    utils.save_csv(results, config.COST_RESULTS_CSV, index=False)
    for h in sorted(results["horizon"].unique()):
        bars(results, h)
        print(f"\ncost ablation, horizon {h} h:")
        table = m05_evaluate.summary_table(results, h).rename(columns={"variant": "loss"})
        utils.show(table.drop(columns=["resampler", "class_weighting"]))
    return results


def run(force=False):
    for folder in [JOBS_DIR, CKPT_DIR, REPORTS_DIR, os.path.join(config.FIGURES_DIR, "cost")]:
        os.makedirs(folder, exist_ok=True)
    names = planned_jobs()
    storage.resume_summary("cost ablation", {n: status(n) for n in names})
    bar = tqdm(total=len(names), desc="cost ablation", unit="job")
    for h in config.COST_HORIZONS:
        for fs in m01_data.FEATURE_SETS:
            if not all(m02_default.job_done(job(fs, h, "XGBoost", loss), JOBS_DIR) for loss in LOSSES):
                sets = m01_data.load_sets(fs, m01_data.MODEL_KEY, h)
                for loss in LOSSES:
                    run_xgb(fs, h, loss, sets)
                    bar.update()
                del sets
            else:
                bar.update(len(LOSSES))
            if not all(m02_default.job_done(job(fs, h, config.COST_DL_MODEL, loss), JOBS_DIR) for loss in LOSSES):
                arrays = d01_sequences.load_arrays(fs, m01_data.MODEL_KEY, h)
                for loss in LOSSES:
                    run_dl(fs, h, loss, arrays)
                    bar.update()
                del arrays
            else:
                bar.update(len(LOSSES))
    bar.close()
    return evaluate()


if __name__ == "__main__":
    run()
