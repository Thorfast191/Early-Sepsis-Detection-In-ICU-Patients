import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, roc_auc_score)

from ablation import a02_train_eval, a03_stats
from data_preprocessing import config, utils
from ml_models import m02_default

JOB_COLS = ["feature_set", "split", "horizon", "model", "variant", "resampler"]
REPORTS_DIR = os.path.join(config.ML_RESULTS_DIR, "reports")
MODEL_ORDER = m02_default.ML_MODELS + m02_default.ENSEMBLES


def parse(name):
    fs, split, horizon, model, variant, resampler = name.split("__")
    return {"feature_set": fs, "split": split, "horizon": int(horizon[1:]), "model": model,
            "variant": variant, "resampler": resampler}


def load_preds(jobs_dir, name, part):
    frame = pd.read_parquet(os.path.join(jobs_dir, f"{name}__{part}.parquet"))
    frame["y"] = frame["y"].astype(int)
    return frame


def job_index(jobs_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(jobs_dir, "*.json"))):
        with open(path) as f:
            info = json.load(f)
        rows.append({**parse(info["name"]), **info})
    return pd.DataFrame(rows)


def point_metrics(train, val, test, info):
    """Metrics of one job; the 90%-specificity threshold comes from the validation set."""
    threshold = a02_train_eval.threshold_at_specificity(val["y"].to_numpy(), val["p"].to_numpy())
    y, p = test["y"].to_numpy(), test["p"].to_numpy()
    alarm = p > threshold
    tp, fn = int((alarm & (y == 1)).sum()), int((~alarm & (y == 1)).sum())
    fp, tn = int((alarm & (y == 0)).sum()), int((~alarm & (y == 0)).sum())
    half = p >= 0.5
    report = classification_report(y, half, output_dict=True, zero_division=0)
    return {
        "train_accuracy": accuracy_score(train["y"], train["p"] >= 0.5),
        "test_accuracy": accuracy_score(y, half),
        "balanced_accuracy": balanced_accuracy_score(y, half),
        "precision_0.5": report["1"]["precision"], "recall_0.5": report["1"]["recall"],
        "f1_0.5": report["1"]["f1-score"],
        "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
        "val_auprc": average_precision_score(val["y"], val["p"]),
        "val_auroc": roc_auc_score(val["y"], val["p"]),
        "threshold_spec90": threshold,
        "sensitivity_spec90": tp / (tp + fn) if tp + fn else np.nan,
        "specificity_spec90": tn / (tn + fp) if tn + fp else np.nan,
        "ppv_spec90": tp / (tp + fp) if tp + fp else np.nan,
        "fit_seconds": info["fit_seconds"],
        "predict_ms_per_1000_rows": info["predict_seconds"] / info["test_rows"] * 1000,
        "train_rows": info["train_rows"],
    }


def bootstrap_pair(frames):
    """Patient bootstrap of AUROC/AUPRC for the feature sets of one test set, same resamples."""
    ref = next(iter(frames.values()))
    for frame in frames.values():
        assert frame[["patient_id", "ICULOS", "y"]].equals(ref[["patient_id", "ICULOS", "y"]]), \
            "feature sets have different test rows"
    y = ref["y"].to_numpy()
    codes, uniques = pd.factorize(ref["patient_id"])
    scores = {fs: a03_stats.SortedScores(y, f["p"].to_numpy(dtype="float64")) for fs, f in frames.items()}
    reps = {fs: {"auroc": [], "auprc": []} for fs in frames}
    rng = np.random.default_rng(config.RANDOM_STATE)
    for w in a03_stats.patient_weights(codes, len(uniques), rng, config.N_BOOTSTRAP):
        for fs, s in scores.items():
            m = s.metrics(w)
            reps[fs]["auroc"].append(m["auroc"])
            reps[fs]["auprc"].append(m["auprc"])
    return {fs: {k: np.concatenate(v) for k, v in r.items()} for fs, r in reps.items()}


def evaluate(jobs_dir, reports_dir=REPORTS_DIR):
    os.makedirs(reports_dir, exist_ok=True)
    index = job_index(jobs_dir)
    rows = []
    group_cols = ["split", "horizon", "model", "variant", "resampler"]
    for key, jobs in index.groupby(group_cols):
        frames = {}
        for job in jobs.itertuples():
            if getattr(job, "status", "ok") == "timeout":
                # the fit hit ML_FIT_TIMEOUT_MIN: recorded, no predictions to score
                for metric, value in [("timeout", 1), ("fit_seconds", job.fit_seconds), ("train_rows", job.train_rows)]:
                    rows.append({**dict(zip(group_cols, key)), "feature_set": job.feature_set,
                                 "metric": metric, "value": value})
                continue
            train = load_preds(jobs_dir, job.name, "train")
            val = load_preds(jobs_dir, job.name, "val")
            test = load_preds(jobs_dir, job.name, "test")
            frames[job.feature_set] = test
            metrics = point_metrics(train, val, test, job._asdict())
            report = classification_report(test["y"], test["p"] >= 0.5, digits=3, zero_division=0)
            utils.save_text(f"{job.name}\nclassification report on the test set, threshold 0.5\n\n{report}",
                            os.path.join(reports_dir, job.name + ".txt"))
            cm = confusion_matrix(test["y"], test["p"] >= 0.5, labels=[0, 1])
            metrics.update({"tn": cm[0, 0], "fp": cm[0, 1], "fn": cm[1, 0], "tp": cm[1, 1]})
            for metric, value in metrics.items():
                rows.append({**dict(zip(group_cols, key)), "feature_set": job.feature_set,
                             "metric": metric, "value": value})
        if not frames:
            continue
        reps = bootstrap_pair(frames)
        for fs, r in reps.items():
            for metric in ["auroc", "auprc"]:
                lo, hi = a03_stats.ci(r[metric])
                rows += [{**dict(zip(group_cols, key)), "feature_set": fs, "metric": f"{metric}_lo", "value": lo},
                         {**dict(zip(group_cols, key)), "feature_set": fs, "metric": f"{metric}_hi", "value": hi}]
        if {"BASE", "NOVEL"} <= set(reps):
            for metric in ["auroc", "auprc"]:
                d = reps["NOVEL"][metric] - reps["BASE"][metric]
                score = roc_auc_score if metric == "auroc" else average_precision_score
                point = (score(frames["NOVEL"]["y"], frames["NOVEL"]["p"])
                         - score(frames["BASE"]["y"], frames["BASE"]["p"]))
                lo, hi = a03_stats.ci(d)
                for name, value in [(f"{metric}_diff", point), (f"{metric}_diff_lo", lo),
                                    (f"{metric}_diff_hi", hi), (f"{metric}_diff_p", a03_stats.boot_p(d))]:
                    rows.append({**dict(zip(group_cols, key)), "feature_set": "NOVEL-BASE",
                                 "metric": name, "value": value})
    results = pd.DataFrame(rows)[JOB_COLS + ["metric", "value"]]
    # the double-balancing rule: class weights are off whenever a resampler is used
    results["class_weighting"] = [m02_default.class_weighting(None if r == "none" else r)
                                  for r in results["resampler"]]
    return results


def wide(results, metrics):
    w = results[results["metric"].isin(metrics)].pivot_table(index=JOB_COLS, columns="metric", values="value")
    return w.reset_index()


# ---- plots ----

def fig(name, prefix=None):
    return (config.ML_MODEL_FIG_PREFIX if prefix is None else prefix) + name


def bars_default_vs_tuned(results, horizon, models=MODEL_ORDER, prefix=None):
    w = wide(results[(results["split"] == "MODEL") & (results["horizon"] == horizon)
                     & (results["resampler"] == "none")], ["auroc", "auprc", "auroc_lo", "auroc_hi",
                                                           "auprc_lo", "auprc_hi"])
    w = w[w["variant"].isin(["default", "tuned"]) & w["feature_set"].isin(["BASE", "NOVEL"])]
    groups = [("BASE", "default"), ("BASE", "tuned"), ("NOVEL", "default"), ("NOVEL", "tuned")]
    colors = ["#9ecae1", "#3182bd", "#fc9272", "#de2d26"]
    x = np.arange(len(models))
    width = 0.2
    fig_, axes = plt.subplots(2, 1, figsize=(15, 9))
    for ax, metric in zip(axes, ["auroc", "auprc"]):
        for i, ((fs, variant), color) in enumerate(zip(groups, colors)):
            rows = w[(w["feature_set"] == fs) & (w["variant"] == variant)].set_index("model").reindex(models)
            err = np.vstack([rows[metric] - rows[f"{metric}_lo"], rows[f"{metric}_hi"] - rows[metric]])
            ax.bar(x + (i - 1.5) * width, rows[metric], width, yerr=err, capsize=2, color=color,
                   label=f"{fs} {variant}")
        ax.set_xticks(x, models)
        ax.set_title(f"Test {metric.upper()} (95% patient bootstrap CI)")
        ax.set_xlabel("Model")
        ax.set_ylabel(metric.upper())
        ax.legend(ncol=4)
    utils.finish_plot(f"Default vs tuned models, BASE vs NOVEL ({horizon} h horizon)", None, None,
                      fig(f"m05_default_vs_tuned_H{horizon}.png", prefix))


def resampler_heatmaps(results, horizon):
    w = wide(results[(results["split"] == "MODEL") & (results["horizon"] == horizon)
                     & (results["variant"] == "tuned")], ["auprc", "recall_0.5"])
    order = ["none", "SMOTE", "ADASYN", "BorderlineSMOTE"]
    fig_, axes = plt.subplots(2, 2, figsize=(16, 10))
    for row, fs in enumerate(["BASE", "NOVEL"]):
        for col, metric in enumerate(["auprc", "recall_0.5"]):
            table = (w[w["feature_set"] == fs].pivot(index="model", columns="resampler", values=metric)
                     .reindex(index=MODEL_ORDER, columns=order))
            sns.heatmap(table, annot=True, fmt=".3f", cmap="viridis", ax=axes[row, col])
            axes[row, col].set_title(f"{fs}: test {metric}")
            axes[row, col].set_xlabel("Resampler (training sample only)")
            axes[row, col].set_ylabel("Model (tuned)")
    utils.finish_plot(f"Effect of resampling ({horizon} h horizon)", None, None,
                      fig(f"m05_resampling_heatmap_H{horizon}.png"))


def overfitting_bars(results, horizon, models=MODEL_ORDER, prefix=None):
    w = wide(results[(results["split"] == "MODEL") & (results["horizon"] == horizon)
                     & (results["resampler"] == "none")], ["train_accuracy", "test_accuracy"])
    w = w[w["variant"].isin(["default", "tuned"])]
    fig_, axes = plt.subplots(2, 2, figsize=(16, 9), sharey=True)
    for i, fs in enumerate(["BASE", "NOVEL"]):
        for j, variant in enumerate(["default", "tuned"]):
            rows = w[(w["feature_set"] == fs) & (w["variant"] == variant)].set_index("model").reindex(models)
            x = np.arange(len(models))
            ax = axes[i, j]
            ax.bar(x - 0.2, rows["train_accuracy"], 0.4, label="train (sample)")
            ax.bar(x + 0.2, rows["test_accuracy"], 0.4, label="test")
            ax.set_xticks(x, models, rotation=30)
            ax.set_ylim(0.8, 1.0)
            ax.set_title(f"{fs}, {variant}")
            ax.set_xlabel("Model")
            ax.set_ylabel("Accuracy at threshold 0.5")
            ax.legend()
    utils.finish_plot(f"Train vs test accuracy ({horizon} h horizon); the majority class alone gives about "
                      f"0.96", None, None, fig(f"m05_train_vs_test_accuracy_H{horizon}.png", prefix))


def confusion_grids(index, jobs_dir, horizon, models=MODEL_ORDER, prefix=None):
    """One grid of confusion matrices (threshold 0.5) per feature set, variant and resampler."""
    index = index[(index["split"] == "MODEL") & (index["horizon"] == horizon)]
    for (fs, variant, resampler), jobs in index.groupby(["feature_set", "variant", "resampler"]):
        jobs = jobs.set_index("model").reindex([m for m in models if m in set(jobs["model"])])
        n = len(jobs)
        cols = 4
        fig_, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(4.5 * cols, 4 * int(np.ceil(n / cols))))
        axes = np.atleast_1d(axes).flatten()
        for ax, (model, job) in zip(axes, jobs.iterrows()):
            test = load_preds(jobs_dir, job["name"], "test")
            cm = confusion_matrix(test["y"], test["p"] >= 0.5, labels=[0, 1])
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                        xticklabels=["no sepsis", "sepsis"], yticklabels=["no sepsis", "sepsis"])
            ax.set_title(model)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
        for ax in axes[n:]:
            ax.remove()
        utils.finish_plot(f"Confusion matrices, {fs}, {variant}, resampler {resampler} (test, threshold 0.5)",
                          None, None, fig(f"m05_cm_{fs}_{variant}_{resampler}_H{horizon}.png", prefix))


def summary_table(results, horizon):
    w = wide(results[(results["split"] == "MODEL") & (results["horizon"] == horizon)],
             ["auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi", "train_accuracy",
              "test_accuracy", "recall_0.5", "sensitivity_spec90", "val_auprc", "fit_seconds",
              "predict_ms_per_1000_rows", "train_rows", "timeout"])
    w = w[w["feature_set"].isin(["BASE", "NOVEL"])].copy()
    w["class_weighting"] = [m02_default.class_weighting(None if r == "none" else r) for r in w["resampler"]]
    timeout = w["timeout"].fillna(0) == 1 if "timeout" in w else pd.Series(False, index=w.index)
    for name, metric in [("AUROC [CI]", "auroc"), ("AUPRC [CI]", "auprc")]:
        w[name] = ["timeout" if t else f"{a:.3f} [{l:.3f}, {h:.3f}]"
                   for t, a, l, h in zip(timeout, w[metric], w[f"{metric}_lo"], w[f"{metric}_hi"])]
    cols = ["feature_set", "variant", "resampler", "class_weighting", "model", "train_rows", "AUROC [CI]",
            "AUPRC [CI]", "val_auprc",
            "train_accuracy", "test_accuracy", "recall_0.5", "sensitivity_spec90", "fit_seconds",
            "predict_ms_per_1000_rows"]
    return w[cols].sort_values(["feature_set", "variant", "resampler", "model"]).round(3)


def run(force=False):
    results = evaluate(m02_default.JOBS_DIR)
    utils.save_csv(results, config.ML_RESULTS_CSV, index=False)
    print(f"{len(results)} rows in {os.path.basename(config.ML_RESULTS_CSV)}")
    index = job_index(m02_default.JOBS_DIR)
    for h in sorted(results["horizon"].unique()):
        bars_default_vs_tuned(results, h)
        resampler_heatmaps(results, h)
        overfitting_bars(results, h)
        confusion_grids(index, m02_default.JOBS_DIR, h)
        print(f"\nresults, horizon {h} h (test set of the holdout split):")
        utils.show(summary_table(results, h))
    return results


if __name__ == "__main__":
    run()
