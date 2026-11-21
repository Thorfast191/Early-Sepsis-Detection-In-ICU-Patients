import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from ablation import a02_train_eval
from data_preprocessing import config, utils
from ml_models import m01_data, m02_default, m03_tuned, m04_resampling, m05_evaluate

CASES = {"true positive": 3, "false negative": 2, "false positive": 2}
LIME_SAMPLES = 2000
TOP = 15
LIME_JSON = os.path.join(config.RESULTS_DIR, "ml_lime_top_features.json")


def select_best(results, fs, horizon):
    """Best model of a feature set by VALIDATION AUPRC; test metrics are never looked at."""
    val = results[(results["split"] == "MODEL") & (results["horizon"] == horizon)
                  & (results["feature_set"] == fs) & (results["metric"] == "val_auprc")]
    best = val.loc[val["value"].idxmax()]
    return {"model": best["model"], "variant": best["variant"], "resampler": best["resampler"],
            "val_auprc": float(best["value"])}


def refit(fs, horizon, best, sets):
    """Fit the chosen model again exactly as in its job (all models use random_state 42)."""
    params = m03_tuned.best_params(fs, horizon) if best["variant"].startswith("tuned") else {}
    params = {n: params[n] for n in m02_default.ML_MODELS} if params else {}
    sampler = None if best["resampler"] == "none" else m04_resampling.make_sampler(best["resampler"])
    part = "train_all" if best["variant"].endswith("allrows") else "train"
    X, y = sets[f"X_{part}"], sets[f"y_{part}"]
    groups = sets[f"meta_{part}"]["patient_id"].to_numpy()
    if best["model"] == "SVM":
        rows = m02_default.svm_rows(y)
        X, y, groups = X[rows], y[rows], groups[rows]
    model = m02_default.fit_any(best["model"], params, sampler, X, y, groups)
    return model, part


def make_explainer(sets):
    """LIME learns its feature statistics from the training sample only."""
    return LimeTabularExplainer(sets["X_train"], feature_names=sets["features"],
                                class_names=["no sepsis", "sepsis"], mode="classification",
                                discretize_continuous=True, random_state=config.RANDOM_STATE)


def pick_cases(y, p, threshold, rng):
    alarm = p > threshold
    kinds = {"true positive": (y == 1) & alarm, "false negative": (y == 1) & ~alarm,
             "false positive": (y == 0) & alarm}
    picks = []
    for kind, n in CASES.items():
        rows = np.nonzero(kinds[kind])[0]
        for row in rng.choice(rows, min(n, len(rows)), replace=False):
            picks.append((kind, int(row)))
    return picks


def explain(fs, horizon, results):
    sets = m01_data.load_sets(fs, m01_data.MODEL_KEY, horizon)
    best = select_best(results, fs, horizon)
    name = m02_default.job_name(fs, m01_data.MODEL_KEY, horizon, best["model"], best["variant"], best["resampler"])
    print(f"{fs}: best model by validation AUPRC is {name} (val AUPRC {best['val_auprc']:.4f})")
    model, part = refit(fs, horizon, best, sets)
    saved = m05_evaluate.load_preds(m02_default.JOBS_DIR, name, "test")["p"].to_numpy()
    p_test = m02_default.predict_proba(model, sets["X_test"])
    print(f"refitted model reproduces the saved test predictions (max diff {np.abs(p_test - saved).max():.2e})")

    def predict(X):
        p = m02_default.predict_proba(model, X.astype("float32"))
        return np.column_stack([1 - p, p])

    explainer = make_explainer(sets)
    p_val = m02_default.predict_proba(model, sets["X_val"])
    threshold = a02_train_eval.threshold_at_specificity(sets["y_val"], p_val)
    rng = np.random.default_rng(config.RANDOM_STATE)
    for i, (kind, row) in enumerate(pick_cases(sets["y_test"], p_test, threshold, rng)):
        exp = explainer.explain_instance(sets["X_test"][row], predict, num_features=10, num_samples=LIME_SAMPLES)
        exp.as_pyplot_figure()
        meta = sets["meta_test"].iloc[row]
        plt.gca().set_xlabel("LIME weight (towards sepsis)")
        plt.gca().set_ylabel("Feature condition")
        utils.finish_plot(f"{fs} {best['model']}: {kind}, patient {meta['patient_id']} hour {int(meta['ICULOS'])}, "
                          f"p = {p_test[row]:.2f}", "LIME weight (towards sepsis)", "Feature condition",
                          config.ML_MODEL_FIG_PREFIX + f"m06_lime_{fs}_case{i + 1}_{kind.replace(' ', '_')}.png")

    rows = rng.choice(len(sets["y_test"]), min(config.LIME_AGGREGATE_ROWS, len(sets["y_test"])), replace=False)
    total = np.zeros(len(sets["features"]))
    for row in rows:
        exp = explainer.explain_instance(sets["X_test"][row], predict, num_features=TOP, num_samples=LIME_SAMPLES)
        for j, weight in exp.as_map()[1]:
            total[j] += abs(weight)
    mean = pd.Series(total / len(rows), index=sets["features"]).sort_values(ascending=False)
    head = mean.head(TOP)[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(head.index, head.values, color="tab:red" if fs == "NOVEL" else "tab:blue")
    utils.finish_plot(f"Top {TOP} LIME features, {fs} {best['model']} ({len(rows)} random test rows)",
                      "Mean |LIME weight|", "Feature", config.ML_MODEL_FIG_PREFIX + f"m06_lime_top_{fs}.png")
    return {**best, "feature_set": fs, "job": name, "top_features": mean.head(TOP).round(5).to_dict()}


def run(force=False, horizon=None):
    horizon = config.PRIMARY_HORIZON if horizon is None else horizon
    results = pd.read_csv(config.ML_RESULTS_CSV)
    out = []
    for fs in m01_data.FEATURE_SETS:
        info = explain(fs, horizon, results)
        out.append(info)
        print(f"top {TOP} LIME features for {fs}:")
        utils.show(pd.Series(info["top_features"]).to_frame("mean |weight|"))
    with open(LIME_JSON, "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run()
