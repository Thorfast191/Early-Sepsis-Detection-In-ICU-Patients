import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV, train_test_split

from tqdm.auto import tqdm

from data_preprocessing import config, storage, utils
from ml_models import m01_data, m02_default

SUBSAMPLED_SEARCH = ["SVM", "KNN"]
SEARCH_DIR = os.path.join(config.ML_RESULTS_DIR, "searches")
SINGLE_THREADED = ["DecisionTree", "AdaBoost", "SVM"]


def search_space(name, y):
    ratio = float((y == 0).sum() / max(1, (y == 1).sum()))
    spaces = {
        "DecisionTree": {"max_depth": [3, 5, 8, 12, 16, None], "min_samples_leaf": [1, 5, 20, 50, 100],
                         "class_weight": [None, "balanced"]},
        "RandomForest": {"n_estimators": [100, 200, 300], "max_depth": [6, 10, 16, None],
                         "max_features": ["sqrt", 0.2, 0.4], "min_samples_leaf": [1, 5, 20, 50],
                         "class_weight": [None, "balanced", "balanced_subsample"]},
        "KNN": {"n_neighbors": [5, 11, 21, 51, 101], "weights": ["uniform", "distance"], "p": [1, 2]},
        "SVM": {"C": loguniform(0.1, 100), "gamma": ["scale", 1e-3, 3e-3, 1e-2, 3e-2],
                "class_weight": [None, "balanced"]},
        "AdaBoost": {"n_estimators": [50, 100, 200, 400], "learning_rate": loguniform(0.01, 1),
                     "estimator__max_depth": [1, 2, 3]},
        "XGBoost": {"n_estimators": randint(100, 800), "max_depth": randint(3, 10),
                    "learning_rate": loguniform(0.01, 0.3), "subsample": uniform(0.6, 0.4),
                    "colsample_bytree": uniform(0.5, 0.5), "scale_pos_weight": [1.0, float(np.sqrt(ratio)), ratio],
                    "min_child_weight": [1, 3, 5, 10]},
    }
    return spaces[name]


def search_estimator(name):
    model = m02_default.make_model(name, {"max_depth": 1} if name == "AdaBoost" else None)
    if name == "SVM":
        # the ranking score (average precision) only needs the decision function, so the
        # search skips the slow probability calibration; the final refit turns it back on
        model.set_params(probability=False)
    return model


def clean_params(name, params):
    """Search parameters -> make_model parameters (JSON-friendly)."""
    out = {}
    for k, v in params.items():
        k = "max_depth" if k == "estimator__max_depth" else k
        out[k] = v.item() if hasattr(v, "item") else v
    return out


def tune_one(name, sets):
    X, y, groups = sets["X_train"], sets["y_train"], sets["groups_train"]
    if name in SUBSAMPLED_SEARCH and len(y) > config.ML_SEARCH_ROWS_SVM_KNN:
        rows, _ = train_test_split(np.arange(len(y)), train_size=config.ML_SEARCH_ROWS_SVM_KNN, stratify=y,
                                   random_state=config.RANDOM_STATE)
        X, y, groups = X[rows], y[rows], groups[rows]
    search = RandomizedSearchCV(search_estimator(name), search_space(name, sets["y_train"]),
                                n_iter=config.ML_SEARCH_ITER, scoring="average_precision",
                                cv=m02_default.group_folds(y, groups, config.ML_SEARCH_FOLDS),
                                random_state=config.RANDOM_STATE, refit=False, error_score="raise",
                                # single-threaded models search in parallel; RF, KNN and XGBoost
                                # already use every core inside each fit
                                n_jobs=config.N_JOBS if name in SINGLE_THREADED else None)
    start = time.time()
    search.fit(X, y)
    return search, time.time() - start, len(y)


def search_path(fs, horizon, name):
    return os.path.join(SEARCH_DIR, f"{fs}_H{horizon}_{name}.csv")


def load_best():
    if utils.is_done(config.ML_BEST_PARAMS_JSON):
        with open(config.ML_BEST_PARAMS_JSON) as f:
            return json.load(f)
    return {}


def save_best(best):
    utils.save_json(best, config.ML_BEST_PARAMS_JSON, indent=2)


def best_params(fs, horizon):
    return load_best()[fs][str(horizon)]


def planned_jobs(feature_sets=None, horizons=None):
    horizons = config.MODEL_HORIZONS if horizons is None else horizons
    return [m02_default.job_name(fs, m01_data.MODEL_KEY, h, m, "tuned")
            for fs in feature_sets or m01_data.FEATURE_SETS for h in horizons
            for m in m02_default.ML_MODELS + m02_default.ENSEMBLES]


def search_status(best, fs, h, name):
    if name in best.get(fs, {}).get(str(h), {}):
        return "done"
    return "partial" if os.path.exists(search_path(fs, h, name) + ".tmp") else "pending"


def run(force=False, horizons=None, feature_sets=None):
    horizons = config.MODEL_HORIZONS if horizons is None else horizons
    feature_sets = feature_sets or m01_data.FEATURE_SETS
    os.makedirs(SEARCH_DIR, exist_ok=True)
    best = {} if force or not config.RESUME else load_best()
    storage.resume_summary("Track A searches", {f"{fs} H{h} {n}": search_status(best, fs, h, n)
                                                for fs in feature_sets for h in horizons
                                                for n in m02_default.ML_MODELS})
    names = planned_jobs(feature_sets, horizons)
    storage.resume_summary("Track A tuned models", {n: m02_default.job_status(n) for n in names})
    bar = tqdm(total=len(names) + len(feature_sets) * len(horizons) * len(m02_default.ML_MODELS),
               desc="Track A searches + tuned", unit="step")
    for fs in feature_sets:
        for h in horizons:
            sets = m01_data.load_sets(fs, m01_data.MODEL_KEY, h)
            entry = best.setdefault(fs, {}).setdefault(str(h), {})
            for name in m02_default.ML_MODELS:
                if name not in entry:
                    search, seconds, rows = tune_one(name, sets)
                    # every finished search is saved, so a restart does not redo it
                    utils.save_csv(pd.DataFrame(search.cv_results_).drop(columns="params"),
                                   search_path(fs, h, name), index=False)
                    params, score = clean_params(name, search.best_params_), float(search.best_score_)
                    entry[name] = params
                    entry.setdefault("_search", {})[name] = {"cv_average_precision": score, "seconds": seconds,
                                                             "search_rows": rows}
                    save_best(best)
                    print(f"{fs} H{h} {name}: best CV AUPRC {score:.4f} in {seconds:.0f}s on {rows} rows, {params}")
                bar.update()
            params = {n: entry[n] for n in m02_default.ML_MODELS}
            for model in m02_default.ML_MODELS + m02_default.ENSEMBLES:
                # the tuned parameters are refitted on the whole training sample
                m02_default.run_job(m02_default.job_name(fs, m01_data.MODEL_KEY, h, model, "tuned"), model,
                                    params, None, sets)
                bar.update()
    bar.close()
    for fs, by_h in best.items():
        for h, entry in by_h.items():
            print(f"\nbest parameters, {fs}, horizon {h} h:")
            for name in m02_default.ML_MODELS:
                print(f"  {name}: {entry[name]}")
    return best


if __name__ == "__main__":
    run()
