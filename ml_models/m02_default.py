import json
import multiprocessing
import os
import time

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ablation import a02_train_eval
from data_preprocessing import config, utils
from ml_models import m01_data

ML_MODELS = ["DecisionTree", "RandomForest", "KNN", "SVM", "AdaBoost", "XGBoost"]
ENSEMBLES = ["Stacking", "Blending"]
JOBS_DIR = os.path.join(config.ML_RESULTS_DIR, "jobs")


def make_model(name, params=None, in_ensemble=False):
    """One base model with default hyperparameters, or with the given (tuned) ones.

    Inside Stacking and Blending the SVM skips its probability calibration (an internal
    5-fold refit) and feeds its decision function to the meta-learner instead.
    """
    params = dict(params or {})
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=config.RANDOM_STATE, **params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1, **params)
    if name == "KNN":
        return KNeighborsClassifier(n_jobs=-1, **params)
    if name == "SVM":
        return SVC(probability=not in_ensemble, random_state=config.RANDOM_STATE, **params)
    if name == "AdaBoost":
        depth = params.pop("max_depth", None)
        estimator = DecisionTreeClassifier(max_depth=depth) if depth else None
        return AdaBoostClassifier(estimator=estimator, random_state=config.RANDOM_STATE, **params)
    if name == "XGBoost":
        device = a02_train_eval.xgb_device()
        return XGBClassifier(random_state=config.RANDOM_STATE, n_jobs=-1, device=device, **params)
    raise ValueError(name)


def with_sampler(model, sampler):
    """The model behind a resampler: the imblearn pipeline resamples only the data it is fitted on."""
    return model if sampler is None else Pipeline([("resample", sampler), ("model", model)])


def group_folds(y, groups, k):
    return list(GroupKFold(n_splits=k, shuffle=True, random_state=config.RANDOM_STATE).split(
        np.zeros(len(y)), y, groups))


def make_stacking(params, sampler, y, groups):
    """StackingClassifier over the 6 models; the 5 internal folds are grouped by patient."""
    estimators = [(n, with_sampler(make_model(n, params.get(n), in_ensemble=True), sampler)) for n in ML_MODELS]
    # "auto": predict_proba where a model has it, the decision function for the SVM
    return StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000),
                              cv=group_folds(y, groups, 5), stack_method="auto", n_jobs=-1)


def fit_blending(params, sampler, X, y, groups):
    """Blending by hand: base models on 80% of the patients, a logistic regression on the
    base-model probabilities of the other 20% (the blend holdout)."""
    split = GroupShuffleSplit(n_splits=1, test_size=config.BLEND_HOLDOUT, random_state=config.RANDOM_STATE)
    fit_rows, hold_rows = next(split.split(X, y, groups))
    assert not set(groups[fit_rows]) & set(groups[hold_rows]), "blend holdout shares patients"
    base = {}
    for name in ML_MODELS:
        model = with_sampler(make_model(name, params.get(name), in_ensemble=True), sampler)
        base[name] = model.fit(X[fit_rows], y[fit_rows])
    meta_X = np.column_stack([score(base[n], X[hold_rows]) for n in ML_MODELS])
    meta = LogisticRegression(max_iter=1000).fit(meta_X, y[hold_rows])
    return {"base": base, "meta": meta}


def score(model, X):
    """Probability of sepsis, or the decision function for a model without probabilities."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def predict_proba(model, X):
    if isinstance(model, dict):
        meta_X = np.column_stack([score(model["base"][n], X) for n in ML_MODELS])
        return model["meta"].predict_proba(meta_X)[:, 1]
    return model.predict_proba(X)[:, 1]


def fit_any(name, params, sampler, X, y, groups):
    if name == "Stacking":
        return make_stacking(params, sampler, y, groups).fit(X, y)
    if name == "Blending":
        return fit_blending(params, sampler, X, y, groups)
    return with_sampler(make_model(name, params.get(name)), sampler).fit(X, y)


# ---- jobs: one saved prediction file per (feature set, split, horizon, model, variant, resampler) ----

def job_name(fs, key, horizon, model, variant, resampler="none"):
    return f"{fs}__{m01_data.key_name(key)}__H{horizon}__{model}__{variant}__{resampler}"


def job_done(name):
    return os.path.exists(os.path.join(JOBS_DIR, name + ".json"))


def svm_rows(y):
    """Stratified part of the training sample for the standalone SVM (ML_SVM_ROWS_CAP rows)."""
    if len(y) <= config.ML_SVM_ROWS_CAP:
        return np.arange(len(y))
    rows, _ = train_test_split(np.arange(len(y)), train_size=config.ML_SVM_ROWS_CAP, stratify=y,
                               random_state=config.RANDOM_STATE)
    return np.sort(rows)


def fit_and_predict(model_name, params, sampler, X, y, groups, X_val, X_test, conn):
    """Child process: fit, predict, send the predictions back (or the error)."""
    try:
        start = time.time()
        model = fit_any(model_name, params, sampler, X, y, groups)
        fit_seconds = time.time() - start
        start = time.time()
        p_test = predict_proba(model, X_test)
        predict_seconds = time.time() - start
        conn.send(("ok", fit_seconds, predict_seconds, p_test, predict_proba(model, X_val), predict_proba(model, X)))
    except Exception as error:
        conn.send(("error", repr(error)))
    conn.close()


def run_with_timeout(args, minutes, retries=1):
    """Run fit_and_predict in a separate process and stop it after `minutes`.

    A child that dies without an answer (killed by the OS, e.g. out of memory) is retried once.
    """
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=fit_and_predict, args=(*args, child))
    process.start()
    child.close()
    if parent.poll(minutes * 60):
        try:
            result = parent.recv()
        except EOFError:
            result = ("died",)
        process.join()
    else:
        process.terminate()
        process.join()
        result = ("timeout",)
    if result[0] == "died":
        print(f"fit process died (exit code {process.exitcode}), " + ("retrying" if retries else "giving up"))
        if retries:
            return run_with_timeout(args, minutes, retries - 1)
        raise RuntimeError(f"fit process died twice (exit code {process.exitcode})")
    if result[0] == "error":
        raise RuntimeError(result[1])
    return result


def run_job(name, model_name, params, sampler, sets, train_part="train"):
    """Fit on the training sample (or all training rows), predict train, validation and test.

    The fit runs in its own process with a time limit (ML_FIT_TIMEOUT_MIN); a fit that takes
    longer is recorded as "timeout" and the run continues.
    """
    if job_done(name):
        return
    X, y = sets[f"X_{train_part}"], sets[f"y_{train_part}"]
    meta = sets[f"meta_{train_part}"]
    if model_name == "SVM":
        rows = svm_rows(y)
        X, y, meta = X[rows], y[rows], meta.iloc[rows].reset_index(drop=True)
    groups = meta["patient_id"].to_numpy()
    info = {"name": name, "model": model_name, "train_part": train_part, "train_rows": len(y),
            "test_rows": len(sets["y_test"]),
            "params": params.get(model_name, {}) if model_name in ML_MODELS else params}
    result = run_with_timeout((model_name, params, sampler, X, y, groups, sets["X_val"], sets["X_test"]),
                              config.ML_FIT_TIMEOUT_MIN)
    if result[0] == "timeout":
        info.update({"status": "timeout", "fit_seconds": config.ML_FIT_TIMEOUT_MIN * 60})
        print(f"{name}: TIMEOUT after {config.ML_FIT_TIMEOUT_MIN} min, recorded and skipped")
    else:
        _, fit_seconds, predict_seconds, p_test, p_val, p_train = result
        parts = [("test", p_test, sets["meta_test"], sets["y_test"]), ("val", p_val, sets["meta_val"], sets["y_val"]),
                 ("train", p_train, meta, y)]
        for part, p, part_meta, part_y in parts:
            frame = part_meta[["patient_id", "ICULOS", "onset_hour", "SepsisLabel"]].copy()
            frame["y"] = part_y
            frame["p"] = p.astype("float32")
            frame.to_parquet(os.path.join(JOBS_DIR, f"{name}__{part}.parquet"))
        info.update({"status": "ok", "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
        print(f"{name}: fit {fit_seconds:.1f}s, predict test {predict_seconds:.1f}s")
    with open(os.path.join(JOBS_DIR, name + ".json"), "w") as f:
        json.dump(info, f, default=str)


def run(force=False, horizons=None, feature_sets=None):
    horizons = config.MODEL_HORIZONS if horizons is None else horizons
    for fs in feature_sets or m01_data.FEATURE_SETS:
        for h in horizons:
            sets = m01_data.load_sets(fs, m01_data.MODEL_KEY, h)
            for model in ML_MODELS + ENSEMBLES:
                name = job_name(fs, m01_data.MODEL_KEY, h, model, "default")
                if force and job_done(name):
                    os.remove(os.path.join(JOBS_DIR, name + ".json"))
                run_job(name, model, {}, None, sets)
            # sensitivity: XGBoost and RandomForest on all training rows
            for model in ["XGBoost", "RandomForest"]:
                run_job(job_name(fs, m01_data.MODEL_KEY, h, model, "default_allrows"), model, {}, None, sets,
                        train_part="train_all")


if __name__ == "__main__":
    run()
