"""Classical ML models (1-4): Decision Tree, Random Forest, XGBoost, and Stacking.

Class imbalance is handled strictly via class weights / scale_pos_weight (no SMOTE).
Stacking builds out-of-fold predictions grouped by patient so no patient leaks into
the LogisticRegression meta-learner.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

ML_MODEL_NAMES = ["decision_tree", "random_forest", "xgboost", "stacking"]

_XGB_DEVICE: str | None = None


def xgb_device() -> str:
    """Use CUDA if available and working, otherwise CPU."""
    global _XGB_DEVICE
    if _XGB_DEVICE is None:
        _XGB_DEVICE = "cpu"
        if xgb.build_info().get("USE_CUDA"):
            try:
                xgb.train(
                    {"device": "cuda", "tree_method": "hist"},
                    xgb.DMatrix(np.array([[0.0], [1.0]]), label=[0, 1]),
                    num_boost_round=1,
                )
                _XGB_DEVICE = "cuda"
            except xgb.core.XGBoostError:
                pass
    return _XGB_DEVICE


def _scale_pos_weight(y: np.ndarray) -> float:
    n_pos = max(1, int((y == 1).sum()))
    n_neg = int((y == 0).sum())
    return float(n_neg / n_pos)


def _xgb_predict_proba(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    """Predict positive probabilities via DMatrix to avoid CPU/CUDA inplace_predict warnings."""
    dmat = xgb.DMatrix(np.asarray(X, dtype=np.float32))
    booster = model.get_booster()
    best_iter = getattr(model, "best_iteration", None)
    if best_iter is not None:
        preds = booster.predict(dmat, iteration_range=(0, int(best_iter) + 1))
    else:
        preds = booster.predict(dmat)
    return np.asarray(preds, dtype="float32").ravel()


def _fit_decision_tree(X_tr: np.ndarray, y_tr: np.ndarray, cfg: Dict[str, Any]):
    hp = cfg["models"]["decision_tree"]
    model = DecisionTreeClassifier(
        max_depth=int(hp["max_depth"]),
        min_samples_leaf=int(hp["min_samples_leaf"]),
        class_weight=hp["class_weight"],
        random_state=int(cfg["project"]["seed"]),
    )
    model.fit(X_tr, y_tr)
    return model


def _fit_random_forest(X_tr: np.ndarray, y_tr: np.ndarray, cfg: Dict[str, Any]):
    hp = cfg["models"]["random_forest"]
    n_est = int(hp["n_estimators"])
    model = RandomForestClassifier(
        n_estimators=n_est,
        max_depth=int(hp["max_depth"]),
        min_samples_leaf=int(hp["min_samples_leaf"]),
        class_weight=hp["class_weight"],
        n_jobs=int(hp["n_jobs"]),
        random_state=int(cfg["project"]["seed"]),
    )
    model.fit(X_tr, y_tr)
    return model


def _fit_xgboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    cfg: Dict[str, Any],
) -> xgb.XGBClassifier:
    hp = cfg["models"]["xgboost"]
    n_est = int(hp["n_estimators"])
    early = int(hp["early_stopping_rounds"]) if X_val is not None else None
    model = xgb.XGBClassifier(
        max_depth=int(hp["max_depth"]),
        learning_rate=float(hp["learning_rate"]),
        subsample=float(hp["subsample"]),
        colsample_bytree=float(hp["colsample_bytree"]),
        n_estimators=n_est,
        early_stopping_rounds=early,
        tree_method=hp["tree_method"],
        eval_metric=hp["eval_metric"],
        scale_pos_weight=_scale_pos_weight(y_tr),
        device=xgb_device(),
        random_state=int(cfg["project"]["seed"]),
        n_jobs=-1,
    )
    if X_val is not None and y_val is not None:
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_tr, y_tr, verbose=False)
    return model


def _fit_predict_stacking(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    cfg: Dict[str, Any],
    n_jobs: Optional[int] = None,
    return_meta_features: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Patient-grouped OOF stacking of DT + RF + XGBoost with LogisticRegression meta-learner."""
    eff_cfg = cfg
    if n_jobs is not None:
        rf_hp = {**cfg["models"]["random_forest"], "n_jobs": int(n_jobs)}
        models_hp = {**cfg["models"], "random_forest": rf_hp}
        eff_cfg = {**cfg, "models": models_hp}

    hp = eff_cfg["models"]["stacking"]
    seed = int(eff_cfg["project"]["seed"])
    n_unique_pts = len(np.unique(groups_tr))
    n_oof = min(int(hp["n_oof_folds"]), n_unique_pts)

    oof = np.zeros((len(y_tr), 3), dtype="float32")
    sgkf = StratifiedGroupKFold(n_splits=n_oof, shuffle=True, random_state=seed)

    for fold_idx, (fold_tr, fold_va) in enumerate(sgkf.split(X_tr, y_tr, groups_tr)):
        # Sanity check: zero patient overlap between OOF train and OOF holdout fold
        assert not (set(groups_tr[fold_tr]) & set(groups_tr[fold_va])), "OOF fold patient leakage"
        dt_f = _fit_decision_tree(X_tr[fold_tr], y_tr[fold_tr], eff_cfg)
        rf_f = _fit_random_forest(X_tr[fold_tr], y_tr[fold_tr], eff_cfg)

        # Inner patient-grouped val split inside fold_tr for XGBoost early stopping (never touch fold_va!)
        tr_groups = groups_tr[fold_tr]
        tr_y = y_tr[fold_tr]
        if len(np.unique(tr_groups)) >= 5 and len(np.unique(tr_y)) == 2:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=seed + fold_idx)
            inner_tr, inner_es = next(gss.split(X_tr[fold_tr], tr_y, tr_groups))
            if len(np.unique(tr_y[inner_tr])) == 2 and len(np.unique(tr_y[inner_es])) == 2:
                xgb_f = _fit_xgboost(
                    X_tr[fold_tr[inner_tr]],
                    tr_y[inner_tr],
                    X_tr[fold_tr[inner_es]],
                    tr_y[inner_es],
                    eff_cfg,
                )
            else:
                xgb_f = _fit_xgboost(X_tr[fold_tr], tr_y, None, None, eff_cfg)
        else:
            xgb_f = _fit_xgboost(X_tr[fold_tr], tr_y, None, None, eff_cfg)

        oof[fold_va, 0] = dt_f.predict_proba(X_tr[fold_va])[:, 1]
        oof[fold_va, 1] = rf_f.predict_proba(X_tr[fold_va])[:, 1]
        oof[fold_va, 2] = _xgb_predict_proba(xgb_f, X_tr[fold_va])
        del dt_f, rf_f, xgb_f

    meta = LogisticRegression(
        C=float(hp["meta_C"]),
        max_iter=int(hp["meta_max_iter"]),
        class_weight=None,
        random_state=seed,
    )
    meta.fit(oof, y_tr)

    # Refit base learners on all training rows to score val and test
    dt = _fit_decision_tree(X_tr, y_tr, eff_cfg)
    rf = _fit_random_forest(X_tr, y_tr, eff_cfg)
    xgbm = _fit_xgboost(X_tr, y_tr, X_val, y_val, eff_cfg)

    val_meta_X = np.column_stack(
        [dt.predict_proba(X_val)[:, 1], rf.predict_proba(X_val)[:, 1], _xgb_predict_proba(xgbm, X_val)]
    )
    te_meta_X = np.column_stack(
        [dt.predict_proba(X_te)[:, 1], rf.predict_proba(X_te)[:, 1], _xgb_predict_proba(xgbm, X_te)]
    )
    p_val = meta.predict_proba(val_meta_X)[:, 1].astype("float32")
    p_test = meta.predict_proba(te_meta_X)[:, 1].astype("float32")

    extra = {
        "n_oof_folds": n_oof,
        "rf_n_jobs": int(eff_cfg["models"]["random_forest"]["n_jobs"]),
        "meta_coef": [float(c) for c in meta.coef_.ravel()],
        "meta_intercept": float(meta.intercept_[0]),
    }
    artifact: Dict[str, Any] = {"base_models": {"dt": dt, "rf": rf, "xgb": xgbm}, "meta": meta}
    if return_meta_features:
        artifact["meta_features"] = {
            "oof": oof,
            "val_meta_X": val_meta_X.astype("float32"),
            "te_meta_X": te_meta_X.astype("float32"),
        }
    return p_val, p_test, artifact, extra


def fit_predict_ml(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Train one classical ML model (1-4) and return validation & test probabilities."""
    if model_name == "decision_tree":
        model = _fit_decision_tree(X_train, y_train, cfg)
        return {
            "p_val": model.predict_proba(X_val)[:, 1].astype("float32"),
            "p_test": model.predict_proba(X_test)[:, 1].astype("float32"),
            "model": model,
            "extra": {"tree_depth": int(model.get_depth()), "n_leaves": int(model.get_n_leaves())},
        }
    if model_name == "random_forest":
        model = _fit_random_forest(X_train, y_train, cfg)
        return {
            "p_val": model.predict_proba(X_val)[:, 1].astype("float32"),
            "p_test": model.predict_proba(X_test)[:, 1].astype("float32"),
            "model": model,
            "extra": {"n_estimators": int(model.n_estimators)},
        }
    if model_name == "xgboost":
        model = _fit_xgboost(X_train, y_train, X_val, y_val, cfg)
        best_iter = getattr(model, "best_iteration", None)
        return {
            "p_val": _xgb_predict_proba(model, X_val),
            "p_test": _xgb_predict_proba(model, X_test),
            "model": model,
            "extra": {
                "best_iteration": int(best_iter) if best_iter is not None else int(model.n_estimators),
                "device": xgb_device(),
            },
        }
    if model_name == "stacking":
        p_val, p_test, artifact, extra = _fit_predict_stacking(
            X_train, y_train, groups_train, X_val, y_val, X_test, cfg
        )
        return {"p_val": p_val, "p_test": p_test, "model": artifact, "extra": extra}

    raise ValueError(f"Unknown ML model: {model_name}")
