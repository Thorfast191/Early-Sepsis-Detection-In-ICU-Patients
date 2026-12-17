"""Blending & Stacking meta-learner comparison: Without HPO vs. GridSearchCV vs. RandomizedSearchCV.

Strictly uses patient-grouped StratifiedGroupKFold (zero patient overlap across folds)
and never touches role == "test" during fitting or hyperparameter tuning.
"""

import inspect
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.utils import load_json, save_json, set_seed  # Must precede torch on macOS

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    cross_val_score,
)

from src.data import labels as label_mod
from src.data import preprocess as pp_mod
from src.data import splits as split_mod
from src.models.ml_models import _fit_predict_stacking
from src.rubric.common import (
    EXISTING_HOLDOUT_MODELS,
    format_prediction_frame,
    rubric_checkpoint_done,
    rubric_checkpoint_paths,
    rubric_job_id,
    rubric_paths,
    save_rubric_predictions,
    save_rubric_table,
)
from src.rubric.metrics_and_plots import compute_model_metrics

HPO_MODES: Tuple[str, ...] = ("no_hpo", "grid_search", "random_search")


def auto_stacking_n_jobs(override: Optional[int] = None, default: int = 2) -> int:
    """Return runtime n_jobs for stacking base RandomForest (auto-scales on 12-vCPU/52GiB L4 VM)."""
    if override is not None:
        return max(1, int(override))
    cpus = os.cpu_count() or 1
    ram_gib = psutil.virtual_memory().total / (1024**3)
    if cpus >= 12 and ram_gib >= 40.0:
        return min(10, max(8, cpus - 2))
    return int(default)


def build_logreg_hpo_spec(seed: int = 42) -> Dict[str, Any]:
    """Build a warning-free LogisticRegression HPO grid matched to the installed scikit-learn version."""
    sig = inspect.signature(LogisticRegression.__init__)
    params = sig.parameters
    c_values = [0.01, 0.1, 1.0, 10.0]
    alpha_values = [100.0, 10.0, 1.0, 0.1]

    has_alpha = "alpha" in params
    c_deprecated = "C" not in params or str(params["C"].default) == "deprecated"
    penalty_deprecated = "penalty" not in params or str(params["penalty"].default) == "deprecated"

    if has_alpha and c_deprecated:
        regime = "alpha_l1_ratio"
        param_grid: List[Dict[str, Any]] = [
            {
                "solver": ["lbfgs"],
                "l1_ratio": [0.0],
                "alpha": alpha_values,
                "class_weight": [None, "balanced"],
            },
            {
                "solver": ["liblinear"],
                "l1_ratio": [0.0, 1.0],
                "alpha": alpha_values,
                "class_weight": [None, "balanced"],
            },
            {
                "solver": ["saga"],
                "l1_ratio": [0.25, 0.5, 0.75],
                "alpha": alpha_values,
                "class_weight": [None, "balanced"],
            },
        ]
    elif penalty_deprecated:
        # scikit-learn 1.8 - 1.9+: penalty is deprecated; use l1_ratio + C
        regime = "l1_ratio_C"
        param_grid = [
            {
                "solver": ["lbfgs"],
                "l1_ratio": [0.0],
                "C": c_values,
                "class_weight": [None, "balanced"],
            },
            {
                "solver": ["liblinear"],
                "l1_ratio": [0.0, 1.0],
                "C": c_values,
                "class_weight": [None, "balanced"],
            },
            {
                "solver": ["saga"],
                "l1_ratio": [0.25, 0.5, 0.75],
                "C": c_values,
                "class_weight": [None, "balanced"],
            },
        ]
    else:
        # scikit-learn < 1.8: penalty + l1_ratio + C
        regime = "penalty_C"
        param_grid = [
            {
                "solver": ["lbfgs"],
                "penalty": ["l2"],
                "C": c_values,
                "class_weight": [None, "balanced"],
            },
            {
                "solver": ["liblinear"],
                "penalty": ["l1", "l2"],
                "C": c_values,
                "class_weight": [None, "balanced"],
            },
            {
                "solver": ["saga"],
                "penalty": ["elasticnet"],
                "l1_ratio": [0.25, 0.5, 0.75],
                "C": c_values,
                "class_weight": [None, "balanced"],
            },
        ]

    return {
        "regime": regime,
        "sklearn_version": sklearn.__version__,
        "base_estimator": LogisticRegression(max_iter=5000, tol=1e-3, random_state=int(seed)),
        "default_estimator": LogisticRegression(max_iter=1000, random_state=int(seed)),
        "param_grid": param_grid,
    }


def build_patient_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Construct patient-grouped StratifiedGroupKFold indices with zero patient overlap."""
    groups_arr = np.asarray(groups)
    y_arr = np.asarray(y, dtype=int)
    unique_pts = np.unique(groups_arr)
    n_pts = len(unique_pts)
    if n_pts < 2:
        raise ValueError("Need at least 2 unique patients for StratifiedGroupKFold")

    # Ensure k does not exceed the number of positive/negative patients when feasible
    pt_pos = pd.Series(y_arr).groupby(groups_arr).max()
    n_pos_pts = int((pt_pos == 1).sum())
    n_neg_pts = int((pt_pos == 0).sum())
    max_strat_splits = min(n_pos_pts, n_neg_pts) if (n_pos_pts > 0 and n_neg_pts > 0) else n_pts
    k = max(2, min(int(n_splits), n_pts, max(2, max_strat_splits)))

    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=int(seed))
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in sgkf.split(X, y_arr, groups_arr):
        if set(groups_arr[tr_idx]) & set(groups_arr[va_idx]):
            raise AssertionError("StratifiedGroupKFold patient leakage detected")
        splits.append((tr_idx, va_idx))
    return splits


def _oof_predict_probs(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    oof = np.zeros(len(y), dtype="float32")
    for tr_idx, va_idx in cv_splits:
        est = clone(estimator)
        est.fit(X[tr_idx], y[tr_idx])
        oof[va_idx] = est.predict_proba(X[va_idx])[:, 1].astype("float32")
    return oof


def fit_meta_learner_variant(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    groups_fit: np.ndarray,
    X_eval_list: Sequence[np.ndarray],
    mode: str,
    seed: int = 42,
    n_splits: int = 5,
    n_iter: int = 16,
    scoring: str = "average_precision",
    search_n_jobs: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit LogisticRegression meta-learner under no_hpo, grid_search, or random_search."""
    if mode not in HPO_MODES:
        raise ValueError(f"Unknown HPO mode '{mode}'. Expected one of {HPO_MODES}.")

    spec = build_logreg_hpo_spec(seed=seed)
    cv_splits = build_patient_cv_splits(X_fit, y_fit, groups_fit, n_splits=n_splits, seed=seed)
    n_jobs_resolved = (1 if sys.platform == "darwin" else -1) if search_n_jobs is None else int(search_n_jobs)

    t0 = time.time()
    if mode == "no_hpo":
        est = clone(spec["default_estimator"])
        cv_scores = cross_val_score(
            est,
            X_fit,
            y_fit,
            cv=cv_splits,
            scoring=scoring,
            n_jobs=n_jobs_resolved,
        )
        cv_score = float(np.mean(cv_scores))
        est.fit(X_fit, y_fit)
        best_params: Dict[str, Any] = {
            "solver": est.solver,
            "class_weight": est.class_weight,
        }
        if hasattr(est, "C"):
            best_params["C"] = est.C
        if hasattr(est, "l1_ratio"):
            best_params["l1_ratio"] = est.l1_ratio
        if hasattr(est, "alpha"):
            best_params["alpha"] = est.alpha
        n_candidates = 1
    elif mode == "grid_search":
        grid = list(ParameterGrid(spec["param_grid"]))
        search = GridSearchCV(
            estimator=clone(spec["base_estimator"]),
            param_grid=spec["param_grid"],
            cv=cv_splits,
            scoring=scoring,
            n_jobs=n_jobs_resolved,
            refit=True,
        )
        search.fit(X_fit, y_fit)
        est = search.best_estimator_
        cv_score = float(search.best_score_)
        best_params = dict(search.best_params_)
        n_candidates = len(grid)
    else:
        grid = list(ParameterGrid(spec["param_grid"]))
        eff_iter = min(int(n_iter), len(grid))
        search = RandomizedSearchCV(
            estimator=clone(spec["base_estimator"]),
            param_distributions=spec["param_grid"],
            n_iter=eff_iter,
            cv=cv_splits,
            scoring=scoring,
            n_jobs=n_jobs_resolved,
            random_state=int(seed),
            refit=True,
        )
        search.fit(X_fit, y_fit)
        est = search.best_estimator_
        cv_score = float(search.best_score_)
        best_params = dict(search.best_params_)
        n_candidates = eff_iter

    oof_probs = _oof_predict_probs(est, X_fit, y_fit, cv_splits)
    eval_probs = [est.predict_proba(X_ev)[:, 1].astype("float32") for X_ev in X_eval_list]
    elapsed = time.time() - t0

    return {
        "estimator": est,
        "best_params": best_params,
        "cv_score": cv_score,
        "oof_probs": oof_probs,
        "eval_probs": eval_probs,
        "fit_seconds": float(elapsed),
        "sklearn_version": spec["sklearn_version"],
        "hpo_regime": spec["regime"],
        "cv_folds": len(cv_splits),
        "n_candidates": n_candidates,
    }


def load_existing_holdout_predictions(
    cfg: Dict[str, Any],
    horizon: int,
    models: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, List[str]]:
    """Load val & test probabilities from completed holdout__full prediction parquets."""
    pred_dir = Path(cfg["resolved_paths"]["predictions_dir"])
    cand_models = list(EXISTING_HOLDOUT_MODELS) if models is None else list(models)

    val_meta: Optional[pd.DataFrame] = None
    test_meta: Optional[pd.DataFrame] = None
    val_cols: List[np.ndarray] = []
    test_cols: List[np.ndarray] = []
    loaded_names: List[str] = []

    for m in cand_models:
        p_path = pred_dir / f"{m}__holdout__H{int(horizon)}__full.parquet"
        if not p_path.exists():
            continue
        df = pd.read_parquet(p_path)
        v = df[df["role"] == "val"].sort_values(["patient_id", "ICULOS"], kind="stable").reset_index(drop=True)
        t = df[df["role"] == "test"].sort_values(["patient_id", "ICULOS"], kind="stable").reset_index(drop=True)
        if len(v) == 0 or len(t) == 0:
            raise ValueError(f"{p_path.name} has empty val or test rows")

        if val_meta is None:
            val_meta = v[["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour", "y"]].copy()
            test_meta = t[["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour", "y"]].copy()
        else:
            assert test_meta is not None
            if not (
                val_meta["patient_id"].equals(v["patient_id"])
                and val_meta["ICULOS"].equals(v["ICULOS"])
                and val_meta["y"].equals(v["y"])
            ):
                raise AssertionError(f"Validation row alignment mismatch for {p_path.name}")
            if not (
                test_meta["patient_id"].equals(t["patient_id"])
                and test_meta["ICULOS"].equals(t["ICULOS"])
                and test_meta["y"].equals(t["y"])
            ):
                raise AssertionError(f"Test row alignment mismatch for {p_path.name}")

        val_cols.append(v["p"].to_numpy(dtype="float32"))
        test_cols.append(t["p"].to_numpy(dtype="float32"))
        loaded_names.append(m)

    if val_meta is None or test_meta is None or not loaded_names:
        raise FileNotFoundError(
            f"No completed holdout__full H{int(horizon)} prediction parquets found in {pred_dir}"
        )

    overlap = set(val_meta["patient_id"].astype(str)) & set(test_meta["patient_id"].astype(str))
    if overlap:
        raise AssertionError(f"Patient overlap between val and test in loaded predictions: {len(overlap)}")

    X_val = np.column_stack(val_cols).astype("float32")
    X_test = np.column_stack(test_cols).astype("float32")
    return val_meta, test_meta, X_val, X_test, loaded_names


def run_blending_hpo(
    cfg: Dict[str, Any],
    horizon: int = 6,
    models: Optional[Sequence[str]] = None,
    n_splits: int = 5,
    n_iter: int = 16,
    force: bool = False,
) -> List[Dict[str, Any]]:
    """Run Blending (no_hpo, grid_search, random_search) strictly on val and evaluate on test."""
    seed = int(cfg["project"]["seed"])
    h = int(horizon)
    records: List[Dict[str, Any]] = []

    pending = [
        mode
        for mode in HPO_MODES
        if force or not rubric_checkpoint_done(cfg, rubric_job_id(f"blending__{mode}", h))
    ]
    loaded: Optional[Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, List[str]]] = None
    if pending:
        loaded = load_existing_holdout_predictions(cfg, horizon=h, models=models)

    for mode in HPO_MODES:
        model_name = f"blending__{mode}"
        jid = rubric_job_id(model_name, h)
        ckpt_path, _ = rubric_checkpoint_paths(cfg, jid)
        if not force and rubric_checkpoint_done(cfg, jid):
            rec = load_json(ckpt_path)
            records.append(rec)
            continue

        assert loaded is not None
        val_meta, test_meta, X_val_p, X_test_p, base_models = loaded
        y_val = val_meta["y"].to_numpy(dtype=int)
        y_test = test_meta["y"].to_numpy(dtype=int)
        groups_val = val_meta["patient_id"].to_numpy()

        out = fit_meta_learner_variant(
            X_fit=X_val_p,
            y_fit=y_val,
            groups_fit=groups_val,
            X_eval_list=[X_test_p],
            mode=mode,
            seed=seed,
            n_splits=n_splits,
            n_iter=n_iter,
        )
        # Use leak-free OOF probabilities on val so thr_f1 selection has zero in-sample optimism
        val_df = format_prediction_frame(val_meta, "val", y_val, out["oof_probs"])
        test_df = format_prediction_frame(test_meta, "test", y_test, out["eval_probs"][0])

        save_rubric_predictions(val_df, test_df, cfg, jid)
        pred_df = pd.concat([val_df, test_df], ignore_index=True)
        m = compute_model_metrics(pred_df, horizon=h, model_name=model_name, family="ensemble_blending")

        rec = {
            "job_id": jid,
            "model": model_name,
            "family": "ensemble_blending",
            "method": "blending",
            "hpo_mode": mode,
            "horizon": h,
            "base_models": base_models,
            "n_base_models": len(base_models),
            "cv_metric": "average_precision",
            "cv_folds": out["cv_folds"],
            "cv_score": round(out["cv_score"], 6),
            "best_params": out["best_params"],
            "n_candidates": out["n_candidates"],
            "sklearn_version": out["sklearn_version"],
            "hpo_regime": out["hpo_regime"],
            "fit_seconds": round(out["fit_seconds"], 3),
            "base_oof_seconds": 0.0,
            "total_seconds": round(out["fit_seconds"], 3),
            **m,
        }
        save_json(rec, ckpt_path)
        records.append(rec)

    return records


def run_stacking_hpo(
    cfg: Dict[str, Any],
    horizon: int = 6,
    stacking_n_jobs: Optional[int] = None,
    n_splits: int = 5,
    n_iter: int = 16,
    force: bool = False,
) -> List[Dict[str, Any]]:
    """Run OOF Stacking + meta-learner HPO (no_hpo, grid_search, random_search) on holdout__full."""
    seed = int(cfg["project"]["seed"])
    h = int(horizon)
    resolved_n_jobs = auto_stacking_n_jobs(stacking_n_jobs)
    rp = rubric_paths(cfg)
    cache_path = rp["checkpoints_dir"] / f"stacking_oof_cache__holdout__H{h}__full.npz"

    pending = [
        mode
        for mode in HPO_MODES
        if force or not rubric_checkpoint_done(cfg, rubric_job_id(f"stacking__{mode}", h))
    ]
    records: List[Dict[str, Any]] = []

    if pending:
        proc_dir = Path(cfg["resolved_paths"]["processed_dir"])
        df = pd.read_parquet(proc_dir / "features_full.parquet")
        splits = split_mod.load_splits(proc_dir / "splits.json")
        sd = split_mod.get_split_dict(splits, "holdout")
        roles = split_mod.get_split_roles(df, splits, "holdout")

        tr_mask = roles == "train"
        va_mask = roles == "val"
        te_mask = roles == "test"

        y_col = label_mod.label_col(h)
        y_tr = df.loc[tr_mask, y_col].to_numpy(dtype=np.int64)
        y_val = df.loc[va_mask, y_col].to_numpy(dtype=np.int64)
        y_te = df.loc[te_mask, y_col].to_numpy(dtype=np.int64)
        groups_tr = df.loc[tr_mask, "patient_id"].to_numpy()

        meta_cols = ["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour"]
        val_meta = df.loc[va_mask, meta_cols].copy()
        test_meta = df.loc[te_mask, meta_cols].copy()

        if not force and cache_path.exists():
            cached = np.load(cache_path)
            oof = cached["oof"]
            val_meta_X = cached["val_meta_X"]
            te_meta_X = cached["te_meta_X"]
            base_oof_seconds = float(cached["base_oof_seconds"][0]) if "base_oof_seconds" in cached else 0.0
        else:
            set_seed(seed + h)
            sp = pp_mod.SplitPreprocessor(cfg, feature_set="full", drop_iculos=False, scale=True)
            sp.fit(df.loc[tr_mask], allowed_train_ids=set(sd["train"]))
            X_tr, _ = sp.transform(df.loc[tr_mask])
            X_val, _ = sp.transform(df.loc[va_mask])
            X_te, _ = sp.transform(df.loc[te_mask])

            t0 = time.time()
            _, _, artifact, _ = _fit_predict_stacking(
                X_tr,
                y_tr,
                groups_tr,
                X_val,
                y_val,
                X_te,
                cfg,
                n_jobs=resolved_n_jobs,
                return_meta_features=True,
            )
            base_oof_seconds = time.time() - t0
            mf = artifact["meta_features"]
            oof = mf["oof"]
            val_meta_X = mf["val_meta_X"]
            te_meta_X = mf["te_meta_X"]

            tmp_npz = cache_path.with_suffix(".tmp.npz")
            np.savez(
                tmp_npz,
                oof=oof,
                val_meta_X=val_meta_X,
                te_meta_X=te_meta_X,
                base_oof_seconds=np.array([base_oof_seconds], dtype="float64"),
            )
            os.replace(tmp_npz, cache_path)
    else:
        oof = val_meta_X = te_meta_X = np.empty((0, 3), dtype="float32")
        y_tr = y_val = y_te = groups_tr = np.empty(0, dtype=np.int64)
        val_meta = test_meta = pd.DataFrame()
        base_oof_seconds = 0.0

    for mode in HPO_MODES:
        model_name = f"stacking__{mode}"
        jid = rubric_job_id(model_name, h)
        ckpt_path, _ = rubric_checkpoint_paths(cfg, jid)
        if not force and rubric_checkpoint_done(cfg, jid):
            rec = load_json(ckpt_path)
            records.append(rec)
            continue

        out = fit_meta_learner_variant(
            X_fit=oof,
            y_fit=y_tr,
            groups_fit=groups_tr,
            X_eval_list=[val_meta_X, te_meta_X],
            mode=mode,
            seed=seed,
            n_splits=n_splits,
            n_iter=n_iter,
        )
        p_val, p_test = out["eval_probs"]
        val_df = format_prediction_frame(val_meta, "val", y_val, p_val)
        test_df = format_prediction_frame(test_meta, "test", y_te, p_test)

        save_rubric_predictions(val_df, test_df, cfg, jid)
        pred_df = pd.concat([val_df, test_df], ignore_index=True)
        m = compute_model_metrics(pred_df, horizon=h, model_name=model_name, family="ensemble_stacking")

        rec = {
            "job_id": jid,
            "model": model_name,
            "family": "ensemble_stacking",
            "method": "stacking",
            "hpo_mode": mode,
            "horizon": h,
            "base_models": ["decision_tree", "random_forest", "xgboost"],
            "n_base_models": 3,
            "rf_n_jobs": resolved_n_jobs,
            "cv_metric": "average_precision",
            "cv_folds": out["cv_folds"],
            "cv_score": round(out["cv_score"], 6),
            "best_params": out["best_params"],
            "n_candidates": out["n_candidates"],
            "sklearn_version": out["sklearn_version"],
            "hpo_regime": out["hpo_regime"],
            "fit_seconds": round(out["fit_seconds"], 3),
            "base_oof_seconds": round(base_oof_seconds, 3),
            "total_seconds": round(base_oof_seconds + out["fit_seconds"], 3),
            **m,
        }
        save_json(rec, ckpt_path)
        records.append(rec)

    return records


def _flag_winners(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        return df
    out = df.copy()
    out["is_best_in_family"] = False
    out["is_best_overall"] = False
    for h, grp in out.groupby("horizon", sort=False):
        best_overall_idx = grp.sort_values(["auprc", "auroc"], ascending=[False, False]).index[0]
        out.loc[best_overall_idx, "is_best_overall"] = True
        for _, fgrp in grp.groupby("method", sort=False):
            best_fam_idx = fgrp.sort_values(["auprc", "auroc"], ascending=[False, False]).index[0]
            out.loc[best_fam_idx, "is_best_in_family"] = True
    return out


def print_ensemble_hpo_winner(df: pd.DataFrame) -> None:
    """Print an explicit summary of which Ensemble x HPO combination works best."""
    if len(df) == 0:
        print("No ensemble HPO results available.")
        return
    for h, grp in df.groupby("horizon", sort=True):
        print(f"\n=== Ensemble & HPO Summary (Horizon H{int(h)}) ===")
        for _, row in grp.sort_values(["auprc", "auroc"], ascending=[False, False]).iterrows():
            tag = " [BEST OVERALL]" if row.get("is_best_overall") else (" [BEST IN METHOD]" if row.get("is_best_in_family") else "")
            print(
                f"  {row['model']:<26s} | CV_AUPRC={row['cv_score']:.4f} | "
                f"Test_AUPRC={row['auprc']:.4f} | Test_AUROC={row['auroc']:.4f} | "
                f"F1={row['f1']:.4f} | time={row['total_seconds']:.2f}s | "
                f"params={row['best_params']}{tag}"
            )
        winners = grp[grp["is_best_overall"]]
        if len(winners):
            w = winners.iloc[0]
            print(
                f"--> WINNER (H{int(h)}): {w['method'].upper()} + {w['hpo_mode']} "
                f"(Test AUPRC={w['auprc']:.4f}, AUROC={w['auroc']:.4f}, F1={w['f1']:.4f}, "
                f"CV AUPRC={w['cv_score']:.4f})"
            )


def run_ensemble_hpo_suite(
    cfg: Dict[str, Any],
    horizons: Iterable[int] = (6,),
    run_blending: bool = True,
    run_stacking: bool = True,
    stacking_n_jobs: Optional[int] = None,
    n_splits: int = 5,
    n_iter: int = 16,
    force: bool = False,
) -> pd.DataFrame:
    """Run Blending and/or Stacking across all 3 HPO modes and save ensemble_hpo_comparison.csv."""
    all_records: List[Dict[str, Any]] = []
    for h in horizons:
        if run_blending:
            all_records.extend(
                run_blending_hpo(cfg, horizon=int(h), n_splits=n_splits, n_iter=n_iter, force=force)
            )
        if run_stacking:
            all_records.extend(
                run_stacking_hpo(
                    cfg,
                    horizon=int(h),
                    stacking_n_jobs=stacking_n_jobs,
                    n_splits=n_splits,
                    n_iter=n_iter,
                    force=force,
                )
            )

    df = pd.DataFrame(all_records)
    df = _flag_winners(df)
    if len(df) > 0:
        save_rubric_table(df, "ensemble_hpo_comparison.csv", cfg)
        print_ensemble_hpo_winner(df)
    return df
