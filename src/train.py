"""Unified checkpointed training runner for all models, splits, and horizons.

Saves a JSON checkpoint + val/test predictions parquet after every finished
(model, split, horizon, feature_set, drop_iculos) job so interrupted Colab runs
automatically skip completed work and resume cleanly.
"""

import gc
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data import labels as label_mod
from src.data import preprocess as pp_mod
from src.data import splits as split_mod
from src.evaluate import evaluate_predictions
from src.models.ml_models import ML_MODEL_NAMES, fit_predict_ml
from src.utils import (
    checkpoint_done,
    ensure_dirs,
    job_id,
    load_json,
    save_json,
    save_parquet,
    set_seed,
)

ALL_MODELS = [
    "decision_tree",
    "random_forest",
    "xgboost",
    "stacking",
    "gru",
    "tcn",
    "tabicl",
    "xrfm",
    "rigor_sepsis",
]


def _load_dataset(cfg: Dict[str, Any], feature_set: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    proc_dir = Path(cfg["resolved_paths"]["processed_dir"])
    fname = "features_base.parquet" if feature_set == "base" else "features_full.parquet"
    df = pd.read_parquet(proc_dir / fname)
    splits = split_mod.load_splits(proc_dir / "splits.json")
    return df, splits


def _prepare_split_data(
    df: pd.DataFrame,
    splits: Dict[str, Any],
    split_name: str,
    feature_set: str,
    drop_iculos: bool,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit SplitPreprocessor strictly on train patients and transform all rows."""
    sd = split_mod.get_split_dict(splits, split_name)
    roles = split_mod.get_split_roles(df, splits, split_name)
    train_mask = roles == "train"
    val_mask = roles == "val"
    test_mask = roles == "test"

    sp = pp_mod.SplitPreprocessor(cfg, feature_set=feature_set, drop_iculos=drop_iculos, scale=True)
    sp.fit(df.loc[train_mask], allowed_train_ids=set(sd["train"]))
    X_all, feature_names = sp.transform(df)

    return {
        "X_all": X_all,
        "feature_names": feature_names,
        "roles": roles,
        "train_idx": np.nonzero(train_mask)[0],
        "val_idx": np.nonzero(val_mask)[0],
        "test_idx": np.nonzero(test_mask)[0],
        "dropped_screen_cols": list(sp.dropped_screen_cols_),
    }


def _dispatch_model(
    model_name: str,
    prepared: Dict[str, Any],
    df: pd.DataFrame,
    horizon: int,
    cfg: Dict[str, Any],
    jid: str,
) -> Dict[str, Any]:
    y_all = df[label_mod.label_col(horizon)].to_numpy(dtype=np.int64)
    X_all = prepared["X_all"]
    tr_idx, va_idx, te_idx = prepared["train_idx"], prepared["val_idx"], prepared["test_idx"]
    groups_all = df["patient_id"].to_numpy()

    if model_name in ML_MODEL_NAMES:
        return fit_predict_ml(
            model_name=model_name,
            X_train=X_all[tr_idx],
            y_train=y_all[tr_idx],
            groups_train=groups_all[tr_idx],
            X_val=X_all[va_idx],
            y_val=y_all[va_idx],
            X_test=X_all[te_idx],
            cfg=cfg,
        )

    if model_name in ("gru", "tcn"):
        from src.models.dl_models import fit_predict_dl

        return fit_predict_dl(
            model_name=model_name,
            X_all=X_all,
            y_all=y_all,
            patient_ids_all=groups_all,
            train_idx=tr_idx,
            val_idx=va_idx,
            test_idx=te_idx,
            cfg=cfg,
            job_tag=jid,
        )

    if model_name == "tabicl":
        from src.models.tabicl_model import fit_predict_tabicl

        return fit_predict_tabicl(
            X_train=X_all[tr_idx],
            y_train=y_all[tr_idx],
            X_val=X_all[va_idx],
            y_val=y_all[va_idx],
            X_test=X_all[te_idx],
            cfg=cfg,
        )

    if model_name == "xrfm":
        from src.models.xrfm_model import fit_predict_xrfm

        return fit_predict_xrfm(
            X_train=X_all[tr_idx],
            y_train=y_all[tr_idx],
            X_val=X_all[va_idx],
            y_val=y_all[va_idx],
            X_test=X_all[te_idx],
            cfg=cfg,
        )

    if model_name == "rigor_sepsis":
        from src.models.rigor_sepsis import fit_predict_rigor_sepsis

        return fit_predict_rigor_sepsis(
            df=df,
            prepared=prepared,
            horizon=horizon,
            cfg=cfg,
            job_tag=jid,
        )

    raise ValueError(f"Unsupported model: {model_name}")


def _save_xgb_for_shap(
    model: Any,
    feature_names: List[str],
    cfg: Dict[str, Any],
    jid: str,
) -> None:
    """Persist XGBoost booster JSON + feature names so SHAP runs without retraining."""
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints_dir"])
    model_path = ckpt_dir / f"{jid}__xgb.json"
    meta_path = ckpt_dir / f"{jid}__features.json"
    model.save_model(str(model_path))
    save_json({"feature_names": feature_names}, meta_path)


def run_experiments(
    cfg: Dict[str, Any],
    models: Iterable[str],
    splits: Iterable[str] = ("holdout",),
    horizons: Optional[Iterable[int]] = None,
    feature_set: str = "full",
    drop_iculos: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Run (or resume) a grid of (model x split x horizon) jobs and return metrics DataFrame."""
    ensure_dirs(cfg)
    set_seed(int(cfg["project"]["seed"]))

    models = list(models)
    split_names = list(splits)
    horizon_list = list(cfg["data"]["horizons"]) if horizons is None else list(horizons)

    df, splits_dict = _load_dataset(cfg, feature_set)
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints_dir"])
    pred_dir = Path(cfg["resolved_paths"]["predictions_dir"])

    records: List[Dict[str, Any]] = []

    for split_name in split_names:
        # Only preprocess this split if at least one job still needs to run
        pending = [
            (m, h)
            for m in models
            for h in horizon_list
            if force or not checkpoint_done(cfg, job_id(m, split_name, h, feature_set, drop_iculos))
        ]
        prepared = (
            _prepare_split_data(df, splits_dict, split_name, feature_set, drop_iculos, cfg)
            if pending
            else None
        )

        for model_name in models:
            for horizon in horizon_list:
                jid = job_id(model_name, split_name, horizon, feature_set, drop_iculos)
                ckpt_path = ckpt_dir / f"{jid}.json"
                pred_path = pred_dir / f"{jid}.parquet"

                if not force and checkpoint_done(cfg, jid):
                    rec = load_json(ckpt_path)
                    print(
                        f"[skip] {jid} | AUROC={rec['auroc']:.4f} AUPRC={rec['auprc']:.4f}"
                    )
                    records.append(rec)
                    continue

                assert prepared is not None
                t0 = time.time()
                set_seed(int(cfg["project"]["seed"]) + int(horizon))
                out = _dispatch_model(model_name, prepared, df, horizon, cfg, jid)
                elapsed = time.time() - t0

                meta_cols = ["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour"]
                y_col = label_mod.label_col(horizon)
                val_df = df.iloc[prepared["val_idx"]][meta_cols].copy()
                val_df["role"] = "val"
                val_df["y"] = df.iloc[prepared["val_idx"]][y_col].to_numpy(dtype=np.int8)
                val_df["p"] = np.asarray(out["p_val"], dtype="float32")

                test_df = df.iloc[prepared["test_idx"]][meta_cols].copy()
                test_df["role"] = "test"
                test_df["y"] = df.iloc[prepared["test_idx"]][y_col].to_numpy(dtype=np.int8)
                test_df["p"] = np.asarray(out["p_test"], dtype="float32")

                metrics = evaluate_predictions(val_df, test_df, horizon=horizon, cfg=cfg)
                rec = {
                    "job_id": jid,
                    "model": model_name,
                    "split": split_name,
                    "horizon": int(horizon),
                    "feature_set": feature_set,
                    "drop_iculos": bool(drop_iculos),
                    "n_features": int(len(prepared["feature_names"])),
                    "n_screen_dropped": int(len(prepared["dropped_screen_cols"])),
                    "train_seconds": round(elapsed, 2),
                    **metrics,
                    **out.get("extra", {}),
                }

                # Save predictions first, then checkpoint JSON (atomic)
                pred_df = pd.concat([val_df, test_df], ignore_index=True)
                save_parquet(pred_df, pred_path, index=False)
                save_json(rec, ckpt_path)

                if (
                    model_name == "xgboost"
                    and split_name == "holdout"
                    and feature_set == "full"
                    and not drop_iculos
                    and out.get("model") is not None
                ):
                    _save_xgb_for_shap(out["model"], prepared["feature_names"], cfg, jid)

                print(
                    f"[done] {jid} | AUROC={rec['auroc']:.4f} "
                    f"[{rec['auroc_lo']:.4f}, {rec['auroc_hi']:.4f}] | "
                    f"AUPRC={rec['auprc']:.4f} | F1={rec['f1']:.4f} ({elapsed:.1f}s)"
                )
                records.append(rec)

        if prepared is not None:
            del prepared
            gc.collect()

    return pd.DataFrame(records)


def load_all_checkpoints(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Load every completed checkpoint JSON into one tidy DataFrame."""
    ckpt_dir = Path(cfg["resolved_paths"]["checkpoints_dir"])
    rows = []
    for path in sorted(ckpt_dir.glob("*.json")):
        if path.name.endswith("__xgb.json") or path.name.endswith("__features.json"):
            continue
        rec = load_json(path)
        if isinstance(rec, dict) and "job_id" in rec:
            rows.append(rec)
    return pd.DataFrame(rows)


def checkpoint_inventory_table(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Summarize completed checkpoints on Drive by (model, split, feature_set, drop_iculos)."""
    df = load_all_checkpoints(cfg)
    if len(df) == 0:
        return pd.DataFrame(columns=["model", "split", "feature_set", "drop_iculos", "horizons_done", "n_jobs"])

    rows = []
    for (m, s, fs, di), grp in df.groupby(["model", "split", "feature_set", "drop_iculos"], sort=True):
        hs = sorted(int(h) for h in grp["horizon"].unique())
        rows.append(
            {
                "model": m,
                "split": s,
                "feature_set": fs,
                "drop_iculos": bool(di),
                "horizons_done": ",".join(f"H{h}" for h in hs),
                "n_jobs": len(hs),
            }
        )
    return pd.DataFrame(rows)
