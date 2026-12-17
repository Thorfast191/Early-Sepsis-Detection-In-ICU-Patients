"""Shared isolated paths, prediction schema validation, CUDA cleanup, and patient subsampling."""

import gc
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.utils import load_json, save_csv, save_figure, save_json, save_parquet  # noqa: F401

import numpy as np
import pandas as pd

EXISTING_HOLDOUT_MODELS: List[str] = [
    "decision_tree",
    "random_forest",
    "xgboost",
    "gru",
    "tcn",
    "tabicl",
    "xrfm",
]

PRED_SCHEMA_COLS: List[str] = [
    "patient_id",
    "hospital",
    "ICULOS",
    "SepsisLabel",
    "onset_hour",
    "role",
    "y",
    "p",
]


def rubric_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Return and ensure all isolated course_rubric directories exist."""
    rp = cfg["resolved_paths"]
    paths = {
        "checkpoints_dir": Path(rp["checkpoints_dir"]) / "course_rubric",
        "predictions_dir": Path(rp["predictions_dir"]) / "course_rubric",
        "results_dir": Path(rp["results_dir"]) / "course_rubric",
        "drive_results_dir": Path(rp["drive_results_dir"]) / "course_rubric",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def rubric_job_id(
    model_name: str,
    horizon: int,
    split_name: str = "holdout",
    feature_set: str = "full",
) -> str:
    """Canonical checkpoint key for an isolated course rubric job."""
    return f"{model_name}__{split_name}__H{int(horizon)}__{feature_set}"


def rubric_checkpoint_paths(cfg: Dict[str, Any], jid: str) -> tuple[Path, Path]:
    """Return (checkpoint_json_path, prediction_parquet_path) under course_rubric/."""
    rp = rubric_paths(cfg)
    return rp["checkpoints_dir"] / f"{jid}.json", rp["predictions_dir"] / f"{jid}.parquet"


def rubric_checkpoint_done(cfg: Dict[str, Any], jid: str) -> bool:
    """Return True if both checkpoint JSON and predictions parquet exist in course_rubric/."""
    ckpt_path, pred_path = rubric_checkpoint_paths(cfg, jid)
    return ckpt_path.exists() and pred_path.exists()


def save_rubric_table(df: pd.DataFrame, filename: str, cfg: Dict[str, Any]) -> Path:
    """Atomically save a CSV table to results/course_rubric/ and mirror to Drive."""
    rp = rubric_paths(cfg)
    repo_path = rp["results_dir"] / filename
    drive_path = rp["drive_results_dir"] / filename
    save_csv(df, repo_path, index=False)
    save_csv(df, drive_path, index=False)
    return repo_path


def save_rubric_figure(fig: Any, filename: str, cfg: Dict[str, Any], dpi: int = 160) -> Path:
    """Atomically save a figure to results/course_rubric/ and mirror to Drive."""
    rp = rubric_paths(cfg)
    repo_path = rp["results_dir"] / filename
    drive_path = rp["drive_results_dir"] / filename
    save_figure(fig, repo_path, dpi=dpi)
    save_figure(fig, drive_path, dpi=dpi)
    return repo_path


def format_prediction_frame(
    meta_df: pd.DataFrame,
    role: str,
    y: np.ndarray,
    p: np.ndarray,
) -> pd.DataFrame:
    """Build a DataFrame matching the exact prediction parquet schema."""
    out = meta_df[["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour"]].copy()
    out["role"] = str(role)
    out["y"] = np.asarray(y, dtype=np.int8)
    out["p"] = np.asarray(p, dtype="float32")
    return out[PRED_SCHEMA_COLS]


def save_rubric_predictions(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Dict[str, Any],
    jid: str,
) -> Path:
    """Validate schema, check zero val/test patient overlap, and save parquet atomically."""
    val_pids = set(val_df["patient_id"].astype(str).unique())
    test_pids = set(test_df["patient_id"].astype(str).unique())
    if val_pids & test_pids:
        raise AssertionError(f"{jid}: patient overlap between val and test predictions")

    pred_df = pd.concat([val_df[PRED_SCHEMA_COLS], test_df[PRED_SCHEMA_COLS]], ignore_index=True)
    if list(pred_df.columns) != PRED_SCHEMA_COLS:
        raise ValueError(f"Invalid prediction columns: {list(pred_df.columns)}")
    if pred_df["p"].isna().any():
        raise ValueError(f"{jid}: NaN values found in predicted probabilities")

    _, pred_path = rubric_checkpoint_paths(cfg, jid)
    save_parquet(pred_df, pred_path, index=False)
    return pred_path


def clear_cuda_cache() -> None:
    """Free Python garbage and CUDA allocator cache between heavy models."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def select_patient_stratified_subset(
    df: pd.DataFrame,
    patient_ids: Iterable[str],
    max_patients: Optional[int] = None,
    max_rows: Optional[int] = None,
    seed: int = 42,
) -> List[str]:
    """Select whole patients stratified by (ever_septic, hospital) without breaking trajectories.

    Preserves 100% patient boundaries and guarantees positive/negative representation
    when available in the candidate pool.
    """
    cand_ids = [str(p) for p in patient_ids]
    if not cand_ids:
        return []
    cand_set = set(cand_ids)
    sub = df[df["patient_id"].astype(str).isin(cand_set)]
    if len(sub) == 0:
        return []

    agg_spec: Dict[str, tuple[str, str]] = {
        "n_rows": ("ICULOS", "size"),
        "hospital": ("hospital", "first"),
    }
    if "ever_septic" in sub.columns:
        agg_spec["ever_septic"] = ("ever_septic", "max")
    elif "SepsisLabel" in sub.columns:
        agg_spec["ever_septic"] = ("SepsisLabel", "max")

    pt_df = sub.groupby(sub["patient_id"].astype(str)).agg(**agg_spec)
    if "ever_septic" not in pt_df.columns:
        pt_df["ever_septic"] = 0
    pt_df["stratum"] = pt_df["ever_septic"].astype(int).astype(str) + "_" + pt_df["hospital"].astype(str)

    rng = np.random.default_rng(seed)
    # Shuffle each stratum independently, then interleave proportionally so prefixes stay stratified
    buckets: List[List[str]] = []
    counts = pt_df["stratum"].value_counts()
    for stratum in sorted(counts.index):
        ids = pt_df.index[pt_df["stratum"] == stratum].to_numpy(dtype=str)
        rng.shuffle(ids)
        buckets.append(ids.tolist())

    total_pts = len(pt_df)
    target_pts = total_pts if max_patients is None else min(int(max_patients), total_pts)

    # Round-robin weighted interleaving via fractional progress per bucket
    interleaved: List[str] = []
    positions = [0] * len(buckets)
    lengths = [len(b) for b in buckets]
    while len(interleaved) < total_pts:
        # Pick bucket with smallest fraction consumed so far
        best_i = min(
            (i for i in range(len(buckets)) if positions[i] < lengths[i]),
            key=lambda i: (positions[i] / lengths[i], i),
        )
        interleaved.append(buckets[best_i][positions[best_i]])
        positions[best_i] += 1

    if max_rows is None:
        return sorted(interleaved[:target_pts])

    row_counts = pt_df["n_rows"].to_dict()
    chosen: List[str] = []
    acc_rows = 0
    for pid in interleaved:
        if len(chosen) >= target_pts:
            break
        n_r = int(row_counts[pid])
        if acc_rows + n_r > int(max_rows) and len(chosen) > 0:
            # Keep scanning in case a smaller patient fits, or stop once target budget reached
            continue
        chosen.append(pid)
        acc_rows += n_r
        if acc_rows >= int(max_rows):
            break

    return sorted(chosen)
