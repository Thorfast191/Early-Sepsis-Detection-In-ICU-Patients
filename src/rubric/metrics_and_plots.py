"""Unified evaluation metrics, confusion-matrix grids, and course rubric report builder."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.utils import load_json  # Must precede torch on macOS

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.evaluate import (
    normalized_utility,
    threshold_for_f1,
    threshold_for_utility,
)
from src.rubric.common import (
    EXISTING_HOLDOUT_MODELS,
    rubric_paths,
    save_rubric_figure,
    save_rubric_table,
)


def compute_model_metrics(
    pred_df: pd.DataFrame,
    horizon: int,
    model_name: str,
    family: str = "",
    full_test_rows: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute unified test metrics using val-selected thr_f1 (zero test leakage)."""
    if "role" not in pred_df.columns:
        raise ValueError("pred_df must contain a 'role' column")

    val_df = pred_df[pred_df["role"] == "val"].copy()
    test_df = pred_df[pred_df["role"] == "test"].copy()
    if len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(f"{model_name}: pred_df must contain non-empty 'val' and 'test' roles")

    if "patient_id" in pred_df.columns:
        overlap = set(val_df["patient_id"].astype(str)) & set(test_df["patient_id"].astype(str))
        if overlap:
            raise AssertionError(f"{model_name}: {len(overlap)} patients overlap between val and test")

    y_val = val_df["y"].to_numpy(dtype=int)
    p_val = val_df["p"].to_numpy(dtype="float64")
    y_test = test_df["y"].to_numpy(dtype=int)
    p_test = test_df["p"].to_numpy(dtype="float64")

    thr_f1 = threshold_for_f1(y_val, p_val)
    y_pred = (p_test >= thr_f1).astype(int)

    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()]
    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred)) if len(np.unique(y_test)) == 2 else float("nan")
    all_zero_acc = float((y_test == 0).mean())
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auroc = float(roc_auc_score(y_test, p_test)) if len(np.unique(y_test)) == 2 else float("nan")
    auprc = float(average_precision_score(y_test, p_test)) if y_test.sum() > 0 else float("nan")

    phys_util = float("nan")
    thr_util = float("nan")
    if (
        int(horizon) == 6
        and "SepsisLabel" in test_df.columns
        and "patient_id" in test_df.columns
        and "ICULOS" in test_df.columns
    ):
        thr_util = threshold_for_utility(val_df)
        util_frame = test_df[["patient_id", "ICULOS", "SepsisLabel"]].copy()
        util_frame["alarm"] = (p_test >= thr_util).astype(int)
        phys_util = normalized_utility(util_frame)

    n_test_rows = int(len(test_df))
    n_test_patients = int(test_df["patient_id"].nunique()) if "patient_id" in test_df.columns else 0
    eval_scope = (
        "stratified_patient_subset"
        if (full_test_rows is not None and n_test_rows < int(full_test_rows))
        else "full_holdout_test"
    )

    return {
        "model": model_name,
        "family": family,
        "horizon": int(horizon),
        "eval_scope": eval_scope,
        "test_rows": n_test_rows,
        "test_patients": n_test_patients,
        "test_pos_rows": int(y_test.sum()),
        "test_pos_rate": round(float(y_test.mean()), 6),
        "thr_f1": round(float(thr_f1), 6),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6) if np.isfinite(bal_acc) else float("nan"),
        "all_zero_baseline_accuracy": round(all_zero_acc, 6),
        "precision": round(prec, 6),
        "recall_sensitivity": round(rec, 6),
        "specificity": round(spec, 6) if np.isfinite(spec) else float("nan"),
        "f1": round(f1, 6),
        "auroc": round(auroc, 6) if np.isfinite(auroc) else float("nan"),
        "auprc": round(auprc, 6) if np.isfinite(auprc) else float("nan"),
        "physionet_utility_h6": round(phys_util, 6) if np.isfinite(phys_util) else float("nan"),
        "thr_utility_h6": round(thr_util, 6) if np.isfinite(thr_util) else float("nan"),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def plot_confusion_matrix_grid(
    cm_entries: List[Dict[str, Any]],
    normalized: bool,
    title: str,
    out_filename: str,
    cfg: Dict[str, Any],
) -> Path:
    """Render and save a grid of raw (TN/FP/FN/TP) or row-normalized confusion matrices."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    n = len(cm_entries)
    if n == 0:
        raise ValueError("cm_entries must not be empty")

    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.8 * nrows), squeeze=False)
    flat_axes = axes.ravel()

    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    for idx, entry in enumerate(cm_entries):
        ax = flat_axes[idx]
        mat = np.array(
            [[entry["tn"], entry["fp"]], [entry["fn"], entry["tp"]]],
            dtype="float64",
        )
        if normalized:
            row_sums = mat.sum(axis=1, keepdims=True)
            disp = np.where(row_sums > 0, mat / np.where(row_sums > 0, row_sums, 1.0), 0.0)
            annot = np.empty((2, 2), dtype=object)
            for r in range(2):
                for c in range(2):
                    annot[r, c] = f"{cell_tags[r][c]}\n{disp[r, c] * 100:.1f}%"
            sns.heatmap(
                disp,
                annot=annot,
                fmt="",
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                cbar=(idx % ncols == ncols - 1 or idx == n - 1),
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                ax=ax,
                annot_kws={"fontsize": 9},
            )
        else:
            annot = np.empty((2, 2), dtype=object)
            for r in range(2):
                for c in range(2):
                    annot[r, c] = f"{cell_tags[r][c]}\n{int(mat[r, c]):,}"
            sns.heatmap(
                mat,
                annot=annot,
                fmt="",
                cmap="Blues",
                cbar=False,
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                ax=ax,
                annot_kws={"fontsize": 9},
            )

        auprc_val = entry.get("auprc", float("nan"))
        f1_val = entry.get("f1", float("nan"))
        sub_txt = f"F1={f1_val:.3f} | AUPRC={auprc_val:.3f}" if np.isfinite(auprc_val) else f"F1={f1_val:.3f}"
        ax.set_title(f"{entry['model']}\n({sub_txt})", fontsize=9.5)

    for idx in range(n, len(flat_axes)):
        flat_axes[idx].axis("off")

    fig.suptitle(title, fontsize=13, y=1.01)
    fig.tight_layout()
    out_path = save_rubric_figure(fig, out_filename, cfg)
    plt.close(fig)
    return out_path


def _infer_family(model_name: str, ckpt_meta: Optional[Dict[str, Any]] = None) -> str:
    if ckpt_meta and ckpt_meta.get("family"):
        return str(ckpt_meta["family"])
    if model_name.startswith("blending__"):
        return "ensemble_blending"
    if model_name.startswith("stacking__"):
        return "ensemble_stacking"
    if "clinicalbert" in model_name:
        return "nlp_encoder"
    if "qwen" in model_name:
        return "llm_decoder"
    if model_name in ("gru", "tcn"):
        return "deep_learning"
    if model_name in ("tabicl", "xrfm"):
        return "tabular_foundation"
    return "classical_ml"


def build_unified_rubric_report(
    cfg: Dict[str, Any],
    horizon: int = 6,
) -> Dict[str, Any]:
    """Collect all existing + course_rubric predictions at H{horizon}, save CSV and CM grids."""
    h = int(horizon)
    orig_pred_dir = Path(cfg["resolved_paths"]["predictions_dir"])
    rp = rubric_paths(cfg)
    rubric_pred_dir = rp["predictions_dir"]
    rubric_ckpt_dir = rp["checkpoints_dir"]

    entries: List[Tuple[str, Path, Optional[Dict[str, Any]]]] = []
    seen_models = set()

    # 1. Existing completed holdout__full baseline models (read-only)
    baseline_order = list(EXISTING_HOLDOUT_MODELS)
    if (orig_pred_dir / f"stacking__holdout__H{h}__full.parquet").exists():
        baseline_order.append("stacking")

    for model_name in baseline_order:
        p_path = orig_pred_dir / f"{model_name}__holdout__H{h}__full.parquet"
        if p_path.exists():
            entries.append((model_name, p_path, None))
            seen_models.add(model_name)

    # 2. Isolated course_rubric models for this horizon
    suffix = f"__holdout__H{h}__full.parquet"
    for p_path in sorted(rubric_pred_dir.glob(f"*{suffix}")):
        model_name = p_path.name[: -len(suffix)]
        if model_name in seen_models:
            continue
        ckpt_meta = load_json(rubric_ckpt_dir / f"{model_name}__holdout__H{h}__full.json")
        entries.append((model_name, p_path, ckpt_meta))
        seen_models.add(model_name)

    if not entries:
        raise FileNotFoundError(
            f"No prediction parquets found for holdout H{h} in {orig_pred_dir} or {rubric_pred_dir}"
        )

    # Determine full holdout test row count from baseline models (or max test_rows)
    loaded: List[Tuple[str, pd.DataFrame, Optional[Dict[str, Any]]]] = []
    full_test_rows: Optional[int] = None
    for model_name, p_path, ckpt_meta in entries:
        dfp = pd.read_parquet(p_path)
        loaded.append((model_name, dfp, ckpt_meta))
        n_te = int((dfp["role"] == "test").sum())
        if model_name in EXISTING_HOLDOUT_MODELS:
            full_test_rows = n_te if full_test_rows is None else max(full_test_rows, n_te)

    rows: List[Dict[str, Any]] = []
    for model_name, dfp, ckpt_meta in loaded:
        fam = _infer_family(model_name, ckpt_meta)
        rec = compute_model_metrics(
            dfp,
            horizon=h,
            model_name=model_name,
            family=fam,
            full_test_rows=full_test_rows,
        )
        rows.append(rec)

    metrics_df = pd.DataFrame(rows)
    metrics_df = metrics_df.sort_values(
        by=["auprc", "auroc", "f1"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    csv_path = save_rubric_table(metrics_df, "all_models_metrics.csv", cfg)
    cm_entries = metrics_df.to_dict(orient="records")
    cm_raw_path = plot_confusion_matrix_grid(
        cm_entries,
        normalized=False,
        title=f"Holdout H{h} Confusion Matrices — Raw Counts (val thr_f1)",
        out_filename=f"cm_grid_raw_H{h}.png",
        cfg=cfg,
    )
    cm_norm_path = plot_confusion_matrix_grid(
        cm_entries,
        normalized=True,
        title=f"Holdout H{h} Confusion Matrices — Row-Normalized (val thr_f1)",
        out_filename=f"cm_grid_normalized_H{h}.png",
        cfg=cfg,
    )

    return {
        "metrics_df": metrics_df,
        "csv_path": csv_path,
        "cm_raw_path": cm_raw_path,
        "cm_norm_path": cm_norm_path,
    }
