"""Model 7: TabICLv2 (official tabicl==2.2.1) + DistPFN post-hoc calibration (ICML 2026).

Uses the official `tabicl.TabICLClassifier` (default TabICLv2 weights) with stratified
context subsampling when the training set exceeds the context budget, followed by the
official DistPFN test-time posterior adjustment (seunghan96/DistPFN).
"""

import sys
from typing import Any, Dict, Tuple

import src.utils  # noqa: F401  # Must precede torch on macOS (xgboost OpenMP order)
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from tabicl import TabICLClassifier

if sys.platform == "darwin":
    torch.set_num_threads(1)


def _tabicl_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def stratified_context_subsample(
    X: np.ndarray,
    y: np.ndarray,
    max_rows: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a stratified subsample of size <= max_rows for in-context learning."""
    if len(y) <= max_rows:
        return X, y
    idx = np.arange(len(y))
    strat = y if np.bincount(y.astype(int)).min() >= 2 else None
    keep_idx, _ = train_test_split(idx, train_size=max_rows, stratify=strat, random_state=seed)
    keep_idx = np.sort(keep_idx)
    return X[keep_idx], y[keep_idx]


def apply_distpfn_adjustment(
    y_prob: np.ndarray,
    y_train_context: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Official DistPFN test-time posterior adjustment (seunghan96/DistPFN, ICML 2026).

    Rescales predicted class probabilities using the average test posterior and
    the in-context training class prior to mitigate label shift / class imbalance.
    """
    probs = np.asarray(y_prob, dtype="float64")
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError(f"Expected 2D class probabilities (N, C), got shape {probs.shape}")

    n_classes = probs.shape[1]
    p_test_avg = probs.mean(axis=0)
    y_prior_train = np.bincount(y_train_context.astype(int), minlength=n_classes) / len(y_train_context)

    adjusted = (probs * p_test_avg) / (y_prior_train + eps)
    row_sums = adjusted.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0, adjusted / row_sums, probs)


def _predict_proba_batched(
    clf: TabICLClassifier, X: np.ndarray, batch_rows: int
) -> np.ndarray:
    if len(X) <= batch_rows:
        return clf.predict_proba(X)
    parts = [clf.predict_proba(X[i : i + batch_rows]) for i in range(0, len(X), batch_rows)]
    return np.vstack(parts)


def fit_predict_tabicl(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit official TabICLv2 on a stratified context and apply DistPFN calibration."""
    hp = cfg["models"]["tabicl"]
    seed = int(cfg["project"]["seed"])
    max_ctx = int(hp["max_context_rows"])
    batch_rows = int(hp["predict_batch_rows"])
    use_distpfn = bool(hp["use_distpfn"])

    X_ctx, y_ctx = stratified_context_subsample(X_train, y_train, max_rows=max_ctx, seed=seed)
    device = _tabicl_device()

    kv_cache = hp.get("kv_cache", "repr")
    clf = TabICLClassifier(
        n_estimators=int(hp["n_estimators"]),
        kv_cache=kv_cache,
        checkpoint_version=str(hp["checkpoint_version"]),
        device=device,
        random_state=seed,
        verbose=False,
    )
    try:
        clf.fit(X_ctx, y_ctx.astype(np.int64))

        probs_val = _predict_proba_batched(clf, X_val, batch_rows)
        probs_test = _predict_proba_batched(clf, X_test, batch_rows)
    finally:
        del clf
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if use_distpfn:
        probs_val = apply_distpfn_adjustment(probs_val, y_ctx)
        probs_test = apply_distpfn_adjustment(probs_test, y_ctx)

    return {
        "p_val": probs_val[:, 1].astype("float32"),
        "p_test": probs_test[:, 1].astype("float32"),
        "model": None,
        "extra": {
            "checkpoint_version": str(hp["checkpoint_version"]),
            "kv_cache": str(kv_cache),
            "context_size": int(len(y_ctx)),
            "full_train_rows": int(len(y_train)),
            "context_pos_rate": round(float(y_ctx.mean()), 5),
            "use_distpfn": use_distpfn,
            "device": device,
        },
    }
