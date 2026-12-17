"""Model 8: xRFM (official xrfm==0.4.5, ICLR 2026).

Uses the official `xrfm.xRFM` recursive feature machine tree model with validation-based
AUC tuning and native `predict_proba`.
"""

import sys
from typing import Any, Dict, Tuple

import src.utils  # noqa: F401  # Must precede torch on macOS (xgboost OpenMP order)
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from xrfm import xRFM

if sys.platform == "darwin":
    torch.set_num_threads(1)


def _xrfm_device() -> torch.device:
    # xRFM uses linear algebra ops that require CUDA or CPU (avoid MPS float64 issues)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _stratified_cap(
    X: np.ndarray, y: np.ndarray, max_rows: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    if len(y) <= max_rows:
        return X, y
    idx = np.arange(len(y))
    strat = y if np.bincount(y.astype(int)).min() >= 2 else None
    keep, _ = train_test_split(idx, train_size=max_rows, stratify=strat, random_state=seed)
    keep = np.sort(keep)
    return X[keep], y[keep]


def _predict_proba_batched(model: xRFM, X: np.ndarray, batch_rows: int) -> np.ndarray:
    X32 = X.astype(np.float32, copy=False)
    if len(X32) <= batch_rows:
        return np.asarray(model.predict_proba(X32), dtype="float32")
    parts = [
        np.asarray(model.predict_proba(X32[i : i + batch_rows]), dtype="float32")
        for i in range(0, len(X32), batch_rows)
    ]
    return np.concatenate(parts, axis=0)


def fit_predict_xrfm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit official xRFM on train + val and return validation & test probabilities."""
    hp = cfg["models"]["xrfm"]
    seed = int(cfg["project"]["seed"])
    max_tr = int(hp["max_train_rows"])
    max_va = int(hp["max_val_rows"])
    batch_rows = int(hp.get("predict_batch_rows", 16384))

    X_tr, y_tr = _stratified_cap(X_train, y_train, max_tr, seed)
    X_va_fit, y_va_fit = _stratified_cap(X_val, y_val, max_va, seed)

    device = _xrfm_device()
    model = xRFM(
        device=device,
        tuning_metric=str(hp["tuning_metric"]),
        max_leaf_size=int(hp["max_leaf_size"]),
        n_trees=int(hp["n_trees"]),
        n_threads=1 if sys.platform == "darwin" else None,
        random_state=seed,
        verbose=False,
    )
    try:
        model.fit(
            X_tr.astype(np.float32),
            y_tr.astype(np.int64),
            X_va_fit.astype(np.float32),
            y_va_fit.astype(np.int64),
        )

        p_val = _predict_proba_batched(model, X_val, batch_rows)
        p_test = _predict_proba_batched(model, X_test, batch_rows)
    finally:
        del model
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    p_val_pos = p_val[:, 1] if p_val.ndim == 2 else p_val.ravel()
    p_test_pos = p_test[:, 1] if p_test.ndim == 2 else p_test.ravel()

    return {
        "p_val": p_val_pos.astype("float32"),
        "p_test": p_test_pos.astype("float32"),
        "model": None,
        "extra": {
            "train_rows_used": int(len(y_tr)),
            "full_train_rows": int(len(y_train)),
            "val_rows_used": int(len(y_va_fit)),
            "tuning_metric": str(hp["tuning_metric"]),
            "device": str(device),
        },
    }
