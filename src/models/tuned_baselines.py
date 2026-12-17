"""Isolated diagnosed baseline upgrades (xRFM leaf-starvation fix, 48h calibrated GRU/TCN).

All checkpoints, prediction parquets, and CSV summaries are strictly isolated under:
  checkpoints/tuned_baselines/
  predictions/tuned_baselines/
  results/tuned_baselines/
"""

import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.utils import (  # Must precede torch on macOS (xgboost OpenMP order)
    atomic_write,
    job_id,
    load_json,
    save_csv,
    save_json,
    save_parquet,
    set_seed,
)

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score
from torch import nn

from src.data import labels as label_mod
from src.data import preprocess as pp_mod
from src.data import splits as split_mod
from src.evaluate import evaluate_predictions
from src.models.dl_models import (
    CausalGRU,
    CausalTCN,
    compute_patient_starts,
    gather_causal_windows,
    select_device,
)
from src.models.xrfm_model import _predict_proba_batched as _xrfm_predict_batched
from src.models.xrfm_model import _xrfm_device

if sys.platform == "darwin":
    torch.set_num_threads(1)

TUNED_BASELINE_MODELS: List[str] = ["xrfm_tuned", "tcn_tuned", "gru_tuned"]


def tuned_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Return and ensure isolated tuned_baselines directories exist."""
    rp = cfg["resolved_paths"]
    paths = {
        "checkpoints_dir": Path(rp["checkpoints_dir"]) / "tuned_baselines",
        "predictions_dir": Path(rp["predictions_dir"]) / "tuned_baselines",
        "results_dir": Path(rp["results_dir"]) / "tuned_baselines",
        "drive_results_dir": Path(rp["drive_results_dir"]) / "tuned_baselines",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def positive_enriched_subsample(
    X: np.ndarray,
    y: np.ndarray,
    max_rows: int,
    target_pos_rate: float = 0.10,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Subsample rows preserving up to target_pos_rate positives (no synthetic rows / SMOTE).

    Returns (X_sub, y_sub, true_pos_rate, sub_pos_rate).
    """
    y_int = np.asarray(y, dtype=np.int64)
    true_pos_rate = float(y_int.mean()) if len(y_int) > 0 else 0.0
    if len(y_int) <= int(max_rows):
        return X, y_int, true_pos_rate, true_pos_rate

    rng = np.random.default_rng(int(seed))
    pos_idx = np.nonzero(y_int == 1)[0]
    neg_idx = np.nonzero(y_int == 0)[0]

    desired_pos = max(1, int(round(int(max_rows) * float(target_pos_rate))))
    n_pos = min(len(pos_idx), desired_pos)
    n_neg = min(len(neg_idx), int(max_rows) - n_pos)

    pick_pos = rng.choice(pos_idx, n_pos, replace=False) if n_pos > 0 else np.empty(0, dtype=np.int64)
    pick_neg = rng.choice(neg_idx, n_neg, replace=False) if n_neg > 0 else np.empty(0, dtype=np.int64)
    keep = np.sort(np.concatenate([pick_pos, pick_neg]))

    y_sub = y_int[keep]
    sub_pos_rate = float(y_sub.mean()) if len(y_sub) > 0 else 0.0
    return X[keep], y_sub, true_pos_rate, sub_pos_rate


def apply_prior_odds_correction(
    probs: np.ndarray,
    sub_pos_rate: float,
    true_pos_rate: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact Bayes log-odds correction from enriched subsample prior back to true prior."""
    p = np.clip(np.asarray(probs, dtype="float64"), eps, 1.0 - eps)
    pi_sub = float(np.clip(sub_pos_rate, eps, 1.0 - eps))
    pi_true = float(np.clip(true_pos_rate, eps, 1.0 - eps))
    if abs(pi_sub - pi_true) < 1e-12:
        return p.astype("float32")

    logit_p = np.log(p / (1.0 - p))
    shift = math.log(pi_true / (1.0 - pi_true)) - math.log(pi_sub / (1.0 - pi_sub))
    corrected = 1.0 / (1.0 + np.exp(-(logit_p + shift)))
    return np.clip(corrected, eps, 1.0 - eps).astype("float32")


def fit_temperature_scaling(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature T in [0.1, 10.0] minimizing BCE strictly on validation logits."""
    z = np.asarray(logits_val, dtype="float64")
    y = np.asarray(y_val, dtype="float64")
    if len(z) == 0 or len(np.unique(y)) < 2:
        return 1.0

    def _nll(temp: float) -> float:
        scaled = z / temp
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(np.mean(loss))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply fitted validation temperature T and return sigmoid probabilities."""
    z = np.asarray(logits, dtype="float64") / max(1e-3, float(temperature))
    probs = np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
    return probs.astype("float32")


def fit_predict_xrfm_tuned(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit official xRFM on positive-enriched subsets with exact Bayes prior correction."""
    from xrfm import xRFM

    hp = cfg["models"]["tuned_baselines"]["xrfm_tuned"]
    seed = int(cfg["project"]["seed"])
    max_tr = int(hp["max_train_rows"])
    max_va = int(hp["max_val_rows"])
    target_rate = float(hp["target_pos_rate"])
    batch_rows = int(hp.get("predict_batch_rows", 16384))

    X_tr, y_tr, true_tr_rate, sub_tr_rate = positive_enriched_subsample(
        X_train, y_train, max_rows=max_tr, target_pos_rate=target_rate, seed=seed
    )
    X_va_fit, y_va_fit, true_va_rate, sub_va_rate = positive_enriched_subsample(
        X_val, y_val, max_rows=max_va, target_pos_rate=target_rate, seed=seed + 1
    )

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
        p_val_raw = _xrfm_predict_batched(model, X_val, batch_rows)
        p_test_raw = _xrfm_predict_batched(model, X_test, batch_rows)
    finally:
        del model
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    p_val_pos = p_val_raw[:, 1] if p_val_raw.ndim == 2 else p_val_raw.ravel()
    p_test_pos = p_test_raw[:, 1] if p_test_raw.ndim == 2 else p_test_raw.ravel()

    p_val = apply_prior_odds_correction(p_val_pos, sub_pos_rate=sub_tr_rate, true_pos_rate=true_tr_rate)
    p_test = apply_prior_odds_correction(p_test_pos, sub_pos_rate=sub_tr_rate, true_pos_rate=true_tr_rate)

    return {
        "p_val": p_val,
        "p_test": p_test,
        "extra": {
            "train_rows_used": int(len(y_tr)),
            "train_pos_used": int((y_tr == 1).sum()),
            "true_train_pos_rate": round(true_tr_rate, 6),
            "sub_pos_rate": round(sub_tr_rate, 6),
            "val_rows_used": int(len(y_va_fit)),
            "val_sub_pos_rate": round(sub_va_rate, 6),
            "true_val_pos_rate": round(true_va_rate, 6),
            "max_leaf_size": int(hp["max_leaf_size"]),
            "device": str(device),
        },
    }


@torch.no_grad()
def _predict_logits_dl(
    model: nn.Module,
    X_tensor: torch.Tensor,
    starts_tensor: torch.Tensor,
    row_indices: np.ndarray,
    seq_len: int,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    rows_t = torch.as_tensor(row_indices, dtype=torch.long, device=X_tensor.device)
    amp_enabled = X_tensor.device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    logits_list = []
    for start in range(0, len(rows_t), batch_size):
        batch_rows = rows_t[start : start + batch_size]
        xb, mb = gather_causal_windows(X_tensor, starts_tensor, batch_rows, seq_len)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            out = model(xb, mb).float()
        logits_list.append(out.detach().cpu().numpy())
    return np.concatenate(logits_list).astype("float32") if logits_list else np.empty(0, dtype="float32")


def fit_predict_dl_tuned(
    model_name: str,
    X_all: np.ndarray,
    y_all: np.ndarray,
    patient_ids_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: Dict[str, Any],
    job_tag: str,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train 48h TCN/GRU with sqrt(neg/pos) BCE weighting, AMP, and val temperature scaling."""
    hp = cfg["models"]["tuned_baselines"][model_name]
    seq_len = int(hp["seq_len"])
    batch_size = int(hp["batch_size"])
    max_epochs = int(hp["max_epochs"])
    patience = int(hp["patience"])

    dev = device if device is not None else select_device()
    starts = compute_patient_starts(patient_ids_all)

    X_t = torch.tensor(X_all, dtype=torch.float32, device=dev)
    y_t = torch.tensor(y_all, dtype=torch.float32, device=dev)
    starts_t = torch.tensor(starts, dtype=torch.long, device=dev)
    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=dev)

    if model_name == "tcn_tuned":
        model: nn.Module = CausalTCN(
            n_features=X_all.shape[1],
            hidden_size=int(hp["hidden_size"]),
            num_layers=int(hp["num_layers"]),
            kernel_size=int(hp["kernel_size"]),
            dropout=float(hp["dropout"]),
        ).to(dev)
    elif model_name == "gru_tuned":
        model = CausalGRU(
            n_features=X_all.shape[1],
            hidden_size=int(hp["hidden_size"]),
            num_layers=int(hp["num_layers"]),
            dropout=float(hp["dropout"]),
        ).to(dev)
    else:
        raise ValueError(f"Unknown tuned DL model: {model_name}")

    y_tr = y_all[train_idx]
    raw_ratio = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    pos_weight_val = float(math.sqrt(max(1.0, raw_ratio)))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=dev))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))

    amp_enabled = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    tp = tuned_paths(cfg)
    ckpt_path = tp["checkpoints_dir"] / f"{job_tag}__epochs.pt"
    start_epoch = 0
    best_auprc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    epochs_ran = 0

    try:
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=dev, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if "scheduler" in state:
                scheduler.load_state_dict(state["scheduler"])
            start_epoch = int(state["epoch"]) + 1
            best_auprc = float(state["best_auprc"])
            best_state = state["best_state"]
            no_improve = int(state["no_improve"])
            epochs_ran = start_epoch

        g = torch.Generator(device="cpu").manual_seed(int(cfg["project"]["seed"]))
        y_val_np = y_all[val_idx]
        n_train = len(train_idx_t)

        for epoch in range(start_epoch, max_epochs):
            model.train()
            perm = torch.randperm(n_train, generator=g).to(dev)
            shuffled_rows = train_idx_t[perm]
            for start in range(0, n_train, batch_size):
                batch_rows = shuffled_rows[start : start + batch_size]
                xb, mb = gather_causal_windows(X_t, starts_t, batch_rows, seq_len)
                yb = y_t[batch_rows]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    loss = criterion(model(xb, mb).float(), yb)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            scheduler.step()

            z_val = _predict_logits_dl(model, X_t, starts_t, val_idx, seq_len, batch_size)
            p_val_tmp = 1.0 / (1.0 + np.exp(-np.clip(z_val, -40.0, 40.0)))
            val_auprc = (
                float(average_precision_score(y_val_np, p_val_tmp))
                if y_val_np.sum() > 0
                else 0.0
            )
            epochs_ran = epoch + 1

            if val_auprc > best_auprc:
                best_auprc = val_auprc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            payload = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_auprc": best_auprc,
                "best_state": best_state,
                "no_improve": no_improve,
            }
            atomic_write(ckpt_path, lambda tmp, obj=payload: torch.save(obj, tmp))
            if no_improve >= patience:
                break

        if best_state is not None:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

        z_val = _predict_logits_dl(model, X_t, starts_t, val_idx, seq_len, batch_size)
        z_test = _predict_logits_dl(model, X_t, starts_t, test_idx, seq_len, batch_size)

        if ckpt_path.exists():
            ckpt_path.unlink()
    finally:
        del X_t, y_t, starts_t, train_idx_t, model
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    temp = fit_temperature_scaling(z_val, y_all[val_idx])
    p_val = apply_temperature_scaling(z_val, temp)
    p_test = apply_temperature_scaling(z_test, temp)

    return {
        "p_val": p_val,
        "p_test": p_test,
        "extra": {
            "device": str(dev),
            "epochs_ran": int(epochs_ran),
            "best_val_auprc": round(best_auprc, 5),
            "seq_len": seq_len,
            "pos_weight_sqrt": round(pos_weight_val, 3),
            "val_temperature": round(temp, 4),
        },
    }


def run_tuned_baselines(
    cfg: Dict[str, Any],
    models: Iterable[str] = ("xrfm_tuned", "tcn_tuned", "gru_tuned"),
    splits: Iterable[str] = ("holdout",),
    horizons: Optional[Iterable[int]] = None,
    feature_set: str = "full",
    drop_iculos: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Run isolated tuned baseline jobs with atomic checkpoints and comparison CSV."""
    tp = tuned_paths(cfg)
    set_seed(int(cfg["project"]["seed"]))

    model_list = list(models)
    split_list = list(splits)
    horizon_list = list(cfg["data"]["horizons"]) if horizons is None else list(horizons)

    proc_dir = Path(cfg["resolved_paths"]["processed_dir"])
    fname = "features_base.parquet" if feature_set == "base" else "features_full.parquet"
    df = pd.read_parquet(proc_dir / fname)
    splits_dict = split_mod.load_splits(proc_dir / "splits.json")

    records: List[Dict[str, Any]] = []
    for split_name in split_list:
        pending = [
            (m, h)
            for m in model_list
            for h in horizon_list
            if force
            or not (
                (tp["checkpoints_dir"] / f"{job_id(m, split_name, int(h), feature_set, drop_iculos)}.json").exists()
                and (tp["predictions_dir"] / f"{job_id(m, split_name, int(h), feature_set, drop_iculos)}.parquet").exists()
            )
        ]
        prepared = None
        if pending:
            sd = split_mod.get_split_dict(splits_dict, split_name)
            roles = split_mod.get_split_roles(df, splits_dict, split_name)
            tr_mask = roles == "train"
            sp = pp_mod.SplitPreprocessor(cfg, feature_set=feature_set, drop_iculos=drop_iculos, scale=True)
            sp.fit(df.loc[tr_mask], allowed_train_ids=set(sd["train"]))
            X_all, feat_names = sp.transform(df)
            prepared = {
                "X_all": X_all,
                "feature_names": feat_names,
                "train_idx": np.nonzero(tr_mask)[0],
                "val_idx": np.nonzero(roles == "val")[0],
                "test_idx": np.nonzero(roles == "test")[0],
            }

        for model_name in model_list:
            for horizon in horizon_list:
                h = int(horizon)
                jid = job_id(model_name, split_name, h, feature_set, drop_iculos)
                ckpt_path = tp["checkpoints_dir"] / f"{jid}.json"
                pred_path = tp["predictions_dir"] / f"{jid}.parquet"

                if not force and ckpt_path.exists() and pred_path.exists():
                    rec = load_json(ckpt_path)
                    print(f"[skip][tuned] {jid} | AUROC={rec['auroc']:.4f} AUPRC={rec['auprc']:.4f}")
                    records.append(rec)
                    continue

                assert prepared is not None
                t0 = time.time()
                set_seed(int(cfg["project"]["seed"]) + h)
                y_all = df[label_mod.label_col(h)].to_numpy(dtype=np.int64)
                X_all = prepared["X_all"]
                tr_idx, va_idx, te_idx = prepared["train_idx"], prepared["val_idx"], prepared["test_idx"]

                if model_name == "xrfm_tuned":
                    out = fit_predict_xrfm_tuned(
                        X_all[tr_idx], y_all[tr_idx], X_all[va_idx], y_all[va_idx], X_all[te_idx], cfg
                    )
                elif model_name in ("tcn_tuned", "gru_tuned"):
                    out = fit_predict_dl_tuned(
                        model_name=model_name,
                        X_all=X_all,
                        y_all=y_all,
                        patient_ids_all=df["patient_id"].to_numpy(),
                        train_idx=tr_idx,
                        val_idx=va_idx,
                        test_idx=te_idx,
                        cfg=cfg,
                        job_tag=jid,
                    )
                else:
                    raise ValueError(f"Unsupported tuned baseline: {model_name}")

                elapsed = time.time() - t0
                meta_cols = ["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour"]
                val_df = df.iloc[va_idx][meta_cols].copy()
                val_df["role"] = "val"
                val_df["y"] = y_all[va_idx].astype(np.int8)
                val_df["p"] = np.asarray(out["p_val"], dtype="float32")

                test_df = df.iloc[te_idx][meta_cols].copy()
                test_df["role"] = "test"
                test_df["y"] = y_all[te_idx].astype(np.int8)
                test_df["p"] = np.asarray(out["p_test"], dtype="float32")

                metrics = evaluate_predictions(val_df, test_df, horizon=h, cfg=cfg)
                rec = {
                    "job_id": jid,
                    "model": model_name,
                    "split": split_name,
                    "horizon": h,
                    "feature_set": feature_set,
                    "drop_iculos": bool(drop_iculos),
                    "n_features": int(len(prepared["feature_names"])),
                    "train_seconds": round(elapsed, 2),
                    **metrics,
                    **out.get("extra", {}),
                }
                pred_df = pd.concat([val_df, test_df], ignore_index=True)
                save_parquet(pred_df, pred_path, index=False)
                save_json(rec, ckpt_path)
                print(
                    f"[done][tuned] {jid} | AUROC={rec['auroc']:.4f} | AUPRC={rec['auprc']:.4f} "
                    f"| F1={rec['f1']:.4f} ({elapsed:.1f}s)"
                )
                records.append(rec)

        if prepared is not None:
            del prepared
            gc.collect()

    out_df = pd.DataFrame(records)
    if len(out_df):
        save_csv(out_df, tp["results_dir"] / "tuned_baselines_comparison.csv", index=False)
        save_csv(out_df, tp["drive_results_dir"] / "tuned_baselines_comparison.csv", index=False)
    return out_df
