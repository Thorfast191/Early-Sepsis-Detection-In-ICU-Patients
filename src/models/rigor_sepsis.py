"""RIGOR-Sepsis: Regime-Invariant Gated Observation-Residual Boosting (Phase 6 Novel Model).

Four modular, toggle-flagged pillars designed for both strong Holdout performance and
zero-shot cross-hospital generalization (without touching target-hospital data or SMOTE):
  1. Patient-anchored causal recovery + decoupled stochastic observation gate.
  2. Long-context (48h) multi-scale causal TCN + 5-fold patient-grouped OOF logits.
  3. Label-free care-regime pseudo-environments + clipped CVaR-DRO residual GPU XGBoost.
  4. Width-safe (<=96 features/bag) bagged TabICLv2 + exact Bayes prior / DistPFN-T + val fusion.
"""

import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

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
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.data import labels as label_mod
from src.data import preprocess as pp_mod
from src.data import splits as split_mod
from src.evaluate import evaluate_predictions
from src.models.dl_models import (
    _CausalTCNBlock,
    compute_patient_starts,
    gather_causal_windows,
    select_device,
)
from src.models.ml_models import xgb_device
from src.models.tuned_baselines import (
    apply_prior_odds_correction,
    apply_temperature_scaling,
    fit_temperature_scaling,
    positive_enriched_subsample,
)

if sys.platform == "darwin":
    torch.set_num_threads(1)

PATIENT_ANCHOR_VARS: List[str] = [
    "HR",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "Temp",
    "O2Sat",
    "Creatinine",
    "pulse_pressure",
    "sofa",
    "shock_index",
]


def is_obs_feature(col: str) -> bool:
    """Return True for observation-process / missingness / timing columns."""
    return col.endswith(("_hsince", "_rate", "_ever", "_missing"))


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype="float64"), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).astype("float32")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zf = np.asarray(z, dtype="float64")
    return np.where(zf >= 0, 1.0 / (1.0 + np.exp(-zf)), np.exp(zf) / (1.0 + np.exp(zf))).astype(
        "float32"
    )


# ---- Pillar 1: Patient-Anchored Causal Recovery + Decoupled Observation Gate ----


def build_patient_anchored_features(
    df: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compute strictly causal within-patient expanding deviations (first, mean, min, max, z).

    Depends ONLY on the current patient's rows at or before hour t (zero future leakage,
    zero cross-patient or hospital-level statistics).
    """
    vars_list = list(PATIENT_ANCHOR_VARS if variables is None else variables)
    pids = df["patient_id"]
    parts: Dict[str, np.ndarray] = {}

    for v in vars_list:
        src_col = f"{v}_last" if f"{v}_last" in df.columns else (v if v in df.columns else None)
        if src_col is None:
            continue
        vals = df[src_col].astype("float64")
        valid = vals.notna()
        cnt = valid.groupby(pids, sort=False).cumsum()
        x0 = vals.fillna(0.0)
        sum1 = x0.groupby(pids, sort=False).cumsum()
        sum2 = (x0 * x0).groupby(pids, sort=False).cumsum()

        cnt_pos = cnt.where(cnt > 0, np.nan)
        exp_mean = sum1 / cnt_pos
        exp_var = (sum2 - (sum1 * sum1) / cnt_pos) / (cnt - 1).where(cnt > 1, np.nan)
        exp_std = np.sqrt(exp_var.clip(lower=0.0))

        exp_min = vals.groupby(pids, sort=False).cummin()
        exp_max = vals.groupby(pids, sort=False).cummax()
        is_first = valid & (cnt == 1)
        first_obs = vals.where(is_first).groupby(pids, sort=False).ffill()

        cur = vals.groupby(pids, sort=False).ffill()
        parts[f"pa_{v}_from_first"] = (cur - first_obs).to_numpy(dtype="float32")
        parts[f"pa_{v}_from_cummean"] = (cur - exp_mean).to_numpy(dtype="float32")
        parts[f"pa_{v}_from_cummin"] = (cur - exp_min).to_numpy(dtype="float32")
        parts[f"pa_{v}_from_cummax"] = (cur - exp_max).to_numpy(dtype="float32")
        z_run = (cur - exp_mean) / (exp_std.fillna(0.0) + 1e-3)
        parts[f"pa_{v}_z_running"] = z_run.to_numpy(dtype="float32")

    return pd.DataFrame(parts, index=df.index)


def fit_transform_patient_anchored(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    allowed_train_ids: Optional[set] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Build patient-anchored features and fit median/scaler strictly on train_idx."""
    pa_df = build_patient_anchored_features(df)
    if pa_df.shape[1] == 0:
        return np.empty((len(df), 0), dtype="float32"), []

    pp_mod._assert_train_only(
        df["patient_id"].iloc[train_idx].to_numpy(),
        allowed_train_ids,
        "rigor_patient_anchored",
    )
    X_pa = pa_df.to_numpy(dtype="float32", copy=True)
    X_pa[~np.isfinite(X_pa)] = np.nan

    X_tr = X_pa[train_idx]
    meds = np.nan_to_num(np.nanmedian(X_tr, axis=0), nan=0.0).astype("float32")
    for j in range(X_pa.shape[1]):
        col = X_pa[:, j]
        np.copyto(col, meds[j], where=np.isnan(col))

    scaler = StandardScaler()
    scaler.fit(X_pa[train_idx])
    mean = scaler.mean_.astype("float32")
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype("float32")
    X_pa = (X_pa - mean) / scale
    return X_pa.astype("float32"), list(pa_df.columns)


def apply_obs_gate(
    X: np.ndarray,
    obs_mask: np.ndarray,
    obs_alpha: float = 1.0,
    dropout_p: float = 0.0,
    groups: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply patient-level stochastic observation dropout (train) or alpha scaling (eval)."""
    if not np.any(obs_mask):
        return X
    out = X.copy()
    if dropout_p > 0.0:
        gen = rng if rng is not None else np.random.default_rng(42)
        if groups is not None:
            uniq = np.unique(groups)
            drop_pts = set(uniq[gen.random(len(uniq)) < float(dropout_p)])
            row_drop = np.isin(groups, list(drop_pts))
        else:
            row_drop = gen.random(len(out)) < float(dropout_p)
        out[np.ix_(row_drop, obs_mask)] = 0.0
    if abs(float(obs_alpha) - 1.0) > 1e-8:
        out[:, obs_mask] *= np.float32(obs_alpha)
    return out


# ---- Pillar 2: Long-Context Multi-Scale Causal TCN + 5-Fold OOF Logits ----


class LongContextCausalTCN(nn.Module):
    """48h dilated causal TCN combined with causal masked window summary pooling."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        blocks = []
        in_ch = n_features + 1
        for i in range(num_layers):
            blocks.append(_CausalTCNBlock(in_ch, hidden_size, kernel_size, 2**i, dropout))
            in_ch = hidden_size
        self.net = nn.Sequential(*blocks)
        proj_in = hidden_size + 4 * n_features
        self.norm = nn.LayerNorm(proj_in)
        self.head = nn.Sequential(
            nn.Linear(proj_in, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, mask.unsqueeze(-1).to(x.dtype)], dim=-1).transpose(1, 2)
        tcn_last = self.net(z)[:, :, -1]

        m_f = mask.unsqueeze(-1).to(x.dtype)
        denom = m_f.sum(dim=1).clamp(min=1.0)
        w_mean = (x * m_f).sum(dim=1) / denom

        m_bool = mask.unsqueeze(-1)
        w_max = x.masked_fill(~m_bool, -1e4).max(dim=1).values
        w_min = x.masked_fill(~m_bool, 1e4).min(dim=1).values

        # First valid timestep in the causal window (mask[:, -1] is always True for target row)
        first_idx = mask.to(torch.int64).argmax(dim=1)
        b_idx = torch.arange(x.shape[0], device=x.device)
        x_first = x[b_idx, first_idx, :]
        w_delta = x[:, -1, :] - x_first

        feat = self.norm(torch.cat([tcn_last, w_mean, w_max, w_min, w_delta], dim=-1))
        return self.head(feat).squeeze(-1)


class _FocalBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        pt = torch.where(targets >= 0.5, probs, 1.0 - probs)
        mod = (1.0 - pt).pow(self.gamma)
        return (mod * bce_loss).mean()


@torch.no_grad()
def _predict_tcn_logits(
    model: nn.Module,
    X_t: torch.Tensor,
    starts_t: torch.Tensor,
    row_indices: np.ndarray,
    seq_len: int,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    rows_t = torch.as_tensor(row_indices, dtype=torch.long, device=X_t.device)
    amp_enabled = X_t.device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    parts = []
    for start in range(0, len(rows_t), batch_size):
        b_rows = rows_t[start : start + batch_size]
        xb, mb = gather_causal_windows(X_t, starts_t, b_rows, seq_len)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(xb, mb).float()
        parts.append(logits.detach().cpu().numpy())
    return np.concatenate(parts).astype("float32") if parts else np.empty(0, dtype="float32")


def _fit_one_tcn_fold(
    X_t: torch.Tensor,
    y_t: torch.Tensor,
    starts_t: torch.Tensor,
    y_all: np.ndarray,
    tr_idx: np.ndarray,
    es_idx: np.ndarray,
    eval_indices_dict: Dict[str, np.ndarray],
    hp: Dict[str, Any],
    seed: int,
    dev: torch.device,
) -> Dict[str, np.ndarray]:
    seq_len = int(hp["seq_len"])
    batch_size = int(hp["tcn_batch_size"])
    max_epochs = int(hp["tcn_max_epochs"])
    patience = int(hp["tcn_patience"])

    torch.manual_seed(seed)
    model = LongContextCausalTCN(
        n_features=X_t.shape[1],
        hidden_size=int(hp["tcn_hidden_size"]),
        num_layers=int(hp["tcn_num_layers"]),
        kernel_size=int(hp["tcn_kernel_size"]),
        dropout=float(hp["tcn_dropout"]),
    ).to(dev)

    y_tr = y_all[tr_idx]
    raw_ratio = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    pw = torch.tensor([math.sqrt(max(1.0, raw_ratio))], dtype=torch.float32, device=dev)
    if str(hp.get("tcn_loss", "sqrt_bce")) == "focal_bce":
        criterion: nn.Module = _FocalBCEWithLogitsLoss(pw, gamma=float(hp.get("focal_gamma", 2.0)))
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(hp["tcn_lr"]), weight_decay=float(hp["tcn_weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))
    amp_enabled = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    y_es_np = y_all[es_idx]
    best_auprc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0

    try:
        for _ in range(max_epochs):
            model.train()
            perm = torch.randperm(len(tr_idx_t), generator=gen).to(dev)
            shuffled = tr_idx_t[perm]
            for start in range(0, len(shuffled), batch_size):
                b_rows = shuffled[start : start + batch_size]
                xb, mb = gather_causal_windows(X_t, starts_t, b_rows, seq_len)
                yb = y_t[b_rows]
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

            z_es = _predict_tcn_logits(model, X_t, starts_t, es_idx, seq_len, batch_size)
            p_es = _sigmoid(z_es)
            auprc = float(average_precision_score(y_es_np, p_es)) if y_es_np.sum() > 0 else 0.0
            if auprc > best_auprc:
                best_auprc = auprc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                break

        if best_state is not None:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

        out = {
            k: _predict_tcn_logits(model, X_t, starts_t, idx_arr, seq_len, batch_size)
            for k, idx_arr in eval_indices_dict.items()
        }
    finally:
        del model, optimizer, scheduler, tr_idx_t
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def fit_oof_temporal_logits(
    X_all: np.ndarray,
    y_all: np.ndarray,
    patient_ids_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: Dict[str, Any],
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Generate 5-fold patient-grouped OOF temporal logits on train + fold-averaged val/test."""
    hp = cfg["models"]["rigor_sepsis"]
    seed = int(cfg["project"]["seed"])
    groups_tr = patient_ids_all[train_idx]
    y_tr = y_all[train_idx]

    pt_pos = pd.Series(y_tr).groupby(groups_tr).max()
    n_pos_pts = int((pt_pos == 1).sum())
    n_neg_pts = int((pt_pos == 0).sum())
    max_strat = min(n_pos_pts, n_neg_pts) if (n_pos_pts > 0 and n_neg_pts > 0) else len(pt_pos)
    n_oof = max(2, min(int(hp["tcn_n_oof_folds"]), len(pt_pos), max(2, max_strat)))

    sgkf = StratifiedGroupKFold(n_splits=n_oof, shuffle=True, random_state=seed)
    folds = list(sgkf.split(train_idx, y_tr, groups_tr))
    for f_tr, f_va in folds:
        if set(groups_tr[f_tr]) & set(groups_tr[f_va]):
            raise AssertionError("Temporal OOF fold patient leakage")

    oof_logits = np.zeros(len(train_idx), dtype="float32")
    val_fold_logits: List[np.ndarray] = []
    test_fold_logits: List[np.ndarray] = []

    dev = select_device()
    starts = compute_patient_starts(patient_ids_all)
    X_t = torch.tensor(X_all, dtype=torch.float32, device=dev)
    y_t = torch.tensor(y_all, dtype=torch.float32, device=dev)
    starts_t = torch.tensor(starts, dtype=torch.long, device=dev)

    start_fold = 0
    if not force and cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        start_fold = int(cached["folds_done"][0])
        oof_logits = cached["oof_logits"]
        for k in range(start_fold):
            val_fold_logits.append(cached[f"val_fold_{k}"])
            test_fold_logits.append(cached[f"test_fold_{k}"])

    try:
        for fold_i in range(start_fold, n_oof):
            f_tr_rel, f_va_rel = folds[fold_i]
            f_tr_abs = train_idx[f_tr_rel]
            f_va_abs = train_idx[f_va_rel]

            f_tr_groups = patient_ids_all[f_tr_abs]
            f_tr_y = y_all[f_tr_abs]
            if len(np.unique(f_tr_groups)) >= 5 and len(np.unique(f_tr_y)) == 2:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=seed + fold_i)
                in_tr, in_es = next(gss.split(f_tr_abs, f_tr_y, f_tr_groups))
                if len(np.unique(f_tr_y[in_tr])) == 2 and len(np.unique(f_tr_y[in_es])) == 2:
                    fit_idx = f_tr_abs[in_tr]
                    es_idx = f_tr_abs[in_es]
                else:
                    fit_idx, es_idx = f_tr_abs, f_va_abs
            else:
                fit_idx, es_idx = f_tr_abs, f_va_abs

            fold_out = _fit_one_tcn_fold(
                X_t,
                y_t,
                starts_t,
                y_all,
                fit_idx,
                es_idx,
                {"oof": f_va_abs, "val": val_idx, "test": test_idx},
                hp,
                seed=seed + fold_i,
                dev=dev,
            )
            oof_logits[f_va_rel] = fold_out["oof"]
            val_fold_logits.append(fold_out["val"])
            test_fold_logits.append(fold_out["test"])

            if cache_path is not None:
                save_dict: Dict[str, Any] = {
                    "folds_done": np.array([fold_i + 1], dtype=np.int32),
                    "oof_logits": oof_logits,
                }
                for k, (vl, tl) in enumerate(zip(val_fold_logits, test_fold_logits)):
                    save_dict[f"val_fold_{k}"] = vl
                    save_dict[f"test_fold_{k}"] = tl
                tmp = cache_path.with_suffix(".tmp.npz")
                np.savez(tmp, **save_dict)
                tmp.replace(cache_path)
    finally:
        del X_t, y_t, starts_t
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    val_logits = np.mean(np.stack(val_fold_logits, axis=0), axis=0).astype("float32")
    test_logits = np.mean(np.stack(test_fold_logits, axis=0), axis=0).astype("float32")
    if cache_path is not None and cache_path.exists():
        cache_path.unlink()

    temp = fit_temperature_scaling(val_logits, y_all[val_idx])
    # Calibrate logits smoothly while preserving ranking
    return {
        "oof_logits": (oof_logits / temp).astype("float32"),
        "val_logits": (val_logits / temp).astype("float32"),
        "test_logits": (test_logits / temp).astype("float32"),
        "temperature": float(temp),
        "n_oof_folds": int(n_oof),
        "device": str(dev),
    }


# ---- Pillar 3: Label-Free Care-Regime Pseudo-Environments + CVaR-DRO Residual XGBoost ----


def fit_pseudo_environments(
    X_env_source: np.ndarray,
    groups_train: np.ndarray,
    n_envs: int = 4,
    seed: int = 42,
) -> np.ndarray:
    """Cluster unique training patients into K care-regime pseudo-environments (strictly label-free)."""
    codes, uniques = pd.factorize(np.asarray(groups_train), sort=False)
    n_pts = len(uniques)
    k = max(2, min(int(n_envs), n_pts))
    if X_env_source.shape[1] == 0 or n_pts < 2:
        return np.zeros(len(groups_train), dtype=np.int32)

    df_env = pd.DataFrame(X_env_source.astype("float64"))
    pt_means = df_env.groupby(codes, sort=False).mean().to_numpy()
    km = MiniBatchKMeans(n_clusters=k, random_state=int(seed), n_init=3, batch_size=min(1024, n_pts))
    pt_clusters = km.fit_predict(pt_means)
    return pt_clusters[codes].astype(np.int32)


def _cvar_dro_sample_weights(
    y: np.ndarray,
    probs: np.ndarray,
    envs: np.ndarray,
    env_weights: np.ndarray,
    cvar_alpha: float = 0.5,
    dro_eta: float = 0.25,
    w_min: float = 0.5,
    w_max: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    p_c = np.clip(probs.astype("float64"), 1e-6, 1.0 - 1e-6)
    losses = -(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c))
    k = len(env_weights)
    env_losses = np.array(
        [float(losses[envs == e].mean()) if np.any(envs == e) else 0.0 for e in range(k)],
        dtype="float64",
    )
    # Emphasize worst tail (CVaR) pseudo-environments
    n_tail = max(1, int(math.ceil(float(cvar_alpha) * k)))
    tail_idx = np.argsort(env_losses)[-n_tail:]
    centered = env_losses - env_losses.mean()
    step = np.zeros(k, dtype="float64")
    step[tail_idx] = np.maximum(0.0, centered[tail_idx])

    new_env_w = env_weights * np.exp(float(dro_eta) * step)
    new_env_w = np.clip(new_env_w, float(w_min), float(w_max))
    new_env_w /= max(1e-8, float(new_env_w.mean()))

    pos_scale = float((y == 0).sum() / max(1, (y == 1).sum()))
    base_w = np.where(y == 1, pos_scale, 1.0)
    row_w = base_w * new_env_w[envs]
    row_w = np.clip(row_w / max(1e-8, float(row_w.mean())), float(w_min), float(w_max) * pos_scale)
    return row_w.astype("float32"), new_env_w


def fit_predict_dro_residual_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    obs_mask: np.ndarray,
    feature_names: List[str],
    cfg: Dict[str, Any],
    base_margin_tr: Optional[np.ndarray] = None,
    base_margin_val: Optional[np.ndarray] = None,
    base_margin_te: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit GPU XGBoost residual booster with optional label-free CVaR-DRO reweighting."""
    hp = cfg["models"]["rigor_sepsis"]
    seed = int(cfg["project"]["seed"])
    use_dro = bool(hp["use_pseudo_env_dro"])
    dropout_p = float(hp["obs_dropout_p"]) if use_dro else 0.0
    obs_alpha = float(hp["obs_alpha"])
    rng = np.random.default_rng(seed)

    X_tr_fit = apply_obs_gate(X_tr, obs_mask, obs_alpha=1.0, dropout_p=dropout_p, groups=groups_tr, rng=rng)
    X_val_fit = apply_obs_gate(X_val, obs_mask, obs_alpha=obs_alpha)
    X_te_fit = apply_obs_gate(X_te, obs_mask, obs_alpha=obs_alpha)

    pos_scale = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    dev = xgb_device()

    dval = xgb.DMatrix(np.asarray(X_val_fit, dtype=np.float32), label=y_val)
    dte = xgb.DMatrix(np.asarray(X_te_fit, dtype=np.float32))
    if base_margin_val is not None:
        dval.set_base_margin(np.asarray(base_margin_val, dtype=np.float32))
    if base_margin_te is not None:
        dte.set_base_margin(np.asarray(base_margin_te, dtype=np.float32))

    # Candidate regularization grid selected strictly on val AUPRC
    candidates = [
        {"max_depth": 6, "min_child_weight": 5.0, "reg_lambda": 2.0, "colsample_bytree": 0.8, "eta": 0.05},
        {"max_depth": 5, "min_child_weight": 15.0, "reg_lambda": 5.0, "colsample_bytree": 0.7, "eta": 0.04},
        {"max_depth": 4, "min_child_weight": 30.0, "reg_lambda": 10.0, "colsample_bytree": 0.6, "eta": 0.04},
    ]
    if not bool(hp.get("tune_gbdt", True)):
        candidates = candidates[:1]

    if use_dro:
        env_src = X_tr[:, obs_mask] if np.any(obs_mask) else X_tr
        envs = fit_pseudo_environments(env_src, groups_tr, n_envs=int(hp["n_pseudo_envs"]), seed=seed)
        n_envs = int(envs.max()) + 1 if len(envs) else 1
    else:
        envs = np.zeros(len(y_tr), dtype=np.int32)
        n_envs = 1

    best_auprc = -1.0
    best_booster: Optional[xgb.Booster] = None
    best_cfg: Dict[str, Any] = candidates[0]
    best_env_weights: List[float] = [1.0] * n_envs

    n_rounds = int(hp["xgb_n_estimators"])
    early = int(hp["xgb_early_stopping_rounds"])

    for cand in candidates:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "device": dev,
            "subsample": 0.8,
            "seed": seed,
            "nthread": -1,
            **cand,
        }
        if use_dro and n_envs >= 2:
            env_w = np.ones(n_envs, dtype="float64")
            row_w = np.where(y_tr == 1, pos_scale, 1.0).astype("float32")
            booster: Optional[xgb.Booster] = None
            n_dro_iters = max(1, int(hp["n_dro_rounds"]))
            rounds_per_stage = max(50, n_rounds // n_dro_iters)
            for dro_step in range(n_dro_iters):
                dtr = xgb.DMatrix(np.asarray(X_tr_fit, dtype=np.float32), label=y_tr, weight=row_w)
                if base_margin_tr is not None:
                    dtr.set_base_margin(np.asarray(base_margin_tr, dtype=np.float32))
                booster = xgb.train(
                    params,
                    dtr,
                    num_boost_round=rounds_per_stage,
                    evals=[(dval, "val")],
                    early_stopping_rounds=early,
                    xgb_model=booster,
                    verbose_eval=False,
                )
                tr_probs = booster.predict(
                    dtr, iteration_range=(0, booster.best_iteration + 1)
                )
                if dro_step < n_dro_iters - 1:
                    row_w, env_w = _cvar_dro_sample_weights(
                        y_tr,
                        tr_probs,
                        envs,
                        env_w,
                        cvar_alpha=float(hp["cvar_alpha"]),
                        dro_eta=float(hp["dro_eta"]),
                        w_min=float(hp["dro_weight_min"]),
                        w_max=float(hp["dro_weight_max"]),
                    )
        else:
            dtr = xgb.DMatrix(np.asarray(X_tr_fit, dtype=np.float32), label=y_tr)
            if base_margin_tr is not None:
                dtr.set_base_margin(np.asarray(base_margin_tr, dtype=np.float32))
            p_no_dro = dict(params, scale_pos_weight=pos_scale)
            booster = xgb.train(
                p_no_dro,
                dtr,
                num_boost_round=n_rounds,
                evals=[(dval, "val")],
                early_stopping_rounds=early,
                verbose_eval=False,
            )
            env_w = np.ones(n_envs, dtype="float64")

        assert booster is not None
        p_val_cand = booster.predict(dval, iteration_range=(0, booster.best_iteration + 1))
        val_auprc = float(average_precision_score(y_val, p_val_cand)) if y_val.sum() > 0 else 0.0
        if val_auprc > best_auprc:
            best_auprc = val_auprc
            best_booster = booster
            best_cfg = cand
            best_env_weights = [round(float(w), 4) for w in env_w]

    assert best_booster is not None
    best_it = best_booster.best_iteration + 1
    p_val = np.asarray(best_booster.predict(dval, iteration_range=(0, best_it)), dtype="float32")
    p_test = np.asarray(best_booster.predict(dte, iteration_range=(0, best_it)), dtype="float32")

    raw_gains = best_booster.get_score(importance_type="gain")
    gain_scores = np.zeros(len(feature_names), dtype="float64")
    for k, val in raw_gains.items():
        if k.startswith("f") and k[1:].isdigit():
            idx = int(k[1:])
            if 0 <= idx < len(feature_names):
                gain_scores[idx] = float(val)

    return {
        "p_val": p_val,
        "p_test": p_test,
        "logits_val": _logit(p_val),
        "logits_test": _logit(p_test),
        "gain_scores": gain_scores,
        "extra": {
            "gbdt_best_params": best_cfg,
            "gbdt_best_iteration": int(best_it),
            "gbdt_val_auprc": round(best_auprc, 5),
            "n_pseudo_envs": n_envs,
            "dro_env_weights": best_env_weights,
            "xgb_device": dev,
        },
    }


# ---- Pillar 4: Width-Safe Bagged TabICLv2 + DistPFN-T + Val-Only Fusion ----


def select_width_safe_bags(
    feature_names: List[str],
    gain_scores: np.ndarray,
    obs_mask: np.ndarray,
    n_bags: int = 3,
    max_features: int = 96,
) -> List[List[int]]:
    """Select <= max_features (<= 96) diverse feature subspaces for TabICLv2."""
    n_total = len(feature_names)
    cap = min(int(max_features), n_total)
    if cap == 0:
        return []

    ranked = np.argsort(-np.asarray(gain_scores, dtype="float64"), kind="stable")
    phys_ranked = [int(i) for i in ranked if not obs_mask[i]]
    obs_ranked = [int(i) for i in ranked if obs_mask[i]]

    bags: List[List[int]] = []
    for b in range(int(n_bags)):
        if b == 0:
            # Bag 0: top overall features by gain
            bag = ranked[:cap].tolist()
        elif b == 1:
            # Bag 1: pure physiological + patient-anchored subspace first
            bag = phys_ranked[:cap]
            if len(bag) < cap:
                bag = bag + [i for i in obs_ranked if i not in set(bag)][: cap - len(bag)]
        else:
            # Bag 2: diverse strided subspace mixing top core + mid-rank features
            core = phys_ranked[: max(1, cap // 2)]
            rest = [int(i) for i in ranked if i not in set(core)]
            stride = max(1, len(rest) // max(1, cap - len(core)))
            sampled = rest[::stride][: cap - len(core)]
            bag = core + sampled
            if len(bag) < cap:
                used = set(bag)
                bag = bag + [int(i) for i in ranked if int(i) not in used][: cap - len(bag)]
        bags.append([int(i) for i in bag[:cap]])
    return bags


def fit_predict_tabicl_bags(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    feature_names: List[str],
    gain_scores: np.ndarray,
    obs_mask: np.ndarray,
    cfg: Dict[str, Any],
    tabicl_factory: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Fit bagged TabICLv2 (<=96 features/bag) with exact Bayes prior & optional DistPFN-T."""
    from tabicl import TabICLClassifier

    hp = cfg["models"]["rigor_sepsis"]
    seed = int(cfg["project"]["seed"])
    bags = select_width_safe_bags(
        feature_names=feature_names,
        gain_scores=gain_scores,
        obs_mask=obs_mask,
        n_bags=int(hp["tabicl_n_bags"]),
        max_features=int(hp["tabicl_max_features"]),
    )
    max_ctx = int(hp["tabicl_max_context_rows"])
    target_rate = float(hp["tabicl_target_pos_rate"])
    batch_rows = int(hp["tabicl_predict_batch_rows"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    val_logits_bags: List[np.ndarray] = []
    test_logits_bags: List[np.ndarray] = []

    for b_idx, cols in enumerate(bags):
        X_ctx, y_ctx, true_rate, sub_rate = positive_enriched_subsample(
            X_tr[:, cols], y_tr, max_rows=max_ctx, target_pos_rate=target_rate, seed=seed + 100 * b_idx
        )
        if tabicl_factory is not None:
            clf = tabicl_factory(seed + b_idx)
        else:
            clf = TabICLClassifier(
                n_estimators=int(hp["tabicl_n_estimators"]),
                kv_cache=hp.get("tabicl_kv_cache", "repr"),
                checkpoint_version=str(hp["tabicl_checkpoint_version"]),
                device=device,
                random_state=seed + b_idx,
                verbose=False,
            )
        try:
            clf.fit(X_ctx, y_ctx.astype(np.int64))
            Xv = X_val[:, cols]
            Xt = X_te[:, cols]
            pv_raw = (
                clf.predict_proba(Xv)
                if len(Xv) <= batch_rows
                else np.vstack([clf.predict_proba(Xv[i : i + batch_rows]) for i in range(0, len(Xv), batch_rows)])
            )
            pt_raw = (
                clf.predict_proba(Xt)
                if len(Xt) <= batch_rows
                else np.vstack([clf.predict_proba(Xt[i : i + batch_rows]) for i in range(0, len(Xt), batch_rows)])
            )
        finally:
            del clf
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        pv_pos = pv_raw[:, 1] if pv_raw.ndim == 2 else pv_raw.ravel()
        pt_pos = pt_raw[:, 1] if pt_raw.ndim == 2 else pt_raw.ravel()
        pv_corr = apply_prior_odds_correction(pv_pos, sub_pos_rate=sub_rate, true_pos_rate=true_rate)
        pt_corr = apply_prior_odds_correction(pt_pos, sub_pos_rate=sub_rate, true_pos_rate=true_rate)
        val_logits_bags.append(_logit(pv_corr))
        test_logits_bags.append(_logit(pt_corr))

    val_logits = np.mean(np.stack(val_logits_bags, axis=0), axis=0).astype("float32")
    test_logits = np.mean(np.stack(test_logits_bags, axis=0), axis=0).astype("float32")

    distpfn_temp = 1.0
    if bool(hp.get("use_distpfn_t", True)):
        distpfn_temp = fit_temperature_scaling(val_logits, y_val)
        val_logits = (val_logits / distpfn_temp).astype("float32")
        test_logits = (test_logits / distpfn_temp).astype("float32")

    p_val = _sigmoid(val_logits)
    p_test = _sigmoid(test_logits)
    return {
        "p_val": p_val,
        "p_test": p_test,
        "logits_val": val_logits,
        "logits_test": test_logits,
        "extra": {
            "tabicl_n_bags": len(bags),
            "tabicl_bag_widths": [len(b) for b in bags],
            "tabicl_distpfn_t": round(float(distpfn_temp), 4),
            "tabicl_val_auprc": round(
                float(average_precision_score(y_val, p_val)) if y_val.sum() > 0 else 0.0, 5
            ),
        },
    }


def fit_nonneg_logit_fusion(
    val_logits_list: Sequence[np.ndarray],
    y_val: np.ndarray,
    l2_reg: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Fit non-negative L2-regularized logistic fusion strictly on validation logits."""
    Z = np.column_stack([np.asarray(z, dtype="float64") for z in val_logits_list])
    y = np.asarray(y_val, dtype="float64")
    k = Z.shape[1]
    if k == 1 or len(np.unique(y)) < 2:
        w = np.ones(k, dtype="float64") / max(1, k)
        return w, 0.0

    def _obj(theta: np.ndarray) -> float:
        w = theta[:-1]
        b = theta[-1]
        logits = Z @ w + b
        bce = np.mean(np.maximum(logits, 0.0) - logits * y + np.log1p(np.exp(-np.abs(logits))))
        reg = 0.5 * float(l2_reg) * float(np.sum((w - (1.0 / k)) ** 2))
        return float(bce + reg)

    x0 = np.r_[np.full(k, 1.0 / k), 0.0]
    bounds = [(0.0, None)] * k + [(None, None)]
    res = minimize(_obj, x0, method="L-BFGS-B", bounds=bounds)
    if not res.success:
        return np.full(k, 1.0 / k, dtype="float64"), 0.0
    w_opt = np.asarray(res.x[:-1], dtype="float64")
    b_opt = float(res.x[-1])
    if w_opt.sum() <= 1e-8:
        return np.full(k, 1.0 / k, dtype="float64"), 0.0
    return w_opt, b_opt


# ---- Unified RIGOR-Sepsis Fit/Predict Entrypoint ----


def fit_predict_rigor_sepsis(
    df: pd.DataFrame,
    prepared: Dict[str, Any],
    horizon: int,
    cfg: Dict[str, Any],
    job_tag: str = "rigor_sepsis",
    overrides: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[Path] = None,
    tabicl_factory: Optional[Callable[..., Any]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run modular RIGOR-Sepsis (Pillars 1-4) strictly inside train/val/test boundaries."""
    eff_cfg = cfg
    if overrides:
        eff_cfg = {
            **cfg,
            "models": {
                **cfg["models"],
                "rigor_sepsis": {**cfg["models"]["rigor_sepsis"], **overrides},
            },
        }
    hp = eff_cfg["models"]["rigor_sepsis"]

    tr_idx = prepared["train_idx"]
    va_idx = prepared["val_idx"]
    te_idx = prepared["test_idx"]
    X_base = prepared["X_all"]
    base_names = list(prepared["feature_names"])

    y_all = df[label_mod.label_col(int(horizon))].to_numpy(dtype=np.int64)
    patient_ids_all = df["patient_id"].to_numpy()

    # Guard: zero patient overlap across train/val/test
    tr_pts = set(patient_ids_all[tr_idx])
    va_pts = set(patient_ids_all[va_idx])
    te_pts = set(patient_ids_all[te_idx])
    if (tr_pts & va_pts) or (tr_pts & te_pts) or (va_pts & te_pts):
        raise AssertionError("RIGOR-Sepsis split patient leakage detected")

    # Pillar 1: Append causal patient-anchored recovery features (fit stats on train_idx only)
    if bool(hp["use_patient_anchored_recovery"]):
        X_pa, pa_names = fit_transform_patient_anchored(df, tr_idx, allowed_train_ids=tr_pts)
        X_all = np.concatenate([X_base, X_pa], axis=1) if X_pa.shape[1] > 0 else X_base
        feature_names = base_names + pa_names
    else:
        X_all = X_base
        feature_names = base_names

    obs_mask = np.array([is_obs_feature(c) for c in feature_names], dtype=bool)
    X_tr = X_all[tr_idx]
    X_va = X_all[va_idx]
    X_te = X_all[te_idx]
    y_tr = y_all[tr_idx]
    y_va = y_all[va_idx]
    groups_tr = patient_ids_all[tr_idx]

    pillar_metrics: Dict[str, Dict[str, float]] = {}
    pillar_warnings: List[str] = []

    # Pillar 2: Long-context causal TCN (5-fold OOF)
    if bool(hp["use_temporal_residual"]):
        ckpt_root = cache_dir if cache_dir is not None else Path(eff_cfg["resolved_paths"]["checkpoints_dir"])
        tcn_cache = Path(ckpt_root) / f"{job_tag}__tcn_oof.npz"
        tcn_out = fit_oof_temporal_logits(
            X_all=X_all,
            y_all=y_all,
            patient_ids_all=patient_ids_all,
            train_idx=tr_idx,
            val_idx=va_idx,
            test_idx=te_idx,
            cfg=eff_cfg,
            cache_path=tcn_cache,
            force=force,
        )
        m_scale = float(hp.get("margin_scale", 0.5))
        margin_tr = m_scale * tcn_out["oof_logits"]
        margin_va = m_scale * tcn_out["val_logits"]
        margin_te = m_scale * tcn_out["test_logits"]

        p_tcn_val = _sigmoid(tcn_out["val_logits"])
        pillar_metrics["temporal_tcn"] = {
            "val_auroc": round(float(roc_auc_score(y_va, p_tcn_val)) if len(np.unique(y_va)) == 2 else float("nan"), 5),
            "val_auprc": round(float(average_precision_score(y_va, p_tcn_val)) if y_va.sum() > 0 else 0.0, 5),
        }
    else:
        tcn_out = {"n_oof_folds": 0, "temperature": 1.0}
        margin_tr = margin_va = margin_te = None

    # Pillar 3: Care-regime pseudo-environments + CVaR-DRO residual XGBoost
    xgb_out = fit_predict_dro_residual_xgb(
        X_tr=X_tr,
        y_tr=y_tr,
        groups_tr=groups_tr,
        X_val=X_va,
        y_val=y_va,
        X_te=X_te,
        obs_mask=obs_mask,
        feature_names=feature_names,
        cfg=eff_cfg,
        base_margin_tr=margin_tr,
        base_margin_val=margin_va,
        base_margin_te=margin_te,
    )
    pillar_metrics["residual_gbdt"] = {
        "val_auroc": round(float(roc_auc_score(y_va, xgb_out["p_val"])) if len(np.unique(y_va)) == 2 else float("nan"), 5),
        "val_auprc": round(float(average_precision_score(y_va, xgb_out["p_val"])) if y_va.sum() > 0 else 0.0, 5),
    }

    # Pillar 4: Width-safe bagged TabICLv2 + val-only non-negative logit fusion
    if bool(hp["use_tabicl_bags"]):
        tabicl_out = fit_predict_tabicl_bags(
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_va,
            y_val=y_va,
            X_te=X_te,
            feature_names=feature_names,
            gain_scores=xgb_out["gain_scores"],
            obs_mask=obs_mask,
            cfg=eff_cfg,
            tabicl_factory=tabicl_factory,
        )
        pillar_metrics["tabicl_bags"] = {
            "val_auroc": round(float(roc_auc_score(y_va, tabicl_out["p_val"])) if len(np.unique(y_va)) == 2 else float("nan"), 5),
            "val_auprc": round(float(average_precision_score(y_va, tabicl_out["p_val"])) if y_va.sum() > 0 else 0.0, 5),
        }

        w_opt, b_opt = fit_nonneg_logit_fusion(
            [xgb_out["logits_val"], tabicl_out["logits_val"]],
            y_va,
            l2_reg=float(hp.get("fusion_l2_reg", 1.0)),
        )
        fused_val_logits = w_opt[0] * xgb_out["logits_val"] + w_opt[1] * tabicl_out["logits_val"] + b_opt
        fused_test_logits = w_opt[0] * xgb_out["logits_test"] + w_opt[1] * tabicl_out["logits_test"] + b_opt
        p_val = _sigmoid(fused_val_logits)
        p_test = _sigmoid(fused_test_logits)

        fused_auprc = float(average_precision_score(y_va, p_val)) if y_va.sum() > 0 else 0.0
        if tabicl_out["extra"]["tabicl_val_auprc"] < xgb_out["extra"]["gbdt_val_auprc"] * 0.85:
            pillar_warnings.append("tabicl_bags val AUPRC lagged residual_gbdt by >15%")
        if w_opt[1] < 1e-3:
            pillar_warnings.append("fusion assigned near-zero weight to tabicl_bags")
        fusion_info = {
            "fusion_weights": [round(float(w), 4) for w in w_opt],
            "fusion_intercept": round(float(b_opt), 4),
            "fusion_val_auprc": round(fused_auprc, 5),
            **tabicl_out["extra"],
        }
    else:
        p_val = xgb_out["p_val"]
        p_test = xgb_out["p_test"]
        fusion_info = {"fusion_weights": [1.0], "fusion_intercept": 0.0}

    if bool(hp["use_temporal_residual"]) and "temporal_tcn" in pillar_metrics:
        if pillar_metrics["temporal_tcn"]["val_auprc"] < 0.02 and y_va.sum() > 0:
            pillar_warnings.append("temporal_tcn val AUPRC < 0.02")

    return {
        "p_val": p_val.astype("float32"),
        "p_test": p_test.astype("float32"),
        "model": None,
        "extra": {
            "n_total_features": len(feature_names),
            "n_obs_features": int(obs_mask.sum()),
            "tcn_oof_folds": int(tcn_out["n_oof_folds"]),
            "tcn_temperature": round(float(tcn_out["temperature"]), 4),
            "pillar_metrics": pillar_metrics,
            "pillar_warnings": pillar_warnings,
            **xgb_out["extra"],
            **fusion_info,
        },
    }


# ---- Isolated Ablation Ladder Runner (checkpoints/novel_ablations/, results/novel_ablations/) ----


RIGOR_ABLATION_CONFIGS: Dict[str, Dict[str, Any]] = {
    "RIGOR-A": {
        "use_patient_anchored_recovery": True,
        "use_temporal_residual": True,
        "use_pseudo_env_dro": False,
        "obs_dropout_p": 0.0,
        "use_tabicl_bags": False,
    },
    "RIGOR-B": {
        "use_patient_anchored_recovery": True,
        "use_temporal_residual": True,
        "use_pseudo_env_dro": True,
        "obs_dropout_p": 0.4,
        "use_tabicl_bags": False,
    },
    "RIGOR-C": {
        "use_patient_anchored_recovery": True,
        "use_temporal_residual": True,
        "use_pseudo_env_dro": True,
        "obs_dropout_p": 0.4,
        "use_tabicl_bags": True,
    },
}


def ablation_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    rp = cfg["resolved_paths"]
    paths = {
        "checkpoints_dir": Path(rp["checkpoints_dir"]) / "novel_ablations",
        "predictions_dir": Path(rp["predictions_dir"]) / "novel_ablations",
        "results_dir": Path(rp["results_dir"]) / "novel_ablations",
        "drive_results_dir": Path(rp["drive_results_dir"]) / "novel_ablations",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def run_rigor_ablations(
    cfg: Dict[str, Any],
    variants: Iterable[str] = ("RIGOR-A", "RIGOR-B", "RIGOR-C"),
    splits: Iterable[str] = ("holdout", "cross_A_to_B", "cross_B_to_A"),
    horizons: Iterable[int] = (6, 24),
    obs_alpha_sweep: Iterable[float] = (0.0, 0.5, 1.0),
    feature_set: str = "full",
    drop_iculos: bool = False,
    tabicl_factory: Optional[Callable[..., Any]] = None,
    force: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Run RIGOR-A/B/C ablation ladder + cross-hospital obs_alpha sweep in isolated folders."""
    ap = ablation_paths(cfg)
    set_seed(int(cfg["project"]["seed"]))

    proc_dir = Path(cfg["resolved_paths"]["processed_dir"])
    fname = "features_base.parquet" if feature_set == "base" else "features_full.parquet"
    df = pd.read_parquet(proc_dir / fname)
    splits_dict = split_mod.load_splits(proc_dir / "splits.json")

    variant_list = list(variants)
    split_list = list(splits)
    horizon_list = [int(h) for h in horizons]
    alpha_list = [float(a) for a in obs_alpha_sweep]

    ladder_records: List[Dict[str, Any]] = []
    alpha_records: List[Dict[str, Any]] = []

    for split_name in split_list:
        sd = split_mod.get_split_dict(splits_dict, split_name)
        roles = split_mod.get_split_roles(df, splits_dict, split_name)
        prepared: Optional[Dict[str, Any]] = None

        def _get_prepared() -> Dict[str, Any]:
            nonlocal prepared
            if prepared is None:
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
            return prepared

        for h in horizon_list:
            # 1. RIGOR-A / RIGOR-B / RIGOR-C ladder
            for var in variant_list:
                if var not in RIGOR_ABLATION_CONFIGS:
                    raise ValueError(f"Unknown RIGOR ablation variant: {var}")
                jid = job_id(var, split_name, h, feature_set, drop_iculos)
                ckpt_path = ap["checkpoints_dir"] / f"{jid}.json"
                pred_path = ap["predictions_dir"] / f"{jid}.parquet"

                if not force and ckpt_path.exists() and pred_path.exists():
                    rec = load_json(ckpt_path)
                    ladder_records.append(rec)
                    continue

                prep = _get_prepared()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                set_seed(int(cfg["project"]["seed"]) + h)
                out = fit_predict_rigor_sepsis(
                    df=df,
                    prepared=prep,
                    horizon=h,
                    cfg=cfg,
                    job_tag=jid,
                    overrides=RIGOR_ABLATION_CONFIGS[var],
                    cache_dir=ap["checkpoints_dir"],
                    tabicl_factory=tabicl_factory,
                    force=force,
                )
                elapsed = time.time() - t0
                peak_vram_gb = (
                    round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                    if torch.cuda.is_available()
                    else 0.0
                )

                rec = _save_ablation_job(
                    df, prep, out, var, split_name, h, feature_set, drop_iculos, elapsed, peak_vram_gb, cfg, ckpt_path, pred_path, jid
                )
                ladder_records.append(rec)

            # 2. Cross-hospital obs_alpha sweep on RIGOR-B
            if split_name.startswith("cross_") and "RIGOR-B" in variant_list:
                for alpha in alpha_list:
                    tag = f"RIGOR-B_alpha{str(alpha).replace('.', 'p')}"
                    jid = job_id(tag, split_name, h, feature_set, drop_iculos)
                    ckpt_path = ap["checkpoints_dir"] / f"{jid}.json"
                    pred_path = ap["predictions_dir"] / f"{jid}.parquet"

                    if not force and ckpt_path.exists() and pred_path.exists():
                        rec = load_json(ckpt_path)
                        rec["obs_alpha"] = alpha
                        alpha_records.append(rec)
                        continue

                    prep = _get_prepared()
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.time()
                    set_seed(int(cfg["project"]["seed"]) + h)
                    ov = {**RIGOR_ABLATION_CONFIGS["RIGOR-B"], "obs_alpha": alpha}
                    out = fit_predict_rigor_sepsis(
                        df=df,
                        prepared=prep,
                        horizon=h,
                        cfg=cfg,
                        job_tag=jid,
                        overrides=ov,
                        cache_dir=ap["checkpoints_dir"],
                        tabicl_factory=tabicl_factory,
                        force=force,
                    )
                    elapsed = time.time() - t0
                    peak_vram_gb = (
                        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    rec = _save_ablation_job(
                        df, prep, out, tag, split_name, h, feature_set, drop_iculos, elapsed, peak_vram_gb, cfg, ckpt_path, pred_path, jid
                    )
                    rec["obs_alpha"] = alpha
                    alpha_records.append(rec)

        if prepared is not None:
            del prepared
            gc.collect()

    ladder_df = pd.DataFrame(ladder_records)
    alpha_df = pd.DataFrame(alpha_records)
    if len(ladder_df):
        save_csv(ladder_df, ap["results_dir"] / "rigor_ablation_ladder.csv", index=False)
        save_csv(ladder_df, ap["drive_results_dir"] / "rigor_ablation_ladder.csv", index=False)
    if len(alpha_df):
        save_csv(alpha_df, ap["results_dir"] / "cross_hospital_obs_alpha_sweep.csv", index=False)
        save_csv(alpha_df, ap["drive_results_dir"] / "cross_hospital_obs_alpha_sweep.csv", index=False)

    return {"ladder": ladder_df, "obs_alpha_sweep": alpha_df}


def _save_ablation_job(
    df: pd.DataFrame,
    prep: Dict[str, Any],
    out: Dict[str, Any],
    model_name: str,
    split_name: str,
    horizon: int,
    feature_set: str,
    drop_iculos: bool,
    elapsed: float,
    peak_vram_gb: float,
    cfg: Dict[str, Any],
    ckpt_path: Path,
    pred_path: Path,
    jid: str,
) -> Dict[str, Any]:
    meta_cols = ["patient_id", "hospital", "ICULOS", "SepsisLabel", "onset_hour"]
    y_col = label_mod.label_col(horizon)
    va_idx, te_idx = prep["val_idx"], prep["test_idx"]

    val_df = df.iloc[va_idx][meta_cols].copy()
    val_df["role"] = "val"
    val_df["y"] = df.iloc[va_idx][y_col].to_numpy(dtype=np.int8)
    val_df["p"] = np.asarray(out["p_val"], dtype="float32")

    test_df = df.iloc[te_idx][meta_cols].copy()
    test_df["role"] = "test"
    test_df["y"] = df.iloc[te_idx][y_col].to_numpy(dtype=np.int8)
    test_df["p"] = np.asarray(out["p_test"], dtype="float32")

    metrics = evaluate_predictions(val_df, test_df, horizon=horizon, cfg=cfg)
    rec = {
        "job_id": jid,
        "model": model_name,
        "split": split_name,
        "horizon": int(horizon),
        "feature_set": feature_set,
        "drop_iculos": bool(drop_iculos),
        "train_seconds": round(elapsed, 2),
        "peak_vram_gb": peak_vram_gb,
        **metrics,
        **out.get("extra", {}),
    }
    pred_df = pd.concat([val_df, test_df], ignore_index=True)
    save_parquet(pred_df, pred_path, index=False)
    save_json(rec, ckpt_path)
    print(
        f"[done][ablation] {jid} | AUROC={rec['auroc']:.4f} | AUPRC={rec['auprc']:.4f} "
        f"| F1={rec['f1']:.4f} ({elapsed:.1f}s, vram={peak_vram_gb:.2f}GB)"
    )
    return rec
