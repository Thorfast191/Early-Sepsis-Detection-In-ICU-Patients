"""Causal deep learning sequence models (5-6): GRU and Temporal Convolutional Network (TCN).

Each prediction at hour t uses only the current patient's rows in [t - seq_len + 1, t]
(left-padded with zeros + explicit validity mask channel). Class imbalance is handled
via BCEWithLogitsLoss(pos_weight=n_neg / n_pos). Epoch checkpoints allow mid-run resume.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Tuple

from src.utils import atomic_write  # Must precede torch on macOS (xgboost OpenMP order)

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

DL_MODEL_NAMES = ["gru", "tcn"]

if sys.platform == "darwin":
    # Avoid macOS OpenMP deadlock when torch and xgboost share a process
    torch.set_num_threads(1)


def select_device() -> torch.device:
    """Use CUDA in Colab, MPS on Apple Silicon, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_patient_starts(patient_ids: np.ndarray) -> np.ndarray:
    """For each row i, return the index of the first row of that same patient."""
    pids = np.asarray(patient_ids)
    is_new = np.r_[True, pids[1:] != pids[:-1]]
    starts = np.nonzero(is_new)[0]
    codes = np.cumsum(is_new) - 1
    return starts[codes]


def gather_causal_windows(
    X_tensor: torch.Tensor,
    starts_tensor: torch.Tensor,
    rows: torch.Tensor,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather causal windows (B, L, F) and validity masks (B, L) for a batch of row indices."""
    device = X_tensor.device
    rows = rows.to(device=device, dtype=torch.long)
    offsets = torch.arange(seq_len - 1, -1, -1, device=device, dtype=torch.long)
    idx = rows[:, None] - offsets[None, :]
    mask = idx >= starts_tensor[rows][:, None]
    x = X_tensor[idx.clamp(min=0)] * mask.unsqueeze(-1).to(X_tensor.dtype)
    return x, mask


class CausalGRU(nn.Module):
    """Causal multi-layer GRU operating on left-padded hourly windows."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_features + 1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, mask.unsqueeze(-1).to(x.dtype)], dim=-1)
        out, _ = self.gru(z)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


class _CausalTCNBlock(nn.Module):
    """One causal dilated residual conv block (strictly left-padded, no future lookahead)."""

    def __init__(
        self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=self.pad)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation, padding=self.pad)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        h = self.drop(self.act(self.conv1(x)[..., :length]))
        h = self.drop(self.act(self.conv2(h)[..., :length]))
        return self.act(h + self.skip(x))


class CausalTCN(nn.Module):
    """Causal Temporal Convolutional Network with exponentially dilated residual blocks."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        num_layers: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        blocks = []
        in_ch = n_features + 1
        for i in range(num_layers):
            blocks.append(_CausalTCNBlock(in_ch, hidden_size, kernel_size, 2**i, dropout))
            in_ch = hidden_size
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, mask.unsqueeze(-1).to(x.dtype)], dim=-1).transpose(1, 2)
        h = self.net(z)
        return self.head(h[:, :, -1]).squeeze(-1)


def build_dl_model(model_name: str, n_features: int, cfg: Dict[str, Any]) -> nn.Module:
    hp = cfg["models"][model_name]
    if model_name == "gru":
        return CausalGRU(
            n_features=n_features,
            hidden_size=int(hp["hidden_size"]),
            num_layers=int(hp["num_layers"]),
            dropout=float(hp["dropout"]),
        )
    if model_name == "tcn":
        return CausalTCN(
            n_features=n_features,
            hidden_size=int(hp["hidden_size"]),
            num_layers=int(hp["num_layers"]),
            kernel_size=int(hp["kernel_size"]),
            dropout=float(hp["dropout"]),
        )
    raise ValueError(f"Unknown DL model: {model_name}")


@torch.no_grad()
def _predict_rows(
    model: nn.Module,
    X_tensor: torch.Tensor,
    starts_tensor: torch.Tensor,
    row_indices: np.ndarray,
    seq_len: int,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    rows_t = torch.as_tensor(row_indices, dtype=torch.long, device=X_tensor.device)
    preds = []
    for start in range(0, len(rows_t), batch_size):
        batch_rows = rows_t[start : start + batch_size]
        xb, mb = gather_causal_windows(X_tensor, starts_tensor, batch_rows, seq_len)
        probs = torch.sigmoid(model(xb, mb)).detach().cpu().numpy()
        preds.append(probs)
    return np.concatenate(preds).astype("float32")


def fit_predict_dl(
    model_name: str,
    X_all: np.ndarray,
    y_all: np.ndarray,
    patient_ids_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: Dict[str, Any],
    job_tag: str = "dl_job",
    device: torch.device | None = None,
) -> Dict[str, Any]:
    """Train GRU or TCN with class-weighted BCE loss, early stopping, and epoch checkpointing."""
    hp = cfg["models"][model_name]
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

    model = build_dl_model(model_name, X_all.shape[1], cfg).to(dev)
    y_tr = y_all[train_idx]
    pos_weight_val = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=dev))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(hp["lr"]), weight_decay=float(hp["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))

    ckpt_path = Path(cfg["resolved_paths"]["checkpoints_dir"]) / f"{job_tag}__epochs.pt"
    start_epoch = 0
    best_auprc = -1.0
    best_state: Dict[str, torch.Tensor] | None = None
    no_improve = 0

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

        g = torch.Generator(device=dev).manual_seed(int(cfg["project"]["seed"]))
        y_val_np = y_all[val_idx]

        epochs_ran = start_epoch
        n_train = len(train_idx_t)
        for epoch in range(start_epoch, max_epochs):
            model.train()
            perm = torch.randperm(n_train, device=dev, generator=g)
            shuffled_rows = train_idx_t[perm]
            for start in range(0, n_train, batch_size):
                batch_rows = shuffled_rows[start : start + batch_size]
                xb, mb = gather_causal_windows(X_t, starts_t, batch_rows, seq_len)
                yb = y_t[batch_rows]
                optimizer.zero_grad()
                loss = criterion(model(xb, mb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            p_val = _predict_rows(model, X_t, starts_t, val_idx, seq_len, batch_size)
            val_auprc = (
                float(average_precision_score(y_val_np, p_val))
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

        p_val = _predict_rows(model, X_t, starts_t, val_idx, seq_len, batch_size)
        p_test = _predict_rows(model, X_t, starts_t, test_idx, seq_len, batch_size)

        # Clean up epoch resume file once the full job succeeds
        if ckpt_path.exists():
            ckpt_path.unlink()
    finally:
        del X_t, y_t, starts_t, train_idx_t, model
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "p_val": p_val,
        "p_test": p_test,
        "model": None,
        "extra": {
            "device": str(dev),
            "epochs_ran": int(epochs_ran),
            "best_val_auprc": round(best_auprc, 5),
            "seq_len": seq_len,
            "pos_weight": round(pos_weight_val, 2),
        },
    }
