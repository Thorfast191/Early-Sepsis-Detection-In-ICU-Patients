import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from data_preprocessing import config
from dl_models import d01_sequences, d02_models

SEARCH_SPACE = {"hidden": [32, 64, 128], "layers": [1, 2, 3], "dropout": [0.0, 0.1, 0.3],
                "lr": [3e-4, 1e-3, 3e-3]}
# quick mode keeps the local run short
MAX_EPOCHS = 8 if config.QUICK_MODE else config.DL_MAX_EPOCHS
TUNE_TRIALS = 3 if config.QUICK_MODE else config.DL_TUNE_TRIALS


def sample_configs(n, seed=config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    return [{k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()} for _ in range(n)]


@torch.no_grad()
def predict(model, arrays, rows, seq_len, batch=4096):
    model.eval()
    out = []
    for start in range(0, len(rows), batch):
        x, mask = d01_sequences.gather(arrays, rows[start:start + batch], seq_len)
        out.append(torch.sigmoid(model(x, mask)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(kind, cfg, arrays, seq_len, ckpt_path, max_epochs=None):
    """Train with BCE (pos_weight = neg/pos), AdamW and early stopping on validation AUPRC.

    A checkpoint is written after every epoch; if one exists the run resumes from it.
    Returns the best model (by validation AUPRC) and its training history.
    """
    max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
    torch.manual_seed(config.RANDOM_STATE)
    dev = arrays["X"].device
    model = d02_models.build(kind, arrays["X"].shape[1], cfg, seq_len).to(dev)
    train_rows, val_rows = arrays["rows"]["train"], arrays["rows"]["val"]
    y = torch.tensor(arrays["y"], device=dev)
    pos = float(arrays["y"][train_rows].sum())
    pos_weight = torch.tensor((len(train_rows) - pos) / max(pos, 1.0), device=dev)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    state = {"epoch": 0, "best_auprc": -1.0, "bad_epochs": 0, "history": [], "best_state": None}
    if os.path.exists(ckpt_path):
        saved = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
    loader = DataLoader(d01_sequences.RowDataset(train_rows), batch_size=config.DL_BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(config.RANDOM_STATE + state["epoch"]))
    while state["epoch"] < max_epochs and state["bad_epochs"] < config.DL_PATIENCE:
        model.train()
        start, total = time.time(), 0.0
        for rows in loader:
            x, mask = d01_sequences.gather(arrays, rows, seq_len)
            loss = loss_fn(model(x, mask), y[rows.to(dev)])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(rows)
        val_auprc = average_precision_score(arrays["y"][val_rows], predict(model, arrays, val_rows, seq_len))
        state["epoch"] += 1
        state["history"].append({"epoch": state["epoch"], "train_loss": total / len(train_rows),
                                 "val_auprc": val_auprc, "seconds": time.time() - start})
        if val_auprc > state["best_auprc"]:
            state["best_auprc"] = val_auprc
            state["bad_epochs"] = 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad_epochs"] += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state}, ckpt_path)
    model.load_state_dict(state["best_state"])
    return model, state


def tune(kind, arrays, seq_len, ckpt_dir):
    """Random search over hidden size, layers, dropout and learning rate, on validation AUPRC."""
    trials = []
    best = None
    for i, cfg in enumerate(sample_configs(TUNE_TRIALS)):
        path = os.path.join(ckpt_dir, f"trial{i}.pt")
        model, state = train(kind, cfg, arrays, seq_len, path)
        trials.append({"trial": i, **cfg, "val_auprc": state["best_auprc"], "epochs": state["epoch"],
                       "seconds": sum(h["seconds"] for h in state["history"])})
        if best is None or state["best_auprc"] > best[2]["best_auprc"]:
            best = (cfg, model, state)
        with open(os.path.join(ckpt_dir, "trials.json"), "w") as f:
            json.dump(trials, f, indent=2, default=float)
    return best, trials
