import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from data_preprocessing import config, storage, utils
from dl_models import d01_sequences, d02_models

SEARCH_SPACE = {"hidden": [32, 64, 128], "layers": [1, 2, 3], "dropout": [0.0, 0.1, 0.3],
                "lr": [3e-4, 1e-3, 3e-3]}
# quick mode keeps the local run short
MAX_EPOCHS = 8 if config.QUICK_MODE else config.DL_MAX_EPOCHS
TUNE_TRIALS = 3 if config.QUICK_MODE else config.DL_TUNE_TRIALS
# losses: weighted_bce (pos_weight = neg/pos, the Track B default), bce, focal, oac (soft targets + weights)
LOSSES = ["weighted_bce", "bce", "focal", "oac"]
FALLBACK_LOG = os.path.join(config.TRACK_B_DIR, "device_fallbacks.json")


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


def rng_states():
    states = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        states["mps"] = torch.mps.get_rng_state()
    return states


def set_rng_states(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"].cpu())
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in states["cuda"]])
    if "mps" in states and torch.backends.mps.is_available():
        torch.mps.set_rng_state(states["mps"].cpu())


def batch_loss(loss, logits, target, weight, pos_weight):
    """Mean loss of a batch; target may be soft (OAC), weight is a per-row weight (or None)."""
    if loss == "weighted_bce":
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    if loss == "focal":
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        return ((1 - p_t) ** config.FOCAL_GAMMA * ce).mean()
    # plain BCE, or OAC: BCE with soft targets and per-row weights
    return F.binary_cross_entropy_with_logits(logits, target, weight=weight)


def train(kind, cfg, arrays, seq_len, ckpt_path, max_epochs=None, loss="weighted_bce", targets=None,
          weights=None, label=None):
    """Train with AdamW, ReduceLROnPlateau and early stopping on validation AUPRC (hard labels).

    After every epoch a checkpoint holds the model, optimizer, scheduler, epoch, best
    validation AUPRC, early-stopping counter and the RNG states; if one exists, training
    continues from the last finished epoch. Returns the best model and its state.
    """
    max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
    label = label or os.path.basename(ckpt_path)
    torch.manual_seed(config.RANDOM_STATE)
    dev = arrays["X"].device
    model = d02_models.build(kind, arrays["X"].shape[1], cfg, seq_len).to(dev)
    train_rows, val_rows = arrays["rows"]["train"], arrays["rows"]["val"]
    y_hard = arrays["y"]
    target = torch.tensor(y_hard if targets is None else targets, dtype=torch.float32, device=dev)
    weight = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=dev)
    pos = float(y_hard[train_rows].sum())
    pos_weight = torch.tensor((len(train_rows) - pos) / max(pos, 1.0), device=dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    state = {"epoch": 0, "best_auprc": -1.0, "bad_epochs": 0, "history": [], "best_state": None}
    if config.RESUME and os.path.exists(ckpt_path):
        saved = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        set_rng_states(saved["rng"])
        state = saved["state"]
        finished = state["epoch"] >= max_epochs or state["bad_epochs"] >= config.DL_PATIENCE
        print(f"{label}: {'finished checkpoint' if finished else 'resuming after epoch'} {state['epoch']} "
              f"(best val AUPRC {state['best_auprc']:.4f}, {state['bad_epochs']} epochs without improvement)",
              flush=True)
    while state["epoch"] < max_epochs and state["bad_epochs"] < config.DL_PATIENCE:
        loader = DataLoader(d01_sequences.RowDataset(train_rows), batch_size=config.DL_BATCH, shuffle=True,
                            generator=torch.Generator().manual_seed(config.RANDOM_STATE + state["epoch"]))
        model.train()
        start, total = time.time(), 0.0
        for rows in loader:
            x, mask = d01_sequences.gather(arrays, rows, seq_len)
            rows_dev = rows.to(dev)
            out = batch_loss(loss, model(x, mask), target[rows_dev],
                             None if weight is None else weight[rows_dev], pos_weight)
            optimizer.zero_grad()
            out.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += out.item() * len(rows)
        val_auprc = average_precision_score(y_hard[val_rows], predict(model, arrays, val_rows, seq_len))
        scheduler.step(val_auprc)
        state["epoch"] += 1
        state["history"].append({"epoch": state["epoch"], "train_loss": total / len(train_rows),
                                 "val_auprc": val_auprc, "lr": optimizer.param_groups[0]["lr"],
                                 "seconds": time.time() - start})
        if val_auprc > state["best_auprc"]:
            state["best_auprc"] = val_auprc
            state["bad_epochs"] = 0
            state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            state["bad_epochs"] += 1
        storage.save_torch({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "state": state, "rng": rng_states(),
                            "setup": {"kind": kind, "cfg": cfg, "seq_len": seq_len, "loss": loss,
                                      "device": str(dev)}}, ckpt_path)
        print(f"{label}: epoch {state['epoch']}/{max_epochs} loss {state['history'][-1]['train_loss']:.4f} "
              f"val AUPRC {val_auprc:.4f} ({time.time() - start:.0f}s, checkpoint saved)", flush=True)
    model.load_state_dict(state["best_state"])
    return model, state


def tune(kind, arrays, seq_len, ckpt_dir):
    """Random search over hidden size, layers, dropout and learning rate, on validation AUPRC."""
    trials = []
    best = None
    for i, cfg in enumerate(sample_configs(TUNE_TRIALS)):
        path = os.path.join(ckpt_dir, f"trial{i}.pt")
        model, state = train(kind, cfg, arrays, seq_len, path, label=f"{os.path.basename(ckpt_dir)} trial {i}")
        trials.append({"trial": i, **cfg, "val_auprc": state["best_auprc"], "epochs": state["epoch"],
                       "seconds": sum(h["seconds"] for h in state["history"])})
        if best is None or state["best_auprc"] > best[2]["best_auprc"]:
            best = (cfg, model, state)
        utils.save_json(trials, os.path.join(ckpt_dir, "trials.json"), indent=2, default=float)
    return best, trials


def with_fallback(name, arrays, fit):
    """Run fit(arrays); if an op fails on Apple's MPS, run this model again on the CPU and log it.

    Returns (result, arrays actually used). The checkpoint written so far is reused on the CPU.
    """
    try:
        return fit(arrays), arrays
    except (RuntimeError, NotImplementedError) as error:
        if arrays["X"].device.type != "mps":
            raise
        print(f"{name}: failed on MPS ({type(error).__name__}: {str(error)[:200]}); falling back to the CPU "
              f"for this model only", flush=True)
        log = storage.load_json(FALLBACK_LOG, [])
        log.append({"model": name, "error": f"{type(error).__name__}: {str(error)[:500]}", "time": storage.now()})
        utils.save_json(log, FALLBACK_LOG, indent=2)
        cpu = d01_sequences.to_device(arrays, torch.device("cpu"))
        return fit(cpu), cpu
