"""NLP sequence encoder (emilyalsentzer/Bio_ClinicalBERT) for causal sepsis prediction.

Uses strictly causal clinical text notes (text_serializer.py), patient-level holdout
splits, class-weighted BCEWithLogitsLoss (pos_weight, zero SMOTE), CUDA AMP
(BF16/FP16), and atomic per-epoch checkpoint/resume.
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.utils import atomic_write, load_json, save_json, set_seed  # Must precede torch on macOS

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from src.data import labels as label_mod
from src.data import splits as split_mod
from src.models.dl_models import select_device
from src.rubric.common import (
    clear_cuda_cache,
    format_prediction_frame,
    rubric_checkpoint_done,
    rubric_checkpoint_paths,
    rubric_job_id,
    save_rubric_predictions,
    select_patient_stratified_subset,
)
from src.rubric.metrics_and_plots import compute_model_metrics
from src.rubric.text_serializer import serialize_dataframe

if sys.platform == "darwin":
    torch.set_num_threads(1)

DEFAULT_NLP_MODEL_ID = "emilyalsentzer/Bio_ClinicalBERT"


def _extract_logits(output: Any) -> torch.Tensor:
    logits = output.logits if hasattr(output, "logits") else output
    if logits.ndim == 2 and logits.shape[-1] == 1:
        return logits.squeeze(-1)
    if logits.ndim == 2 and logits.shape[-1] == 2:
        return logits[:, 1] - logits[:, 0]
    return logits.reshape(-1)


@torch.no_grad()
def predict_text_probs(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
    max_length: int = 192,
    batch_size: int = 256,
    use_amp: bool = True,
) -> np.ndarray:
    """Run batched inference over text notes and return sigmoid probabilities."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    preds: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = _extract_logits(model(**enc))
        probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
        preds.append(probs)
    return np.concatenate(preds).astype("float32") if preds else np.empty(0, dtype="float32")


def train_eval_text_classifier(
    model: nn.Module,
    tokenizer: Any,
    train_texts: Sequence[str],
    y_train: np.ndarray,
    val_texts: Sequence[str],
    y_val: np.ndarray,
    test_texts: Sequence[str],
    ckpt_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
    max_length: int = 192,
    batch_size: int = 64,
    eval_batch_size: int = 256,
    epochs: int = 3,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    patience: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a sequence classifier with pos_weight BCE, AMP, and per-epoch resume."""
    dev = device if device is not None else select_device()
    model = model.to(dev)

    y_tr_np = np.asarray(y_train, dtype=np.float32)
    y_val_np = np.asarray(y_val, dtype=np.int64)
    n_pos = max(1, int((y_tr_np == 1).sum()))
    n_neg = int((y_tr_np == 0).sum())
    pos_weight_val = float(n_neg / n_pos)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=dev)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))

    amp_enabled = dev.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    start_epoch = 0
    best_auprc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0

    try:
        if ckpt_path is not None and ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=dev, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if "scheduler" in state:
                scheduler.load_state_dict(state["scheduler"])
            start_epoch = int(state["epoch"]) + 1
            best_auprc = float(state["best_auprc"])
            best_state = state["best_state"]
            no_improve = int(state["no_improve"])

        n_train = len(train_texts)
        gen = torch.Generator().manual_seed(int(seed))
        epochs_ran = start_epoch

        for epoch in range(start_epoch, int(epochs)):
            model.train()
            perm = torch.randperm(n_train, generator=gen).tolist()
            total_loss = 0.0
            n_batches = 0

            for start in range(0, n_train, int(batch_size)):
                batch_idx = perm[start : start + int(batch_size)]
                batch_texts = [train_texts[i] for i in batch_idx]
                yb = torch.tensor(y_tr_np[batch_idx], dtype=torch.float32, device=dev)

                enc = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=int(max_length),
                    return_tensors="pt",
                )
                enc = {k: v.to(dev) for k, v in enc.items()}

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    logits = _extract_logits(model(**enc))
                    loss = criterion(logits.float(), yb)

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

                total_loss += float(loss.detach().cpu())
                n_batches += 1

            scheduler.step()
            p_val = predict_text_probs(
                model,
                tokenizer,
                val_texts,
                device=dev,
                max_length=max_length,
                batch_size=eval_batch_size,
            )
            val_auprc = (
                float(average_precision_score(y_val_np, p_val))
                if y_val_np.sum() > 0
                else 0.0
            )
            epochs_ran = epoch + 1
            mean_loss = total_loss / max(1, n_batches)

            if val_auprc > best_auprc:
                best_auprc = val_auprc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if ckpt_path is not None:
                payload = {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_auprc": best_auprc,
                    "best_state": best_state,
                    "no_improve": no_improve,
                    "pos_weight": pos_weight_val,
                }
                atomic_write(ckpt_path, lambda tmp, obj=payload: torch.save(obj, tmp))

            print(
                f"  [Bio_ClinicalBERT epoch {epochs_ran}/{epochs}] "
                f"loss={mean_loss:.4f} val_AUPRC={val_auprc:.4f} best={best_auprc:.4f}"
            )
            if no_improve >= int(patience):
                break

        if best_state is not None:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

        p_val = predict_text_probs(
            model,
            tokenizer,
            val_texts,
            device=dev,
            max_length=max_length,
            batch_size=eval_batch_size,
        )
        p_test = predict_text_probs(
            model,
            tokenizer,
            test_texts,
            device=dev,
            max_length=max_length,
            batch_size=eval_batch_size,
        )

        if ckpt_path is not None and ckpt_path.exists():
            ckpt_path.unlink()
    finally:
        del model, optimizer, scheduler
        clear_cuda_cache()

    return {
        "p_val": p_val,
        "p_test": p_test,
        "extra": {
            "device": str(dev),
            "amp_dtype": str(amp_dtype) if amp_enabled else "fp32",
            "epochs_ran": int(epochs_ran),
            "best_val_auprc": round(float(best_auprc), 5),
            "pos_weight": round(pos_weight_val, 3),
        },
    }


def run_bio_clinicalbert(
    cfg: Dict[str, Any],
    horizon: int = 6,
    model_id: str = DEFAULT_NLP_MODEL_ID,
    max_train_rows: Optional[int] = 40_000,
    max_val_patients: Optional[int] = None,
    max_test_patients: Optional[int] = None,
    max_length: int = 192,
    batch_size: int = 64,
    eval_batch_size: int = 256,
    epochs: int = 3,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    patience: int = 2,
    force: bool = False,
) -> Dict[str, Any]:
    """Fine-tune emilyalsentzer/Bio_ClinicalBERT on causal clinical notes and save isolated results."""
    h = int(horizon)
    model_name = "bio_clinicalbert"
    jid = rubric_job_id(model_name, h)
    ckpt_path, _ = rubric_checkpoint_paths(cfg, jid)
    if not force and rubric_checkpoint_done(cfg, jid):
        rec = load_json(ckpt_path)
        print(f"[skip] {jid} | AUROC={rec['auroc']:.4f} AUPRC={rec['auprc']:.4f}")
        return rec

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed = int(cfg["project"]["seed"])
    set_seed(seed + h)
    proc_dir = Path(cfg["resolved_paths"]["processed_dir"])
    df = pd.read_parquet(proc_dir / "features_full.parquet")
    splits = split_mod.load_splits(proc_dir / "splits.json")
    sd = split_mod.get_split_dict(splits, "holdout")

    tr_all = set(sd["train"])
    va_all = set(sd["val"])
    te_all = set(sd["test"])
    assert not (tr_all & va_all) and not (tr_all & te_all) and not (va_all & te_all)

    # Verify strictly pre-onset rows only
    septic_rows = df[df["onset_hour"].notna()]
    if len(septic_rows) and not (septic_rows["ICULOS"] < septic_rows["onset_hour"]).all():
        raise AssertionError("Post-onset rows detected in features_full.parquet")

    train_pids = (
        select_patient_stratified_subset(df, sd["train"], max_rows=max_train_rows, seed=seed)
        if max_train_rows is not None
        else list(sd["train"])
    )
    val_pids = (
        select_patient_stratified_subset(df, sd["val"], max_patients=max_val_patients, seed=seed)
        if max_val_patients is not None
        else list(sd["val"])
    )
    test_pids = (
        select_patient_stratified_subset(df, sd["test"], max_patients=max_test_patients, seed=seed)
        if max_test_patients is not None
        else list(sd["test"])
    )

    tr_df = df[df["patient_id"].isin(set(train_pids))].copy()
    va_df = df[df["patient_id"].isin(set(val_pids))].copy()
    te_df = df[df["patient_id"].isin(set(test_pids))].copy()

    y_col = label_mod.label_col(h)
    y_train = tr_df[y_col].to_numpy(dtype=np.int64)
    y_val = va_df[y_col].to_numpy(dtype=np.int64)
    y_test = te_df[y_col].to_numpy(dtype=np.int64)

    t0 = time.time()
    train_texts = serialize_dataframe(tr_df)
    val_texts = serialize_dataframe(va_df)
    test_texts = serialize_dataframe(te_df)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=1)

    epoch_ckpt = ckpt_path.parent / f"{jid}__epochs.pt"
    out = train_eval_text_classifier(
        model=model,
        tokenizer=tokenizer,
        train_texts=train_texts,
        y_train=y_train,
        val_texts=val_texts,
        y_val=y_val,
        test_texts=test_texts,
        ckpt_path=epoch_ckpt,
        max_length=max_length,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        patience=patience,
        seed=seed + h,
    )
    elapsed = time.time() - t0

    val_pred = format_prediction_frame(va_df, "val", y_val, out["p_val"])
    test_pred = format_prediction_frame(te_df, "test", y_test, out["p_test"])
    save_rubric_predictions(val_pred, test_pred, cfg, jid)

    pred_df = pd.concat([val_pred, test_pred], ignore_index=True)
    full_test_rows = int(df["patient_id"].isin(te_all).sum())
    metrics = compute_model_metrics(
        pred_df,
        horizon=h,
        model_name=model_name,
        family="nlp_encoder",
        full_test_rows=full_test_rows,
    )

    rec = {
        "job_id": jid,
        "model": model_name,
        "hf_model_id": model_id,
        "family": "nlp_encoder",
        "horizon": h,
        "max_train_rows_cap": max_train_rows,
        "train_patients_used": int(tr_df["patient_id"].nunique()),
        "total_train_patients": len(tr_all),
        "train_rows_used": int(len(tr_df)),
        "val_patients_used": int(va_df["patient_id"].nunique()),
        "max_length": int(max_length),
        "train_seconds": round(elapsed, 2),
        **out["extra"],
        **metrics,
    }
    save_json(rec, ckpt_path)
    print(
        f"[done] {jid} | AUROC={rec['auroc']:.4f} | AUPRC={rec['auprc']:.4f} "
        f"| F1={rec['f1']:.4f} ({elapsed:.1f}s)"
    )
    return rec
