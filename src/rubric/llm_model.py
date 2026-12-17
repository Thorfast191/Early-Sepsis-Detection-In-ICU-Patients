"""LLM decoder (Qwen/Qwen3-4B-Instruct-2507) for causal ICU sepsis risk scoring.

Loads Qwen3-4B-Instruct-2507 in 4-bit NF4 via bitsandbytes + accelerate (with optional
toggleable QLoRA fine-tuning via peft), scores sepsis risk via single-pass next-token
'Yes'/'No' logit-difference probabilities, and evaluates on a stratified patient-level
holdout test subset for fast Colab L4 execution with chunk-level checkpoint/resume.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.utils import load_json, save_json, save_parquet, set_seed  # Must precede torch on macOS

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import labels as label_mod
from src.data import splits as split_mod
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

DEFAULT_LLM_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def resolve_yes_no_token_ids(tokenizer: Any) -> Tuple[List[int], List[int]]:
    """Resolve disjoint single-token IDs representing 'Yes' and 'No' for logit scoring."""
    yes_ids: List[int] = []
    no_ids: List[int] = []

    for tok in ("Yes", "yes", " Yes", "YES"):
        ids = tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in yes_ids:
            yes_ids.append(int(ids[0]))
    for tok in ("No", "no", " No", "NO"):
        ids = tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in no_ids:
            no_ids.append(int(ids[0]))

    if not yes_ids:
        yes_ids = [int(tokenizer.encode("Yes", add_special_tokens=False)[0])]
    if not no_ids:
        no_ids = [int(tokenizer.encode("No", add_special_tokens=False)[0])]

    overlap = set(yes_ids) & set(no_ids)
    if overlap:
        yes_ids = [i for i in yes_ids if i not in overlap]
        no_ids = [i for i in no_ids if i not in overlap]
    if not yes_ids or not no_ids:
        raise ValueError("Could not resolve disjoint Yes/No token IDs from tokenizer")
    return yes_ids, no_ids


def yes_no_logit_diff_probs(
    next_token_logits: torch.Tensor,
    yes_token_ids: Sequence[int],
    no_token_ids: Sequence[int],
) -> torch.Tensor:
    """Compute sigmoid(logsumexp(yes_logits) - logsumexp(no_logits)) in float32."""
    logits_f = next_token_logits.float()
    yes_idx = torch.as_tensor(list(yes_token_ids), dtype=torch.long, device=logits_f.device)
    no_idx = torch.as_tensor(list(no_token_ids), dtype=torch.long, device=logits_f.device)
    yes_lse = torch.logsumexp(logits_f.index_select(-1, yes_idx), dim=-1)
    no_lse = torch.logsumexp(logits_f.index_select(-1, no_idx), dim=-1)
    return torch.sigmoid(yes_lse - no_lse)


def build_few_shot_examples(
    train_df: pd.DataFrame,
    horizon: int,
    n_few_shot: int = 2,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """Select balanced Yes/No clinical examples strictly from train_df."""
    if n_few_shot <= 0 or len(train_df) == 0:
        return []
    y_col = label_mod.label_col(int(horizon))
    rng = np.random.default_rng(int(seed))
    pos_df = train_df[train_df[y_col] == 1]
    neg_df = train_df[train_df[y_col] == 0]
    n_pos = min(len(pos_df), max(1, int(n_few_shot) // 2))
    n_neg = min(len(neg_df), int(n_few_shot) - n_pos)

    examples: List[Tuple[str, str]] = []
    if n_pos > 0:
        pos_pick = rng.choice(len(pos_df), n_pos, replace=False)
        for txt in serialize_dataframe(pos_df.iloc[pos_pick]):
            examples.append((txt, "Yes"))
    if n_neg > 0:
        neg_pick = rng.choice(len(neg_df), n_neg, replace=False)
        for txt in serialize_dataframe(neg_df.iloc[neg_pick]):
            examples.append((txt, "No"))
    return examples


def format_sepsis_prompt(
    note: str,
    horizon: int,
    tokenizer: Any = None,
    few_shot_examples: Optional[Sequence[Tuple[str, str]]] = None,
) -> str:
    """Format a causal clinical note into a Yes/No sepsis risk prompt."""
    system_msg = (
        f"You are an ICU clinical decision support assistant. Given a causal hourly summary "
        f"of vital signs, clinical scores, and recent lab measurements, predict whether the patient "
        f"will develop sepsis within the next {int(horizon)} hours. "
        f"Reply with a single word only: Yes or No."
    )
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_msg}]
    if few_shot_examples:
        for ex_note, ex_ans in few_shot_examples:
            messages.append({"role": "user", "content": f"Clinical summary:\n{ex_note}\nSepsis within {int(horizon)}h?"})
            messages.append({"role": "assistant", "content": ex_ans})
    messages.append({"role": "user", "content": f"Clinical summary:\n{note}\nSepsis within {int(horizon)}h?"})

    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    parts = [f"System: {system_msg}"]
    for msg in messages[1:]:
        parts.append(f"{msg['role'].capitalize()}: {msg['content']}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


@torch.inference_mode()
def score_notes_with_llm(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    yes_token_ids: Sequence[int],
    no_token_ids: Sequence[int],
    batch_size: int = 16,
    max_length: int = 768,
    progress_path: Optional[Path] = None,
    save_every_batches: int = 16,
) -> np.ndarray:
    """Score prompts via single-pass next-token Yes/No logit-difference probabilities."""
    model.eval()
    n = len(prompts)
    if n == 0:
        return np.empty(0, dtype="float32")

    probs = np.full(n, np.nan, dtype="float32")
    done_mask = np.zeros(n, dtype=bool)
    if progress_path is not None and progress_path.exists():
        prev = pd.read_parquet(progress_path)
        idx_arr = prev["idx"].to_numpy(dtype=np.int64)
        valid = (idx_arr >= 0) & (idx_arr < n)
        probs[idx_arr[valid]] = prev["p"].to_numpy(dtype="float32")[valid]
        done_mask[idx_arr[valid]] = True

    todo_indices = np.nonzero(~done_mask)[0]
    if len(todo_indices) == 0:
        return probs

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        model_device = next(model.parameters()).device
        batch_counter = 0
        for start in range(0, len(todo_indices), int(batch_size)):
            b_idx = todo_indices[start : start + int(batch_size)]
            b_prompts = [prompts[int(i)] for i in b_idx]
            enc = tokenizer(
                b_prompts,
                padding=True,
                truncation=True,
                max_length=int(max_length),
                return_tensors="pt",
            )
            enc = {k: v.to(model_device) for k, v in enc.items()}
            outputs = model(**enc)
            next_logits = outputs.logits[:, -1, :]
            b_probs = yes_no_logit_diff_probs(next_logits, yes_token_ids, no_token_ids)
            probs[b_idx] = b_probs.detach().cpu().numpy().astype("float32")
            done_mask[b_idx] = True
            batch_counter += 1

            if progress_path is not None and (batch_counter % int(save_every_batches) == 0 or start + int(batch_size) >= len(todo_indices)):
                done_idx = np.nonzero(done_mask)[0]
                prog_df = pd.DataFrame({"idx": done_idx, "p": probs[done_idx]})
                save_parquet(prog_df, progress_path, index=False)
    finally:
        tokenizer.padding_side = orig_padding_side

    return probs


def _apply_qlora_finetune(
    model: nn.Module,
    tokenizer: Any,
    train_prompts: Sequence[str],
    y_train: np.ndarray,
    yes_ids: Sequence[int],
    no_ids: Sequence[int],
    adapter_dir: Path,
    epochs: int = 1,
    batch_size: int = 4,
    max_length: int = 768,
    lr: float = 2e-4,
    seed: int = 42,
) -> nn.Module:
    """Optional QLoRA fine-tuning of 4-bit Qwen3 on Yes/No logit-diff BCE loss."""
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    y_np = np.asarray(y_train, dtype=np.float32)
    pos_weight_val = float((y_np == 0).sum() / max(1, (y_np == 1).sum()))
    model_device = next(model.parameters()).device
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=model_device)
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(lr),
    )

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    gen = torch.Generator().manual_seed(int(seed))
    yes_idx = torch.as_tensor(list(yes_ids), dtype=torch.long, device=model_device)
    no_idx = torch.as_tensor(list(no_ids), dtype=torch.long, device=model_device)

    try:
        for _ in range(int(epochs)):
            perm = torch.randperm(len(train_prompts), generator=gen).tolist()
            for start in range(0, len(perm), int(batch_size)):
                b_idx = perm[start : start + int(batch_size)]
                b_prompts = [train_prompts[i] for i in b_idx]
                yb = torch.tensor(y_np[b_idx], dtype=torch.float32, device=model_device)
                enc = tokenizer(
                    b_prompts,
                    padding=True,
                    truncation=True,
                    max_length=int(max_length),
                    return_tensors="pt",
                )
                enc = {k: v.to(model_device) for k, v in enc.items()}
                optimizer.zero_grad(set_to_none=True)
                logits_f = model(**enc).logits[:, -1, :].float()
                diff = torch.logsumexp(logits_f.index_select(-1, yes_idx), dim=-1) - torch.logsumexp(
                    logits_f.index_select(-1, no_idx), dim=-1
                )
                loss = criterion(diff, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
    finally:
        tokenizer.padding_side = orig_padding_side

    tmp_dir = adapter_dir.with_name(adapter_dir.name + ".tmp")
    model.save_pretrained(str(tmp_dir))
    if adapter_dir.exists():
        import shutil

        shutil.rmtree(adapter_dir)
    os.replace(tmp_dir, adapter_dir)
    return model


def run_qwen3_llm(
    cfg: Dict[str, Any],
    horizon: int = 6,
    model_id: str = DEFAULT_LLM_MODEL_ID,
    use_qlora: bool = False,
    n_few_shot: int = 2,
    max_val_patients: Optional[int] = 80,
    max_test_patients: Optional[int] = 150,
    qlora_max_train_rows: int = 2000,
    qlora_epochs: int = 1,
    batch_size: int = 16,
    max_length: int = 768,
    force: bool = False,
) -> Dict[str, Any]:
    """Load Qwen/Qwen3-4B-Instruct-2507 in 4-bit NF4 and score causal sepsis risk."""
    h = int(horizon)
    model_name = "qwen3_4b_instruct_qlora" if use_qlora else "qwen3_4b_instruct"
    jid = rubric_job_id(model_name, h)
    ckpt_path, _ = rubric_checkpoint_paths(cfg, jid)
    if not force and rubric_checkpoint_done(cfg, jid):
        rec = load_json(ckpt_path)
        print(f"[skip] {jid} | AUROC={rec['auroc']:.4f} AUPRC={rec['auprc']:.4f}")
        return rec

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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

    septic_rows = df[df["onset_hour"].notna()]
    if len(septic_rows) and not (septic_rows["ICULOS"] < septic_rows["onset_hour"]).all():
        raise AssertionError("Post-onset rows detected in features_full.parquet")

    train_df = df[df["patient_id"].isin(tr_all)]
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

    va_df = df[df["patient_id"].isin(set(val_pids))].copy()
    te_df = df[df["patient_id"].isin(set(test_pids))].copy()

    y_col = label_mod.label_col(h)
    y_val = va_df[y_col].to_numpy(dtype=np.int64)
    y_test = te_df[y_col].to_numpy(dtype=np.int64)

    t0 = time.time()
    few_shot = build_few_shot_examples(train_df, horizon=h, n_few_shot=n_few_shot, seed=seed)
    val_notes = serialize_dataframe(va_df)
    test_notes = serialize_dataframe(te_df)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    yes_ids, no_ids = resolve_yes_no_token_ids(tokenizer)

    compute_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_cfg,
        device_map="auto",
    )

    try:
        if use_qlora:
            tr_pids = select_patient_stratified_subset(
                train_df, sd["train"], max_rows=qlora_max_train_rows, seed=seed
            )
            tr_sub = train_df[train_df["patient_id"].isin(set(tr_pids))].copy()
            tr_notes = serialize_dataframe(tr_sub)
            tr_prompts = [
                format_sepsis_prompt(n, h, tokenizer=tokenizer, few_shot_examples=None)
                for n in tr_notes
            ]
            adapter_dir = ckpt_path.parent / f"{jid}__qlora_adapter"
            model = _apply_qlora_finetune(
                model=model,
                tokenizer=tokenizer,
                train_prompts=tr_prompts,
                y_train=tr_sub[y_col].to_numpy(dtype=np.int64),
                yes_ids=yes_ids,
                no_ids=no_ids,
                adapter_dir=adapter_dir,
                epochs=qlora_epochs,
                max_length=max_length,
                seed=seed + h,
            )

        val_prompts = [
            format_sepsis_prompt(n, h, tokenizer=tokenizer, few_shot_examples=few_shot)
            for n in val_notes
        ]
        test_prompts = [
            format_sepsis_prompt(n, h, tokenizer=tokenizer, few_shot_examples=few_shot)
            for n in test_notes
        ]

        val_prog = ckpt_path.parent / f"{jid}__val_progress.parquet"
        test_prog = ckpt_path.parent / f"{jid}__test_progress.parquet"
        if force:
            for p in (val_prog, test_prog):
                if p.exists():
                    p.unlink()

        p_val = score_notes_with_llm(
            model,
            tokenizer,
            val_prompts,
            yes_ids,
            no_ids,
            batch_size=batch_size,
            max_length=max_length,
            progress_path=val_prog,
        )
        p_test = score_notes_with_llm(
            model,
            tokenizer,
            test_prompts,
            yes_ids,
            no_ids,
            batch_size=batch_size,
            max_length=max_length,
            progress_path=test_prog,
        )

        for p in (val_prog, test_prog):
            if p.exists():
                p.unlink()
    finally:
        del model
        clear_cuda_cache()

    elapsed = time.time() - t0
    val_pred = format_prediction_frame(va_df, "val", y_val, p_val)
    test_pred = format_prediction_frame(te_df, "test", y_test, p_test)
    save_rubric_predictions(val_pred, test_pred, cfg, jid)

    pred_df = pd.concat([val_pred, test_pred], ignore_index=True)
    full_test_rows = int(df["patient_id"].isin(te_all).sum())
    metrics = compute_model_metrics(
        pred_df,
        horizon=h,
        model_name=model_name,
        family="llm_decoder",
        full_test_rows=full_test_rows,
    )

    rec = {
        "job_id": jid,
        "model": model_name,
        "hf_model_id": model_id,
        "family": "llm_decoder",
        "horizon": h,
        "use_qlora": bool(use_qlora),
        "n_few_shot": int(len(few_shot)),
        "val_patients_used": int(va_df["patient_id"].nunique()),
        "total_val_patients": len(va_all),
        "test_patients_used": int(te_df["patient_id"].nunique()),
        "total_test_patients": len(te_all),
        "max_length": int(max_length),
        "compute_dtype": str(compute_dtype),
        "train_seconds": round(elapsed, 2),
        **metrics,
    }
    save_json(rec, ckpt_path)
    print(
        f"[done] {jid} | AUROC={rec['auroc']:.4f} | AUPRC={rec['auprc']:.4f} "
        f"| F1={rec['f1']:.4f} ({elapsed:.1f}s)"
    )
    return rec
