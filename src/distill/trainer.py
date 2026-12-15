"""Token-level Generalized Knowledge Distillation (GKD) training engine.

Supports:
  - Loss types: Forward KL ('fkl') and Reverse KL ('rkl') over full ~152k vocabulary
  - Policy schedules: Off-Policy (lambda=0), On-Policy (lambda=1), or mixed lambda in [0, 1]
  - Step 3 interventions: Divergence-Truncated GKD (`kl_truncation_threshold`) and
    Noisy Off-Policy prefix perturbation (`off_policy_noise_prob`)
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from peft import PeftModel
from tqdm import tqdm
from transformers import get_scheduler

from distill.data import load_gsm8k_split, load_teacher_cache
from distill.generation import generate_batched, resolve_eos_token_ids
from distill.losses import (
    apply_divergence_truncation_mask,
    build_shifted_response_mask,
    chunked_lm_head_ce_loss,
    chunked_lm_head_gkd_loss,
    compute_gkd_loss_from_logits,
)
from distill.models import save_lora_adapter
from distill.prompts import V1_PROMPT_HASH, compute_prompt_hash, render_prompt
from distill.utils import append_jsonl, read_json, read_jsonl, resolve_path, write_json


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_epoch_response_cache(
    cache_path: Path,
    train_ids: set[str],
    expected_prompt_hash: str,
    tokenizer: Any,
    eos_ids: set[int],
    primary_eos_id: int,
    smoke: bool = False,
    expected_cache_mode: str | None = None,
    require_seed_match: bool = False,
    expected_seed: int | None = None,
) -> tuple[dict[int, dict[str, tuple[list[int], bool]]], str, dict[str, Any] | None]:
    """Load and strictly validate a Step 4 per-epoch response cache (Arms 3, 4, 5)."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing epoch_response_cache_file: {cache_path}")
    file_sha256 = _sha256_file(cache_path)
    rows = read_jsonl(cache_path)
    if not rows:
        raise ValueError(f"Empty epoch_response_cache_file: {cache_path}")

    by_epoch: dict[int, dict[str, tuple[list[int], bool]]] = {}
    for idx, row in enumerate(rows):
        row_hash = row.get("prompt_hash")
        if str(row_hash) != expected_prompt_hash:
            raise ValueError(
                f"Prompt hash mismatch in epoch_response_cache_file row {idx} (id={row.get('id')}): "
                f"cache has {row_hash}, active config has {expected_prompt_hash}."
            )
        ep = int(row.get("epoch_idx", 0))
        rid = str(row["id"])
        ep_map = by_epoch.setdefault(ep, {})
        if rid in ep_map:
            raise ValueError(f"Duplicate (epoch_idx={ep}, id={rid!r}) in {cache_path}")
        saved_toks = row.get("token_ids")
        if isinstance(saved_toks, list) and saved_toks:
            r_ids = [int(t) for t in saved_toks]
        else:
            r_ids = tokenizer.encode(str(row["response"]), add_special_tokens=False)
            if not row.get("truncated", False) and (not r_ids or r_ids[-1] not in eos_ids):
                r_ids.append(primary_eos_id)
        ep_map[rid] = (r_ids, bool(row.get("truncated", False)))

    expected_epochs = list(range(len(by_epoch)))
    if sorted(by_epoch.keys()) != expected_epochs:
        raise ValueError(
            f"Non-contiguous epoch_idx keys in {cache_path}: got {sorted(by_epoch.keys())}, "
            f"expected {expected_epochs}."
        )
    for ep, ep_map in by_epoch.items():
        if set(ep_map.keys()) != train_ids:
            missing = len(train_ids - set(ep_map.keys()))
            extra = len(set(ep_map.keys()) - train_ids)
            raise ValueError(
                f"ID set mismatch in {cache_path} epoch_idx={ep}: "
                f"{missing} missing IDs, {extra} extra IDs vs train_rows (N={len(train_ids)})."
            )

    # Audit #4: sidecar named after cache file (<cache_stem>.meta.json) so multiple caches in data/ never collide
    sidecar_meta: dict[str, Any] | None = None
    named_meta = cache_path.with_suffix(".meta.json")
    legacy_meta = cache_path.parent / "cache_meta.json"
    meta_path = named_meta if named_meta.exists() else (legacy_meta if legacy_meta.exists() else None)
    if meta_path is not None:
        sidecar_meta = read_json(meta_path)
        meta_sha = sidecar_meta.get("cache_sha256")
        if meta_sha is not None and str(meta_sha) != file_sha256:
            raise ValueError(
                f"Sidecar metadata SHA-256 mismatch for {cache_path}: "
                f"meta ({meta_path.name}) has {meta_sha}, file has {file_sha256}."
            )
        meta_phash = sidecar_meta.get("prompt_hash")
        if meta_phash is not None and str(meta_phash) != expected_prompt_hash:
            raise ValueError(
                f"Sidecar metadata prompt_hash mismatch for {cache_path}: "
                f"meta has {meta_phash}, active config has {expected_prompt_hash}."
            )
    elif not smoke:
        raise FileNotFoundError(
            f"Missing required sidecar metadata file {named_meta} for non-smoke epoch_response_cache_file."
        )

    # Audit #5: verify cache mode & optional seed match
    if expected_cache_mode is not None:
        actual_mode = sidecar_meta.get("mode") if sidecar_meta else None
        if actual_mode != expected_cache_mode:
            raise ValueError(
                f"Cache mode mismatch for {cache_path}: expected {expected_cache_mode!r}, got {actual_mode!r}."
            )
    if require_seed_match and expected_seed is not None:
        actual_seed = sidecar_meta.get("seed") if sidecar_meta else None
        if actual_seed is None or int(actual_seed) != int(expected_seed):
            raise ValueError(
                f"Per-seed cache mismatch for {cache_path}: expected seed={expected_seed}, got {actual_seed}."
            )

    return by_epoch, file_sha256, sidecar_meta


def unwrap_backbone_and_head(model: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Extract transformer backbone (before lm_head) and output lm_head if standard HF CausalLM."""
    causal_lm = model.get_base_model() if isinstance(model, PeftModel) else model
    prefix = getattr(causal_lm, "base_model_prefix", None)
    backbone = getattr(causal_lm, prefix, None) if prefix else None
    get_head = getattr(causal_lm, "get_output_embeddings", None)
    lm_head = get_head() if callable(get_head) else getattr(causal_lm, "lm_head", None)
    if backbone is not None and lm_head is not None and backbone is not causal_lm:
        return backbone, lm_head
    return None, None


def collate_prompt_and_response_ids(
    prompt_id_lists: list[list[int]],
    resp_id_lists: list[list[int]],
    pad_token_id: int,
    eos_token_id: int,
    max_seq_len: int,
    device: torch.device,
    off_policy_noise_prob: float = 0.0,
    noise_vocab_size: int | None = None,
    excluded_noise_ids: set[int] | None = None,
    noise_rng: random.Random | None = None,
) -> dict[str, Any]:
    """Right-pad [prompt_ids + resp_ids] cleanly and build causal shifted response_mask."""
    if len(prompt_id_lists) != len(resp_id_lists):
        raise ValueError("Mismatched prompt and response list lengths.")

    sequences: list[list[int]] = []
    prompt_lens: list[int] = []
    seq_lens: list[int] = []
    resp_lens: list[int] = []
    banned = excluded_noise_ids or set()

    for p_ids, r_ids in zip(prompt_id_lists, resp_id_lists, strict=True):
        if not p_ids:
            raise ValueError("Empty prompt_ids encountered in GKD batch.")
        clean_r = list(r_ids) if r_ids else [eos_token_id]

        # Reserve at least 1 response token if prompt + response exceeds max_seq_len
        if len(p_ids) >= max_seq_len:
            p_ids = p_ids[: max_seq_len - 1]
        avail_r = max_seq_len - len(p_ids)
        clean_r = clean_r[:avail_r]

        # Optional Step 3 Noisy Off-Policy prefix corruption (regular vocab tokens only, never special IDs)
        if (
            off_policy_noise_prob > 0.0
            and noise_vocab_size is not None
            and noise_vocab_size > len(banned) + 1
            and len(clean_r) > 1
        ):
            rng = noise_rng or random
            corrupted_r = list(clean_r)
            for idx in range(len(corrupted_r) - 1):
                if rng.random() < off_policy_noise_prob:
                    for _ in range(32):
                        cand = rng.randrange(0, noise_vocab_size)
                        if cand not in banned:
                            corrupted_r[idx] = cand
                            break
            clean_r = corrupted_r

        full = list(p_ids) + clean_r
        sequences.append(full)
        prompt_lens.append(len(p_ids))
        seq_lens.append(len(full))
        resp_lens.append(len(clean_r))

    max_len = max(seq_lens)
    bsz = len(sequences)
    input_ids = torch.full((bsz, max_len), fill_value=pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)

    for b, seq in enumerate(sequences):
        slen = len(seq)
        input_ids[b, :slen] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[b, :slen] = 1

    response_mask = build_shifted_response_mask(
        prompt_lens=prompt_lens,
        seq_lens=seq_lens,
        total_seq_len=max_len,
        device=device,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "prompt_lens": prompt_lens,
        "seq_lens": seq_lens,
        "resp_lens": resp_lens,
    }


def forward_gkd_microbatch(
    student: nn.Module,
    teacher: nn.Module | None,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    loss_type: str,
    chunk_size: int = 64,
    kl_truncation_threshold: float | None = None,
    kl_truncation_patience: int = 3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute token-level GKD KL or CE loss without materializing full [B, S, V] logits."""
    kind = loss_type.lower()
    s_backbone, s_head = unwrap_backbone_and_head(student)

    if kind == "ce":
        target_ids = input_ids[:, 1:]
        if s_backbone is not None and s_head is not None:
            s_out = s_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            loss, _ = chunked_lm_head_ce_loss(
                student_hidden=s_out.last_hidden_state,
                student_lm_head=s_head,
                target_ids=target_ids,
                response_mask=response_mask,
                chunk_size=chunk_size,
            )
        else:
            s_logits = student(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :].float()
            b_sz, p_len, vocab = s_logits.shape
            token_ce = torch.nn.functional.cross_entropy(
                s_logits.reshape(b_sz * p_len, vocab),
                target_ids.reshape(b_sz * p_len),
                reduction="none",
            ).reshape(b_sz, p_len)
            mask_f = response_mask.to(dtype=torch.float32, device=token_ce.device)
            loss = (token_ce * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        active = int(response_mask.bool().sum().item())
        return loss, {
            "loss": float(loss.detach().item()),
            "active_tokens": active,
            "truncated_kl_frac": 0.0,
        }

    if teacher is None:
        raise ValueError(f"teacher model is required for loss_type={loss_type!r}")
    t_backbone, t_head = unwrap_backbone_and_head(teacher)

    if s_backbone is not None and s_head is not None and t_backbone is not None and t_head is not None:
        s_out = s_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        s_hidden = s_out.last_hidden_state
        with torch.no_grad():
            t_out = t_backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            t_hidden = t_out.last_hidden_state

        loss, detached_kl = chunked_lm_head_gkd_loss(
            student_hidden=s_hidden,
            student_lm_head=s_head,
            teacher_hidden=t_hidden,
            teacher_lm_head=t_head,
            response_mask=response_mask,
            loss_type=loss_type,
            chunk_size=chunk_size,
            kl_truncation_threshold=kl_truncation_threshold,
            kl_truncation_patience=kl_truncation_patience,
        )
    else:
        # Fallback for custom/tiny test models without standard HF backbone+lm_head split
        s_logits = student(input_ids=input_ids, attention_mask=attention_mask).logits
        with torch.no_grad():
            t_logits = teacher(input_ids=input_ids, attention_mask=attention_mask).logits
        _, detached_kl = compute_gkd_loss_from_logits(
            student_logits=s_logits,
            teacher_logits=t_logits,
            response_mask=response_mask,
            loss_type=loss_type,
            chunk_size=chunk_size,
        )
        effective_mask = apply_divergence_truncation_mask(
            detached_token_kl=detached_kl,
            response_mask=response_mask,
            threshold=kl_truncation_threshold,
            patience=kl_truncation_patience,
        )
        loss, _ = compute_gkd_loss_from_logits(
            student_logits=s_logits,
            teacher_logits=t_logits,
            response_mask=effective_mask,
            loss_type=loss_type,
            chunk_size=chunk_size,
        )

    orig_active = int(response_mask.bool().sum().item())
    eff_mask = apply_divergence_truncation_mask(
        detached_token_kl=detached_kl,
        response_mask=response_mask,
        threshold=kl_truncation_threshold,
        patience=kl_truncation_patience,
    )
    eff_active = int(eff_mask.sum().item())
    trunc_kl_frac = (
        1.0 - (eff_active / orig_active) if orig_active > 0 and kl_truncation_threshold else 0.0
    )
    stats = {
        "loss": float(loss.detach().item()),
        "active_tokens": eff_active,
        "truncated_kl_frac": round(trunc_kl_frac, 4),
    }
    return loss, stats


def load_training_dataset_for_gkd(
    cfg: dict[str, Any],
    smoke: bool = False,
    project_root: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load cached teacher training data; in --smoke mode, allow safe fallback ONLY for untagged GSM8K runs."""
    filter_correct = bool(cfg["train"].get("filter_teacher_correct", True))
    expected_task = cfg["train"].get("expected_task")
    limit = int(cfg["smoke"]["num_examples"]) if smoke else None

    cache_path = resolve_path(cfg["paths"]["teacher_cache_file"], project_root)
    if cache_path.exists():
        rows, stats = load_teacher_cache(
            cfg,
            filter_correct=filter_correct,
            limit=limit,
            project_root=project_root,
        )
        if expected_task is not None:
            for idx, r in enumerate(rows):
                if str(r.get("task")) != str(expected_task):
                    raise ValueError(
                        f"Task mismatch at teacher cache row {idx} (id={r.get('id')}): "
                        f"expected task={expected_task!r}, got {r.get('task')!r}."
                    )
        return rows, stats

    if expected_task is not None:
        raise FileNotFoundError(
            f"Missing required teacher cache for task={expected_task!r}: {cache_path}. "
            "Refusing to fall back to GSM8K data (even in --smoke mode)."
        )

    if not smoke:
        raise FileNotFoundError(
            f"Missing canonical teacher cache: {cache_path}. "
            "Run `python scripts/generate_teacher_data.py --config configs/base.yaml` first."
        )

    # Smoke-only fallback: prefer newest smoke cache matching active prompt_hash, else train_2k gold
    expected_hash = compute_prompt_hash(cfg)
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"], project_root)
    smoke_caches = sorted(
        outputs_dir.glob("smoke_*teacher_cache*/teacher_train_smoke.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for sc in smoke_caches:
        rows = read_jsonl(sc)
        if not rows:
            continue
        row_hash = rows[0].get("prompt_hash")
        if row_hash == expected_hash or (row_hash is None and expected_hash == V1_PROMPT_HASH):
            selected = [r for r in rows if r.get("correct", True)] if filter_correct else rows
            if not selected:
                selected = rows
            selected = selected[: (limit or 20)]
            return selected, {
                "total_cached": len(rows),
                "correct_cached": sum(1 for r in rows if r.get("correct")),
                "retention_rate": 1.0,
                "selected_count": len(selected),
                "filter_correct": filter_correct,
                "source": str(sc),
            }

    raw_train = load_gsm8k_split(cfg, split="train_2k", limit=limit or 20, project_root=project_root)
    fallback_rows = [
        {
            "id": r["id"],
            "index": r["index"],
            "question": r["question"],
            "gold_answer": r["gold_answer"],
            "response": r["gold_solution"],
            "pred_answer": r["gold_answer"],
            "correct": True,
            "truncated": False,
            "prompt_hash": expected_hash,
        }
        for r in raw_train
    ]
    return fallback_rows, {
        "total_cached": len(fallback_rows),
        "correct_cached": len(fallback_rows),
        "retention_rate": 1.0,
        "selected_count": len(fallback_rows),
        "filter_correct": filter_correct,
        "source": "smoke_fallback_gsm8k_gold",
    }


def run_gkd_training(
    cfg: dict[str, Any],
    run_dir: Path,
    run_name: str,
    student: nn.Module,
    teacher: nn.Module | None,
    tokenizer: Any,
    device: torch.device,
    train_rows: list[dict[str, Any]],
    cache_stats: dict[str, Any],
    smoke: bool = False,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Execute full-vocab GKD (or CE reference) training loop with exact step parity and LoRA-only checkpoints."""
    if not train_rows:
        raise ValueError("No training examples available for GKD.")

    train_cfg = cfg["train"]
    seed = int(cfg.get("seed", 42))
    loss_type = str(cfg.get("loss_type", "fkl")).lower()
    if loss_type not in ("fkl", "rkl", "ce"):
        raise ValueError(f"train_gkd requires loss_type in {{'fkl', 'rkl', 'ce'}}, got {loss_type!r}")

    lambda_on_policy = float(cfg.get("lambda_on_policy", 0.0))
    if not (0.0 <= lambda_on_policy <= 1.0):
        raise ValueError(f"lambda_on_policy must be in [0, 1], got {lambda_on_policy}")
    if loss_type == "ce" and lambda_on_policy != 0.0:
        raise ValueError(
            f"loss_type='ce' is strictly off-policy (lambda_on_policy must be 0.0, got {lambda_on_policy})."
        )
    if loss_type != "ce" and teacher is None:
        raise ValueError(f"teacher model must be provided when loss_type={loss_type!r}.")

    per_device_bsz = (
        int(cfg["smoke"]["batch_size"])
        if smoke
        else int(train_cfg.get("per_device_batch_size", 4))
    )
    grad_accum = 1 if smoke else int(train_cfg.get("grad_accum_steps", 8))
    epochs = int(train_cfg.get("epochs", 3))
    max_seq_len = int(train_cfg.get("max_seq_len", 768))
    kl_chunk_size = int(train_cfg.get("kl_chunk_size", 64))
    kl_trunc_thresh = train_cfg.get("kl_truncation_threshold", None)
    kl_trunc_patience = int(train_cfg.get("kl_truncation_patience", 3))
    off_noise_prob = float(train_cfg.get("off_policy_noise_prob", 0.0))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    log_every = 1 if smoke else int(train_cfg.get("log_every_steps", 5))
    save_every_epochs = 0 if smoke else int(train_cfg.get("save_every_epochs", 1))

    microbatches_per_epoch = math.ceil(len(train_rows) / per_device_bsz)
    opt_steps_per_epoch = math.ceil(microbatches_per_epoch / grad_accum)
    configured_max_steps = train_cfg.get("max_steps")
    if smoke:
        total_opt_steps = int(cfg["smoke"]["max_steps"])
    elif configured_max_steps is not None:
        total_opt_steps = int(configured_max_steps)
    else:
        total_opt_steps = epochs * opt_steps_per_epoch

    if bool(train_cfg.get("gradient_checkpointing", False)) and hasattr(
        student, "gradient_checkpointing_enable"
    ):
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()
        student.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("Student model has zero trainable parameters!")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(train_cfg.get("lr", 5e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    warmup_steps = int(round(total_opt_steps * float(train_cfg.get("warmup_ratio", 0.05))))
    scheduler = get_scheduler(
        name=str(train_cfg.get("lr_scheduler", "cosine")),
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    eos_ids = resolve_eos_token_ids(student, tokenizer)
    primary_eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else sorted(eos_ids)[0]
    pad_token_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else primary_eos_id
    base_vocab_size = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    special_ids.update(eos_ids)
    special_ids.add(pad_token_id)

    # Verify teacher cache prompt_hash and optional expected_task match active config.
    # Hash-less rows are accepted ONLY when the active prompt hash equals the exact V1_PROMPT_HASH.
    expected_prompt_hash = compute_prompt_hash(cfg)
    expected_task = train_cfg.get("expected_task")
    for idx, row in enumerate(train_rows):
        if expected_task is not None and str(row.get("task")) != str(expected_task):
            raise ValueError(
                f"Task mismatch at train_rows[{idx}] (id={row.get('id')}): "
                f"expected task={expected_task!r}, got {row.get('task')!r}. "
                "Refusing to mix tasks."
            )
        row_hash = row.get("prompt_hash")
        if row_hash is None:
            if expected_prompt_hash != V1_PROMPT_HASH:
                raise ValueError(
                    f"Teacher cache row {idx} (id={row.get('id')}) is missing 'prompt_hash', "
                    f"and active prompt hash {expected_prompt_hash[:12]}... != V1_PROMPT_HASH. "
                    "Regenerate the teacher cache under the active prompt or pass a matching cache."
                )
        elif str(row_hash) != expected_prompt_hash:
            raise ValueError(
                f"Prompt hash mismatch at teacher cache row {idx} (id={row.get('id')}): "
                f"cache has {row_hash}, active config has {expected_prompt_hash}. "
                "Refusing to mix prompt versions."
            )

    # Pre-render and pre-tokenize prompts + cached off-policy responses (prefer exact saved token_ids)
    prepared_items: list[dict[str, Any]] = []
    for row in train_rows:
        p_str = render_prompt(tokenizer, row["question"], cfg)
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        saved_toks = row.get("token_ids")
        if isinstance(saved_toks, list) and saved_toks:
            r_ids = [int(t) for t in saved_toks]
        else:
            r_ids = tokenizer.encode(row["response"], add_special_tokens=False)
            if not row.get("truncated", False) and (not r_ids or r_ids[-1] not in eos_ids):
                r_ids.append(primary_eos_id)
        prepared_items.append(
            {
                "id": row["id"],
                "prompt_str": p_str,
                "prompt_ids": p_ids,
                "cached_resp_ids": r_ids,
                "cached_truncated": bool(row.get("truncated", False)),
            }
        )

    # Optional Step 4 per-epoch response cache (Arms 3, 4, 5)
    epoch_cache_cfg_path = cfg.get("paths", {}).get("epoch_response_cache_file")
    epoch_cache: dict[int, dict[str, tuple[list[int], bool]]] | None = None
    epoch_cache_sha256: str | None = None
    epoch_cache_meta: dict[str, Any] | None = None
    over_max_seq_len_count = 0
    over_max_seq_len_denom = 0

    if epoch_cache_cfg_path:
        if lambda_on_policy != 0.0:
            raise ValueError(
                f"paths.epoch_response_cache_file requires lambda_on_policy == 0.0, got {lambda_on_policy}."
            )
        if loss_type == "ce":
            raise ValueError(
                "paths.epoch_response_cache_file is reserved for KL distillation arms (loss_type != 'ce')."
            )
        resolved_ep_cache = resolve_path(str(epoch_cache_cfg_path), project_root)
        train_id_set = {str(r["id"]) for r in train_rows}
        epoch_cache, epoch_cache_sha256, epoch_cache_meta = _load_epoch_response_cache(
            cache_path=resolved_ep_cache,
            train_ids=train_id_set,
            expected_prompt_hash=expected_prompt_hash,
            tokenizer=tokenizer,
            eos_ids=eos_ids,
            primary_eos_id=primary_eos_id,
            smoke=smoke,
            expected_cache_mode=train_cfg.get("expected_cache_mode"),
            require_seed_match=bool(train_cfg.get("require_cache_seed_match", False)),
            expected_seed=seed,
        )
        p_len_by_id = {str(it["id"]): len(it["prompt_ids"]) for it in prepared_items}
        for ep_map in epoch_cache.values():
            for rid, (r_ids, _) in ep_map.items():
                over_max_seq_len_denom += 1
                if p_len_by_id[rid] + len(r_ids) > max_seq_len:
                    over_max_seq_len_count += 1
    else:
        for it in prepared_items:
            over_max_seq_len_denom += 1
            if len(it["prompt_ids"]) + len(it["cached_resp_ids"]) > max_seq_len:
                over_max_seq_len_count += 1

    rollout_cfg = dict(cfg["generation"]["rollout"])
    rollout_max_new_tokens = (
        int(cfg["smoke"]["max_new_tokens"])
        if smoke
        else int(rollout_cfg.get("max_new_tokens", 512))
    )

    policy_rng = random.Random(seed + 10_000)
    noise_rng = random.Random(seed + 20_000)

    checkpoints_base = resolve_path(cfg["paths"]["checkpoints_dir"], project_root) / run_name
    train_log_path = run_dir / "train_log.jsonl"

    student.train()
    if teacher is not None:
        teacher.eval()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    all_step_losses: list[float] = []
    effective_bsz = per_device_bsz * grad_accum
    rollout_bsz = int(rollout_cfg.get("batch_size", 16))
    if smoke:
        rollout_bsz = min(rollout_bsz, max(per_device_bsz, 4))

    pbar = tqdm(total=total_opt_steps, desc=f"Train ({run_name})")
    max_epochs_needed = max(epochs, math.ceil(total_opt_steps / max(1, opt_steps_per_epoch)) + 1)

    for epoch in range(max_epochs_needed):
        if opt_step >= total_opt_steps:
            break
        # Non-overlapping per-epoch seed derivation prevents seed 42 epoch 1 == seed 43 epoch 0!
        epoch_rng = random.Random(seed * 1_000 + epoch)
        order = list(range(len(prepared_items)))
        epoch_rng.shuffle(order)

        for win_start in range(0, len(order), effective_bsz):
            if opt_step >= total_opt_steps:
                break

            step_start_time = time.time()
            window_indices = order[win_start : win_start + effective_bsz]
            window_items = [prepared_items[i] for i in window_indices]

            # Split optimizer-step window into microbatches of size per_device_bsz
            mb_groups = [
                window_items[k : k + per_device_bsz]
                for k in range(0, len(window_items), per_device_bsz)
            ]
            mb_on_policy_flags = [
                True
                if lambda_on_policy >= 1.0
                else (False if lambda_on_policy <= 0.0 else (policy_rng.random() < lambda_on_policy))
                for _ in mb_groups
            ]

            # Batch all on-policy rollouts across the optimizer step once (theta is fixed during grad_accum -> 3-4x faster!)
            on_policy_prompts: list[str] = []
            on_policy_positions: list[tuple[int, int]] = []
            for g_idx, (grp, is_on) in enumerate(zip(mb_groups, mb_on_policy_flags, strict=True)):
                if is_on:
                    for item_idx, it in enumerate(grp):
                        on_policy_prompts.append(it["prompt_str"])
                        on_policy_positions.append((g_idx, item_idx))

            generated_lookup: dict[tuple[int, int], Any] = {}
            if on_policy_prompts:
                rollouts = generate_batched(
                    model=student,
                    tokenizer=tokenizer,
                    prompts=on_policy_prompts,
                    gen_cfg=rollout_cfg,
                    batch_size=min(rollout_bsz, len(on_policy_prompts)),
                    max_new_tokens_override=rollout_max_new_tokens,
                    show_progress=False,
                )
                for pos, sample in zip(on_policy_positions, rollouts, strict=True):
                    generated_lookup[pos] = sample
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Pre-collate microbatches on CPU/device so we know exact total active tokens across the full step (AUDIT #5)
            collated_mbs: list[dict[str, Any]] = []
            step_resp_lens: list[int] = []
            step_trunc_flags: list[bool] = []
            for g_idx, (grp, is_on) in enumerate(zip(mb_groups, mb_on_policy_flags, strict=True)):
                p_lists = [it["prompt_ids"] for it in grp]
                if is_on:
                    r_lists = [generated_lookup[(g_idx, j)].token_ids for j in range(len(grp))]
                    t_flags = [generated_lookup[(g_idx, j)].truncated for j in range(len(grp))]
                    noise_p = 0.0
                else:
                    if epoch_cache is not None:
                        ep_map = epoch_cache[epoch % len(epoch_cache)]
                        r_lists = [ep_map[str(it["id"])][0] for it in grp]
                        t_flags = [ep_map[str(it["id"])][1] for it in grp]
                    else:
                        r_lists = [it["cached_resp_ids"] for it in grp]
                        t_flags = [it["cached_truncated"] for it in grp]
                    noise_p = off_noise_prob

                col = collate_prompt_and_response_ids(
                    prompt_id_lists=p_lists,
                    resp_id_lists=r_lists,
                    pad_token_id=pad_token_id,
                    eos_token_id=primary_eos_id,
                    max_seq_len=max_seq_len,
                    device=torch.device("cpu"),
                    off_policy_noise_prob=noise_p,
                    noise_vocab_size=base_vocab_size,
                    excluded_noise_ids=special_ids,
                    noise_rng=noise_rng,
                )
                col["num_active"] = int(col["response_mask"].bool().sum().item())
                collated_mbs.append(col)
                step_resp_lens.extend(col["resp_lens"])
                step_trunc_flags.extend(t_flags)

            total_step_tokens = max(1, sum(c["num_active"] for c in collated_mbs))
            weighted_loss_sum = 0.0
            step_eff_tokens = 0
            step_kl_trunc_fracs: list[float] = []

            for col in collated_mbs:
                mb_active = col["num_active"]
                if mb_active <= 0:
                    continue
                mb_loss, mb_stats = forward_gkd_microbatch(
                    student=student,
                    teacher=teacher,
                    input_ids=col["input_ids"].to(device),
                    attention_mask=col["attention_mask"].to(device),
                    response_mask=col["response_mask"].to(device),
                    loss_type=loss_type,
                    chunk_size=kl_chunk_size,
                    kl_truncation_threshold=kl_trunc_thresh,
                    kl_truncation_patience=kl_trunc_patience,
                )
                # Exact global-batch token-mean weighting across microbatches (AUDIT #5)
                weight = mb_active / total_step_tokens
                (mb_loss * weight).backward()
                weighted_loss_sum += mb_stats["loss"] * weight
                step_eff_tokens += mb_stats["active_tokens"]
                step_kl_trunc_fracs.append(mb_stats["truncated_kl_frac"])

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item()
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            opt_step += 1
            step_loss = weighted_loss_sum
            all_step_losses.append(step_loss)
            current_lr = float(scheduler.get_last_lr()[0])
            step_elapsed = time.time() - step_start_time
            on_frac = sum(1 for f in mb_on_policy_flags if f) / max(1, len(mb_on_policy_flags))

            if opt_step == 1 or opt_step % log_every == 0 or opt_step == total_opt_steps:
                log_rec = {
                    "step": opt_step,
                    "total_steps": total_opt_steps,
                    "epoch": round(epoch + min(win_start + effective_bsz, len(order)) / len(order), 4),
                    "loss": round(step_loss, 6),
                    "lr": current_lr,
                    "grad_norm": round(grad_norm, 6),
                    "active_tokens": step_eff_tokens,
                    "mean_resp_token_len": round(float(np.mean(step_resp_lens)), 2),
                    "rollout_truncated_rate": round(float(np.mean(step_trunc_flags)), 4),
                    "kl_truncated_frac": round(float(np.mean(step_kl_trunc_fracs)), 4)
                    if step_kl_trunc_fracs
                    else 0.0,
                    "on_policy_microbatch_frac": round(on_frac, 4),
                    "step_time_sec": round(step_elapsed, 3),
                }
                append_jsonl(train_log_path, log_rec)

            pbar.set_postfix(loss=f"{step_loss:.4f}", lr=f"{current_lr:.2e}")
            pbar.update(1)

        if (
            save_every_epochs > 0
            and (epoch + 1) % save_every_epochs == 0
            and opt_step < total_opt_steps
            and isinstance(student, PeftModel)
        ):
            ep_ckpt_dir = checkpoints_base / f"epoch_{epoch + 1}"
            save_lora_adapter(student, ep_ckpt_dir)

    pbar.close()

    final_adapter_dir: Path | None = None
    if isinstance(student, PeftModel):
        final_adapter_dir = save_lora_adapter(student, checkpoints_base / "final")

    ckpt_info = {
        "run_name": run_name,
        "final_adapter_path": str(final_adapter_dir) if final_adapter_dir else None,
        "checkpoints_base_dir": str(checkpoints_base),
    }
    write_json(run_dir / "checkpoint_info.json", ckpt_info)

    derived_policy = "on" if lambda_on_policy >= 1.0 else ("off" if lambda_on_policy <= 0.0 else "mixed")
    summary_metrics = {
        "run_name": run_name,
        "stage": cfg.get("stage", "p1"),
        "loss_type": loss_type,
        "policy": derived_policy,
        "lambda_on_policy": lambda_on_policy,
        "smoke": smoke,
        "completed_steps": opt_step,
        "target_steps": total_opt_steps,
        "effective_batch_size": per_device_bsz * grad_accum,
        "per_device_batch_size": per_device_bsz,
        "grad_accum_steps": grad_accum,
        "initial_loss": round(all_step_losses[0], 6) if all_step_losses else None,
        "final_loss": round(all_step_losses[-1], 6) if all_step_losses else None,
        "mean_last_10_loss": round(float(np.mean(all_step_losses[-10:])), 6)
        if all_step_losses
        else None,
        "teacher_cache_stats": cache_stats,
        "epoch_response_cache_file": str(epoch_cache_cfg_path) if epoch_cache_cfg_path else None,
        "epoch_response_cache_sha256": epoch_cache_sha256,
        "epoch_response_cache_epochs": len(epoch_cache) if epoch_cache is not None else None,
        "epoch_response_cache_meta": epoch_cache_meta,
        "over_max_seq_len_count": over_max_seq_len_count,
        "over_max_seq_len_rate": round(over_max_seq_len_count / max(1, over_max_seq_len_denom), 6),
        "final_adapter_path": str(final_adapter_dir) if final_adapter_dir else None,
    }
    write_json(run_dir / "metrics.json", summary_metrics)
    return summary_metrics
