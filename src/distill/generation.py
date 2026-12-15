"""Batched greedy evaluation and sampled on-policy rollout generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tqdm import tqdm


@dataclass(frozen=True)
class GeneratedSample:
    """Single decoded model generation with exact token-length accounting."""

    text: str
    token_ids: list[int]
    response_token_len: int
    truncated: bool


def resolve_eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    """Collect all valid EOS token IDs (e.g. Qwen2.5 '<|im_end|>' + '<|endoftext|>')."""
    eos_ids: set[int] = set()
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        eos_ids.add(tok_eos)
    elif isinstance(tok_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in tok_eos if x is not None)

    gen_cfg = getattr(model, "generation_config", None)
    cfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in cfg_eos if x is not None)

    return eos_ids


def trim_generated_ids(
    raw_gen_ids: list[int],
    eos_token_ids: set[int],
) -> tuple[list[int], list[int], bool]:
    """Trim right-padded generated token slice at the first EOS token.

    Returns:
      - token_ids_with_eos: generated token IDs including the terminating EOS (if hit)
      - token_ids_for_text: generated token IDs before EOS (for clean text decoding)
      - truncated: True iff no EOS token was emitted within max_new_tokens
    """
    for idx, tok_id in enumerate(raw_gen_ids):
        if tok_id in eos_token_ids:
            return raw_gen_ids[: idx + 1], raw_gen_ids[:idx], False
    return list(raw_gen_ids), list(raw_gen_ids), True


def build_generation_kwargs(
    gen_cfg: dict[str, Any],
    tokenizer: Any,
    eos_token_ids: set[int],
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Build HuggingFace generate() kwargs without Qwen generation_config warnings."""
    do_sample = bool(gen_cfg.get("do_sample", False))
    temperature = float(gen_cfg.get("temperature", 0.0))
    if temperature <= 0.0:
        do_sample = False

    max_new_tokens = int(max_new_tokens_override or gen_cfg.get("max_new_tokens", 512))
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if eos_token_ids:
        kwargs["eos_token_id"] = sorted(eos_token_ids)

    if do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = float(gen_cfg.get("top_p", 0.95))
        kwargs["top_k"] = gen_cfg.get("top_k", None)
    else:
        # Explicitly clear sampling params loaded from Hub generation_config.json
        kwargs["temperature"] = None
        kwargs["top_p"] = None
        kwargs["top_k"] = None

    if "repetition_penalty" in gen_cfg:
        kwargs["repetition_penalty"] = float(gen_cfg["repetition_penalty"])
    else:
        kwargs["repetition_penalty"] = 1.0

    return kwargs


@torch.no_grad()
def generate_batched(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    gen_cfg: dict[str, Any],
    batch_size: int | None = None,
    max_new_tokens_override: int | None = None,
    desc: str = "Generating",
    show_progress: bool = True,
) -> list[GeneratedSample]:
    """Run left-padded batched generation (no gradient through sampling)."""
    if not prompts:
        return []

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    was_training = model.training
    model.eval()

    try:
        bsz = int(batch_size or gen_cfg.get("batch_size", 16))
        eos_ids = resolve_eos_token_ids(model, tokenizer)
        gen_kwargs = build_generation_kwargs(
            gen_cfg=gen_cfg,
            tokenizer=tokenizer,
            eos_token_ids=eos_ids,
            max_new_tokens_override=max_new_tokens_override,
        )
        model_device = next(model.parameters()).device

        outputs: list[GeneratedSample] = []
        iterator = range(0, len(prompts), bsz)
        if show_progress:
            iterator = tqdm(iterator, desc=desc, total=(len(prompts) + bsz - 1) // bsz)

        for start in iterator:
            batch_prompts = prompts[start : start + bsz]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"].to(model_device)
            attention_mask = enc["attention_mask"].to(model_device)
            input_len = input_ids.size(1)

            seq_out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
            gen_slice = seq_out[:, input_len:].cpu().tolist()
            for row_ids in gen_slice:
                ids_with_eos, ids_for_text, truncated = trim_generated_ids(row_ids, eos_ids)
                text = tokenizer.decode(ids_for_text, skip_special_tokens=True)
                outputs.append(
                    GeneratedSample(
                        text=text,
                        token_ids=ids_with_eos,
                        response_token_len=len(ids_with_eos),
                        truncated=truncated,
                    )
                )
        return outputs
    finally:
        tokenizer.padding_side = orig_padding_side
        if was_training:
            model.train()


@torch.no_grad()
def generate_batched_from_ids(
    model: Any,
    tokenizer: Any,
    input_id_lists: list[list[int]],
    gen_cfg: dict[str, Any],
    batch_size: int | None = None,
    max_new_tokens_override: int | None = None,
    desc: str = "Generating",
    show_progress: bool = True,
) -> list[GeneratedSample]:
    """Run left-padded batched generation directly from exact token ID lists (no string re-tokenization)."""
    if not input_id_lists:
        return []

    was_training = model.training
    model.eval()
    try:
        bsz = int(batch_size or gen_cfg.get("batch_size", 16))
        eos_ids = resolve_eos_token_ids(model, tokenizer)
        pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else sorted(eos_ids)[0]
        gen_kwargs = build_generation_kwargs(
            gen_cfg=gen_cfg,
            tokenizer=tokenizer,
            eos_token_ids=eos_ids,
            max_new_tokens_override=max_new_tokens_override,
        )
        model_device = next(model.parameters()).device

        outputs: list[GeneratedSample] = []
        iterator = range(0, len(input_id_lists), bsz)
        if show_progress:
            iterator = tqdm(iterator, desc=desc, total=(len(input_id_lists) + bsz - 1) // bsz)

        for start in iterator:
            batch_lists = input_id_lists[start : start + bsz]
            max_len = max(len(seq) for seq in batch_lists)
            cur_bsz = len(batch_lists)
            input_ids = torch.full((cur_bsz, max_len), fill_value=pad_id, dtype=torch.long, device=model_device)
            attention_mask = torch.zeros((cur_bsz, max_len), dtype=torch.long, device=model_device)
            for b, seq in enumerate(batch_lists):
                slen = len(seq)
                input_ids[b, max_len - slen :] = torch.tensor(seq, dtype=torch.long, device=model_device)
                attention_mask[b, max_len - slen :] = 1

            seq_out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
            gen_slice = seq_out[:, max_len:].cpu().tolist()
            for row_ids in gen_slice:
                ids_with_eos, ids_for_text, truncated = trim_generated_ids(row_ids, eos_ids)
                text = tokenizer.decode(ids_for_text, skip_special_tokens=True)
                outputs.append(
                    GeneratedSample(
                        text=text,
                        token_ids=ids_with_eos,
                        response_token_len=len(ids_with_eos),
                        truncated=truncated,
                    )
                )
        return outputs
    finally:
        if was_training:
            model.train()
