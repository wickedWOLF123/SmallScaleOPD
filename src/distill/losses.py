"""Chunked full-vocabulary Forward/Reverse KL losses and prompt masking for GKD.

Implements sequence-chunked fp32 KL computation so Qwen2.5's ~152k vocabulary
never materializes full [B, L, V] fp32 logit/gradient tensors simultaneously.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_shifted_response_mask(
    prompt_lens: torch.Tensor | list[int],
    seq_lens: torch.Tensor | list[int],
    total_seq_len: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build boolean mask of shape [B, total_seq_len - 1] over shifted causal LM logits.

    In a right-padded sequence of length `total_seq_len`:
    - Tokens `0 .. prompt_len - 1` are prompt tokens.
    - Tokens `prompt_len .. seq_len - 1` are response tokens.
    - Tokens `seq_len .. total_seq_len - 1` are right-padding tokens.

    Shifted logit index `t` predicts token `input_ids[:, t + 1]`.
    Thus `t` predicts a response token iff `prompt_len - 1 <= t <= seq_len - 2`.
    """
    if total_seq_len < 2:
        raise ValueError(f"total_seq_len must be >= 2, got {total_seq_len}")

    dev = device or (prompt_lens.device if isinstance(prompt_lens, torch.Tensor) else torch.device("cpu"))
    p_lens = torch.as_tensor(prompt_lens, dtype=torch.long, device=dev).unsqueeze(1)
    s_lens = torch.as_tensor(seq_lens, dtype=torch.long, device=dev).unsqueeze(1)

    if torch.any(p_lens < 1):
        raise ValueError("All prompt_lens must be >= 1 for causal next-token prediction.")
    if torch.any(s_lens > total_seq_len):
        raise ValueError("seq_lens cannot exceed total_seq_len.")

    positions = torch.arange(total_seq_len - 1, dtype=torch.long, device=dev).unsqueeze(0)
    mask = (positions >= (p_lens - 1)) & (positions <= (s_lens - 2))
    return mask


def apply_divergence_truncation_mask(
    detached_token_kl: torch.Tensor,
    response_mask: torch.Tensor,
    threshold: float | None,
    patience: int = 3,
) -> torch.Tensor:
    """Mask out response suffix tokens after `patience` consecutive steps with KL > threshold.

    Used for Step 3 Divergence-Truncated GKD: once an on-policy rollout falls off an
    arithmetic cliff (`KL > threshold` for `patience` consecutive response tokens),
    subsequent off-manifold tokens are masked from gradient updates while preserving
    the cliff tokens themselves so the student still learns to avoid the mistake.
    """
    mask_bool = response_mask.bool().clone()
    if threshold is None or threshold <= 0.0:
        return mask_bool
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")

    bsz, pred_len = mask_bool.shape
    high_kl = (detached_token_kl > float(threshold)) & mask_bool
    for b in range(bsz):
        run = 0
        for t in range(pred_len):
            if not mask_bool[b, t]:
                continue
            if high_kl[b, t]:
                run += 1
                if run >= patience:
                    if t + 1 < pred_len:
                        mask_bool[b, t + 1 :] = False
                    break
            else:
                run = 0
    return mask_bool


def _kl_from_chunk_logits(
    student_chunk_logits: torch.Tensor,
    teacher_chunk_logits: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    """Compute exact per-token full-vocab KL in fp32 for a sequence chunk [B, C, V]."""
    vocab_dim = min(student_chunk_logits.size(-1), teacher_chunk_logits.size(-1))
    s_logits = student_chunk_logits[..., :vocab_dim].float()
    t_logits = teacher_chunk_logits[..., :vocab_dim].detach().float()

    log_p_s = F.log_softmax(s_logits, dim=-1)
    log_p_t = F.log_softmax(t_logits, dim=-1)

    kind = loss_type.lower()
    if kind in ("fkl", "forward", "forward_kl"):
        # sum_v p_T(v) * (log p_T(v) - log p_S(v))
        p_t = log_p_t.exp()
        diff = log_p_t - log_p_s
        per_vocab = torch.where(p_t > 0.0, p_t * diff, torch.zeros_like(diff))
        return per_vocab.sum(dim=-1)

    if kind in ("rkl", "reverse", "reverse_kl"):
        # sum_v p_S(v) * (log p_S(v) - log p_T(v))
        p_s = log_p_s.exp()
        diff = log_p_s - log_p_t
        per_vocab = torch.where(p_s > 0.0, p_s * diff, torch.zeros_like(diff))
        return per_vocab.sum(dim=-1)

    raise ValueError(f"Unsupported loss_type={loss_type!r}; expected 'fkl' or 'rkl'.")


def compute_token_kl_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    loss_type: str = "fkl",
    chunk_size: int = 64,
) -> torch.Tensor:
    """Compute per-position KL [B, S - 1] from full [B, S, V] causal LM logits in chunks.

    Slices `[:, :-1, :]` (next-token prediction logits) and processes `chunk_size`
    positions at a time in fp32.
    """
    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise ValueError("student_logits and teacher_logits must have shape [B, S, V].")
    if student_logits.shape[:2] != teacher_logits.shape[:2]:
        raise ValueError(
            f"Batch/sequence mismatch: student {student_logits.shape[:2]} vs teacher {teacher_logits.shape[:2]}"
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    pred_len = student_logits.size(1) - 1
    chunks: list[torch.Tensor] = []
    for start in range(0, pred_len, chunk_size):
        end = min(start + chunk_size, pred_len)
        kl_chunk = _kl_from_chunk_logits(
            student_logits[:, start:end, :],
            teacher_logits[:, start:end, :],
            loss_type=loss_type,
        )
        chunks.append(kl_chunk)
    return torch.cat(chunks, dim=1)


def compute_gkd_loss_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    response_mask: torch.Tensor,
    loss_type: str = "fkl",
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked response-token mean KL loss and detached per-token KL tensor [B, S - 1]."""
    token_kl = compute_token_kl_from_logits(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        loss_type=loss_type,
        chunk_size=chunk_size,
    )
    mask_f = response_mask.to(dtype=token_kl.dtype, device=token_kl.device)
    denom = mask_f.sum().clamp_min(1.0)
    loss = (token_kl * mask_f).sum() / denom
    return loss, token_kl.detach()


def chunked_lm_head_gkd_loss(
    student_hidden: torch.Tensor,
    student_lm_head: nn.Module,
    teacher_hidden: torch.Tensor,
    teacher_lm_head: nn.Module,
    response_mask: torch.Tensor,
    loss_type: str = "fkl",
    chunk_size: int = 64,
    kl_truncation_threshold: float | None = None,
    kl_truncation_patience: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """VRAM-efficient GKD loss projecting hidden states through lm_head per chunk.

    Uses activation checkpointing per chunk when gradients are enabled so peak VRAM
    in BOTH forward and backward is strictly O(B * chunk_size * V) (~150 MB on 152k vocab)
    instead of O(B * S * V). Skips chunks where `response_mask` has zero active tokens.
    """
    from torch.utils.checkpoint import checkpoint

    if student_hidden.shape[:2] != teacher_hidden.shape[:2]:
        raise ValueError(
            f"Hidden shape mismatch: student {student_hidden.shape[:2]} vs teacher {teacher_hidden.shape[:2]}"
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    batch_size, seq_len, _ = student_hidden.shape
    pred_len = seq_len - 1
    if response_mask.shape != (batch_size, pred_len):
        raise ValueError(
            f"response_mask shape {tuple(response_mask.shape)} != expected {(batch_size, pred_len)}"
        )

    mask_bool = response_mask.bool()
    use_ckpt = torch.is_grad_enabled() and (
        student_hidden.requires_grad
        or any(p.requires_grad for p in student_lm_head.parameters())
    )

    def _eval_chunk(s_h: torch.Tensor, t_h: torch.Tensor) -> torch.Tensor:
        # Project in model dtype (eliminating 1.7 GiB temporary fp32 lm_head weight copies on 16GB GPUs),
        # then immediately cast chunk logits to fp32 for exact log_softmax + KL computation.
        s_logits = student_lm_head(s_h).float()
        with torch.no_grad():
            t_logits = teacher_lm_head(t_h).float()
        return _kl_from_chunk_logits(s_logits, t_logits, loss_type=loss_type)

    kl_chunks: list[torch.Tensor] = []
    for start in range(0, pred_len, chunk_size):
        end = min(start + chunk_size, pred_len)
        chunk_mask = mask_bool[:, start:end]
        if not torch.any(chunk_mask):
            kl_chunks.append(
                student_hidden.new_zeros((batch_size, end - start), dtype=torch.float32)
            )
            continue

        s_slice = student_hidden[:, start:end, :]
        t_slice = teacher_hidden[:, start:end, :].detach()
        if use_ckpt:
            kl_chunk = checkpoint(_eval_chunk, s_slice, t_slice, use_reentrant=False)
        else:
            kl_chunk = _eval_chunk(s_slice, t_slice)
        kl_chunks.append(kl_chunk)

    token_kl = torch.cat(kl_chunks, dim=1)
    detached_kl = token_kl.detach()
    effective_mask = apply_divergence_truncation_mask(
        detached_token_kl=detached_kl,
        response_mask=mask_bool,
        threshold=kl_truncation_threshold,
        patience=kl_truncation_patience,
    )
    mask_f = effective_mask.to(dtype=torch.float32, device=token_kl.device)
    total_active = mask_f.sum().clamp_min(1.0)
    loss = (token_kl * mask_f).sum() / total_active
    return loss, detached_kl


def chunked_lm_head_ce_loss(
    student_hidden: torch.Tensor,
    student_lm_head: nn.Module,
    target_ids: torch.Tensor,
    response_mask: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """VRAM-efficient causal cross-entropy loss projecting hidden states through lm_head per chunk.

    Uses the exact same shifted response_mask (including EOS) and activation-checkpointed
    fp32 chunk projection as `chunked_lm_head_gkd_loss` for 100% CE vs GKD parity.
    """
    from torch.utils.checkpoint import checkpoint

    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    batch_size, seq_len, _ = student_hidden.shape
    pred_len = seq_len - 1
    if target_ids.shape != (batch_size, pred_len):
        raise ValueError(
            f"target_ids shape {tuple(target_ids.shape)} != expected {(batch_size, pred_len)}"
        )
    if response_mask.shape != (batch_size, pred_len):
        raise ValueError(
            f"response_mask shape {tuple(response_mask.shape)} != expected {(batch_size, pred_len)}"
        )

    mask_bool = response_mask.bool()
    use_ckpt = torch.is_grad_enabled() and (
        student_hidden.requires_grad
        or any(p.requires_grad for p in student_lm_head.parameters())
    )

    def _eval_ce_chunk(s_h: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        logits = student_lm_head(s_h).float()
        b_sz, c_len, vocab = logits.shape
        return F.cross_entropy(
            logits.reshape(b_sz * c_len, vocab),
            tgt.reshape(b_sz * c_len),
            reduction="none",
        ).reshape(b_sz, c_len)

    ce_chunks: list[torch.Tensor] = []
    for start in range(0, pred_len, chunk_size):
        end = min(start + chunk_size, pred_len)
        chunk_mask = mask_bool[:, start:end]
        if not torch.any(chunk_mask):
            ce_chunks.append(
                student_hidden.new_zeros((batch_size, end - start), dtype=torch.float32)
            )
            continue

        s_slice = student_hidden[:, start:end, :]
        t_slice = target_ids[:, start:end]
        if use_ckpt:
            ce_chunk = checkpoint(_eval_ce_chunk, s_slice, t_slice, use_reentrant=False)
        else:
            ce_chunk = _eval_ce_chunk(s_slice, t_slice)
        ce_chunks.append(ce_chunk)

    token_ce = torch.cat(ce_chunks, dim=1)
    mask_f = mask_bool.to(dtype=torch.float32, device=token_ce.device)
    total_active = mask_f.sum().clamp_min(1.0)
    loss = (token_ce * mask_f).sum() / total_active
    return loss, token_ce.detach()
