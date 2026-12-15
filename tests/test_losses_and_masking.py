"""Fast CPU checks for shifted prompt masking and chunked Forward/Reverse KL math + gradients."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from distill.losses import (
    build_shifted_response_mask,
    chunked_lm_head_gkd_loss,
    compute_gkd_loss_from_logits,
    compute_token_kl_from_logits,
)


def test_build_shifted_response_mask_exact_alignment() -> None:
    # Sequence 0: prompt_len=3 ([p0, p1, p2]), response_len=2 ([r0, r1]), 1 pad -> seq_len=5, total=6
    # Shifted indices t=0..4 predict tokens at index 1..5:
    #   t=0->p1 (F), t=1->p2 (F), t=2->r0 (T), t=3->r1 (T), t=4->pad (F)
    # Sequence 1: prompt_len=2 ([p0, p1]), response_len=4 ([r0, r1, r2, r3]), 0 pad -> seq_len=6, total=6
    #   t=0->p1 (F), t=1->r0 (T), t=2->r1 (T), t=3->r2 (T), t=4->r3 (T)
    mask = build_shifted_response_mask(
        prompt_lens=[3, 2],
        seq_lens=[5, 6],
        total_seq_len=6,
    )
    expected = torch.tensor(
        [
            [False, False, True, True, False],
            [False, True, True, True, True],
        ]
    )
    assert torch.equal(mask, expected)
    assert int(mask[0].sum()) == 2
    assert int(mask[1].sum()) == 4


def test_kl_zero_when_identical_and_asymmetry() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 8, 32)
    for kind in ("fkl", "rkl"):
        kl = compute_token_kl_from_logits(logits, logits.clone(), loss_type=kind, chunk_size=3)
        assert kl.shape == (2, 7)
        assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)

    # Distinct teacher vs student distributions -> strictly positive and FKL != RKL in general
    s_logits = torch.tensor([[[2.0, 0.0, -2.0], [1.0, 1.0, 1.0]]])
    t_logits = torch.tensor([[[0.0, 1.5, -0.5], [3.0, -1.0, -2.0]]])
    fkl = compute_token_kl_from_logits(s_logits, t_logits, loss_type="fkl", chunk_size=1)
    rkl = compute_token_kl_from_logits(s_logits, t_logits, loss_type="rkl", chunk_size=1)
    assert torch.all(fkl > 0.0)
    assert torch.all(rkl > 0.0)
    assert not torch.allclose(fkl, rkl)

    # Verify against textbook sum_v p * (log p - log q) on position 0
    p_s = F.softmax(s_logits[:, :1, :], dim=-1)
    p_t = F.softmax(t_logits[:, :1, :], dim=-1)
    expected_fkl = (p_t * (p_t.log() - p_s.log())).sum(-1)
    expected_rkl = (p_s * (p_s.log() - p_t.log())).sum(-1)
    assert torch.allclose(fkl, expected_fkl, atol=1e-6)
    assert torch.allclose(rkl, expected_rkl, atol=1e-6)


def test_reverse_kl_analytical_logit_gradient() -> None:
    torch.manual_seed(7)
    s_logits = torch.randn(1, 3, 17, dtype=torch.float32, requires_grad=True)
    t_logits = torch.randn(1, 3, 17, dtype=torch.float32)
    mask = torch.tensor([[False, True]])  # only score t=1

    loss, _ = compute_gkd_loss_from_logits(s_logits, t_logits, mask, loss_type="rkl", chunk_size=1)
    loss.backward()

    # Position t=0 was masked -> zero gradient; position t=2 is unused last token -> zero gradient
    assert torch.allclose(s_logits.grad[:, 0, :], torch.zeros(1, 17), atol=1e-7)
    assert torch.allclose(s_logits.grad[:, 2, :], torch.zeros(1, 17), atol=1e-7)

    # Analytical RKL gradient at t=1: dL/dz_S(u) = p_S(u) * ((log p_S(u) - log p_T(u)) - KL)
    with torch.no_grad():
        log_ps = F.log_softmax(s_logits[:, 1, :], dim=-1)
        log_pt = F.log_softmax(t_logits[:, 1, :], dim=-1)
        ps = log_ps.exp()
        kl_val = (ps * (log_ps - log_pt)).sum(dim=-1, keepdim=True)
        expected_grad = ps * ((log_ps - log_pt) - kl_val)

    assert torch.allclose(s_logits.grad[:, 1, :], expected_grad, atol=1e-6)


def test_chunked_lm_head_matches_unchunked_values_and_gradients() -> None:
    torch.manual_seed(42)
    bsz, seq_len, d_s, d_t, vocab = 2, 11, 16, 24, 53
    mask = build_shifted_response_mask(prompt_lens=[4, 2], seq_lens=[9, 11], total_seq_len=seq_len)

    # 1. Exact float32 equivalence (< 1e-6 on loss, hidden grads, and lm_head grads)
    for loss_type in ("fkl", "rkl"):
        s_hidden_full = torch.randn(bsz, seq_len, d_s, dtype=torch.float32, requires_grad=True)
        s_head_full = nn.Linear(d_s, vocab, bias=False, dtype=torch.float32)

        s_hidden_chunk = s_hidden_full.detach().clone().requires_grad_(True)
        s_head_chunk = nn.Linear(d_s, vocab, bias=False, dtype=torch.float32)
        s_head_chunk.load_state_dict(s_head_full.state_dict())

        t_hidden = torch.randn(bsz, seq_len, d_t, dtype=torch.float32)
        t_head = nn.Linear(d_t, vocab, bias=False, dtype=torch.float32)

        full_s_logits = s_head_full(s_hidden_full)
        with torch.no_grad():
            full_t_logits = t_head(t_hidden)
        loss_ref, _ = compute_gkd_loss_from_logits(
            full_s_logits, full_t_logits, mask, loss_type=loss_type, chunk_size=1024
        )
        loss_ref.backward()

        loss_chunked, _ = chunked_lm_head_gkd_loss(
            student_hidden=s_hidden_chunk,
            student_lm_head=s_head_chunk,
            teacher_hidden=t_hidden,
            teacher_lm_head=t_head,
            response_mask=mask,
            loss_type=loss_type,
            chunk_size=3,
        )
        loss_chunked.backward()

        assert torch.allclose(loss_ref, loss_chunked, atol=1e-6, rtol=1e-5)
        assert torch.allclose(s_hidden_full.grad, s_hidden_chunk.grad, atol=1e-6, rtol=1e-5)
        assert torch.allclose(
            s_head_full.weight.grad, s_head_chunk.weight.grad, atol=1e-6, rtol=1e-5
        )

    # 2. Native bf16 hidden states -> fp32 KL loss check
    s_bf16 = torch.randn(bsz, seq_len, d_s, dtype=torch.bfloat16, requires_grad=True)
    head_bf16 = nn.Linear(d_s, vocab, bias=False, dtype=torch.bfloat16)
    t_bf16 = torch.randn(bsz, seq_len, d_t, dtype=torch.bfloat16)
    thead_bf16 = nn.Linear(d_t, vocab, bias=False, dtype=torch.bfloat16)
    loss_bf16, _ = chunked_lm_head_gkd_loss(
        s_bf16, head_bf16, t_bf16, thead_bf16, mask, loss_type="rkl", chunk_size=3
    )
    assert loss_bf16.dtype == torch.float32
    loss_bf16.backward()
    assert s_bf16.grad is not None and torch.isfinite(s_bf16.grad).all()


def test_vocab_padding_mismatch_slicing() -> None:
    s_logits = torch.randn(1, 4, 100, requires_grad=True)
    t_logits = torch.randn(1, 4, 108)  # simulated padded teacher lm_head
    mask = torch.tensor([[False, True, True]])
    loss, token_kl = compute_gkd_loss_from_logits(s_logits, t_logits, mask, loss_type="fkl")
    loss.backward()
    assert token_kl.shape == (1, 3)
    assert s_logits.grad is not None
