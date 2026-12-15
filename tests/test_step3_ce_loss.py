"""CPU unit tests for Step 3: chunked CE loss parity, EOS masking parity, teacher=None training, and group stats."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill.losses import (
    build_shifted_response_mask,
    chunked_lm_head_ce_loss,
    chunked_lm_head_gkd_loss,
)
from distill.prompts import compute_prompt_hash
from distill.stats import compare_eval_groups
from distill.trainer import collate_prompt_and_response_ids, run_gkd_training
from distill.utils import load_config
from test_trainer_probes_and_plots import _make_tiny_qwen_pair


def test_chunked_lm_head_ce_matches_unchunked_value_and_grads() -> None:
    torch.manual_seed(7)
    bsz, seq_len, hidden, vocab = 2, 14, 16, 64  # pred_len=13, chunk_size=5 -> partial last chunk (3)
    h_ref = torch.randn(bsz, seq_len, hidden, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)

    head_ref = nn.Linear(hidden, vocab, bias=False)
    head_chk = nn.Linear(hidden, vocab, bias=False)
    head_chk.load_state_dict(head_ref.state_dict())

    target_ids = torch.randint(0, vocab, (bsz, seq_len - 1))
    rmask = build_shifted_response_mask(prompt_lens=[4, 6], seq_lens=[14, 11], total_seq_len=seq_len)

    # Reference unchunked CE over response positions
    logits_ref = head_ref(h_ref[:, :-1, :]).float()
    tok_ce_ref = F.cross_entropy(
        logits_ref.reshape(-1, vocab),
        target_ids.reshape(-1),
        reduction="none",
    ).reshape(bsz, seq_len - 1)
    mask_f = rmask.float()
    loss_ref = (tok_ce_ref * mask_f).sum() / mask_f.sum()
    loss_ref.backward()

    loss_chk, detached_ce = chunked_lm_head_ce_loss(
        student_hidden=h_chk,
        student_lm_head=head_chk,
        target_ids=target_ids,
        response_mask=rmask,
        chunk_size=5,
    )
    loss_chk.backward()

    assert torch.allclose(loss_chk, loss_ref, atol=1e-5)
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=1e-5)
    assert torch.allclose(head_chk.weight.grad, head_ref.weight.grad, atol=1e-5)
    assert torch.allclose(detached_ce[rmask], tok_ce_ref.detach()[rmask], atol=1e-5)


def test_ce_and_fkl_score_exact_same_response_positions_including_eos() -> None:
    """Verify CE and FKL share the exact same response_mask (including EOS token)."""
    eos_id = 1
    col = collate_prompt_and_response_ids(
        prompt_id_lists=[[10, 11, 12], [20, 21]],
        resp_id_lists=[[30, 31, eos_id], [40, eos_id]],
        pad_token_id=0,
        eos_token_id=eos_id,
        max_seq_len=16,
        device=torch.device("cpu"),
    )
    rmask = col["response_mask"]
    target_ids = col["input_ids"][:, 1:]
    # Sequence 0: prompt len=3, resp=[30, 31, 1] -> active targets are [30, 31, 1]
    assert target_ids[0][rmask[0]].tolist() == [30, 31, eos_id]
    # Sequence 1: prompt len=2, resp=[40, 1] -> active targets are [40, 1]
    assert target_ids[1][rmask[1]].tolist() == [40, eos_id]

    # Pass a peaked one-hot teacher directly into production chunked_lm_head_gkd_loss
    torch.manual_seed(0)
    bsz, seq_len = col["input_ids"].shape
    hidden, vocab = 8, 64
    s_h = torch.randn(bsz, seq_len, hidden)
    s_head = nn.Linear(hidden, vocab, bias=False)
    ce_loss, _ = chunked_lm_head_ce_loss(s_h, s_head, target_ids, rmask, chunk_size=2)

    t_h = torch.full((bsz, seq_len, vocab), -80.0)
    t_h[:, :-1, :].scatter_(2, target_ids.unsqueeze(-1), 80.0)
    t_head = nn.Identity()
    fkl_loss, _ = chunked_lm_head_gkd_loss(
        student_hidden=s_h,
        student_lm_head=s_head,
        teacher_hidden=t_h,
        teacher_lm_head=t_head,
        response_mask=rmask,
        loss_type="fkl",
        chunk_size=2,
    )
    assert torch.allclose(ce_loss, fkl_loss, atol=1e-4)


def test_end_to_end_ce_training_without_teacher_and_on_policy_guard(tmp_path: Path) -> None:
    student, _, tok = _make_tiny_qwen_pair()
    before_norm = sum(p.detach().abs().sum().item() for p in student.parameters() if p.requires_grad)

    cfg = load_config(
        "configs/step3/ce_off_0.5b.yaml",
        set_overrides=[
            f"paths.outputs_dir={tmp_path / 'outputs'}",
            f"paths.checkpoints_dir={tmp_path / 'ckpts'}",
            "train.lr=1e-2",
            "smoke.max_steps=2",
            "smoke.batch_size=2",
            "train.kl_chunk_size=8",
        ],
    )
    ph = compute_prompt_hash(cfg)
    rows = [
        {"id": f"train_{i:04d}", "question": f"What is {i} + 2?", "gold_answer": str(i + 2), "response": f"\\boxed{{{i + 2}}}", "correct": True, "truncated": False, "prompt_hash": ph}
        for i in range(4)
    ]
    run_dir = tmp_path / "outputs" / "smoke_ce_test"
    run_dir.mkdir(parents=True)

    summary = run_gkd_training(
        cfg=cfg,
        run_dir=run_dir,
        run_name="smoke_ce_test",
        student=student,
        teacher=None,
        tokenizer=tok,
        device=torch.device("cpu"),
        train_rows=rows,
        cache_stats={"selected_count": 4},
        smoke=True,
    )
    assert summary["loss_type"] == "ce"
    assert summary["completed_steps"] == 2
    assert summary["final_adapter_path"] is not None
    adapter_dir = Path(summary["final_adapter_path"])
    assert (adapter_dir / "adapter_config.json").exists()
    assert (adapter_dir / "adapter_model.safetensors").exists()
    after_norm = sum(p.detach().abs().sum().item() for p in student.parameters() if p.requires_grad)
    assert after_norm != before_norm

    # Verify CE vs FKL same-seed step/token parity
    from distill.utils import read_jsonl

    s_fkl, t_fkl, tok_fkl = _make_tiny_qwen_pair()
    cfg_fkl = load_config(
        "configs/step3/fkl_off_0.5b.yaml",
        set_overrides=[
            f"paths.outputs_dir={tmp_path / 'outputs'}",
            f"paths.checkpoints_dir={tmp_path / 'ckpts'}",
            "train.lr=1e-2",
            "smoke.max_steps=2",
            "smoke.batch_size=2",
            "train.kl_chunk_size=8",
        ],
    )
    fkl_dir = tmp_path / "outputs" / "smoke_fkl_parity"
    fkl_dir.mkdir(parents=True)
    fkl_summary = run_gkd_training(cfg_fkl, fkl_dir, "smoke_fkl_parity", s_fkl, t_fkl, tok_fkl, torch.device("cpu"), rows, {"selected_count": 4}, smoke=True)
    ce_logs = read_jsonl(run_dir / "train_log.jsonl")
    fkl_logs = read_jsonl(fkl_dir / "train_log.jsonl")
    assert fkl_summary["target_steps"] == summary["target_steps"]
    assert [r["active_tokens"] for r in ce_logs] == [r["active_tokens"] for r in fkl_logs]
    assert [r["mean_resp_token_len"] for r in ce_logs] == [r["mean_resp_token_len"] for r in fkl_logs]

    # Reject lambda_on_policy > 0 with loss_type='ce'
    cfg_bad = load_config("configs/step3/ce_off_0.5b.yaml", set_overrides=["lambda_on_policy=1.0"])
    with pytest.raises(ValueError, match="strictly off-policy"):
        run_gkd_training(cfg_bad, run_dir, "smoke_ce_bad", student, None, tok, torch.device("cpu"), rows, {}, smoke=True)


def test_compare_eval_groups_includes_base_parseable_subset() -> None:
    base = [
        {"id": f"test_{i:04d}", "pred_answer": "5" if i < 10 else None, "correct": i < 3, "strict_format_ok": i < 3}
        for i in range(12)
    ]
    distilled = [
        {"id": f"test_{i:04d}", "pred_answer": "5", "correct": i < 9, "strict_format_ok": i < 9}
        for i in range(12)
    ]
    res = compare_eval_groups([base], [distilled, distilled, distilled], num_resamples=1000, seed=42)
    assert res["excludes_zero"] is True
    assert res["base_parseable"]["n"] == 10
    assert res["base_parseable"]["delta"] == pytest.approx(0.6)
    assert res["base_parseable"]["excludes_zero"] is True
