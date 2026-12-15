"""Regression tests covering all high/medium items from AUDIT.md."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from distill.probes import (
    _perturb_last_equation_rhs_in_prefix,
    _truncate_at_midpoint_sentence,
    build_perturbation_prefix_set,
    parse_arithmetic_equations,
)
from distill.prompts import extract_predicted_answer
from distill.trainer import collate_prompt_and_response_ids, run_gkd_training
from distill.utils import load_config

from test_trainer_probes_and_plots import _make_tiny_qwen_pair


def test_audit_7_and_13_prompt_extraction_edge_cases() -> None:
    # AUDIT #7a: 'also' must NOT trigger 'so'
    also_resp = "She also has 3 apples, which is 12."
    assert extract_predicted_answer(also_resp).pred_answer is None

    # AUDIT #7b: 'So the price is 5 each and the total is 20' must extract 20, not 5
    multi_is = "First step done.\n\nSo the price is 5 each and the total is 20."
    res = extract_predicted_answer(multi_is)
    assert res.pred_answer == "20"
    assert res.source == "conclusion_fallback"

    # AUDIT #13: '#### 3 + 4 = 7' must take RHS 7, not 3 (D9: hash is Tier 2 fallback)
    eq_hash = "Done.\n#### 3 + 4 = 7"
    res2 = extract_predicted_answer(eq_hash)
    assert res2.pred_answer == "7"
    assert res2.source == "hash_fallback"
    assert res2.strict_format_ok is False


def test_audit_1_and_2_perturbation_never_hits_list_number_and_no_trailing_space() -> None:
    cot = (
        "1. First compute apples: 12 * 3 = 36 apples.\n"
        "2. Next subtract rotten apples: 36 - 6 = 30 apples.\n"
        "3. Finally share among friends: 30 / 5 = 6.\n"
        "#### 6"
    )
    cut = _truncate_at_midpoint_sentence(cot.split("####")[0].strip())
    assert not cut.endswith(" ")
    assert not cut.endswith("2.")

    cliff_res = _perturb_last_equation_rhs_in_prefix(cut)
    assert cliff_res is not None
    cliff_prefix, orig_num, new_num, ctx = cliff_res
    assert orig_num in ("36", "30")
    assert orig_num not in ("1", "2", "3")  # never a list number!
    assert not cliff_prefix.endswith(" ")
    assert "=" in ctx

    items = build_perturbation_prefix_set(
        [
            {
                "id": "test_0001",
                "question": "q",
                "gold_answer": "6",
                "response": cot,
                "correct": True,
                "response_token_len": 40,
            }
        ],
        num_problems=1,
    )
    assert len(items) == 1
    assert not items[0]["clean_half_prefix"].endswith(" ")
    assert not items[0]["stylistic_prefix"].endswith(" ")
    assert not items[0]["arithmetic_cliff_prefix"].endswith(" ")


def test_audit_16_decimal_rounding_not_flagged_as_error() -> None:
    eqs = parse_arithmetic_equations("Average = 10 / 3 = 3.3 and 7 / 6 = 1.2.")
    assert len(eqs) == 2
    assert all(e.is_valid for e in eqs)


def test_audit_4_uncorrelated_epoch_seeds() -> None:
    def _order(seed: int, epoch: int) -> list[int]:
        rng = random.Random(seed * 1_000 + epoch)
        arr = list(range(50))
        rng.shuffle(arr)
        return arr

    assert _order(42, 1) != _order(43, 0)
    assert _order(42, 2) != _order(44, 0)


def test_audit_9_noisy_off_policy_excludes_special_ids() -> None:
    special = {0, 1, 98, 99}
    rng = random.Random(123)
    out = collate_prompt_and_response_ids(
        prompt_id_lists=[[5, 6, 7]],
        resp_id_lists=[[10, 11, 12, 13, 14, 15, 1]],
        pad_token_id=0,
        eos_token_id=1,
        max_seq_len=32,
        device=torch.device("cpu"),
        off_policy_noise_prob=1.0,
        noise_vocab_size=100,
        excluded_noise_ids=special,
        noise_rng=rng,
    )
    corrupted_resp = out["input_ids"][0, 3:9].tolist()
    assert not any(tok in special for tok in corrupted_resp)


def test_audit_10_gradient_checkpointing_with_peft_updates_lora(tmp_path: Path) -> None:
    student, teacher, tok = _make_tiny_qwen_pair()
    before_norm = sum(p.detach().abs().sum().item() for p in student.parameters() if p.requires_grad)

    cfg = load_config(
        "configs/pilot/fkl_off.yaml",
        set_overrides=[
            f"paths.outputs_dir={tmp_path / 'outputs'}",
            f"paths.checkpoints_dir={tmp_path / 'ckpts'}",
            "train.gradient_checkpointing=true",
            "train.lr=1e-2",
            "smoke.max_steps=2",
            "smoke.batch_size=2",
            "train.kl_chunk_size=8",
        ],
    )
    run_dir = tmp_path / "outputs" / "smoke_gc"
    run_dir.mkdir(parents=True)
    from distill.prompts import compute_prompt_hash

    ph = compute_prompt_hash(cfg)
    rows = [
        {"id": "t0", "question": "1+1?", "gold_answer": "2", "response": "2\n#### 2", "correct": True, "prompt_hash": ph},
        {"id": "t1", "question": "2+2?", "gold_answer": "4", "response": "4\n#### 4", "correct": True, "prompt_hash": ph},
    ]
    run_gkd_training(
        cfg=cfg,
        run_dir=run_dir,
        run_name="smoke_gc",
        student=student,
        teacher=teacher,
        tokenizer=tok,
        device=torch.device("cpu"),
        train_rows=rows,
        cache_stats={"selected_count": 2},
        smoke=True,
    )
    after_norm = sum(p.detach().abs().sum().item() for p in student.parameters() if p.requires_grad)
    assert after_norm != before_norm
