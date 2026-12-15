"""CPU unit tests for Step 4 decomposition caches (Arms 3, 4, 5) and Step 6 teacher slip evaluation."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))

from build_step4_caches import stitch_arm4_token_ids
from distill.prompts import compute_prompt_hash
from distill.slips import (
    classify_teacher_continuation,
    compute_teacher_slip_token_probs,
    find_first_invalid_equation_prefix,
    parse_latex_equations,
    plant_arithmetic_slip,
)
from distill.trainer import run_gkd_training
from distill.utils import load_config, read_json, write_json, write_jsonl


# ---------------------------------------------------------------------------
# 1. LaTeX Equation Parser & Slip Planting Tests (Real 3B v2_boxed Lines)
# ---------------------------------------------------------------------------


def test_parse_latex_equations_real_3b_lines() -> None:
    text = (
        "2 \\text{ large pizzas} \\times 16 \\text{ slices per large pizza} = 32 \\text{ slices}\n"
        "2 \\text{ small pizzas} \\times 8 \\text{ slices per small pizza} = 16 \\text{ slices}\n"
        "32 \\text{ slices from large pizzas} + 16 \\text{ slices from small pizzas} = 48 \\text{ slices}\n"
        "He walks \\(4 \\text{ hours/trip} \\times 3 \\text{ trips/week} = 12 \\text{ hours/week}\\).\n"
        "Also \\frac{12 \\text{ hours}}{3} = 4 \\text{ hours}.\n"
        "Wrong equation: 7 \\times 8 = 54.\n"
    )
    eqs = parse_latex_equations(text)
    assert len(eqs) == 6
    assert [e.op for e in eqs] == ["*", "*", "+", "*", "/", "*"]
    assert [e.stated_rhs for e in eqs] == [32.0, 16.0, 48.0, 12.0, 4.0, 54.0]
    assert [e.is_valid for e in eqs] == [True, True, True, True, True, False]
    # Exact raw character span check
    for eq in eqs:
        assert text[eq.rhs_start : eq.rhs_end] == eq.rhs_raw


def test_plant_arithmetic_slip_consequential_and_post_digit_cut() -> None:
    # Equation 1 (32) is used in Equation 3 (32 + 16 = 48); Equation 2 (16) is also used.
    # Side calculation (99 - 98 = 1) is NOT used downstream and must not be chosen if require_downstream_use=True.
    resp = (
        "First: 2 \\text{ large pizzas} \\times 16 \\text{ slices} = 32 \\text{ slices}, so 32 total.\n"
        "Next: 2 \\text{ small pizzas} \\times 8 \\text{ slices} = 16 \\text{ slices}.\n"
        "Total: 32 \\text{ slices} + 16 \\text{ slices} = 48 \\text{ slices}.\n"
        "The final answer is \\boxed{48}."
    )
    slip = plant_arithmetic_slip(
        resp,
        question="How many slices?",
        slip_mode="plus_one",
        require_downstream_use=True,
        avoid_planted_collision=True,
    )
    assert slip is not None
    # Cut immediately right after planted digits -> NO trailing restated original_rhs!
    assert slip.corrupted_prefix.endswith(slip.planted_rhs)
    assert slip.clean_prefix.endswith(slip.original_rhs)
    assert "\\boxed" not in slip.corrupted_prefix
    assert slip.first_downstream_use_offset_in_suffix is not None
    assert slip.first_downstream_equation_raw is not None


def test_plant_arithmetic_slip_drops_inconsequential_and_collisions() -> None:
    # Only one intermediate equation whose RHS (10) is NEVER used as an operand later
    resp_inseq = "Side note: 5 + 5 = 10.\nAnother calc: 3 * 4 = 12.\nAnswer: \\boxed{12}."
    assert plant_arithmetic_slip(resp_inseq, require_downstream_use=True) is None

    # Collision: planted 12 + 1 = 13 already appears in the question!
    resp_col = "Step 1: 4 \\times 3 = 12.\nStep 2: 12 + 5 = 17.\n\\boxed{17}"
    assert (
        plant_arithmetic_slip(
            resp_col,
            question="She had 13 apples originally.",
            slip_mode="plus_one",
            require_downstream_use=True,
            avoid_planted_collision=True,
        )
        is None
    )
    # With plus_ten (12 + 10 = 22), no collision -> eligible!
    slip_ten = plant_arithmetic_slip(
        resp_col,
        question="She had 13 apples originally.",
        slip_mode="plus_ten",
        require_downstream_use=True,
        avoid_planted_collision=True,
    )
    assert slip_ten is not None
    assert slip_ten.planted_rhs == "22"


def test_classify_teacher_continuation_first_reference_and_outcomes() -> None:
    prefix = "Step 1: 4 \\times 3 = 13"
    # Case 1: Teacher carries on using 13 -> wrong final answer 18
    c_carried = " hours.\nStep 2: 13 + 5 = 18.\nTherefore \\boxed{18}."
    res1 = classify_teacher_continuation(prefix, c_carried, gold_answer="17", original_rhs_val=12.0, planted_rhs_val=13.0)
    assert res1["correct_gold"] is False
    assert res1["first_ref"] == "uses_planted"
    assert res1["outcome"] == "carried_on_wrong"

    # Case 2: Teacher explicitly self-corrects back to 12 -> right final answer 17
    c_fix = " hours. Wait, 4 * 3 = 12, not 13. So 12 + 5 = 17.\n\\boxed{17}"
    res2 = classify_teacher_continuation(prefix, c_fix, gold_answer="17", original_rhs_val=12.0, planted_rhs_val=13.0)
    assert res2["correct_gold"] is True
    assert res2["explicit_self_correction"] is True
    assert res2["outcome"] == "corrected_explicit"

    # Case 3: Silent recovery using 12 -> right final answer 17
    c_silent = " hours.\nNext, 12 + 5 = 17.\n\\boxed{17}"
    res3 = classify_teacher_continuation(prefix, c_silent, gold_answer="17", original_rhs_val=12.0, planted_rhs_val=13.0)
    assert res3["correct_gold"] is True
    assert res3["first_ref"] == "uses_original"
    assert res3["outcome"] == "corrected_silent"


def test_find_first_invalid_equation_prefix() -> None:
    bad_student = "First: 3 * 4 = 12.\nSecond: 12 + 9 = 20.\nTotal: 20 * 2 = 40.\n\\boxed{40}"
    found = find_first_invalid_equation_prefix(bad_student)
    assert found is not None
    pref, eq = found
    assert pref.endswith("12 + 9 = 20")
    assert eq.stated_rhs == 20.0
    assert eq.expected_rhs == 21.0


def test_audit_regressions_percent_chained_comma_decimal_and_flags() -> None:
    # Audit #11 & #16e: percent lines & chained expressions must be skipped (not falsely invalid!)
    assert parse_latex_equations("20\\% \\times 50 = 10") == []
    assert parse_latex_equations("20% * 50 = 10") == []
    assert parse_latex_equations("3 + 4 + 5 = 12") == []
    assert plant_arithmetic_slip("No equations at all here. Final answer \\boxed{5}.") is None

    # Audit #16c: comma and decimal perturbation preservation
    r_comma = "Step 1: 1,000 + 999 = 1,999.\nStep 2: 1,999 + 500 = 2,499.\n\\boxed{2499}"
    s_comma = plant_arithmetic_slip(r_comma, slip_mode="plus_one", require_downstream_use=True)
    assert s_comma is not None and s_comma.original_rhs == "1,999" and s_comma.planted_rhs == "2,000"

    r_dec = "Step 1: 1.25 + 1.25 = 2.50.\nStep 2: 2.50 * 4 = 10.00.\n\\boxed{10}"
    s_dec = plant_arithmetic_slip(r_dec, slip_mode="plus_one", require_downstream_use=True)
    assert s_dec is not None and s_dec.original_rhs == "2.50" and s_dec.planted_rhs == "3.50"

    # Audit #2 & #3: flags for c_value_in_question and orig_rhs_in_prefix_before_slip
    r_pre = "She earns 12 dollars.\n\\[ 4 \\times 3 = 12 \\]\nThen 12 + 5 = 17.\n\\boxed{17}"
    s_pre = plant_arithmetic_slip(r_pre, question="How much?", slip_mode="plus_one", require_downstream_use=True)
    assert s_pre is not None
    assert s_pre.orig_rhs_in_prefix_before_slip is True
    assert s_pre.is_clean_denominator is False

    # Audit #12: truncated continuation with no answer must be unparsed, NOT pick up a number from prefix
    res_trunc = classify_teacher_continuation(
        prefix="So the answer is 13",
        continuation=" and next we compute",
        gold_answer="13",
        original_rhs_val=12.0,
        planted_rhs_val=13.0,
        truncated=True,
    )
    assert res_trunc["outcome"] == "unparsed"
    assert res_trunc["correct_gold"] is False


def test_stitch_arm4_token_ids() -> None:
    clean = [10, 20, 30, 1, 2]
    corr = [10, 20, 30, 1, 3]
    gen = [40, 50, 99]
    full, slip_start = stitch_arm4_token_ids(clean, corr, gen)
    assert full == [10, 20, 30, 1, 3, 40, 50, 99]
    assert slip_start == 4


# ---------------------------------------------------------------------------
# 2. Tiny Model Helpers for Trainer Multi-Epoch Cache & Token-Prob Tests
# ---------------------------------------------------------------------------


class _CharTokenizer:
    eos_token_id = 1
    pad_token_id = 0
    vocab_size = 64
    all_special_ids = [0, 1]

    def __len__(self) -> int:
        return self.vocab_size

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [f"{m['role']}:{m['content']}" for m in messages]
        return "|".join(parts) + "|assistant:"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [2 + (ord(ch) % 60) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(32 + (i % 60)) for i in ids if not (skip_special_tokens and i in (0, 1)))


class _TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.proj = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        class _Out:
            pass

        out = _Out()
        out.logits = self.proj(self.emb(input_ids))
        return out


def test_compute_teacher_slip_token_probs() -> None:
    tok = _CharTokenizer()
    model = _TinyLM(vocab_size=64)
    resp = "Step 1: 4 * 3 = 12.\nStep 2: 12 + 5 = 17.\n\\boxed{17}"
    slip = plant_arithmetic_slip(resp, slip_mode="plus_one", require_downstream_use=True)
    assert slip is not None
    res = compute_teacher_slip_token_probs(model, tok, "Q: test", slip, torch.device("cpu"))
    assert res is not None
    assert 0.0 <= res["prob_orig"] <= 1.0
    assert 0.0 <= res["prob_planted"] <= 1.0
    assert res["orig_diff_token_id"] != res["plant_diff_token_id"]


def test_trainer_epoch_response_cache_3ep_and_1ep_parity_and_guards(tmp_path: Path) -> None:
    cfg = load_config("configs/step4/arm3_teacher_sampled.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["paths"]["outputs_dir"] = str(tmp_path / "outputs")
    cfg["paths"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    cfg["train"]["per_device_batch_size"] = 2
    cfg["train"]["grad_accum_steps"] = 2  # effective bsz = 4 -> 2 steps/epoch -> 6 steps for 3 epochs
    cfg["train"]["epochs"] = 3
    cfg["train"]["max_seq_len"] = 256
    cfg["train"]["gradient_checkpointing"] = False

    phash = compute_prompt_hash(cfg)
    train_rows = [
        {
            "id": f"train_{i}",
            "index": i,
            "question": f"What is {i} + 1?",
            "gold_answer": str(i + 1),
            "response": f"Answer \\boxed{{{i + 1}}}",
            "token_ids": [10 + i, 11 + i, 1],
            "correct": True,
            "truncated": False,
            "prompt_hash": phash,
        }
        for i in range(8)
    ]

    # Build a 3-epoch cache where each epoch has distinct token lengths so we prove substitution happens!
    ep3_dir = tmp_path / "arm3_cache"
    ep3_dir.mkdir()
    ep3_file = ep3_dir / "cache.jsonl"
    ep3_rows = []
    for ep in range(3):
        for r in train_rows:
            ep3_rows.append(
                {
                    "id": r["id"],
                    "epoch_idx": ep,
                    "response": f"ep{ep} " + r["response"],
                    "token_ids": [20 + ep] * (3 + ep) + [1],
                    "truncated": False,
                    "prompt_hash": phash,
                }
            )
    write_jsonl(ep3_file, ep3_rows)
    from distill.trainer import _sha256_file

    ep3_sha = _sha256_file(ep3_file)
    write_json(
        ep3_file.with_suffix(".meta.json"),
        {"mode": "arm3_teacher_sampled", "seed": 42, "cache_sha256": ep3_sha, "prompt_hash": phash},
    )

    cfg["paths"]["epoch_response_cache_file"] = str(ep3_file)
    run_dir = tmp_path / "outputs" / "test_arm3_3ep"
    run_dir.mkdir(parents=True)

    tok = _CharTokenizer()
    student = _TinyLM()
    teacher = _TinyLM()
    metrics = run_gkd_training(
        cfg=cfg,
        run_dir=run_dir,
        run_name="test_arm3_3ep",
        student=student,
        teacher=teacher,
        tokenizer=tok,
        device=torch.device("cpu"),
        train_rows=train_rows,
        cache_stats={"selected_count": len(train_rows)},
        smoke=False,
    )
    assert metrics["completed_steps"] == 6
    assert metrics["target_steps"] == 6
    assert metrics["epoch_response_cache_epochs"] == 3
    assert metrics["epoch_response_cache_sha256"] is not None
    assert len(metrics["epoch_response_cache_sha256"]) == 64
    assert metrics["epoch_response_cache_meta"]["mode"] == "arm3_teacher_sampled"
    assert metrics["over_max_seq_len_count"] == 0

    # Verify mean_resp_token_len actually changed across epochs (ep0=4, ep1=5, ep2=6)!
    log_rows = [read_json_line for read_json_line in (run_dir / "train_log.jsonl").read_text().splitlines() if read_json_line.strip()]
    import json

    parsed_logs = [json.loads(x) for x in log_rows]
    assert parsed_logs[0]["mean_resp_token_len"] == 4.0
    assert parsed_logs[-1]["mean_resp_token_len"] == 6.0

    # 1-epoch cache (Arm 4 style) should run exact same 6 optimizer steps across 3 epochs and reuse ep-0 len=4 every epoch
    ep1_file = tmp_path / "arm4_cache.jsonl"
    write_jsonl(ep1_file, [r for r in ep3_rows if r["epoch_idx"] == 0])
    ep1_sha = _sha256_file(ep1_file)
    write_json(
        ep1_file.with_suffix(".meta.json"),
        {"mode": "arm4_teacher_slipped", "seed": 42, "cache_sha256": ep1_sha, "prompt_hash": phash},
    )
    cfg_ep1 = copy.deepcopy(cfg)
    cfg_ep1["paths"]["epoch_response_cache_file"] = str(ep1_file)
    cfg_ep1["train"]["expected_cache_mode"] = "arm4_teacher_slipped"
    run_dir1 = tmp_path / "outputs" / "test_arm4_1ep"
    run_dir1.mkdir(parents=True)
    m1 = run_gkd_training(
        cfg=cfg_ep1,
        run_dir=run_dir1,
        run_name="test_arm4_1ep",
        student=_TinyLM(),
        teacher=teacher,
        tokenizer=tok,
        device=torch.device("cpu"),
        train_rows=train_rows,
        cache_stats={"selected_count": len(train_rows)},
        smoke=False,
    )
    assert m1["completed_steps"] == 6
    assert m1["epoch_response_cache_epochs"] == 1
    logs_ep1 = [json.loads(x) for x in (run_dir1 / "train_log.jsonl").read_text().splitlines() if x.strip()]
    assert all(r["mean_resp_token_len"] == 4.0 for r in logs_ep1)

    # Guard 4: reject loss_type == "ce" with epoch_response_cache_file (Audit #16a)
    cfg_ce = copy.deepcopy(cfg)
    cfg_ce["loss_type"] = "ce"
    with pytest.raises(ValueError, match="loss_type != 'ce'"):
        run_gkd_training(
            cfg=cfg_ce,
            run_dir=run_dir1,
            run_name="bad_ce",
            student=_TinyLM(),
            teacher=None,
            tokenizer=tok,
            device=torch.device("cpu"),
            train_rows=train_rows,
            cache_stats={"selected_count": len(train_rows)},
            smoke=False,
        )

    # Guard 5: reject expected_cache_mode mismatch & require_cache_seed_match mismatch (Audit #5)
    cfg_mode = copy.deepcopy(cfg)
    cfg_mode["train"]["expected_cache_mode"] = "arm5_student_early"
    with pytest.raises(ValueError, match="Cache mode mismatch"):
        run_gkd_training(
            cfg=cfg_mode,
            run_dir=run_dir1,
            run_name="bad_mode",
            student=_TinyLM(),
            teacher=teacher,
            tokenizer=tok,
            device=torch.device("cpu"),
            train_rows=train_rows,
            cache_stats={"selected_count": len(train_rows)},
            smoke=False,
        )

    cfg_seed_mm = copy.deepcopy(cfg)
    cfg_seed_mm["seed"] = 43
    cfg_seed_mm["train"]["require_cache_seed_match"] = True
    with pytest.raises(ValueError, match="Per-seed cache mismatch"):
        run_gkd_training(
            cfg=cfg_seed_mm,
            run_dir=run_dir1,
            run_name="bad_seed",
            student=_TinyLM(),
            teacher=teacher,
            tokenizer=tok,
            device=torch.device("cpu"),
            train_rows=train_rows,
            cache_stats={"selected_count": len(train_rows)},
            smoke=False,
        )

    # Guard 6: reject sidecar SHA-256 mismatch (Audit #4)
    bad_meta_file = tmp_path / "bad_meta_cache.jsonl"
    write_jsonl(bad_meta_file, [r for r in ep3_rows if r["epoch_idx"] == 0])
    write_json(
        bad_meta_file.with_suffix(".meta.json"),
        {"mode": "arm3_teacher_sampled", "seed": 42, "cache_sha256": "deadbeef" * 8, "prompt_hash": phash},
    )
    cfg_bm = copy.deepcopy(cfg)
    cfg_bm["paths"]["epoch_response_cache_file"] = str(bad_meta_file)
    with pytest.raises(ValueError, match="Sidecar metadata SHA-256 mismatch"):
        run_gkd_training(
            cfg=cfg_bm,
            run_dir=run_dir1,
            run_name="bad_meta",
            student=_TinyLM(),
            teacher=teacher,
            tokenizer=tok,
            device=torch.device("cpu"),
            train_rows=train_rows,
            cache_stats={"selected_count": len(train_rows)},
            smoke=False,
        )

    # Null cache path (Arm 2 unchanged, Audit #16b)
    cfg_null = copy.deepcopy(cfg)
    cfg_null["paths"]["epoch_response_cache_file"] = None
    run_dir2 = tmp_path / "outputs" / "test_arm2_null"
    run_dir2.mkdir(parents=True)
    m2 = run_gkd_training(
        cfg=cfg_null,
        run_dir=run_dir2,
        run_name="test_arm2_null",
        student=_TinyLM(),
        teacher=teacher,
        tokenizer=tok,
        device=torch.device("cpu"),
        train_rows=train_rows,
        cache_stats={"selected_count": len(train_rows)},
        smoke=False,
    )
    assert m2["completed_steps"] == 6
    assert m2["epoch_response_cache_file"] is None
    assert m2["epoch_response_cache_sha256"] is None

    # Guard 1: reject missing ID
    bad_id_file = tmp_path / "bad_ids.jsonl"
    write_jsonl(bad_id_file, [r for r in ep3_rows if not (r["epoch_idx"] == 0 and r["id"] == "train_0")])
    cfg_bad = copy.deepcopy(cfg)
    cfg_bad["paths"]["epoch_response_cache_file"] = str(bad_id_file)
    with pytest.raises(ValueError, match="ID set mismatch"):
        run_gkd_training(
            cfg=cfg_bad,
            run_dir=run_dir1,
            run_name="bad_ids",
            student=_TinyLM(),
            teacher=teacher,
            tokenizer=tok,
            device=torch.device("cpu"),
            train_rows=train_rows,
            cache_stats={"selected_count": len(train_rows)},
            smoke=False,
        )

    # Guard 2: reject lambda_on_policy > 0 with epoch_response_cache_file
    cfg_on = copy.deepcopy(cfg)
    cfg_on["lambda_on_policy"] = 1.0
    with pytest.raises(ValueError, match="lambda_on_policy == 0.0"):
        run_gkd_training(
            cfg=cfg_on,
            run_dir=run_dir1,
            run_name="bad_lam",
            student=_TinyLM(),
            teacher=teacher,
            tokenizer=tok,
            device=torch.device("cpu"),
            train_rows=train_rows,
            cache_stats={"selected_count": len(train_rows)},
            smoke=False,
        )

    # Guard 3: reject prompt_hash mismatch
    bad_hash_file = tmp_path / "bad_hash.jsonl"
    bad_hash_rows = [dict(r, prompt_hash="0" * 64) for r in ep3_rows if r["epoch_idx"] == 0]
    write_jsonl(bad_hash_file, bad_hash_rows)
    cfg_bh = copy.deepcopy(cfg)
    cfg_bh["paths"]["epoch_response_cache_file"] = str(bad_hash_file)
    with pytest.raises(ValueError, match="Prompt hash mismatch"):
        run_gkd_training(
            cfg=cfg_bh,
            run_dir=run_dir1,
            run_name="bad_hash",
            student=_TinyLM(),
            teacher=teacher,
            tokenizer=tok,
            device=torch.device("cpu"),
            train_rows=train_rows,
            cache_stats={"selected_count": len(train_rows)},
            smoke=False,
        )
