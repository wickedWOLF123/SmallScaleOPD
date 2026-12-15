"""CPU unit tests for Step 5a: Stationary Chained-Arithmetic Task, Scorer, Trainer Guard, D3 & Step 6."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import GPT2Config, GPT2LMHeadModel

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from distill.chained_arith import (
    CHAINED_PRESETS,
    classify_chained_slip_continuation,
    compare_chained_arms,
    compare_interaction_contrast,
    compute_mean_token_entropy,
    compute_position_stationarity_stats,
    compute_split_fingerprint,
    default_split_specs,
    generate_chained_splits,
    plant_chained_slip,
    score_chained_response,
    score_chained_slip_teacher_probs,
    score_teacher_forced_steps_batch,
    summarize_chained_eval_records,
    task_tag_for_preset,
)
from distill.prompts import answers_match, compute_prompt_hash, extract_predicted_answer, render_prompt
from distill.trainer import load_training_dataset_for_gkd, run_gkd_training, unwrap_backbone_and_head
from distill.utils import load_config, write_jsonl


class _AsciiCharTokenizer:
    """Deterministic ASCII character-level tokenizer for fast CPU tests."""

    def __init__(self) -> None:
        self.vocab_size = 128
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.all_special_ids = [0, 1]
        self.padding_side = "left"
        self.chat_template = None

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(127, max(2, ord(ch))) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i in (0, 1):
                continue
            out.append(chr(int(i)))
        return "".join(out)

    def __call__(self, texts: Any, return_tensors: str | None = None, padding: bool = False, **kwargs: Any) -> dict[str, Any]:
        if isinstance(texts, str):
            ids = self.encode(texts)
            if kwargs.get("return_offsets_mapping"):
                offsets = [(i, i + 1) for i in range(len(ids))]
                return {"input_ids": ids, "offset_mapping": offsets}
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([ids], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                }
            return {"input_ids": ids}
        encoded = [self.encode(t) for t in texts]
        max_len = max(len(x) for x in encoded)
        padded, masks = [], []
        for x in encoded:
            pad_n = max_len - len(x)
            padded.append([0] * pad_n + x)
            masks.append([0] * pad_n + [1] * len(x))
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


def _tiny_gpt2_and_tok(seed: int = 0) -> tuple[GPT2LMHeadModel, _AsciiCharTokenizer]:
    torch.manual_seed(seed)
    tok = _AsciiCharTokenizer()
    cfg = GPT2Config(
        vocab_size=tok.vocab_size,
        n_positions=2048,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = GPT2LMHeadModel(cfg)
    return model, tok


def test_split_determinism_and_global_dedup() -> None:
    specs_a = default_split_specs(
        calib_per_k=10, dev_per_k=15, train_per_k=20, eval_per_k=25, sft_teacher_per_k=30, eval_extrap_n=10
    )
    splits_1 = generate_chained_splits("add_sub_3d_2d", specs_a, base_seed=2026)
    splits_2 = generate_chained_splits("add_sub_3d_2d", specs_a, base_seed=2026)

    for sname in specs_a:
        assert compute_split_fingerprint(splits_1[sname]) == compute_split_fingerprint(splits_2[sname])

    # Global deduplication across ALL 6 splits
    seen = set()
    for sname, rows in splits_1.items():
        for r in rows:
            assert r["task"] == "chained_arith:add_sub_3d_2d"
            key = (r["start_value"], tuple((op, val) for op, val in r["ops"]))
            assert key not in seen, f"Overlap found in {sname}: {r['id']}"
            seen.add(key)

    # Canonical held-out-first order: changing train/sft_teacher sizes MUST NOT alter eval/dev/calib
    specs_b = default_split_specs(
        calib_per_k=10, dev_per_k=15, train_per_k=50, eval_per_k=25, sft_teacher_per_k=60, eval_extrap_n=10
    )
    splits_b = generate_chained_splits("add_sub_3d_2d", specs_b, base_seed=2026)
    for heldout in ("eval", "eval_extrap", "dev", "calib"):
        assert compute_split_fingerprint(splits_1[heldout]) == compute_split_fingerprint(splits_b[heldout])


@pytest.mark.parametrize("preset", list(CHAINED_PRESETS.keys()))
def test_positional_stationarity_all_presets(preset: str) -> None:
    """Verify: step 1, step 8, and step 16 match on op-mix, operand mean, carry rate, digits."""
    splits = generate_chained_splits(preset, {"calib": {16: 1200}}, base_seed=777)
    stats = compute_position_stationarity_stats(splits["calib"], k=16)["positions"]

    p1, p8, p16 = stats["1"], stats["8"], stats["16"]
    for op in ("+", "-", "*"):
        assert abs(p1["op_mix"][op] - p16["op_mix"][op]) < 0.06, f"{preset} op {op} drift: {p1} vs {p16}"
        assert abs(p1["op_mix"][op] - p8["op_mix"][op]) < 0.06
    assert abs(p1["carry_or_borrow_rate"] - p16["carry_or_borrow_rate"]) < 0.06
    assert abs(p1["mean_state_digits"] - p16["mean_state_digits"]) < 0.06
    assert abs(p1["mean_result_digits"] - p16["mean_result_digits"]) < 0.06
    # Operand mean relative tolerance (within ~8% of range)
    tol = max(4.0, 0.08 * p1["operand_mean"])
    assert abs(p1["operand_mean"] - p16["operand_mean"]) < tol


def test_negative_boxed_answers_match_frozen() -> None:
    """Verify: frozen extract_predicted_answer & answers_match handle negative values."""
    ext1 = extract_predicted_answer("Step 1: 5 - 17 = -12\nFinal answer: \\boxed{-12}")
    assert ext1.strict_format_ok is True
    assert ext1.pred_answer == "-12"
    assert answers_match(ext1.pred_answer, "-12") is True
    assert answers_match(ext1.pred_answer, "12") is False

    ext2 = extract_predicted_answer("Final answer: \\boxed{-1,234}")
    assert ext2.strict_format_ok is True
    assert answers_match(ext2.pred_answer, "-1234") is True


def test_scorer_error_taxonomy_and_missing_steps() -> None:
    prob = {
        "id": "ca_test_k4_0000",
        "k": 4,
        "start_value": 50,
        "ops": [("+", 10), ("-", 25), ("*", 2), ("+", 5)],
        "gold_steps": [60, 35, 70, 75],
        "gold_answer": "75",
    }

    # 1. Clean solution with LaTeX / unicode / bold formatting
    clean_resp = (
        "**Step 1:** 50 + 10 = 60.\n"
        "Step 2: $60 − 25 = 35$\n"
        "Step 3: 35 \\times 2 = 70\n"
        "Step 4: 70 + 5 = 75\n"
        "Final answer: \\boxed{75}"
    )
    sc = score_chained_response(prob, clean_resp)
    assert sc["final_correct"] is True
    assert sc["all_steps_exact"] is True
    assert sc["all_steps_parsed"] is True
    assert sc["step_error_rate"] == 0.0
    assert sc["first_error_step"] is None
    assert sc["post_error_conditional_acc"] is None

    # 2. Single compute error at step 2, clean carry-on at steps 3 & 4
    slip_resp = (
        "Step 1: 50 + 10 = 60\n"
        "Step 2: 60 - 25 = 36\n"   # compute error (should be 35)
        "Step 3: 36 * 2 = 72\n"    # conditionally correct from 36!
        "Step 4: 72 + 5 = 77\n"    # conditionally correct from 72!
        "Final answer: \\boxed{77}"
    )
    sc2 = score_chained_response(prob, slip_resp)
    assert sc2["final_correct"] is False
    assert sc2["compute_errors"] == [False, True, False, False]
    assert sc2["copy_errors"] == [False, False, False, False]
    assert sc2["op_misread_errors"] == [False, False, False, False]
    assert sc2["conditional_step_correct"] == [True, False, True, True]
    assert sc2["first_error_step"] == 2
    assert sc2["post_error_conditional_acc"] == 1.0

    # 3. Copy error at step 2, op misread at step 3, missing step 4 (must count as error, never dropped!)
    bad_resp = (
        "Step 1: 50 + 10 = 60\n"
        "Step 2: 61 - 25 = 36\n"   # copy_error (61 != 60), compute OK
        "Step 3: 36 + 2 = 38\n"    # op_misread_error (+ != *), compute OK
        "Final answer: \\boxed{38}"
    )
    sc3 = score_chained_response(prob, bad_resp)
    assert sc3["copy_errors"] == [False, True, False, False]
    assert sc3["op_misread_errors"] == [False, False, True, False]
    assert sc3["format_missing_errors"] == [False, False, False, True]
    assert sc3["conditional_step_correct"] == [True, False, False, False]
    assert sc3["step_error_rate"] == pytest.approx(0.75)
    assert sc3["step_line_parse_rate"] == pytest.approx(0.75)

    # 4. Audit #1 & #17: missing step 2 MUST NOT cascade into copy_error at step 3; (+, -25) == (-, 25)
    missing_mid = (
        "Step 1: 50 + 10 = 60\n"
        "Step 3: 35 * 2 = 70\n"
        "Step 4: 70 + 5 = 75\n"
        "Final answer: \\boxed{75}"
    )
    sc4 = score_chained_response(prob, missing_mid)
    assert sc4["format_missing_errors"] == [False, True, False, False]
    assert sc4["prev_missing_unscorable"] == [False, False, True, False]
    assert sc4["copy_errors"] == [False, False, False, False]  # NO cascade!
    assert sc4["local_result_correct"] == [True, None, None, True]

    equiv_sign = (
        "Step 1: 50 + 10 = 60\n"
        "Step 2: 60 + -25 = 35\n"
        "Step 3: 35 * 2 = 70\n"
        "Step 4: 70 + 5 = 75\n"
        "Final answer: \\boxed{75}"
    )
    sc5 = score_chained_response(prob, equiv_sign)
    assert sc5["op_misread_errors"] == [False, False, False, False]
    assert sc5["local_result_correct"] == [True, True, True, True]


def test_teacher_forced_single_pass_equals_greedy_decoding() -> None:
    """Verify: 1-pass teacher-forced exact match == step-by-step greedy decoding."""
    model, tok = _tiny_gpt2_and_tok(seed=12)
    model.eval()
    cfg = load_config(_ROOT / "configs/step5/chained_distill.yaml")
    splits = generate_chained_splits("add_sub_2d", {"calib": {4: 3}}, base_seed=99)
    probs = splits["calib"]

    tf_res = score_teacher_forced_steps_batch(
        model=model,
        tokenizer=tok,
        problems=probs,
        cfg=cfg,
        device=torch.device("cpu"),
        batch_size=2,
    )

    # Now verify against explicit autoregressive greedy decoding from exact gold prefixes (digits + non-digit check)
    for prob, tf in zip(probs, tf_res, strict=True):
        p_str = render_prompt(tok, prob["question"], cfg)
        lines = prob["gold_solution"].splitlines(keepends=True)
        step_lines = [ln for ln in lines if ln.startswith("Step ")]
        prefix = p_str
        for i, ln in enumerate(step_lines):
            eq_idx = ln.find("= ")
            res_prefix = prefix + ln[: eq_idx + 2]
            gold_digits_str = ln[eq_idx + 2 :].rstrip("\r\n")
            gold_digits_ids = tok.encode(gold_digits_str)

            # Manual greedy rollout of digits + 1 terminating token (must not start with digit)
            cur_ids = tok.encode(res_prefix)
            gen_ids = []
            for _ in range(len(gold_digits_ids)):
                with torch.no_grad():
                    nxt = int(model(input_ids=torch.tensor([cur_ids])).logits[0, -1].argmax().item())
                gen_ids.append(nxt)
                cur_ids.append(nxt)
            with torch.no_grad():
                after_tok = int(model(input_ids=torch.tensor([cur_ids])).logits[0, -1].argmax().item())
            after_txt = tok.decode([after_tok], skip_special_tokens=False)
            expected_ok = (gen_ids == gold_digits_ids) and not (after_txt and after_txt[0].isdigit())
            assert tf["tf_result_exact"][i] == expected_ok
            prefix += ln

    # Audit #2: verify teacher-forced scoring works on a non-canonical 3B-style reference chain (bold + trailing period)
    styled_refs = [
        p["gold_solution"].replace("Step ", "**Step ").replace(": ", ":** ").replace("\n", ".\n")
        for p in probs
    ]
    tf_styled = score_teacher_forced_steps_batch(
        model=model,
        tokenizer=tok,
        problems=probs,
        cfg=cfg,
        device=torch.device("cpu"),
        batch_size=2,
        reference_responses=styled_refs,
    )
    assert all(r["tf_reference_source"] == "teacher_chain" for r in tf_styled)
    assert all(len(r["tf_result_exact"]) == 4 for r in tf_styled)

    # Also verify mean token entropy runs cleanly and is positive
    ent = compute_mean_token_entropy(
        model=model,
        tokenizer=tok,
        prompt_strs=[render_prompt(tok, p["question"], cfg) for p in probs],
        response_strs=[p["gold_solution"] for p in probs],
        device=torch.device("cpu"),
    )
    assert ent > 0.0


def test_expected_task_blocks_gsm8k_smoke_fallback(tmp_path: Path) -> None:
    """Verify: missing chained cache raises FileNotFoundError even with smoke=True."""
    cfg = load_config(_ROOT / "configs/step5/chained_distill.yaml")
    cfg["paths"]["teacher_cache_file"] = str(tmp_path / "does_not_exist.jsonl")
    cfg["train"]["expected_task"] = "chained_arith:add_sub_3d_2d"

    with pytest.raises(FileNotFoundError, match="Refusing to fall back to GSM8K"):
        load_training_dataset_for_gkd(cfg, smoke=True)

    # Existing cache with wrong task must also raise ValueError
    wrong_cache = tmp_path / "wrong_task.jsonl"
    write_jsonl(
        wrong_cache,
        [
            {
                "id": "gsm8k_0",
                "question": "2+2?",
                "response": "4",
                "correct": True,
                "prompt_hash": compute_prompt_hash(cfg),
                "task": "gsm8k",
            }
        ],
    )
    cfg["paths"]["teacher_cache_file"] = str(wrong_cache)
    with pytest.raises(ValueError, match="Task mismatch"):
        load_training_dataset_for_gkd(cfg, smoke=True)

    # Held-out split inside a chained cache must also be rejected!
    leaked_cache = tmp_path / "leaked_eval.jsonl"
    write_jsonl(
        leaked_cache,
        [
            {
                "id": "ca_add_sub_3d_2d_eval_k4_0000",
                "split": "eval",
                "question": "q",
                "response": "r",
                "correct": True,
                "prompt_hash": compute_prompt_hash(cfg),
                "task": "chained_arith:add_sub_3d_2d",
            }
        ],
    )
    cfg["paths"]["teacher_cache_file"] = str(leaked_cache)
    with pytest.raises(ValueError, match="held-out split"):
        load_training_dataset_for_gkd(cfg, smoke=True)

    # Valid train chained cache loads cleanly
    ok_cache = tmp_path / "ok_train.jsonl"
    write_jsonl(
        ok_cache,
        [
            {
                "id": "ca_add_sub_3d_2d_train_k4_0000",
                "split": "train",
                "question": "q",
                "response": "r",
                "correct": True,
                "prompt_hash": compute_prompt_hash(cfg),
                "task": "chained_arith:add_sub_3d_2d",
            }
        ],
    )
    cfg["paths"]["teacher_cache_file"] = str(ok_cache)
    loaded, _ = load_training_dataset_for_gkd(cfg, smoke=True)
    assert len(loaded) == 1
    assert loaded[0]["id"] == "ca_add_sub_3d_2d_train_k4_0000"


def test_unmerged_peft_teacher_and_gkd_integration(tmp_path: Path) -> None:
    """Verify: unmerged frozen PeftModel teacher executes LoRA weights & trains cleanly."""
    base_teacher, tok = _tiny_gpt2_and_tok(seed=5)
    base_logits_ref = base_teacher(input_ids=torch.tensor([[10, 20, 30, 40]])).logits.detach().clone()

    lcfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["c_attn", "c_proj"],
    )
    peft_teacher = get_peft_model(base_teacher, lcfg)
    # Give LoRA B non-zero weights so teacher differs from base
    with torch.no_grad():
        for name, p in peft_teacher.named_parameters():
            if "lora_B" in name:
                p.fill_(0.25)
    peft_teacher.eval()
    for p in peft_teacher.parameters():
        p.requires_grad_(False)

    # Confirm unwrap_backbone_and_head preserves LoRA adapter output!
    t_backbone, t_head = unwrap_backbone_and_head(peft_teacher)
    assert t_backbone is not None and t_head is not None
    inp = torch.tensor([[10, 20, 30, 40]])
    with torch.no_grad():
        full_out = peft_teacher(input_ids=inp).logits
        unwrapped_out = t_head(t_backbone(input_ids=inp).last_hidden_state)
    assert torch.allclose(full_out, unwrapped_out, atol=1e-5)
    assert not torch.allclose(full_out, base_logits_ref, atol=1e-3)

    # End-to-end tiny run_gkd_training with unmerged PeftModel teacher and expected_task guard
    base_student, _ = _tiny_gpt2_and_tok(seed=5)
    student = get_peft_model(base_student, lcfg)
    cfg = load_config(_ROOT / "configs/step5/chained_distill.yaml")
    cfg["paths"]["checkpoints_dir"] = str(tmp_path / "ckpts")
    cfg["paths"]["outputs_dir"] = str(tmp_path / "outs")
    cfg["train"]["expected_task"] = task_tag_for_preset("add_sub_2d")
    cfg["train"]["max_seq_len"] = 256
    cfg["smoke"]["max_steps"] = 2
    cfg["smoke"]["batch_size"] = 2
    cfg["smoke"]["max_new_tokens"] = 16

    splits = generate_chained_splits("add_sub_2d", {"train": {4: 4}}, base_seed=11)
    phash = compute_prompt_hash(cfg)
    train_rows = [
        {**r, "prompt_hash": phash, "response": r["gold_solution"], "correct": True, "truncated": False}
        for r in splits["train"]
    ]
    run_dir = tmp_path / "outs" / "tiny_d3_off"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = run_gkd_training(
        cfg=cfg,
        student=student,
        teacher=peft_teacher,
        tokenizer=tok,
        train_rows=train_rows,
        cache_stats={"selected_count": len(train_rows)},
        run_dir=run_dir,
        run_name="tiny_d3_off",
        device=torch.device("cpu"),
        smoke=True,
    )
    assert metrics["completed_steps"] == 2
    assert Path(metrics["final_adapter_path"]).exists()
    assert (Path(metrics["final_adapter_path"]) / "adapter_config.json").exists()


def test_step6_chained_slip_planting_and_classification() -> None:
    """Verify: +1 and +10 slips at m = k // 2, 3-way classification & token probs."""
    splits = generate_chained_splits("add_sub_3d_2d", {"dev": {8: 2}}, base_seed=42)
    prob = splits["dev"][0]
    resp = prob["gold_solution"]

    for delta in (1, 10):
        spec = plant_chained_slip(prob, resp, slip_delta=delta)
        assert spec is not None
        assert spec.slip_step == 4
        assert spec.planted_val == spec.orig_val + delta
        assert spec.planted_prefix.endswith(str(spec.planted_val))

        # 1. Carries on cleanly from planted value
        carried_lines = []
        cur = spec.planted_val
        for idx in range(spec.slip_step, prob["k"]):
            op, val = prob["ops"][idx]
            nxt = spec.carried_steps_after_slip[idx - spec.slip_step]
            carried_lines.append(f"Step {idx + 1}: {cur} {op} {val} = {nxt}")
            cur = nxt
        carried_cont = "\n" + "\n".join(carried_lines) + f"\nFinal answer: \\boxed{{{spec.carried_final_answer}}}"
        c1 = classify_chained_slip_continuation(spec, carried_cont)
        assert c1["outcome"] == "carries_on_from_planted"
        assert c1["step_m1_uses_planted"] is True

        # 2. Recomputes original value and reaches gold answer
        orig_lines = []
        cur = spec.orig_val
        for idx in range(spec.slip_step, prob["k"]):
            op, val = prob["ops"][idx]
            nxt = prob["gold_steps"][idx]
            orig_lines.append(f"Step {idx + 1}: {cur} {op} {val} = {nxt}")
            cur = nxt
        orig_cont = "\n" + "\n".join(orig_lines) + f"\nFinal answer: \\boxed{{{spec.gold_final_answer}}}"
        c2 = classify_chained_slip_continuation(spec, orig_cont)
        assert c2["outcome"] == "recomputes_orig"
        assert c2["step_m1_uses_orig"] is True

        # 3. Garbled / other
        c3 = classify_chained_slip_continuation(spec, "\nStep 5: 999 + 1 = 1000\nFinal answer: \\boxed{1000}")
        assert c3["outcome"] == "other"

    # Token prob readout on tiny model
    model, tok = _tiny_gpt2_and_tok(seed=3)
    cfg = load_config(_ROOT / "configs/step5/chained_distill.yaml")
    p_str = render_prompt(tok, prob["question"], cfg)
    spec1 = plant_chained_slip(prob, resp, slip_delta=1)
    assert spec1 is not None
    prob_info = score_chained_slip_teacher_probs(model, tok, p_str, spec1, torch.device("cpu"))
    assert prob_info is not None
    assert 0.0 <= prob_info["prob_orig"] <= 1.0
    assert 0.0 <= prob_info["prob_planted"] <= 1.0


def test_compare_chained_arms_d3_equivalence_and_interaction_contrast() -> None:
    """Verify: D3 equivalence test and DiD interaction contrast on shift_gap slope."""
    def _make_run(n: int, k: int, e_free_curve: list[float], e_tf: float, seed: int) -> list[dict[str, Any]]:
        rng = torch.Generator().manual_seed(seed)
        recs = []
        for i in range(n):
            cond_ok = [bool(torch.rand(1, generator=rng).item() >= e_free_curve[p]) for p in range(k)]
            tf_ok = [bool(torch.rand(1, generator=rng).item() >= e_tf) for p in range(k)]
            final_ok = all(cond_ok)
            recs.append(
                {
                    "id": f"p_k{k}_{i:04d}",
                    "k": k,
                    "final_correct": final_ok,
                    "strict_format_ok": final_ok,
                    "all_steps_exact": final_ok,
                    "parse_ok": True,
                    "step_line_parse_rate": 1.0,
                    "all_steps_parsed": True,
                    "conditional_step_correct": cond_ok,
                    "tf_result_exact": tf_ok,
                    "tf_line_exact": tf_ok,
                    "copy_errors": [False] * k,
                    "op_misread_errors": [False] * k,
                    "compute_errors": [not c for c in cond_ok],
                    "format_missing_errors": [False] * k,
                    "num_wrong_steps": sum(not c for c in cond_ok),
                    "step_error_rate": sum(not c for c in cond_ok) / k,
                }
            )
        return recs

    k = 8
    # Misspecified arm (r=4): off-policy has growing compounding error; on-policy stays flat
    r4_off = [_make_run(80, k, [0.02 + 0.03 * p for p in range(k)], 0.02, seed=10 + s) for s in range(3)]
    r4_on = [_make_run(80, k, [0.02] * k, 0.02, seed=20 + s) for s in range(3)]
    # Realizable D3 arm: identical zero error under both policies -> strictly equivalent!
    d3_off = [_make_run(80, k, [0.0] * k, 0.0, seed=30 + s) for s in range(3)]
    d3_on = [_make_run(80, k, [0.0] * k, 0.0, seed=40 + s) for s in range(3)]

    s_r4 = summarize_chained_eval_records(r4_off[0])
    assert s_r4["by_k"]["8"]["shift_gap_slope"] > 0.01

    cmp_d3 = compare_chained_arms(
        d3_off, d3_on, num_resamples=500, is_d3_arm=True, d3_e2e_margin=0.02, d3_step_margin=0.003, d3_slope_margin=0.003
    )
    assert cmp_d3["d3_equivalence"]["e2e_equivalent_all_k"] is True
    assert cmp_d3["d3_equivalence"]["step_equivalent_all_k"] is True
    assert cmp_d3["d3_equivalence"]["slope_equivalent_all_k"] is True
    assert cmp_d3["d3_equivalence"]["all_d3_margins_passed"] is True

    cmp_r4 = compare_chained_arms(r4_off, r4_on, num_resamples=500, is_d3_arm=False)
    assert "d3_equivalence" not in cmp_r4
    assert cmp_r4["by_k"]["8"]["e2e_on_minus_off"] > 0.20
    assert cmp_r4["by_k"]["8"]["e2e_excludes_zero"] is True
    assert cmp_r4["by_k"]["8"]["shift_gap_slope"]["on_minus_off_slope"] < -0.01

    did = compare_interaction_contrast(r4_off, r4_on, d3_off, d3_on, num_resamples=500)
    assert did["by_k"]["8"]["e2e_excludes_zero"] is True
    assert did["by_k"]["8"]["shift_gap_slope_interaction"]["excludes_zero"] is True
    assert did["by_k"]["8"]["shift_gap_slope_interaction"]["interaction_contrast"] > 0.01
    assert did["primary_pooled_shift_gap_slope_interaction"]["excludes_zero"] is True
    assert did["primary_pooled_shift_gap_slope_interaction"]["interaction_contrast"] > 0.01


def test_audit_regressions_guards_and_slip_range(tmp_path: Path) -> None:
    """Verify Audit #3 (teacher provenance & role split), #4 (--final-report guard), #16 (in-range slip), #19 (shuffle)."""
    import importlib.util

    spec_mod = importlib.util.spec_from_file_location("run_chained_arith", _ROOT / "scripts/run_chained_arith.py")
    assert spec_mod and spec_mod.loader
    cli = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(cli)

    cfg = load_config(_ROOT / "configs/step5/chained_distill.yaml")
    preset = cfg["chained"]["preset"]
    phash = compute_prompt_hash(cfg)

    # Audit #3: cache built by 3B rejected when teacher_name is 0.5B (D1/D3 mix-up)
    cache_p = tmp_path / "cache_3b.jsonl"
    rows_3b = [
        {
            "id": f"ca_{preset}_train_k4_0000",
            "split": "train",
            "task": f"chained_arith:{preset}",
            "prompt_hash": phash,
            "teacher_name": "Qwen/Qwen2.5-3B-Instruct",
            "teacher_adapter_path": None,
            "teacher_adapter_sha256": None,
            "question": "q",
            "response": "r",
            "correct": True,
        }
    ]
    write_jsonl(cache_p, rows_3b)
    cfg_d3 = copy.deepcopy(cfg)
    cfg_d3["models"]["teacher_name"] = "Qwen/Qwen2.5-0.5B-Instruct"
    with pytest.raises(ValueError, match="Teacher cache mismatch"):
        cli._validate_train_cache_provenance(cfg_d3, cache_p, rows_3b, role="student")

    # Audit #3: sft_teacher split rejected when --role student, accepted when --role d3_teacher
    rows_sft = [dict(rows_3b[0], id=f"ca_{preset}_sft_teacher_k4_0000", split="sft_teacher")]
    cache_sft = tmp_path / "cache_sft.jsonl"
    write_jsonl(cache_sft, rows_sft)
    with pytest.raises(ValueError, match="Split mismatch"):
        cli._validate_train_cache_provenance(cfg, cache_sft, rows_sft, role="student")
    sha, hist = cli._validate_train_cache_provenance(cfg, cache_sft, rows_sft, role="d3_teacher")
    assert len(sha) == 64 and hist == {"sft_teacher": 1}

    # Audit #4: mode_eval refuses --split eval without --final-report
    import argparse

    ns = argparse.Namespace(split="eval", final_report=False, split_file=None, smoke=True)
    with pytest.raises(ValueError, match="--final-report"):
        cli.mode_eval(cfg, ns)

    # Audit #16: +10 slip near upper bound 999 flips to -10 to stay in range [100, 999]
    prob_edge = {
        "id": "ca_add_sub_3d_2d_dev_k4_9999",
        "preset": "add_sub_3d_2d",
        "k": 4,
        "start_value": 950,
        "ops": [("+", 20), ("+", 25), ("-", 30), ("-", 20)],
        "gold_steps": [970, 995, 965, 945],
        "gold_answer": "945",
        "gold_solution": (
            "Step 1: 950 + 20 = 970\n"
            "Step 2: 970 + 25 = 995\n"
            "Step 3: 995 - 30 = 965\n"
            "Step 4: 965 - 20 = 945\n"
            "Final answer: \\boxed{945}"
        ),
    }
    slip_edge = plant_chained_slip(prob_edge, prob_edge["gold_solution"], slip_delta=10)
    assert slip_edge is not None
    assert slip_edge.slip_delta == -10
    assert slip_edge.planted_val == 985
    assert slip_edge.planted_in_range is True

    # Audit #19c: paired seed produces exact same epoch shuffle order for on and off policies
    import random

    order_a = list(range(200))
    order_b = list(range(200))
    random.Random(42 * 1_000 + 0).shuffle(order_a)
    random.Random(42 * 1_000 + 0).shuffle(order_b)
    assert order_a == order_b


def test_qwen_tokenizer_span_alignment_if_cached() -> None:
    """Audit #19a: exercise _locate_step_token_spans on real Qwen2.5 BPE tokenizer if cached locally."""
    from transformers import AutoTokenizer
    from distill.chained_arith import _locate_step_token_spans

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen/Qwen2.5-0.5B-Instruct tokenizer not cached locally.")

    cfg = load_config(_ROOT / "configs/step5/chained_distill.yaml")
    prob = generate_chained_splits("add_sub_3d_2d", {"calib": {4: 1}}, base_seed=5)[ "calib"][0]
    p_str = render_prompt(tok, prob["question"], cfg)
    full_ids, res_spans, _ = _locate_step_token_spans(tok, p_str, prob["gold_solution"], 4)
    for i, (rs, re_end) in enumerate(res_spans):
        decoded = tok.decode(full_ids[rs:re_end]).strip()
        assert decoded == str(prob["gold_steps"][i]), f"Step {i+1}: got {decoded!r}, expected {prob['gold_steps'][i]}"
        assert "\n" not in tok.decode(full_ids[rs:re_end])


def test_audit_high1_missing_lines_do_not_fake_compounding() -> None:
    """Audit High #1 regression: stopping Step lines partway through k=8 must NOT create fake shift_gap_slope > 0."""
    prob = generate_chained_splits("add_sub_2d", {"calib": {8: 1}}, base_seed=7)["calib"][0]
    first_4_lines = "\n".join(prob["gold_solution"].splitlines()[:4]) + f"\nFinal answer: \\boxed{{{prob['gold_answer']}}}"
    sc = score_chained_response(prob, first_4_lines)
    # Zero arithmetic error on steps 1..4, steps 5..8 missing -> unscorable (None), NOT compute error!
    assert sc["local_result_correct"] == [True, True, True, True, None, None, None, None]
    assert sc["format_missing_errors"] == [False, False, False, False, True, True, True, True]
    rec = {**prob, **sc, "tf_result_exact": [True] * 8, "tf_line_exact": [True] * 8, "tf_reference_source": "teacher_chain"}
    summary = summarize_chained_eval_records([rec])["by_k"]["8"]
    assert summary["shift_gap_slope"] == 0.0
    assert summary["shift_gap_by_pos"][:4] == [0.0, 0.0, 0.0, 0.0]
    assert summary["shift_gap_by_pos"][4:] == [None, None, None, None]
    assert summary["error_taxonomy"]["format_missing_by_pos"] == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]



def test_step5a_one_shot_prompt_consistency() -> None:
    """Verify chained_calib.yaml and chained_distill.yaml share identical 1-shot ChatML prompt config."""
    from distill.chained_arith import build_chained_question, build_gold_solution

    cfg_base = load_config(_ROOT / "configs/base.yaml")
    cfg_calib = load_config(_ROOT / "configs/step5/chained_calib.yaml")
    cfg_distill = load_config(_ROOT / "configs/step5/chained_distill.yaml")

    h_base = compute_prompt_hash(cfg_base)
    h_calib = compute_prompt_hash(cfg_calib)
    h_distill = compute_prompt_hash(cfg_distill)
    assert h_calib == h_distill, "chained_calib.yaml and chained_distill.yaml must have identical prompt_hash"
    assert h_calib != h_base, "1-shot chained prompt must have distinct prompt_hash from GSM8K v2_boxed 0-shot"

    examples = cfg_calib["prompt"]["few_shot_examples"]
    assert len(examples) == 1
    ex_ops = [("+", 5), ("-", 3), ("*", 2)]
    expected_q = build_chained_question(14, ex_ops)
    _, expected_a = build_gold_solution(14, ex_ops)
    assert examples[0]["question"].strip() == expected_q.strip()
    assert examples[0]["answer"].strip() == expected_a.strip()

    # Check the 1-shot example answer itself passes the canonical scorer cleanly
    dummy_prob = {
        "start_value": 14,
        "ops": ex_ops,
        "k": 3,
        "gold_steps": [19, 16, 32],
        "gold_answer": "32",
        "gold_solution": expected_a,
    }
    sc = score_chained_response(dummy_prob, examples[0]["answer"])
    assert sc["correct"] is True
    assert sc["canonical_line_format_exact"] is True
    assert sc["step_line_parse_rate"] == 1.0
