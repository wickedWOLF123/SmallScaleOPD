"""End-to-end CPU tests for GKD trainer (Qwen2 + PEFT), Step 2 diagnostic probes, and plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from distill.losses import apply_divergence_truncation_mask
from distill.plotting import generate_all_plots_for_probes_run
from distill.probes import (
    analyze_natural_error_recovery,
    build_length_stratified_report,
    build_perturbation_prefix_set,
    evaluate_model_on_perturbations,
    parse_arithmetic_equations,
    run_controlled_drift_probe,
)
from distill.trainer import run_gkd_training
from distill.utils import load_config, write_json, write_jsonl


class DummyCharTokenizer:
    """Deterministic lightweight tokenizer for fast CPU integration tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"
        self.chat_template = None

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((ord(c) % (self.vocab_size - 4)) + 2) for c in text[:48]] or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        # Return valid #### formatted string so downstream answer parsers work cleanly
        return "Step 1: 4 + 5 = 9.\n#### 9"

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = False,
        add_special_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        encoded = [self.encode(t) for t in texts]
        max_len = max(len(x) for x in encoded)
        input_ids = []
        attn = []
        for seq in encoded:
            pad_n = max_len - len(seq)
            if self.padding_side == "left":
                input_ids.append([self.pad_token_id] * pad_n + seq)
                attn.append([0] * pad_n + [1] * len(seq))
            else:
                input_ids.append(seq + [self.pad_token_id] * pad_n)
                attn.append([1] * len(seq) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def _make_tiny_qwen_pair() -> tuple[Any, Qwen2ForCausalLM, DummyCharTokenizer]:
    torch.manual_seed(0)
    tok = DummyCharTokenizer(vocab_size=128)
    s_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=1,
    )
    t_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=1,
    )
    base_student = Qwen2ForCausalLM(s_cfg)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
    )
    student = get_peft_model(base_student, lora_cfg)
    teacher = Qwen2ForCausalLM(t_cfg).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return student, teacher, tok


def test_divergence_truncation_mask() -> None:
    kl = torch.tensor([[0.5, 6.0, 7.0, 8.0, 1.0, 1.0]])
    rmask = torch.tensor([[False, True, True, True, True, True]])
    # Patience=2, threshold=5.0 -> t=1 (6.0, run=1), t=2 (7.0, run=2 -> truncate t>=3!)
    eff = apply_divergence_truncation_mask(kl, rmask, threshold=5.0, patience=2)
    assert torch.equal(eff, torch.tensor([[False, True, True, False, False, False]]))


def test_end_to_end_gkd_trainer_off_and_on_policy(tmp_path: Path) -> None:
    train_rows = [
        {
            "id": f"train_{i:04d}",
            "question": f"What is {i} + 5?",
            "gold_answer": str(i + 5),
            "response": f"Add {i} + 5 = {i + 5}.\n#### {i + 5}",
            "correct": True,
            "truncated": False,
        }
        for i in range(6)
    ]

    for cfg_file, extra in (
        ("configs/pilot/fkl_off.yaml", ["train.off_policy_noise_prob=0.1"]),
        ("configs/pilot/rkl_on.yaml", ["train.kl_truncation_threshold=5.0", "smoke.max_new_tokens=8", "smoke.max_steps=3"]),
    ):
        student, teacher, tok = _make_tiny_qwen_pair()
        cfg = load_config(
            cfg_file,
            set_overrides=[
                f"paths.outputs_dir={tmp_path / 'outputs'}",
                f"paths.checkpoints_dir={tmp_path / 'ckpts'}",
                "smoke.max_steps=3",
                "smoke.batch_size=2",
                "train.kl_chunk_size=8",
                *extra,
            ],
        )
        run_name = f"smoke_test_{cfg['loss_type']}_{cfg['policy']}"
        run_dir = tmp_path / "outputs" / run_name
        run_dir.mkdir(parents=True)

        from distill.prompts import compute_prompt_hash

        ph = compute_prompt_hash(cfg)
        rows_with_hash = [{**r, "prompt_hash": ph} for r in train_rows]
        summary = run_gkd_training(
            cfg=cfg,
            run_dir=run_dir,
            run_name=run_name,
            student=student,
            teacher=teacher,
            tokenizer=tok,
            device=torch.device("cpu"),
            train_rows=rows_with_hash,
            cache_stats={"retention_rate": 1.0, "selected_count": 6},
            smoke=True,
        )
        assert summary["completed_steps"] == 3
        assert (run_dir / "train_log.jsonl").exists()
        assert (run_dir / "checkpoint_info.json").exists()
        adapter_dir = Path(summary["final_adapter_path"])
        assert (adapter_dir / "adapter_config.json").exists()


def test_natural_error_recovery_and_chained_equations() -> None:
    # Chained equation `48 + 24 + 10 = 82` MUST NOT falsely parse `24 + 10 = 82` as an error!
    chained = parse_arithmetic_equations("Total is 48 + 24 + 10 = 82.\n#### 82")
    assert all(eq.is_valid for eq in chained)

    # Standalone wrong equation followed by verbal self-correction and right final answer
    records = [
        {
            "id": "test_0001",
            "response": "First 12 * 4 = 46. Wait, let me recalculate: 12 * 4 = 48.\n#### 48",
            "correct": True,
        },
        {
            "id": "test_0002",
            "response": "We compute 15 + 10 = 26, so total is 26.\n#### 26",
            "correct": False,
        },
        {
            "id": "test_0003",
            "response": "Clean calculation: 7 * 8 = 56.\n#### 56",
            "correct": True,
        },
    ]
    res = analyze_natural_error_recovery(records)
    assert res["rollouts_with_error"] == 2
    assert res["recovered_count"] == 1
    assert res["recovery_rate_given_error"] == pytest.approx(0.5)
    assert res["explicit_self_correction_count"] == 1
    assert res["recovered_with_explicit_self_correction"] == 1


def test_probes_and_plotting_end_to_end(tmp_path: Path) -> None:
    student, teacher, tok = _make_tiny_qwen_pair()
    cfg = load_config("configs/base.yaml", set_overrides=["train.kl_chunk_size=8"])

    teacher_eval = [
        {
            "id": f"test_{i:04d}",
            "question": f"If Alice has {i + 2} boxes of 3 apples, how many apples?",
            "gold_answer": "9",
            "response": f"Alice multiplies {i + 2} * 3 = {(i + 2) * 3} apples in step one. Then she checks the final count carefully.\n#### 9",
            "pred_answer": "9",
            "correct": True,
            "strict_format_ok": True,
            "extraction_source": "strict_hash",
            "response_token_len": 20 + i * 5,
            "truncated": False,
        }
        for i in range(6)
    ]
    student_eval = [
        {**r, "response": "Step 1: 3 * 3 = 9.\n#### 9", "response_token_len": 15}
        for r in teacher_eval
    ]

    drift = run_controlled_drift_probe(
        student=student,
        teacher=teacher,
        tokenizer=tok,
        cfg=cfg,
        teacher_eval_records=teacher_eval,
        student_eval_records=student_eval,
        device=torch.device("cpu"),
        batch_size=3,
        show_progress=False,
    )
    assert len(drift["fkl"]["normalized"]["delta_mean"]) == 20

    pert_items = build_perturbation_prefix_set(teacher_eval, num_problems=4, seed=42)
    assert len(pert_items) == 4
    assert pert_items[0]["stylistic_prefix"] != pert_items[0]["arithmetic_cliff_prefix"]

    pert_res = evaluate_model_on_perturbations(
        model=student,
        teacher=teacher,
        tokenizer=tok,
        cfg=cfg,
        perturbation_items=pert_items,
        device=torch.device("cpu"),
        batch_size=2,
        max_new_tokens=6,
        post_kl_window=5,
        compute_kl_to_teacher=True,
        show_progress=False,
    )
    assert pert_res["stylistic"]["mean_post_30tok_fkl"] is not None
    assert pert_res["arithmetic_cliff"]["mean_post_30tok_fkl"] is not None

    # Save mock probes folder & verify make_plots generates all 4 figures cleanly
    probes_run = tmp_path / "outputs" / "step2_probes_test"
    pdir = probes_run / "probes"
    pdir.mkdir(parents=True)
    terc = {
        "q33_token_len": 25.0,
        "q67_token_len": 35.0,
        "bucket_counts": {"short": 2, "medium": 2, "long": 2},
        "problem_buckets": {f"test_{i:04d}": ("short" if i < 2 else ("medium" if i < 4 else "long")) for i in range(6)},
    }
    len_rep = build_length_stratified_report(
        {"base_0.5b": student_eval, "teacher_3b": teacher_eval}, terc
    )
    write_json(pdir / "length_stratified.json", len_rep)
    write_json(pdir / "drift_base_0.5b.json", drift)
    write_json(
        probes_run / "metrics.json",
        {
            "perturbation_summary": {
                "base_0.5b": {
                    "stylistic_recovery_rate": pert_res["stylistic"]["recovery_rate"],
                    "stylistic_post_30tok_fkl": pert_res["stylistic"]["mean_post_30tok_fkl"],
                    "cliff_recovery_rate": pert_res["arithmetic_cliff"]["recovery_rate"],
                    "cliff_post_30tok_fkl": pert_res["arithmetic_cliff"]["mean_post_30tok_fkl"],
                }
            },
            "natural_error_recovery": {"base_0.5b": {"recovery_rate_given_error": 0.5}},
        },
    )
    mock_train = tmp_path / "outputs" / "p1_rkl_on_s42_261205-0300"
    write_jsonl(
        mock_train / "train_log.jsonl",
        [{"step": 1, "loss": 1.8}, {"step": 2, "loss": 1.4}, {"step": 3, "loss": 1.1}],
    )

    figs = generate_all_plots_for_probes_run(probes_run, outputs_root=tmp_path / "outputs")
    assert len(figs) == 5  # fig1, fig2a, fig2b, fig3, fig4
    for fig_p in figs:
        assert fig_p.exists() and fig_p.stat().st_size > 1000
