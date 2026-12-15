"""CPU unit tests for Step 2 (measurement fix): prompt v2, dev_500 split, prompt hash, and paired stats."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from distill.data import compute_eval_metrics, load_gsm8k_split, load_terciles_if_available
from distill.prompts import build_messages, compute_prompt_hash, render_prompt
from distill.stats import (
    compare_eval_groups,
    compare_eval_runs,
    exact_mcnemar_pvalue,
    paired_bootstrap_ci,
)
from distill.trainer import run_gkd_training
from distill.utils import load_config, read_json
from test_trainer_probes_and_plots import _make_tiny_qwen_pair


def test_prompt_v2_boxed_and_v1_byte_identity_with_real_qwen_template() -> None:
    """D9 v2_boxed prompt renders Qwen 0-shot boxed prompt, while saved v1 configs still reproduce v1 byte-for-byte."""
    import yaml
    from transformers import AutoTokenizer
    from distill.probes import _strip_final_answer_line
    from distill.prompts import V1_PROMPT_HASH

    cfg_v2 = load_config("configs/base.yaml")
    assert cfg_v2["prompt"]["version"] == "v2_boxed"
    assert cfg_v2["prompt"]["few_shot_examples"] == []
    assert "\\boxed{}" in cfg_v2["prompt"]["system_message"]
    assert cfg_v2["prompt"]["user_template"] == "{question}"
    assert cfg_v2["generation"]["eval"]["max_new_tokens"] == 768
    assert cfg_v2["generation"]["teacher_cache"]["max_new_tokens"] == 768
    assert cfg_v2["generation"]["rollout"]["max_new_tokens"] == 768

    msgs_v2 = build_messages("What is 3 + 4?", cfg_v2)
    assert [m["role"] for m in msgs_v2] == ["system", "user"]
    assert msgs_v2[1]["content"] == "What is 3 + 4?"
    assert compute_prompt_hash(cfg_v2) != V1_PROMPT_HASH
    assert compute_prompt_hash({}) == V1_PROMPT_HASH

    # Verify byte-identity for v1 configs using real Qwen2.5 tokenizer
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("Qwen2.5-0.5B-Instruct tokenizer not cached locally")
    rendered_default = render_prompt(tok, "What is 3 + 4?", {})
    rendered_v2 = render_prompt(tok, "What is 3 + 4?", cfg_v2)
    v1_cfg_path = Path("outputs/base_0.5b_eval_261206-0418/config.yaml")
    if v1_cfg_path.exists():
        saved_v1_cfg = yaml.safe_load(v1_cfg_path.read_text(encoding="utf-8"))
        assert render_prompt(tok, "What is 3 + 4?", saved_v1_cfg) == rendered_default
        assert compute_prompt_hash(saved_v1_cfg) == V1_PROMPT_HASH
    assert rendered_v2 != rendered_default
    assert rendered_v2.endswith("<|im_start|>assistant\n")

    # Verify probes._strip_final_answer_line strips both #### and concluding \boxed{...} blocks
    boxed_resp = "Step 1: 4 * 5 = 20.\nStep 2: 20 + 3 = 23.\n\nTherefore, the answer is \\[\n\\boxed{23}\n\\]"
    stripped = _strip_final_answer_line(boxed_resp)
    assert "\\boxed" not in stripped
    assert "20 + 3 = 23" in stripped
    hash_resp = "Step 1: 4 + 5 = 9.\n#### 9"
    assert _strip_final_answer_line(hash_resp) == "Step 1: 4 + 5 = 9."


def test_dev_500_split_disjoint_prefix_and_train_full_exclusion() -> None:
    """dev_500 loads train_XXXX IDs, fails no SHA check, produces by_tercile=None, and is excluded from train_full."""
    cfg = load_config("configs/base.yaml")
    train_2k = load_gsm8k_split(cfg, split="train_2k")
    dev_500 = load_gsm8k_split(cfg, split="dev_500")
    assert len(dev_500) == 500
    assert all(r["id"].startswith("train_") for r in dev_500)
    assert {r["id"] for r in dev_500}.isdisjoint({r["id"] for r in train_2k})

    # Verify frozen eval_gsm8k.py override path: split='eval_500' with eval_split_file=dev_500_ids.json
    cfg_dev_override = load_config(
        "configs/base.yaml",
        set_overrides=["paths.eval_split_file=data/splits/dev_500_ids.json"],
    )
    dev_via_override = load_gsm8k_split(cfg_dev_override, split="eval_500")
    assert [r["id"] for r in dev_via_override] == [r["id"] for r in dev_500]
    assert all(r["id"].startswith("train_") for r in dev_via_override)

    # Ensure dev_500 records never match test_XXXX tercile buckets
    terciles = load_terciles_if_available(cfg)
    dummy_records = [
        {
            "id": r["id"],
            "correct": True,
            "strict_format_ok": True,
            "pred_answer": r["gold_answer"],
            "extraction_source": "strict_hash",
            "response_token_len": 100,
            "truncated": False,
        }
        for r in dev_via_override[:10]
    ]
    metrics = compute_eval_metrics(dummy_records, split_name="eval_500", terciles_data=terciles)
    assert metrics["by_tercile"] is None
    assert metrics["parse_rate"] == pytest.approx(1.0)

    # Verify train_full strictly excludes dev_500 (7473 - 500 = 6973)
    train_full = load_gsm8k_split(cfg, split="train_full")
    assert len(train_full) == 6973
    assert {r["id"] for r in train_full}.isdisjoint({r["id"] for r in dev_500})


def test_trainer_rejects_prompt_hash_mismatch_and_missing_hash(tmp_path: Path) -> None:
    student, teacher, tok = _make_tiny_qwen_pair()
    cfg = load_config(
        "configs/pilot/fkl_off.yaml",
        set_overrides=[
            f"paths.outputs_dir={tmp_path / 'outputs'}",
            f"paths.checkpoints_dir={tmp_path / 'ckpts'}",
            "smoke.max_steps=1",
            "smoke.batch_size=2",
        ],
    )
    run_dir = tmp_path / "outputs" / "smoke_hash_test"
    run_dir.mkdir(parents=True)

    rows_missing = [{"id": "t0", "question": "1+1?", "gold_answer": "2", "response": "2\n#### 2", "correct": True}]
    with pytest.raises(ValueError, match="missing 'prompt_hash'"):
        run_gkd_training(cfg, run_dir, "smoke_hash_test", student, teacher, tok, torch.device("cpu"), rows_missing, {}, smoke=True)

    rows_wrong = [{**rows_missing[0], "prompt_hash": "deadbeef"}]
    with pytest.raises(ValueError, match="Prompt hash mismatch"):
        run_gkd_training(cfg, run_dir, "smoke_hash_test", student, teacher, tok, torch.device("cpu"), rows_wrong, {}, smoke=True)

    # Audit #1 regression: setting prompt.version='v1' while keeping v2 example must NOT bypass hash guard
    cfg_spoof_v1 = load_config(
        "configs/pilot/fkl_off.yaml",
        set_overrides=[
            f"paths.outputs_dir={tmp_path / 'outputs'}",
            f"paths.checkpoints_dir={tmp_path / 'ckpts'}",
            "prompt.version=v1",
            "smoke.max_steps=1",
            "smoke.batch_size=2",
        ],
    )
    with pytest.raises(ValueError, match="V1_PROMPT_HASH"):
        run_gkd_training(cfg_spoof_v1, run_dir, "smoke_hash_test", student, teacher, tok, torch.device("cpu"), rows_missing, {}, smoke=True)

    # Audit #2 regression: train_full must fail loudly if dev_500_ids.json is missing
    cfg_missing_dev = load_config(
        "configs/base.yaml",
        set_overrides=[f"paths.dev_split_file={tmp_path / 'nonexistent_dev.json'}"],
    )
    with pytest.raises(FileNotFoundError, match="Refusing to load train_full"):
        load_gsm8k_split(cfg_missing_dev, split="train_full")


def test_exact_mcnemar_and_paired_bootstrap_stats() -> None:
    # Known exact two-sided McNemar value: b=10, c=2 -> 2*(1+12+66)/4096 = 158/4096 = 0.03857421875
    assert exact_mcnemar_pvalue(10, 2) == pytest.approx(158.0 / 4096.0, rel=1e-9)
    assert exact_mcnemar_pvalue(2, 10) == pytest.approx(158.0 / 4096.0, rel=1e-9)
    assert exact_mcnemar_pvalue(0, 0) == 1.0

    # Paired bootstrap determinism and single-run comparison with echo detection
    recs_a = [
        {"id": f"test_{i:04d}", "question": "John has 5 cats." if i != 0 else "A bakery sells muffins.", "gold_answer": "5", "pred_answer": "5" if i < 2 else None, "correct": i < 2, "strict_format_ok": i < 2, "truncated": False, "response_token_len": 100, "response": "bakery muffin #### 5" if i == 0 else "ok #### 5"}
        for i in range(12)
    ]
    recs_b = [
        {"id": f"test_{i:04d}", "question": "John has 5 cats." if i != 0 else "A bakery sells muffins.", "gold_answer": "5", "pred_answer": "5" if i < 10 else "11", "correct": i < 10, "strict_format_ok": i < 10, "truncated": False, "response_token_len": 120, "response": "muffin #### 11" if i >= 10 else ("bakery muffin #### 5" if i == 0 else "ok #### 5")}
        for i in range(12)
    ]
    comp = compare_eval_runs(recs_a, recs_b, num_resamples=2000, seed=42)
    assert comp["contingency"] == {"n11": 2, "n10": 0, "n01": 8, "n00": 2}
    assert comp["delta"] == pytest.approx(8.0 / 12.0)
    assert comp["excludes_zero"] is True
    assert comp["a"]["echo_keyword_count"] == 0  # problem 0 had 'bakery'/'muffin' in question -> excluded
    assert comp["a"]["echo_keyword_denom"] == 11
    assert comp["b"]["echo_answer_count"] == 2
    assert comp["b"]["echo_keyword_count"] == 2
    assert comp["b"]["echo_keyword_denom"] == 11
    assert comp["diagnostic_jointly_parseable"]["n"] == 2

    # Multi-seed paired group comparison
    grp = compare_eval_groups([recs_a, recs_a], [recs_b, recs_b], num_resamples=2000, seed=42)
    assert grp["delta"] == pytest.approx(8.0 / 12.0)
    assert grp["excludes_zero"] is True
    assert grp["num_seeds_a"] == 2 and grp["num_seeds_b"] == 2


def test_inspect_results_dev_split_mismatch_guard() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("inspect_results", Path("scripts/inspect_results.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Matching dev500 name and config passes
    mod._check_dev_split_consistency(
        "base_0.5b_v2_dev500_261206",
        {"paths": {"eval_split_file": "data/splits/dev_500_ids.json"}},
        {"split": "eval_500"},
    )
    # Mismatched dev500 name with eval_500_ids.json fails loudly
    with pytest.raises(ValueError, match="Split mismatch"):
        mod._check_dev_split_consistency(
            "base_0.5b_v2_dev500_261206",
            {"paths": {"eval_split_file": "data/splits/eval_500_ids.json"}},
            {"split": "eval_500"},
        )
