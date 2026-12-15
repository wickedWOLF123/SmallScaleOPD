"""CPU unit tests for Step 5b: GSM-Symbolic eval hygiene + 1.5B GSM8K D11 config parity + D16 chained defaults."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from distill.prompts import compute_prompt_hash, extract_predicted_answer
from distill.utils import load_config


def _load_gsm_symbolic_module():
    spec = importlib.util.spec_from_file_location(
        "eval_gsm_symbolic", _ROOT / "scripts/eval_gsm_symbolic.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_gsm_symbolic_template_stratified_selection_and_no_derivatives() -> None:
    mod = _load_gsm_symbolic_module()

    # Simulate main/p1: 100 templates x 50 instances = 5000
    rows_100 = [
        {"id": tid, "instance": inst, "original_id": 1000 + tid, "question": f"Secret Q {tid}-{inst}", "answer": f"Work\n#### {tid + inst}"}
        for tid in range(100)
        for inst in range(50)
    ]
    sel_500 = mod.select_template_stratified_rows(rows_100, per_split=500)
    assert len(sel_500) == 500
    assert len({r["id"] for r in sel_500}) == 100
    # Exactly 5 instances (0..4) per template
    for tid in range(100):
        insts = [r["instance"] for r in sel_500 if r["id"] == tid]
        assert insts == [0, 1, 2, 3, 4]

    # Simulate p2: 50 templates x 50 instances = 2500
    rows_50 = [
        {"id": tid, "instance": inst, "original_id": 2000 + tid, "question": f"Secret P2 {tid}-{inst}", "answer": "Steps\n#### 42"}
        for tid in range(50)
        for inst in range(50)
    ]
    sel_p2 = mod.select_template_stratified_rows(rows_50, per_split=500)
    assert len(sel_p2) == 500
    assert len({r["id"] for r in sel_p2}) == 50
    for tid in range(50):
        insts = [r["instance"] for r in sel_p2 if r["id"] == tid]
        assert insts == list(range(10))

    # Gold answer extraction + license-safe scalar record (NO dataset or response text!)
    assert mod.extract_symbolic_gold_answer("Line 1\n#### $1,234.00") == "1234"
    ext = extract_predicted_answer("Therefore \\boxed{42}")
    rec = mod.build_safe_record("p2", sel_p2[0], ext, correct=True, truncated=False, response_token_len=120)
    forbidden_keys = {"question", "answer", "original_question", "original_answer", "response", "text", "prompt"}
    assert forbidden_keys.isdisjoint(set(rec.keys()))
    assert rec["correct"] is True
    assert rec["strict_correct"] is True
    assert rec["parse_ok"] is True


def test_step5b_1_5b_configs_match_d11_parity() -> None:
    cfg_base = load_config(_ROOT / "configs/base.yaml")
    cfg_off = load_config(_ROOT / "configs/step5/gsm8k_1.5b_fkl_off.yaml")
    cfg_on = load_config(_ROOT / "configs/step5/gsm8k_1.5b_fkl_on.yaml")

    assert compute_prompt_hash(cfg_off) == compute_prompt_hash(cfg_base)
    assert compute_prompt_hash(cfg_on) == compute_prompt_hash(cfg_base)

    for cfg, exp_policy, exp_lam in [(cfg_off, "off", 0.0), (cfg_on, "on", 1.0)]:
        assert cfg["loss_type"] == "fkl"
        assert cfg["policy"] == exp_policy
        assert cfg["lambda_on_policy"] == exp_lam
        assert cfg["models"]["student_name"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert cfg["models"]["teacher_name"] == "Qwen/Qwen2.5-3B-Instruct"
        assert cfg["lora"]["r"] == 16
        assert cfg["lora"]["lora_alpha"] == 32
        assert cfg["train"]["lr"] == 2.0e-4
        assert cfg["train"]["epochs"] == 3
        assert cfg["train"]["per_device_batch_size"] == 2
        assert cfg["train"]["grad_accum_steps"] == 16
        assert cfg["train"]["gradient_checkpointing"] is True
        assert cfg["generation"]["rollout"]["batch_size"] == 32


def test_step5a_chained_distill_d16_defaults() -> None:
    cfg = load_config(_ROOT / "configs/step5/chained_distill.yaml")
    assert cfg["chained"]["preset"] == "add_sub_2d"
    assert cfg["lora"]["r"] == 4
    assert cfg["lora"]["lora_alpha"] == 8
    assert cfg["train"]["max_steps"] == 189
    assert cfg["train"]["filter_teacher_correct"] is False


def test_gsm_symbolic_main_end_to_end_and_zero_text_leak(tmp_path: Path, monkeypatch) -> None:
    """Exercise eval_gsm_symbolic.main() end-to-end with mocked HF dataset & model; verify zero dataset text on disk."""
    import json
    import types
    from distill.generation import GeneratedSample

    mod = _load_gsm_symbolic_module()
    secret_marker = "UNIQUE_DATASET_SECRET_QUESTION_TEXT_999"

    def fake_load_dataset(path: str, name: str = "main", **kwargs):
        split_cfg = name
        return [
            {
                "id": i // 2,
                "instance": i % 2,
                "original_id": 500 + i,
                "question": f"{secret_marker} {split_cfg} {i}",
                "answer": f"Secret solution {i}\n#### {10 + i}",
            }
            for i in range(6)
        ]

    class _FakeTok:
        chat_template = None

    def fake_load_model_for_eval(**kwargs):
        return object(), _FakeTok(), "cpu"

    def fake_generate_batched(**kwargs):
        n = len(kwargs["prompts"])
        return [
            GeneratedSample(text=f"Work...\n\\boxed{{{10 + i}}}", token_ids=[1, 2], response_token_len=12, truncated=False)
            for i in range(n)
        ]

    fake_datasets_mod = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)
    monkeypatch.setattr(mod, "load_model_for_eval", fake_load_model_for_eval)
    monkeypatch.setattr(mod, "generate_batched", fake_generate_batched)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_gsm_symbolic.py",
            "--config",
            str(_ROOT / "configs/base.yaml"),
            "--model",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "--splits",
            "main,p1",
            "--per-split",
            "4",
            "--run-name",
            "test_gsmsym_e2e",
            "--set",
            f"paths.outputs_dir={tmp_path}",
        ],
    )

    mod.main()

    run_dir = tmp_path / "test_gsmsym_e2e"
    assert (run_dir / "meta.json").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "records.jsonl").exists()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["prompt_hash"] == "0516386b7034b7dc3d848a8efa6416611609406ce90b1d58e768f45660724a3a"
    assert metrics["by_split"]["main"]["n"] == 4
    # Round-robin across 3 templates selects indices [0, 1, 2, 4] -> golds [10, 11, 12, 14] vs mock [10, 11, 12, 13] -> 3/4
    assert metrics["by_split"]["main"]["pass_at_1"] == 0.75
    for p in run_dir.iterdir():
        txt = p.read_text(encoding="utf-8")
        assert secret_marker not in txt
        assert "Secret solution" not in txt
