"""Fast CPU checks for config overrides, immutable run dirs, LoRA guard, EOS trimming, and terciles."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch.nn as nn

from distill.data import compute_and_save_terciles, compute_eval_metrics
from distill.generation import trim_generated_ids
from distill.models import save_lora_adapter
from distill.utils import format_run_name, load_config, prepare_run_dir


def test_config_inheritance_and_cli_overrides() -> None:
    cfg = load_config(
        config_path="configs/pilot/rkl_on.yaml",
        set_overrides=["train.lr=2e-5", "generation.eval.batch_size=8"],
        unknown_cli_args=["--seed=99", "--smoke_flag", "true"],
    )
    assert cfg["stage"] == "p1"
    assert cfg["loss_type"] == "rkl"
    assert cfg["policy"] == "on"
    assert cfg["lambda_on_policy"] == 1.0
    assert cfg["models"]["student_name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg["train"]["lr"] == pytest.approx(2e-5)
    assert cfg["generation"]["eval"]["batch_size"] == 8
    assert cfg["seed"] == 99
    assert cfg["smoke_flag"] is True


def test_run_name_and_immutable_run_dir(tmp_path: Path) -> None:
    cfg = load_config(
        config_path="configs/pilot/fkl_off.yaml",
        set_overrides=[f"paths.outputs_dir={tmp_path / 'outputs'}"],
    )
    smoke_name = format_run_name(cfg, smoke=True)
    assert smoke_name.startswith("smoke_p1_fkl_off_s42_")

    run_dir = prepare_run_dir(cfg, run_name="p1_fkl_off_s42_261205-0300")
    assert (run_dir / "config.yaml").exists()

    # Must strictly refuse overwriting an existing run folder
    with pytest.raises(FileExistsError):
        prepare_run_dir(cfg, run_name="p1_fkl_off_s42_261205-0300")


def test_save_lora_adapter_rejects_full_model(tmp_path: Path) -> None:
    plain_model = nn.Linear(8, 8)
    with pytest.raises(TypeError, match="Refusing to save non-PeftModel"):
        save_lora_adapter(plain_model, tmp_path / "bad_ckpt")


def test_trim_generated_ids_multi_eos_and_truncation() -> None:
    eos_set = {151643, 151645}
    # Hits <|im_end|> (151645) at index 2, followed by right-pad tokens
    ids_eos, ids_text, truncated = trim_generated_ids([10, 20, 151645, 151643, 151643], eos_set)
    assert ids_eos == [10, 20, 151645]
    assert ids_text == [10, 20]
    assert truncated is False

    # Never hits EOS -> truncated=True
    ids_eos2, ids_text2, truncated2 = trim_generated_ids([10, 20, 30, 40], eos_set)
    assert len(ids_eos2) == 4
    assert ids_text2 == [10, 20, 30, 40]
    assert truncated2 is True


def test_dotenv_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from distill.utils import load_dotenv_if_present
    import os

    monkeypatch.delenv("TEST_DISTILL_DUMMY_VAR", raising=False)
    (tmp_path / ".env").write_text("TEST_DISTILL_DUMMY_VAR='hello_hf'\n# comment\nEMPTY_VAR=\n", encoding="utf-8")
    load_dotenv_if_present(tmp_path)
    assert os.environ.get("TEST_DISTILL_DUMMY_VAR") == "hello_hf"
    assert "EMPTY_VAR" not in os.environ
    monkeypatch.delenv("TEST_DISTILL_DUMMY_VAR", raising=False)


def test_terciles_and_eval_metrics(tmp_path: Path) -> None:
    teacher_eval = [
        {"id": f"test_{i:04d}", "response_token_len": (i + 1) * 10, "correct": True, "strict_format_ok": True, "pred_answer": "1", "extraction_source": "strict_hash", "truncated": False}
        for i in range(9)
    ]
    terc_path = tmp_path / "terciles.json"
    terc_data = compute_and_save_terciles(teacher_eval, terc_path, source_run_name="base_3b")
    assert terc_data["bucket_counts"] == {"short": 3, "medium": 3, "long": 3}

    # Student gets 3/3 short, 2/3 medium (one via boxed fallback), 0/3 long
    student_eval = []
    for i in range(9):
        is_corr = i < 5
        strict_ok = i < 4
        student_eval.append(
            {
                "id": f"test_{i:04d}",
                "response_token_len": 50,
                "correct": is_corr,
                "strict_format_ok": strict_ok,
                "pred_answer": "1" if is_corr else "99",
                "extraction_source": "strict_hash" if strict_ok else ("boxed_fallback" if is_corr else "strict_hash"),
                "truncated": False,
            }
        )
    metrics = compute_eval_metrics(student_eval, split_name="eval_500", terciles_data=terc_data)
    assert metrics["pass_at_1"] == pytest.approx(5 / 9)
    assert metrics["strict_pass_at_1"] == pytest.approx(4 / 9)
    assert metrics["by_tercile"]["short"]["pass_at_1"] == pytest.approx(1.0)
    assert metrics["by_tercile"]["medium"]["pass_at_1"] == pytest.approx(2 / 3)
    assert metrics["by_tercile"]["long"]["pass_at_1"] == pytest.approx(0.0)
