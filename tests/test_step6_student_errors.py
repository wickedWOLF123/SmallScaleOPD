"""CPU unit tests for Step 6 Item 7: real 0.5B fkl_off student-error single-pass cutting, dev_500 guard, and end-to-end mock."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "run_step6_student_errors", _ROOT / "scripts/run_step6_student_errors.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_single_pass_first_wrong_step_ordering() -> None:
    """Audit High #1: earlier divergent step MUST be cut before a later arithmetic slip."""
    mod = _load_mod()
    txt = "Step 1: 10 + 5 = 15.\nStep 2: 15 * 2 = 31.\nFinal answer: \\boxed{31}"
    # 15 is NOT in valid_target_values ({12, 24}), so Step 1 is divergent BEFORE Step 2's arith slip!
    cut = mod.find_first_wrong_student_step(txt, {"12", "24"})
    assert cut is not None
    assert cut["error_type"] == "reasoning_divergent_step"
    assert cut["eq_index"] == 0
    assert cut["is_strictly_intermediate"] is True
    assert cut["pre_error_prefix"].strip() == "Step 1:"
    assert cut["post_error_prefix"].endswith("15")

    # When Step 1 IS valid and in gold ({15}), Step 2's arith slip is caught
    cut2 = mod.find_first_wrong_student_step(txt, {"15", "30"})
    assert cut2 is not None
    assert cut2["error_type"] == "arith_slip"
    assert cut2["eq_index"] == 1
    assert cut2["wrong_rhs_norm"] == "31"


def test_dev_500_guard_rejects_test_ids(tmp_path: Path) -> None:
    """Audit Medium #4: refuse any non-dev_500 IDs (zero eval_full leakage)."""
    mod = _load_mod()
    dev_ids = _ROOT / "data/splits/dev_500_ids.json"
    with pytest.raises(ValueError, match="non-dev_500"):
        mod.validate_dev_split_ids([{"id": "test_0001"}], dev_ids, label="student_eval")


def test_step6_student_errors_main_end_to_end_mock(tmp_path: Path, monkeypatch) -> None:
    """Audit Medium #5: exercise main() end-to-end with mocked model & dev_500 rows."""
    from distill.generation import GeneratedSample

    mod = _load_mod()
    dev_ids = json.loads((_ROOT / "data/splits/dev_500_ids.json").read_text())["ids"]
    pid = dev_ids[0]  # e.g., train_XXXX
    pid_idx = int(pid.split("_")[1])

    stud_file = tmp_path / "stud.jsonl"
    teach_file = tmp_path / "teach.jsonl"
    stud_file.write_text(
        json.dumps(
            {
                "id": pid,
                "question": "Q",
                "gold_answer": "24",
                "pred_answer": "30",
                "correct": False,
                "response": "Step 1: 10 + 5 = 15.\nStep 2: 15 * 2 = 30.\n\\boxed{30}",
            }
        )
        + "\n"
    )
    teach_file.write_text(
        json.dumps(
            {
                "id": pid,
                "question": "Q",
                "gold_answer": "24",
                "pred_answer": "24",
                "correct": True,
                "response": "Step 1: 10 + 2 = 12.\nStep 2: 12 * 2 = 24.\n\\boxed{24}",
            }
        )
        + "\n"
    )

    class _FakeDS(list):
        pass

    fake_train = _FakeDS([{"answer": "<<10+2=12>> <<12*2=24>>\n#### 24"}] * (pid_idx + 1))

    class _FakeTok:
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(c) % 100 for c in text]

        def decode(self, ids, skip_special_tokens: bool = True):
            return ""

    call_n = {"k": 0}

    def fake_gen_from_ids(**kwargs):
        call_n["k"] += 1
        # Call 1 = pre_error_control -> recovers gold 24; Call 2 = post_error -> carries on wrong 30
        ans = "24" if call_n["k"] == 1 else "30"
        return [
            GeneratedSample(text=f" then 15 * 2 = {ans}. \\boxed{{{ans}}}", token_ids=[1, 2], response_token_len=8, truncated=False)
            for _ in kwargs["input_id_lists"]
        ]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **kw: fake_train))
    monkeypatch.setattr(mod, "load_model_for_eval", lambda **kw: (object(), _FakeTok(), "cpu"))
    monkeypatch.setattr(mod, "generate_batched_from_ids", fake_gen_from_ids)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_step6_student_errors.py",
            "--config",
            str(_ROOT / "configs/base.yaml"),
            "--student-eval",
            str(stud_file),
            "--teacher-eval",
            str(teach_file),
            "--run-name",
            "test_s6_real_e2e",
            "--set",
            f"paths.outputs_dir={tmp_path}",
        ],
    )
    mod.main()

    out_dir = tmp_path / "test_s6_real_e2e"
    assert (out_dir / "meta.json").exists()
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["same_problem_pre_error_control"]["rate"] == 1.0
    assert metrics["all_real_student_mistakes"]["recovered_gold"]["rate"] == 0.0
    assert metrics["all_real_student_mistakes"]["carried_on_wrong"]["rate"] == 1.0
