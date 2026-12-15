"""Fast CPU checks for GSM8K prompt formatting and deterministic answer extraction."""

from __future__ import annotations

import pytest

from distill.prompts import (
    answers_match,
    extract_gold_answer,
    extract_predicted_answer,
    normalize_number,
    render_prompt,
)


def test_normalize_number_variants() -> None:
    assert normalize_number("42") == "42"
    assert normalize_number("  $1,234.00 ") == "1234"
    assert normalize_number("+007") == "7"
    assert normalize_number("-0.0") == "0"
    assert normalize_number("-15") == "-15"
    assert normalize_number("12.50") == "12.5"
    assert normalize_number("\\text{99 dollars}") == "99"
    assert normalize_number("2{,}500") == "2500"
    assert normalize_number("2 \\times 9 = 18") == "18"
    assert normalize_number("\\frac{3}{4}") == "0.75"
    assert normalize_number("no digits here") is None


def test_extract_gold_answer() -> None:
    gsm8k_gold = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n48+24 = <<48+24=72>>72.\n#### 72"
    assert extract_gold_answer(gsm8k_gold) == "72"

    with_commas = "Total revenue is $12,500.\n#### 12,500"
    assert extract_gold_answer(with_commas) == "12500"

    with pytest.raises(ValueError):
        extract_gold_answer("Solution missing hash marker 72")


def test_extract_predicted_primary_boxed_and_hash_fallback() -> None:
    # D9 Tier 1 (Primary): \boxed{...} -> strict_format_ok = True
    boxed = "We compute 9 * 12 = 108. So the final answer is \\boxed{1,080}."
    res = extract_predicted_answer(boxed)
    assert res.pred_answer == "1080"
    assert res.strict_pred_answer == "1080"
    assert res.strict_format_ok is True
    assert res.source == "strict_boxed"

    # Nested braces inside \boxed{\text{...}}
    nested = "Hence \\boxed{\\text{$56}}."
    res_nested = extract_predicted_answer(nested)
    assert res_nested.pred_answer == "56"
    assert res_nested.strict_format_ok is True
    assert res_nested.source == "strict_boxed"

    # Boxed inside #### still resolves to Tier 1 strict_boxed
    res3 = extract_predicted_answer("Final result:\n#### \\boxed{-42}")
    assert res3.pred_answer == "-42"
    assert res3.strict_format_ok is True
    assert res3.source == "strict_boxed"

    # D9 Tier 2 (Fallback): legacy '#### <number>' -> strict_format_ok = False
    res_h = extract_predicted_answer("Step 1: 10 + 5 = 15.\n#### 15")
    assert res_h.pred_answer == "15"
    assert res_h.strict_pred_answer is None
    assert res_h.strict_format_ok is False
    assert res_h.source == "hash_fallback"

    res2 = extract_predicted_answer("Therefore she earns:\n#### $1,250.00.")
    assert res2.pred_answer == "1250"
    assert res2.strict_format_ok is False
    assert res2.source == "hash_fallback"


def test_extract_predicted_uses_last_valid_hash_and_ignores_placeholder() -> None:
    text = (
        "Remember to output #### <number> at the end.\n"
        "First sub-answer: 3 * 4 = 12.\n"
        "#### 12\n"
        "Wait, multiply by 2: 24.\n"
        "#### 24"
    )
    res = extract_predicted_answer(text)
    assert res.pred_answer == "24"
    assert res.strict_format_ok is False
    assert res.source == "hash_fallback"

    # Echoed placeholder with \boxed{} hits Tier 1 strict_boxed
    echo_then_box = "Format: #### <number>\nThus the answer is \\boxed{88}."
    res_box = extract_predicted_answer(echo_then_box)
    assert res_box.pred_answer == "88"
    assert res_box.strict_pred_answer == "88"
    assert res_box.strict_format_ok is True
    assert res_box.source == "strict_boxed"


def test_extract_predicted_conclusion_fallback_and_no_loose_trailing_number() -> None:
    # Explicit non-boxed concluding sentence ('So, the total ... is **260**.')
    concl = "Step 2: 20 + 80 + 160 = 260.\n\nSo, the total number of sheep is **260**."
    res_concl = extract_predicted_answer(concl)
    assert res_concl.pred_answer == "260"
    assert res_concl.strict_format_ok is False
    assert res_concl.source == "conclusion_fallback"

    # Truncated mid-thought response without \boxed{}, ####, or conclusion MUST NOT guess last number
    truncated = "Step 3: Next we multiply 14 by 3 to get 42 and then add 7 which gives"
    res_trunc = extract_predicted_answer(truncated)
    assert res_trunc.pred_answer is None
    assert res_trunc.strict_format_ok is False
    assert res_trunc.source == "none"


def test_answers_match_and_render_prompt() -> None:
    assert answers_match("1,200.0", "1200") is True
    assert answers_match("-5", "-5.00") is True
    assert answers_match(None, "5") is False
    assert answers_match("41", "42") is False

    prompt = render_prompt(tokenizer=None, question="What is 2 + 2?", cfg={})
    assert "#### <number>" in prompt
    assert "What is 2 + 2?" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")
