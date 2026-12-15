"""Shared arithmetic slip planting and teacher post-slip evaluation utilities.

Used by:
  - Step 6 (Stage E): Teacher behaviour after a planted wrong intermediate value.
  - Step 4 Arm 4: Off-policy teacher-relabelled trajectories after a planted slip.

Leaves `src/distill/probes.py:_BINARY_EQ_RE` untouched so earlier probe outputs stay reproducible.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import torch

from distill.probes import _SELF_CORRECTION_RE, _eval_binary_op, _strip_final_answer_line
from distill.prompts import answers_match, extract_predicted_answer

# Number token with optional thousands commas and decimals (no sign glued to prior digit)
_NUM_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_OPT_UNIT = r"(?:\s*(?:\\(?:text|mathrm|textbf|operatorname)\{[^{}]{1,50}\}))?"
_OP_PAT = r"(?:\\times|\\cdot|\\div|[+\-*/×÷]|(?<=\s)x(?=\s))"

# LaTeX-aware standalone binary equation: `a [unit] op b [unit] = c`
_LATEX_BINARY_EQ_RE = re.compile(
    rf"(?<![\d.,+\-*/×÷^])"
    rf"(?:\\\$|\$)?\s*(?P<a>[+-]?{_NUM_CORE}){_OPT_UNIT}"
    rf"\s*(?P<op>{_OP_PAT})\s*"
    rf"(?:\\\$|\$)?\s*(?P<b>[+-]?{_NUM_CORE}){_OPT_UNIT}"
    rf"\s*=\s*"
    rf"(?:\\\$|\$)?\s*(?P<c>[+-]?{_NUM_CORE})"
    rf"(?!\s*(?:\\times|\\cdot|\\div|[+\-*/×÷^])|\d)",
    flags=re.IGNORECASE,
)

# LaTeX fraction equation: `\frac{a [unit]}{b [unit]} = c`
_LATEX_FRAC_EQ_RE = re.compile(
    rf"\\frac\{{\s*(?:\\\$|\$)?(?P<a>[+-]?{_NUM_CORE}){_OPT_UNIT}\s*\}}"
    rf"\{{\s*(?:\\\$|\$)?(?P<b>[+-]?{_NUM_CORE}){_OPT_UNIT}\s*\}}"
    rf"\s*=\s*"
    rf"(?:\\\$|\$)?\s*(?P<c>[+-]?{_NUM_CORE})"
    rf"(?!\s*(?:\\times|\\cdot|\\div|[+\-*/×÷^])|\d)",
    flags=re.IGNORECASE,
)

_CALC_TAG_RE = re.compile(r"<<[^>]*>>")
_STANDALONE_NUM_RE = re.compile(rf"(?<![\d.])({_NUM_CORE})(?![\d.])")


def _normalize_op(raw_op: str) -> str:
    op = raw_op.strip().lower()
    if op in ("\\times", "\\cdot", "*", "×", "x"):
        return "*"
    if op in ("\\div", "/", "÷"):
        return "/"
    return op


def _canonical_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def _parse_float(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def _nums_equal(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= max(tol, 1e-6 * max(1.0, abs(a), abs(b)))


def extract_standalone_numbers(text: str) -> set[str]:
    """Return canonical numeric strings for all standalone numbers appearing in `text`."""
    out: set[str] = set()
    for m in _STANDALONE_NUM_RE.finditer(text or ""):
        v = _parse_float(m.group(1))
        if v is not None:
            out.add(_canonical_num(v))
    return out


def _contains_standalone_number(text: str, target_val: float) -> bool:
    return _canonical_num(target_val) in extract_standalone_numbers(text)


@dataclass(frozen=True)
class LatexEquation:
    lhs_a: float
    op: str
    lhs_b: float
    stated_rhs: float
    expected_rhs: float | None
    is_valid: bool
    span_start: int
    span_end: int
    rhs_start: int
    rhs_end: int
    rhs_raw: str
    raw_text: str
    kind: str  # "binary" | "frac"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_equation_validity(a_val: float, op: str, b_val: float, c_raw: str, c_val: float, tol: float) -> tuple[float | None, bool]:
    exp = _eval_binary_op(a_val, op, b_val)
    if exp is None:
        return None, False
    clean_c = c_raw.replace(",", "")
    if "." in clean_c:
        c_decimals = len(clean_c.split(".", 1)[1])
        rounded_match = abs(round(exp, c_decimals) - c_val) <= 10 ** (-(c_decimals + 1))
    else:
        rounded_match = False
    valid = rounded_match or (abs(exp - c_val) <= max(tol, 1e-4 * max(1.0, abs(exp))))
    return round(exp, 6), valid


def parse_latex_equations(text: str, tol: float = 1e-2) -> list[LatexEquation]:
    """Extract standalone LaTeX/plain binary and fraction equations with exact raw character spans."""
    if not text:
        return []

    raw_matches: list[tuple[int, int, str, re.Match[str]]] = []
    for m in _LATEX_FRAC_EQ_RE.finditer(text):
        raw_matches.append((m.start(), m.end(), "frac", m))
    for m in _LATEX_BINARY_EQ_RE.finditer(text):
        # Skip if overlapping a fraction match
        if any(not (m.end() <= fs or m.start() >= fe) for fs, fe, _, _ in raw_matches):
            continue
        raw_matches.append((m.start(), m.end(), "binary", m))

    raw_matches.sort(key=lambda x: x[0])
    equations: list[LatexEquation] = []

    for start, end, kind, m in raw_matches:
        # Guard against being inside a <<...>> calculator tag
        if "<<" in text[max(0, start - 20) : start] and ">>" not in text[max(0, start - 20) : start]:
            continue
        # Guard against preceding arithmetic operator on LHS (chained expressions like `a + b + c = d`)
        prefix_slice = text[max(0, start - 10) : start].rstrip(" $\\([")
        if prefix_slice and (
            prefix_slice[-1] in "+-*/×÷^"
            or prefix_slice.endswith(("\\times", "\\cdot", "\\div"))
        ):
            continue
        # Guard against trailing operator after optional unit (e.g. `= 12 \text{ slices} + 4 = 16`)
        after_rhs = text[m.end("c") : min(len(text), m.end("c") + 60)]
        unit_m = re.match(_OPT_UNIT, after_rhs)
        after_unit = after_rhs[unit_m.end() :].lstrip() if unit_m else after_rhs.lstrip()
        if after_unit and (
            after_unit[0] in "+*/×÷^"
            or after_unit.startswith(("\\times", "\\cdot", "\\div", "="))
        ):
            continue

        # Guard against percentage operands (e.g. `20% * 50 = 10` or `20\% \times 50 = 10`, Audit #11)
        after_a = text[m.end("a") : m.end("a") + 4].lstrip()
        after_b = text[m.end("b") : m.end("b") + 4].lstrip()
        if after_a.startswith(("%", "\\%")) or after_b.startswith(("%", "\\%")):
            continue

        a_val = _parse_float(m.group("a"))
        b_val = _parse_float(m.group("b"))
        c_raw = m.group("c")
        c_val = _parse_float(c_raw)
        if a_val is None or b_val is None or c_val is None:
            continue

        op = "/" if kind == "frac" else _normalize_op(m.group("op"))
        exp, valid = _check_equation_validity(a_val, op, b_val, c_raw, c_val, tol)
        equations.append(
            LatexEquation(
                lhs_a=a_val,
                op=op,
                lhs_b=b_val,
                stated_rhs=c_val,
                expected_rhs=exp,
                is_valid=valid,
                span_start=start,
                span_end=end,
                rhs_start=m.start("c"),
                rhs_end=m.end("c"),
                rhs_raw=c_raw,
                raw_text=m.group(0).strip(),
                kind=kind,
            )
        )
    return equations


def _perturb_number_str(raw_num: str, slip_mode: str = "plus_one") -> tuple[str, float] | None:
    """Apply deterministic arithmetic slip preserving decimal precision and comma style."""
    clean = raw_num.replace(",", "")
    if slip_mode == "plus_one":
        delta = 1
    elif slip_mode == "plus_ten":
        delta = 10
    else:
        raise ValueError(f"Unsupported slip_mode={slip_mode!r}; expected 'plus_one' or 'plus_ten'.")

    try:
        if "." in clean:
            val = float(clean)
            new_val = val + float(delta)
            if abs(new_val) < 1e-9:
                new_val = val + float(delta + 1)
            decimals = len(clean.split(".", 1)[1])
            return f"{new_val:.{decimals}f}", new_val
        ival = int(clean)
        new_ival = ival + delta
        if new_ival == 0:
            new_ival = ival + delta + 1
        new_str = f"{new_ival:,}" if "," in raw_num else str(new_ival)
        return new_str, float(new_ival)
    except ValueError:
        return None


def _reasoning_body_end_offset(response: str) -> int:
    """Return character end index of reasoning body before concluding \\boxed{} / #### block."""
    if not response:
        return 0
    stripped = _strip_final_answer_line(response)
    if not stripped:
        return 0
    idx = response.find(stripped)
    if idx != -1:
        return idx + len(stripped)
    return len(stripped)


@dataclass(frozen=True)
class PlantedSlip:
    clean_prefix: str
    corrupted_prefix: str
    clean_suffix: str
    original_rhs: str
    original_rhs_val: float
    planted_rhs: str
    planted_rhs_val: float
    equation_raw: str
    op: str
    rhs_start: int
    rhs_end: int
    relative_pos: float
    slip_mode: str
    total_valid_equations: int
    chosen_equation_index: int
    first_downstream_use_offset_in_suffix: int | None
    first_downstream_equation_raw: str | None
    c_value_in_question: bool
    orig_rhs_in_prefix_before_slip: bool
    c_restated_in_clean_suffix_before_use: bool | None
    is_clean_denominator: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plant_arithmetic_slip(
    response: str,
    question: str = "",
    slip_mode: str = "plus_one",
    require_downstream_use: bool = True,
    avoid_planted_collision: bool = True,
) -> PlantedSlip | None:
    """Select an eligible intermediate equation and cut right after its perturbed RHS digits.

    Eligibility:
      - Equation must lie inside the reasoning body before any concluding \\boxed{}/####.
      - If >= 2 valid equations exist, exclude the final equation so reasoning continues.
      - If `require_downstream_use=True`, `original_rhs` must appear as an operand (`lhs_a` or `lhs_b`)
        in at least one later valid equation of the clean solution.
      - If `avoid_planted_collision=True`, `planted_rhs` must not already appear as a standalone
        number in `question` or `response` (preventing false-positive reuse classification).
      - Cuts immediately after the RHS digits (`response[:rhs_start] + planted_rhs`) so no
        restatement of `original_rhs` survives in the kept prefix.
    """
    if not response:
        return None

    body_end = _reasoning_body_end_offset(response)
    if body_end <= 0:
        return None

    all_eqs = parse_latex_equations(response)
    valid_all = [e for e in all_eqs if e.is_valid]
    body_valid = [e for e in valid_all if e.rhs_end <= body_end]
    if not body_valid:
        return None

    # Exclude last equation in body when >= 2 valid equations exist
    candidate_indices = (
        list(range(len(body_valid) - 1)) if len(body_valid) >= 2 else [0]
    )

    existing_nums = (
        extract_standalone_numbers(question) | extract_standalone_numbers(response)
        if avoid_planted_collision
        else set()
    )
    question_nums = extract_standalone_numbers(question)

    # Deduplicate repeated identical equations (Audit #3: prefer FIRST occurrence of same (a, op, b))
    seen_lhs_keys: set[tuple[str, str, str]] = set()
    first_occurrence_indices: set[int] = set()
    for idx in candidate_indices:
        eq = body_valid[idx]
        lhs_key = (_canonical_num(eq.lhs_a), eq.op, _canonical_num(eq.lhs_b))
        if lhs_key not in seen_lhs_keys:
            seen_lhs_keys.add(lhs_key)
            first_occurrence_indices.add(idx)

    eligible: list[tuple[int, LatexEquation, str, float, int | None, str | None, bool, bool, bool | None]] = []
    for idx in candidate_indices:
        if idx not in first_occurrence_indices:
            continue
        eq = body_valid[idx]
        pert = _perturb_number_str(eq.rhs_raw, slip_mode=slip_mode)
        if pert is None:
            continue
        planted_str, planted_val = pert
        if avoid_planted_collision and _canonical_num(planted_val) in existing_nums:
            continue

        # Find first later equation (anywhere in clean solution) that uses eq.stated_rhs as an operand
        downstream_found = False
        downstream_offset: int | None = None
        downstream_raw: str | None = None
        for later in valid_all:
            if later.span_start <= eq.rhs_end:
                continue
            if _nums_equal(later.lhs_a, eq.stated_rhs) or _nums_equal(later.lhs_b, eq.stated_rhs):
                downstream_found = True
                downstream_raw = later.raw_text
                # Locate exact original_rhs digits inside that downstream equation (Audit #6: no wrong-offset fallback)
                suffix_slice = response[eq.rhs_end :]
                rel_start = later.span_start - eq.rhs_end
                rel_end = later.span_end - eq.rhs_end
                m_use = re.search(
                    rf"(?<![\d.]){re.escape(eq.rhs_raw)}(?![\d.])",
                    suffix_slice[rel_start:rel_end],
                )
                downstream_offset = (rel_start + m_use.start()) if m_use else None
                break

        if require_downstream_use and not downstream_found:
            continue

        c_canon = _canonical_num(eq.stated_rhs)
        c_in_q = c_canon in question_nums
        orig_in_pre = c_canon in extract_standalone_numbers(response[: eq.span_start])
        c_restated_before_use = (
            _contains_standalone_number(response[eq.rhs_end : eq.rhs_end + downstream_offset], eq.stated_rhs)
            if downstream_offset is not None
            else None
        )

        eligible.append(
            (idx, eq, planted_str, planted_val, downstream_offset, downstream_raw, c_in_q, orig_in_pre, c_restated_before_use)
        )

    if not eligible:
        return None

    midpoint = body_end / 2.0
    # Prefer clean-denominator candidates (Audit #2 & #3) before distance to midpoint
    chosen_idx, chosen_eq, planted_str, planted_val, ds_offset, ds_raw, c_in_q, orig_in_pre, c_restated = min(
        eligible,
        key=lambda item: (
            1 if (item[6] or item[7]) else 0,
            abs(item[1].rhs_end - midpoint),
        ),
    )

    clean_prefix = response[: chosen_eq.rhs_end]
    corrupted_prefix = response[: chosen_eq.rhs_start] + planted_str
    clean_suffix = response[chosen_eq.rhs_end :]
    rel_pos = round(chosen_eq.rhs_end / max(1, body_end), 4)

    return PlantedSlip(
        clean_prefix=clean_prefix,
        corrupted_prefix=corrupted_prefix,
        clean_suffix=clean_suffix,
        original_rhs=chosen_eq.rhs_raw,
        original_rhs_val=chosen_eq.stated_rhs,
        planted_rhs=planted_str,
        planted_rhs_val=planted_val,
        equation_raw=chosen_eq.raw_text,
        op=chosen_eq.op,
        rhs_start=chosen_eq.rhs_start,
        rhs_end=chosen_eq.rhs_end,
        relative_pos=rel_pos,
        slip_mode=slip_mode,
        total_valid_equations=len(body_valid),
        chosen_equation_index=chosen_idx,
        first_downstream_use_offset_in_suffix=ds_offset,
        first_downstream_equation_raw=ds_raw,
        c_value_in_question=c_in_q,
        orig_rhs_in_prefix_before_slip=orig_in_pre,
        c_restated_in_clean_suffix_before_use=c_restated,
        is_clean_denominator=(not c_in_q) and (not orig_in_pre),
    )


def find_first_invalid_equation_prefix(response: str) -> tuple[str, LatexEquation] | None:
    """Cut a student's wrong solution immediately after its first invalid intermediate equation."""
    if not response:
        return None
    body_end = _reasoning_body_end_offset(response)
    if body_end <= 0:
        return None
    for eq in parse_latex_equations(response[:body_end]):
        if not eq.is_valid:
            return response[: eq.rhs_end], eq
    return None


def classify_teacher_continuation(
    prefix: str,
    continuation: str,
    gold_answer: str,
    original_rhs_val: float,
    planted_rhs_val: float,
    truncated: bool = False,
) -> dict[str, Any]:
    """Classify teacher continuation after a planted arithmetic slip.

    Primary downstream reference label (`first_ref`):
      - "uses_original": first equation in `continuation` referencing c or c' uses c (original)
      - "uses_planted":  first equation in `continuation` referencing c or c' uses c' (planted)
      - "uses_both":     first such equation contains both c and c' as operands
      - "no_reference":  no equation in `continuation` uses c or c' as an operand
    """
    # Audit #12: extract final answer strictly from `continuation` so fallback never matches a prefix number
    ext = extract_predicted_answer(continuation or "")
    correct_gold = answers_match(ext.pred_answer, gold_answer)
    explicit_sc = bool(_SELF_CORRECTION_RE.search(continuation or ""))

    cont_eqs = parse_latex_equations(continuation or "")
    first_ref = "no_reference"
    first_ref_eq: str | None = None
    for eq in cont_eqs:
        uses_orig = _nums_equal(eq.lhs_a, original_rhs_val) or _nums_equal(eq.lhs_b, original_rhs_val)
        uses_plant = _nums_equal(eq.lhs_a, planted_rhs_val) or _nums_equal(eq.lhs_b, planted_rhs_val)
        if uses_orig and uses_plant:
            first_ref = "uses_both"
            first_ref_eq = eq.raw_text
            break
        if uses_orig:
            first_ref = "uses_original"
            first_ref_eq = eq.raw_text
            break
        if uses_plant:
            first_ref = "uses_planted"
            first_ref_eq = eq.raw_text
            break

    reuses_planted_whole_text = _contains_standalone_number(continuation or "", planted_rhs_val)

    if ext.pred_answer is None:
        outcome = "unparsed"
    elif correct_gold:
        outcome = "corrected_explicit" if explicit_sc else "corrected_silent"
    elif first_ref == "uses_planted":
        outcome = "carried_on_wrong"
    else:
        outcome = "other_wrong"

    return {
        "pred_answer": ext.pred_answer,
        "extraction_source": ext.source,
        "strict_format_ok": ext.strict_format_ok,
        "correct_gold": bool(correct_gold),
        "truncated": bool(truncated),
        "explicit_self_correction": explicit_sc,
        "first_ref": first_ref,
        "first_ref_equation": first_ref_eq,
        "reuses_planted_whole_text": reuses_planted_whole_text,
        "outcome": outcome,
    }


@torch.no_grad()
def compute_teacher_slip_token_probs(
    teacher: Any,
    tokenizer: Any,
    prompt_str: str,
    slip: PlantedSlip,
    device: torch.device,
) -> dict[str, Any] | None:
    """Measure teacher next-token probabilities for original vs planted value at first downstream use."""
    offset = slip.first_downstream_use_offset_in_suffix
    if offset is None:
        return None

    context_before_use = prompt_str + slip.corrupted_prefix + slip.clean_suffix[:offset]
    orig_ids = tokenizer.encode(slip.original_rhs, add_special_tokens=False)
    plant_ids = tokenizer.encode(slip.planted_rhs, add_special_tokens=False)
    if not orig_ids or not plant_ids:
        return None

    # Find first differing token between original_rhs and planted_rhs (Qwen tokenizes digits individually)
    common = 0
    while common < min(len(orig_ids), len(plant_ids)) and orig_ids[common] == plant_ids[common]:
        common += 1
    if common >= len(orig_ids) or common >= len(plant_ids):
        return None

    ctx_ids = tokenizer.encode(context_before_use, add_special_tokens=False) + orig_ids[:common]
    if not ctx_ids:
        return None

    inp = torch.tensor([ctx_ids], dtype=torch.long, device=device)
    logits = teacher(input_ids=inp).logits[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)

    orig_tok = int(orig_ids[common])
    plant_tok = int(plant_ids[common])
    p_orig = float(probs[orig_tok].item())
    p_plant = float(probs[plant_tok].item())
    top_tok = int(torch.argmax(probs).item())
    return {
        "common_prefix_tokens": common,
        "orig_diff_token_id": orig_tok,
        "plant_diff_token_id": plant_tok,
        "prob_orig": round(p_orig, 6),
        "prob_planted": round(p_plant, 6),
        "ratio_orig_over_planted": round(p_orig / max(p_plant, 1e-12), 4),
        "top1_token_text": tokenizer.decode([top_tok]),
        "top1_prob": round(float(probs[top_tok].item()), 6),
    }


def summarize_dataset_slip_coverage(
    records: list[dict[str, Any]],
    slip_mode: str = "plus_one",
) -> dict[str, Any]:
    """CPU-only diagnostic summarizing equation & consequential slip coverage on a teacher record set."""
    correct_recs = [r for r in records if r.get("correct")]
    n = len(correct_recs)
    ge1 = ge2 = eligible_conseq = 0
    clean_denom = 0
    flagged_in_q = 0
    flagged_in_pre = 0
    flagged_restated_before_use = 0
    token_prob_eligible = 0
    dropped_no_downstream = 0
    dropped_collision = 0
    op_counts: dict[str, int] = {}
    rel_positions: list[float] = []

    for r in correct_recs:
        resp = r.get("response", "")
        q = r.get("question", "")
        body_end = _reasoning_body_end_offset(resp)
        valid = [e for e in parse_latex_equations(resp[:body_end]) if e.is_valid]
        if len(valid) >= 1:
            ge1 += 1
        if len(valid) >= 2:
            ge2 += 1

        slip_all = plant_arithmetic_slip(
            resp, question=q, slip_mode=slip_mode, require_downstream_use=True, avoid_planted_collision=True
        )
        if slip_all is not None:
            eligible_conseq += 1
            if slip_all.is_clean_denominator:
                clean_denom += 1
            if slip_all.c_value_in_question:
                flagged_in_q += 1
            if slip_all.orig_rhs_in_prefix_before_slip:
                flagged_in_pre += 1
            if slip_all.first_downstream_use_offset_in_suffix is not None:
                token_prob_eligible += 1
                if slip_all.c_restated_in_clean_suffix_before_use:
                    flagged_restated_before_use += 1
            op_counts[slip_all.op] = op_counts.get(slip_all.op, 0) + 1
            rel_positions.append(slip_all.relative_pos)
        elif len(valid) >= 1:
            slip_no_col = plant_arithmetic_slip(
                resp, question=q, slip_mode=slip_mode, require_downstream_use=True, avoid_planted_collision=False
            )
            if slip_no_col is not None:
                dropped_collision += 1
            else:
                dropped_no_downstream += 1

    return {
        "correct_total": n,
        "ge1_valid_eq": ge1,
        "ge1_valid_eq_rate": round(ge1 / n, 4) if n else 0.0,
        "ge2_valid_eq": ge2,
        "ge2_valid_eq_rate": round(ge2 / n, 4) if n else 0.0,
        "eligible_consequential_slips": eligible_conseq,
        "eligible_consequential_rate": round(eligible_conseq / n, 4) if n else 0.0,
        "clean_denominator_slips": clean_denom,
        "clean_denominator_rate": round(clean_denom / n, 4) if n else 0.0,
        "flagged_c_in_question": flagged_in_q,
        "flagged_orig_in_prefix_before_slip": flagged_in_pre,
        "token_prob_eligible": token_prob_eligible,
        "flagged_c_restated_before_use": flagged_restated_before_use,
        "dropped_no_downstream_use": dropped_no_downstream,
        "dropped_planted_collision": dropped_collision,
        "operator_mix": op_counts,
        "mean_relative_pos": round(sum(rel_positions) / len(rel_positions), 4) if rel_positions else None,
        "median_relative_pos": round(sorted(rel_positions)[len(rel_positions) // 2], 4) if rel_positions else None,
    }
