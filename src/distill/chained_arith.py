"""Controlled Chained-Arithmetic Task (Step 5a: Stages C1, D1, D3, and Step 6 half).

Key design invariants (from the Step 5a design review):
  1. Stationary per-step difficulty across all positions i = 1..k:
     - Pure add/sub presets use an exact reversible Markov chain on [lo, hi] initialized
       at its exact stationary distribution pi(v) propto |N(v)|, so the joint distribution
       of (v_{i-1}, op_i, b_i, v_i) is mathematically identical at every step i.
     - Mixed (+, -, *) preset uses an ergodic bounded kernel with burn-in >= 80 steps
       (mixing rate < 0.35^80 ~ 1e-37) so step 1 and step 16 share the same stationary law.
  2. Strict split isolation:
     - 6 disjoint splits (`eval`, `eval_extrap`, `dev`, `calib`, `train`, `sft_teacher`)
       with distinct seeds and global (start_value, ops) deduplication across all splits & k.
  3. Primary compounding readout:
     - Per-position conditional step error measured BOTH free-running (own prefix) AND
       teacher-forced (gold prefix, via exact 1-forward-pass greedy match), yielding
       `shift_gap(i) = e_free(i) - e_tf(i)`.
  4. Detailed error taxonomy per step:
     - `copy_error`, `op_misread_error`, `compute_error`, `format_missing_error`,
       aligned by written step number with missing steps always counted in the denominator.
  5. Step 6 chained-arithmetic slip evaluation:
     - Plants +1 and +10 slips at m = k // 2, classifies continuations into
       `carries_on_from_planted` / `recomputes_orig` / `other`, and scores teacher
       next-token probability at step m + 1 for v_tilde vs v_orig.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from distill.prompts import answers_match, extract_predicted_answer, render_prompt


# ---------------------------------------------------------------------------
# Preset definitions (exact stationary reversible / burned-in Markov chains)
# ---------------------------------------------------------------------------

CHAINED_PRESETS: dict[str, dict[str, Any]] = {
    "add_sub_2d": {
        "kind": "reversible_add_sub",
        "state_lo": 10,
        "state_hi": 99,
        "delta_lo": 1,
        "delta_hi": 89,
        "description": "2-digit state [10, 99], exact stationary reversible walk (+/-; uniform degree on [10, 99]).",
    },
    "add_sub_3d_2d": {
        "kind": "reversible_add_sub",
        "state_lo": 100,
        "state_hi": 999,
        "delta_lo": 10,
        "delta_hi": 99,
        "description": "3-digit state [100, 999] with 2-digit operands [10, 99] (exact stationary reversible walk, +/-).",
    },
    "add_sub_3d": {
        "kind": "reversible_add_sub",
        "state_lo": 100,
        "state_hi": 999,
        "delta_lo": 10,
        "delta_hi": 899,
        "description": "3-digit state [100, 999] with 2-3 digit operands [10, 899] (exact stationary reversible walk, +/-).",
    },
    "mixed_3d": {
        "kind": "ergodic_mixed",
        "state_lo": 10,
        "state_hi": 999,
        "delta_lo": 10,
        "delta_hi": 899,
        "mul_prob": 0.35,
        "mul_factors": (2, 3, 4),
        "burn_in": 80,
        "description": "Bounded [10, 999] mixing +, -, and * (x2/x3/x4 when product <= 999), burned in to stationarity.",
    },
}

DEFAULT_LENGTHS: tuple[int, ...] = (4, 8, 12, 16)

# Fixed canonical split order: held-out splits generated FIRST so train size changes never touch eval!
CANONICAL_SPLIT_ORDER: tuple[str, ...] = (
    "eval",
    "eval_extrap",
    "dev",
    "calib",
    "train",
    "sft_teacher",
)

SPLIT_SEED_OFFSETS: dict[str, int] = {
    "eval": 505_001,
    "eval_extrap": 606_001,
    "dev": 202_001,
    "calib": 101_001,
    "train": 404_001,
    "sft_teacher": 303_001,
}


def task_tag_for_preset(preset: str) -> str:
    if preset not in CHAINED_PRESETS:
        raise ValueError(f"Unknown chained_arith preset {preset!r}; expected one of {sorted(CHAINED_PRESETS)}")
    return f"chained_arith:{preset}"


def _build_reversible_tables(
    lo: int, hi: int, delta_lo: int, delta_hi: int
) -> tuple[list[int], list[float], dict[int, list[int]]]:
    """Build exact neighbor lists and stationary distribution pi(v) propto |N(v)|."""
    states = list(range(lo, hi + 1))
    neighbors: dict[int, list[int]] = {}
    weights: list[float] = []
    for v in states:
        nbrs = [u for u in states if delta_lo <= abs(u - v) <= delta_hi]
        if not nbrs:
            raise ValueError(f"State {v} has zero neighbors for [{lo}, {hi}], delta=[{delta_lo}, {delta_hi}]")
        neighbors[v] = nbrs
        weights.append(float(len(nbrs)))
    return states, weights, neighbors


_REVERSIBLE_CACHE: dict[str, tuple[list[int], list[float], dict[int, list[int]]]] = {}


def _get_reversible_tables(preset: str) -> tuple[list[int], list[float], dict[int, list[int]]]:
    if preset not in _REVERSIBLE_CACHE:
        spec = CHAINED_PRESETS[preset]
        _REVERSIBLE_CACHE[preset] = _build_reversible_tables(
            int(spec["state_lo"]),
            int(spec["state_hi"]),
            int(spec["delta_lo"]),
            int(spec["delta_hi"]),
        )
    return _REVERSIBLE_CACHE[preset]


def _step_ergodic_mixed(v: int, spec: dict[str, Any], rng: random.Random) -> tuple[str, int, int]:
    lo = int(spec["state_lo"])
    hi = int(spec["state_hi"])
    delta_lo = int(spec["delta_lo"])
    mul_prob = float(spec["mul_prob"])
    mul_factors = tuple(int(m) for m in spec["mul_factors"])

    valid_muls = [m for m in mul_factors if lo <= v * m <= hi]
    if valid_muls and rng.random() < mul_prob:
        m = rng.choice(valid_muls)
        return "*", m, v * m

    # Uniform jump on [lo, hi] with |u - v| >= delta_lo
    while True:
        u = rng.randint(lo, hi)
        if abs(u - v) >= delta_lo:
            if u > v:
                return "+", u - v, u
            return "-", v - u, u


def apply_op(prev_val: int, op: str, operand: int) -> int:
    if op == "+":
        return prev_val + operand
    if op == "-":
        return prev_val - operand
    if op == "*":
        return prev_val * operand
    raise ValueError(f"Unsupported op {op!r}")


def format_op_instruction(op: str, operand: int) -> str:
    if op == "+":
        return f"add {operand}"
    if op == "-":
        return f"subtract {operand}"
    if op == "*":
        return f"multiply by {operand}"
    raise ValueError(f"Unsupported op {op!r}")


def build_chained_question(start_value: int, ops: Sequence[tuple[str, int]]) -> str:
    """Format the chained-arithmetic question (paired with 1-shot ChatML example in Step 5a configs)."""
    k = len(ops)
    op_lines = "\n".join(f"{i}. {format_op_instruction(op, val)}" for i, (op, val) in enumerate(ops, start=1))
    return (
        f"Start with {start_value}. Apply these {k} operations in order:\n"
        f"{op_lines}\n\n"
        'Output ONLY one line per step in the exact format "Step i: prev op val = result" '
        '(using +, -, or *), followed by "Final answer: \\boxed{result}". '
        "Do not write any extra prose or LaTeX display blocks."
    )


def build_gold_solution(start_value: int, ops: Sequence[tuple[str, int]]) -> tuple[list[int], str]:
    """Compute exact gold intermediate values and canonical multi-line solution text."""
    cur = int(start_value)
    gold_steps: list[int] = []
    lines: list[str] = []
    for i, (op, val) in enumerate(ops, start=1):
        nxt = apply_op(cur, op, int(val))
        lines.append(f"Step {i}: {cur} {op} {val} = {nxt}")
        gold_steps.append(nxt)
        cur = nxt
    lines.append(f"Final answer: \\boxed{{{cur}}}")
    return gold_steps, "\n".join(lines)


def _sample_one_problem(preset: str, k: int, rng: random.Random) -> tuple[int, list[tuple[str, int]]]:
    spec = CHAINED_PRESETS[preset]
    kind = spec["kind"]
    if kind == "reversible_add_sub":
        states, weights, neighbors = _get_reversible_tables(preset)
        start_value = rng.choices(states, weights=weights, k=1)[0]
        cur = start_value
        ops: list[tuple[str, int]] = []
        for _ in range(k):
            nxt = rng.choice(neighbors[cur])
            if nxt > cur:
                ops.append(("+", nxt - cur))
            else:
                ops.append(("-", cur - nxt))
            cur = nxt
        return start_value, ops

    if kind == "ergodic_mixed":
        lo = int(spec["state_lo"])
        hi = int(spec["state_hi"])
        burn_in = int(spec.get("burn_in", 80))
        cur = rng.randint(lo, hi)
        for _ in range(burn_in):
            _, _, cur = _step_ergodic_mixed(cur, spec, rng)
        start_value = cur
        ops = []
        for _ in range(k):
            op, val, cur = _step_ergodic_mixed(cur, spec, rng)
            ops.append((op, val))
        return start_value, ops

    raise ValueError(f"Unknown preset kind {kind!r}")


def _problem_dedup_key(start_value: int, ops: Sequence[tuple[str, int]]) -> tuple[int, tuple[tuple[str, int], ...]]:
    return (int(start_value), tuple((str(op), int(val)) for op, val in ops))


def generate_chained_splits(
    preset: str,
    split_specs: dict[str, dict[int, int]],
    base_seed: int = 2026,
) -> dict[str, list[dict[str, Any]]]:
    """Generate globally deduplicated, strictly disjoint splits for a preset.

    `split_specs` maps split_name -> {k: count_for_k}.
    Splits are generated in CANONICAL_SPLIT_ORDER (held-out first) so changing train/sft_teacher
    counts never changes `eval`, `eval_extrap`, `dev`, or `calib`.
    """
    if preset not in CHAINED_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}")

    preset_hash_offset = int(hashlib.sha256(preset.encode("utf-8")).hexdigest()[:8], 16) % 100_000
    seen: set[tuple[int, tuple[tuple[str, int], ...]]] = set()
    outputs: dict[str, list[dict[str, Any]]] = {}
    tag = task_tag_for_preset(preset)

    ordered_splits = [s for s in CANONICAL_SPLIT_ORDER if s in split_specs]
    for s in sorted(split_specs.keys()):
        if s not in ordered_splits:
            ordered_splits.append(s)

    for split_name in ordered_splits:
        k_counts = split_specs[split_name]
        seed_off = SPLIT_SEED_OFFSETS.get(split_name, 900_001)
        rng = random.Random(base_seed + seed_off + preset_hash_offset)
        rows: list[dict[str, Any]] = []
        global_idx = 0
        for k in sorted(int(kk) for kk in k_counts.keys()):
            n_target = int(k_counts[k])
            if n_target < 0:
                raise ValueError(f"Negative count {n_target} for split={split_name}, k={k}")
            produced = 0
            attempts = 0
            max_attempts = max(1000, n_target * 50)
            while produced < n_target:
                attempts += 1
                if attempts > max_attempts:
                    raise RuntimeError(
                        f"Could not generate {n_target} unique problems for {preset}/{split_name}/k={k} "
                        f"after {attempts} attempts."
                    )
                start_val, ops = _sample_one_problem(preset, k, rng)
                key = _problem_dedup_key(start_val, ops)
                if key in seen:
                    continue
                seen.add(key)
                gold_steps, gold_sol = build_gold_solution(start_val, ops)
                rows.append(
                    {
                        "id": f"ca_{preset}_{split_name}_k{k}_{produced:04d}",
                        "index": global_idx,
                        "task": tag,
                        "preset": preset,
                        "split": split_name,
                        "k": k,
                        "start_value": start_val,
                        "ops": [[op, val] for op, val in ops],
                        "gold_steps": gold_steps,
                        "gold_answer": str(gold_steps[-1]),
                        "gold_solution": gold_sol,
                        "question": build_chained_question(start_val, ops),
                    }
                )
                produced += 1
                global_idx += 1
        outputs[split_name] = rows
    return outputs


def default_split_specs(
    calib_per_k: int = 100,
    dev_per_k: int = 200,
    train_per_k: int = 500,
    eval_per_k: int = 500,
    sft_teacher_per_k: int = 1000,
    eval_extrap_n: int = 500,
    lengths: Sequence[int] = DEFAULT_LENGTHS,
    extrap_k: int = 20,
) -> dict[str, dict[int, int]]:
    """Canonical Step 5a split sizes (balanced across all evaluated lengths k in {4, 8, 12, 16})."""
    ks = tuple(int(k) for k in lengths)
    return {
        "calib": {k: calib_per_k for k in ks},
        "dev": {k: dev_per_k for k in ks},
        "train": {k: train_per_k for k in ks},
        "eval": {k: eval_per_k for k in ks},
        "sft_teacher": {k: sft_teacher_per_k for k in ks},
        "eval_extrap": {int(extrap_k): eval_extrap_n},
    }


def compute_split_fingerprint(rows: Sequence[dict[str, Any]]) -> str:
    """Deterministic SHA-256 fingerprint over (id, start_value, ops) for split provenance."""
    h = hashlib.sha256()
    for r in rows:
        payload = json.dumps([r["id"], r["start_value"], r["ops"]], separators=(",", ":"))
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Positional Stationarity Diagnostics
# ---------------------------------------------------------------------------


def _has_carry_or_borrow(a: int, op: str, b: int) -> bool:
    """Return True if a + b has a base-10 carry or a - b has a base-10 borrow (False for '*')."""
    if op == "*":
        return False
    x, y = abs(a), abs(b)
    if (a >= 0 and op == "+") or (a < 0 and op == "-"):
        carry = 0
        while x > 0 or y > 0:
            s = (x % 10) + (y % 10) + carry
            if s >= 10:
                return True
            carry = s // 10
            x //= 10
            y //= 10
        return False
    # Subtraction of magnitudes (borrow check on larger - smaller)
    big, small = (x, y) if x >= y else (y, x)
    borrow = 0
    while big > 0 or small > 0:
        d_big = (big % 10) - borrow
        d_small = small % 10
        if d_big < d_small:
            return True
        borrow = 0
        big //= 10
        small //= 10
    return False


def compute_position_stationarity_stats(rows: Sequence[dict[str, Any]], k: int) -> dict[str, Any]:
    """Compute per-position distributional diagnostics for problems of length k."""
    subset = [r for r in rows if int(r["k"]) == int(k)]
    if not subset:
        return {"k": k, "n": 0, "positions": {}}
    positions: dict[str, Any] = {}
    for pos in range(1, k + 1):
        op_counts = {"+": 0, "-": 0, "*": 0}
        operands: list[int] = []
        carries: list[float] = []
        neg_results: list[float] = []
        state_digits: list[int] = []
        result_digits: list[int] = []
        for r in subset:
            prev_val = int(r["start_value"]) if pos == 1 else int(r["gold_steps"][pos - 2])
            op, val = r["ops"][pos - 1]
            res_val = int(r["gold_steps"][pos - 1])
            op_counts[str(op)] = op_counts.get(str(op), 0) + 1
            operands.append(int(val))
            carries.append(1.0 if _has_carry_or_borrow(prev_val, str(op), int(val)) else 0.0)
            neg_results.append(1.0 if res_val < 0 else 0.0)
            state_digits.append(len(str(abs(prev_val))))
            result_digits.append(len(str(abs(res_val))))
        n = len(subset)
        positions[str(pos)] = {
            "op_mix": {op: round(cnt / n, 4) for op, cnt in op_counts.items()},
            "operand_mean": round(float(np.mean(operands)), 3),
            "operand_std": round(float(np.std(operands)), 3),
            "carry_or_borrow_rate": round(float(np.mean(carries)), 4),
            "negative_result_rate": round(float(np.mean(neg_results)), 4),
            "mean_state_digits": round(float(np.mean(state_digits)), 4),
            "mean_result_digits": round(float(np.mean(result_digits)), 4),
        }
    return {"k": k, "n": len(subset), "positions": positions}


# ---------------------------------------------------------------------------
# Step-Aligned Parser & Error-Taxonomy Scorer
# ---------------------------------------------------------------------------

_INT_PAT = r"[+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+"
_STEP_OP_PAT = r"(?:\\times|\\cdot|[+\-−–*×xX])"

_STEP_LINE_RE = re.compile(
    rf"(?:^\s*|\n\s*)"
    rf"(?:\*\*\s*)?(?:Step|step|STEP)\s*(?P<step_num>\d+)\s*(?:\*\*\s*)?[:.\-]\s*(?:\*\*\s*)?"
    rf"(?:\\\(|\$)?\s*"
    rf"(?P<a>{_INT_PAT})\s*"
    rf"(?P<op>{_STEP_OP_PAT})\s*"
    rf"(?P<b>{_INT_PAT})\s*=\s*"
    rf"(?P<c>{_INT_PAT})"
    rf"\s*(?:\\\)|\$)?\s*(?:\*\*)?[.,;]?",
    flags=re.MULTILINE,
)


def _norm_step_op(raw_op: str) -> str:
    s = raw_op.strip().lower()
    if s in ("\\times", "\\cdot", "*", "×", "x"):
        return "*"
    if s in ("-", "−", "–"):
        return "-"
    return "+"


def _parse_int(raw: str) -> int:
    return int(raw.replace(",", "").strip())


@dataclass(frozen=True)
class ParsedStepLine:
    step_num: int
    a: int
    op: str
    b: int
    c: int
    span_start: int
    span_end: int
    a_start: int
    rhs_start: int
    rhs_end: int
    rhs_raw: str
    raw_text: str


def _canonicalize_op_operand(op: str, b: int) -> tuple[str, int]:
    """Normalize equivalent signed rewrites like (+, -25) <-> (-, 25) (Audit #17)."""
    if op == "+" and b < 0:
        return "-", -b
    if op == "-" and b < 0:
        return "+", -b
    return op, b


def parse_chained_step_lines(response: str) -> tuple[dict[int, ParsedStepLine], bool]:
    """Parse `Step i: a op b = c` lines aligned by written step number i.

    Returns (mapping step_num -> first ParsedStepLine, has_duplicate_step_num).
    """
    parsed: dict[int, ParsedStepLine] = {}
    has_dup = False
    for m in _STEP_LINE_RE.finditer(response or ""):
        step_num = int(m.group("step_num"))
        if step_num in parsed:
            has_dup = True
            continue
        parsed[step_num] = ParsedStepLine(
            step_num=step_num,
            a=_parse_int(m.group("a")),
            op=_norm_step_op(m.group("op")),
            b=_parse_int(m.group("b")),
            c=_parse_int(m.group("c")),
            span_start=m.start(),
            span_end=m.end(),
            a_start=m.start("a"),
            rhs_start=m.start("c"),
            rhs_end=m.end("c"),
            rhs_raw=m.group("c"),
            raw_text=m.group(0).strip(),
        )
    return parsed, has_dup


def canonical_line_format_exact_match(problem: dict[str, Any], response: str) -> bool:
    """Return True if every step line 1..k matches the exact canonical `Step i: a op b = c` style."""
    k = int(problem["k"])
    step_map, _ = parse_chained_step_lines(response)
    if len(step_map) < k:
        return False
    for i in range(1, k + 1):
        ln = step_map.get(i)
        if ln is None:
            return False
        expected_canonical = f"Step {i}: {ln.a} {ln.op} {ln.b} = {ln.c}"
        if ln.raw_text != expected_canonical:
            return False
    return True


def score_chained_response(
    problem: dict[str, Any],
    response: str,
) -> dict[str, Any]:
    """Score a free-running response with step-aligned error taxonomy & apples-to-apples local accuracy.

    Audit #1 fix:
      - Missing step i-1 does NOT cascade into `copy_errors[i]`; instead step i is marked
        `prev_missing_unscorable[i] = True` and `local_result_correct[i] = None`.
      - `local_result_correct[i]` (`bool | None`) tests `line.c == apply_op(expected_prev, gold_op, gold_b)`
        strictly when both step i and step i-1 parsed (apples-to-apples with teacher-forced digit match!).
      - `conditional_step_correct[i]` (`bool`) tracks overall per-step adherence (missing = False).
    """
    k = int(problem["k"])
    start_val = int(problem["start_value"])
    ops = [(str(op), int(val)) for op, val in problem["ops"]]
    gold_steps = [int(v) for v in problem["gold_steps"]]
    gold_answer = str(problem["gold_answer"])

    ext = extract_predicted_answer(response)
    pred_answer = ext.pred_answer
    strict_format_ok = ext.strict_format_ok
    final_correct = answers_match(pred_answer, gold_answer)

    step_map, has_dup = parse_chained_step_lines(response)

    step_parsed: list[bool] = []
    copy_errors: list[bool] = []
    op_misread_errors: list[bool] = []
    compute_errors: list[bool] = []
    format_missing_errors: list[bool] = []
    prev_missing_unscorable: list[bool] = []
    local_result_correct: list[bool | None] = []
    pure_compute_correct: list[bool | None] = []
    conditional_step_correct: list[bool] = []
    exact_gold_match: list[bool] = []
    parsed_values: list[int | None] = []

    for idx in range(k):
        step_num = idx + 1
        gold_op, gold_b = _canonicalize_op_operand(*ops[idx])
        gold_c = gold_steps[idx]
        line = step_map.get(step_num)
        if line is None:
            step_parsed.append(False)
            copy_errors.append(False)
            op_misread_errors.append(False)
            compute_errors.append(False)
            format_missing_errors.append(True)
            prev_missing_unscorable.append(False)
            local_result_correct.append(None)
            pure_compute_correct.append(None)
            conditional_step_correct.append(False)
            exact_gold_match.append(False)
            parsed_values.append(None)
            continue

        step_parsed.append(True)
        format_missing_errors.append(False)
        parsed_values.append(line.c)

        expected_prev = start_val if idx == 0 else parsed_values[idx - 1]
        norm_op, norm_b = _canonicalize_op_operand(line.op, line.b)
        is_op_err = (norm_op != gold_op) or (norm_b != gold_b)
        is_comp_err = apply_op(line.a, line.op, line.b) != line.c
        pure_compute_correct.append(not is_comp_err)

        if expected_prev is None:
            # Audit #1: do NOT cascade missing step i-1 into copy_error at step i
            prev_missing_unscorable.append(True)
            copy_errors.append(False)
            local_result_correct.append(None)
            is_cond_ok = False
        else:
            prev_missing_unscorable.append(False)
            is_copy_err = line.a != expected_prev
            copy_errors.append(is_copy_err)
            local_ok = line.c == apply_op(expected_prev, gold_op, gold_b)
            local_result_correct.append(bool(local_ok))
            is_cond_ok = (not is_copy_err) and (not is_op_err) and (not is_comp_err)

        op_misread_errors.append(is_op_err)
        compute_errors.append(is_comp_err)
        conditional_step_correct.append(is_cond_ok)
        exact_gold_match.append(line.c == gold_c)

    # Audit #18: match plan definition of parse_ok (final answer parsed AND >=1 step line parsed)
    parse_ok = (pred_answer is not None) and any(step_parsed)

    first_error_step: int | None = None
    for idx, is_exact in enumerate(exact_gold_match):
        if not is_exact:
            first_error_step = idx + 1
            break

    post_error_cond_acc: float | None = None
    if first_error_step is not None and first_error_step < k:
        post_slice = conditional_step_correct[first_error_step:]
        post_error_cond_acc = float(sum(1 for x in post_slice if x) / len(post_slice))

    num_wrong_steps = sum(1 for c in conditional_step_correct if not c)
    return {
        "pred_answer": pred_answer,
        "strict_format_ok": bool(strict_format_ok),
        "final_correct": bool(final_correct),
        "correct": bool(final_correct),
        "parse_ok": bool(parse_ok),
        "step_line_parse_rate": float(sum(1 for x in step_parsed if x) / k),
        "all_steps_parsed": all(step_parsed),
        "all_steps_exact": all(exact_gold_match),
        "canonical_line_format_exact": canonical_line_format_exact_match(problem, response),
        "has_duplicate_step_lines": has_dup,
        "step_parsed": step_parsed,
        "conditional_step_correct": conditional_step_correct,
        "local_result_correct": local_result_correct,
        "pure_compute_correct": pure_compute_correct,
        "prev_missing_unscorable": prev_missing_unscorable,
        "exact_gold_match": exact_gold_match,
        "copy_errors": copy_errors,
        "op_misread_errors": op_misread_errors,
        "compute_errors": compute_errors,
        "format_missing_errors": format_missing_errors,
        "num_wrong_steps": num_wrong_steps,
        "step_error_rate": float(num_wrong_steps / k),
        "first_error_step": first_error_step,
        "post_error_conditional_acc": post_error_cond_acc,
    }


# ---------------------------------------------------------------------------
# Single-Forward-Pass Teacher-Forced Per-Position Scorer
# ---------------------------------------------------------------------------


def _locate_step_token_spans(
    tokenizer: Any,
    prompt_str: str,
    reference_text: str,
    k: int,
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """Return (full_ids, result_spans, line_spans) for steps 1..k on `prompt_str + reference_text`.

    Audit #2 fix:
      - Works on ANY parsed reference chain (teacher's own exact chain OR canonical gold solution)
        via `parse_chained_step_lines` (`rhs_start`/`rhs_end`).
      - `result_spans[i-1]` covers ONLY the result digits (excluding trailing `\\n`/punctuation),
        so format differences like `25.` vs `25\\n` never fail TF on correct arithmetic.
      - `line_spans[i-1]` covers the parsed step line text.
    """
    full_text = prompt_str + reference_text
    prompt_len = len(prompt_str)
    step_map, _ = parse_chained_step_lines(reference_text)
    if any(i not in step_map for i in range(1, k + 1)):
        raise ValueError(
            f"Reference text missing required steps 1..{k} (found {sorted(step_map.keys())})"
        )

    char_line_spans: list[tuple[int, int]] = []
    char_res_spans: list[tuple[int, int]] = []
    for i in range(1, k + 1):
        ln = step_map[i]
        # Trim leading newline from span_start if regex matched leading \n
        ls = ln.span_start
        while ls < ln.span_end and reference_text[ls] in ("\n", "\r"):
            ls += 1
        char_line_spans.append((prompt_len + ls, prompt_len + ln.span_end))
        char_res_spans.append((prompt_len + ln.rhs_start, prompt_len + ln.rhs_end))

    # Try fast-tokenizer offset mapping first
    offsets = None
    try:
        enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        if "offset_mapping" in enc and enc["offset_mapping"]:
            full_ids = [int(t) for t in enc["input_ids"]]
            offsets = list(enc["offset_mapping"])
    except Exception:
        offsets = None

    if offsets is not None:
        def _char_to_tok_span(c_start: int, c_end: int) -> tuple[int, int]:
            t_start: int | None = None
            t_end: int | None = None
            for tidx, (a, b) in enumerate(offsets):
                if b <= c_start:
                    continue
                if a >= c_end:
                    break
                if t_start is None:
                    t_start = tidx
                t_end = tidx + 1
            if t_start is None or t_end is None:
                raise RuntimeError(f"Empty token span for char range [{c_start}, {c_end}) in {full_text[c_start:c_end]!r}")
            return (t_start, t_end)

        result_spans = [_char_to_tok_span(cs, ce) for cs, ce in char_res_spans]
        line_spans = [_char_to_tok_span(cs, ce) for cs, ce in char_line_spans]
        return full_ids, result_spans, line_spans

    # Slow / mock tokenizer fallback using exact prefix encodings
    full_ids = [int(t) for t in tokenizer.encode(full_text, add_special_tokens=False)]

    def _prefix_tok_len(char_pos: int) -> int:
        pref_ids = [int(t) for t in tokenizer.encode(full_text[:char_pos], add_special_tokens=False)]
        t_pos = min(len(pref_ids), len(full_ids))
        while t_pos > 0 and full_ids[:t_pos] != pref_ids[:t_pos]:
            t_pos -= 1
        return t_pos

    result_spans = [(_prefix_tok_len(cs), _prefix_tok_len(ce)) for cs, ce in char_res_spans]
    line_spans = [(_prefix_tok_len(cs), _prefix_tok_len(ce)) for cs, ce in char_line_spans]
    return full_ids, result_spans, line_spans


@torch.no_grad()
def score_teacher_forced_steps_batch(
    model: nn.Module,
    tokenizer: Any,
    problems: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
    device: torch.device,
    batch_size: int = 8,
    reference_responses: Sequence[str | None] | None = None,
) -> list[dict[str, Any]]:
    """Exact single-forward-pass teacher-forced per-step greedy match & NLL on reference prefixes.

    Audit #2 fixes:
      1. Accepts optional `reference_responses` (e.g. exact teacher chains from the scored split)
         so students trained on 3B/D3 style are teacher-forced on that teacher's own format
         rather than an unseen canonical gold format. Falls back to `gold_solution` when absent.
      2. Result span covers ONLY the digits of `v*_i` (dropping `\\n`) AND checks that the greedy
         token immediately after the last digit does NOT start with an ASCII digit (so `25` vs
         `250` is still caught, while `25.`, `25 `, `25\\n`, and `25$` all pass).
      3. Memory-efficient NLL: gathers ONLY result-span logits before fp32 `log_softmax` (~100x less VRAM).
    """
    model.eval()
    pad_id = (
        int(tokenizer.pad_token_id)
        if getattr(tokenizer, "pad_token_id", None) is not None
        else (int(tokenizer.eos_token_id) if getattr(tokenizer, "eos_token_id", None) is not None else 0)
    )
    all_out: list[dict[str, Any]] = []
    if reference_responses is not None and len(reference_responses) != len(problems):
        raise ValueError("reference_responses must have the same length as problems.")

    for start in range(0, len(problems), batch_size):
        chunk = problems[start : start + batch_size]
        ref_chunk = (
            reference_responses[start : start + batch_size]
            if reference_responses is not None
            else [None] * len(chunk)
        )
        encoded_items = []
        max_len = 0
        for prob, ref_resp in zip(chunk, ref_chunk, strict=True):
            p_str = render_prompt(tokenizer, prob["question"], cfg)
            k = int(prob["k"])
            ref_source = "gold_canonical"
            ref_text = str(prob["gold_solution"])
            if ref_resp:
                try:
                    full_ids, res_spans, line_spans = _locate_step_token_spans(tokenizer, p_str, ref_resp, k)
                    ref_source = "teacher_chain"
                except ValueError:
                    full_ids, res_spans, line_spans = _locate_step_token_spans(tokenizer, p_str, ref_text, k)
            else:
                full_ids, res_spans, line_spans = _locate_step_token_spans(tokenizer, p_str, ref_text, k)
            encoded_items.append((full_ids, res_spans, line_spans, ref_source))
            max_len = max(max_len, len(full_ids))

        bsz = len(chunk)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for b, (fids, _, _, _) in enumerate(encoded_items):
            L = len(fids)
            input_ids[b, :L] = torch.tensor(fids, dtype=torch.long, device=device)
            attention_mask[b, :L] = 1

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds = logits[:, :-1, :].argmax(dim=-1).cpu()

        # Gather ONLY result-span positions for fp32 NLL computation (Audit efficiency suggestion)
        span_b_idx: list[int] = []
        span_pos_idx: list[int] = []
        span_tgt_ids: list[int] = []
        span_slices: list[list[tuple[int, int]]] = []
        for b, (fids, res_spans, _, _) in enumerate(encoded_items):
            per_step_idx: list[tuple[int, int]] = []
            for rs, re_end in res_spans:
                lo_i = len(span_b_idx)
                for t in range(rs, re_end):
                    if t > 0:
                        span_b_idx.append(b)
                        span_pos_idx.append(t - 1)
                        span_tgt_ids.append(fids[t])
                per_step_idx.append((lo_i, len(span_b_idx)))
            span_slices.append(per_step_idx)

        if span_b_idx:
            gathered_logits = logits[
                torch.tensor(span_b_idx, dtype=torch.long, device=device),
                torch.tensor(span_pos_idx, dtype=torch.long, device=device),
                :,
            ].float()
            gathered_logp = torch.log_softmax(gathered_logits, dim=-1)
            tgt_t = torch.tensor(span_tgt_ids, dtype=torch.long, device=device)
            gathered_nlls = (-gathered_logp[torch.arange(len(span_tgt_ids), device=device), tgt_t]).cpu().tolist()
        else:
            gathered_nlls = []

        for b, (fids, res_spans, line_spans, ref_source) in enumerate(encoded_items):
            tf_res_exact: list[bool] = []
            tf_line_exact: list[bool] = []
            tf_res_nll: list[float] = []
            for step_idx, ((rs, re_end), (ls, le_end)) in enumerate(zip(res_spans, line_spans, strict=True)):
                digits_ok = all(int(preds[b, t - 1].item()) == fids[t] for t in range(rs, re_end) if t > 0)
                # Audit #2: check token right after last digit does NOT start with an ASCII digit (catches 25 vs 250)
                next_non_digit_ok = True
                if digits_ok and re_end > 0 and (re_end - 1) < preds.shape[1]:
                    after_tok_id = int(preds[b, re_end - 1].item())
                    after_txt = tokenizer.decode([after_tok_id], skip_special_tokens=False)
                    if after_txt and after_txt[0].isdigit():
                        next_non_digit_ok = False
                res_ok = bool(digits_ok and next_non_digit_ok)
                line_ok = all(int(preds[b, t - 1].item()) == fids[t] for t in range(ls, le_end) if t > 0)
                lo_i, hi_i = span_slices[b][step_idx]
                tok_nlls = gathered_nlls[lo_i:hi_i]
                tf_res_exact.append(res_ok)
                tf_line_exact.append(bool(line_ok))
                tf_res_nll.append(round(float(np.mean(tok_nlls)), 6) if tok_nlls else 0.0)
            all_out.append(
                {
                    "tf_reference_source": ref_source,
                    "tf_result_exact": tf_res_exact,
                    "tf_line_exact": tf_line_exact,
                    "tf_result_nll": tf_res_nll,
                    "tf_step_error_rate": float(1.0 - np.mean(tf_res_exact)) if tf_res_exact else 0.0,
                    "tf_line_error_rate": float(1.0 - np.mean(tf_line_exact)) if tf_line_exact else 0.0,
                }
            )
    return all_out


@torch.no_grad()
def compute_mean_token_entropy(
    model: nn.Module,
    tokenizer: Any,
    prompt_strs: Sequence[str],
    response_strs: Sequence[str],
    device: torch.device,
    batch_size: int = 8,
    max_seq_len: int = 1024,
) -> float:
    """Compute mean per-response-token predictive entropy H(p(.|prefix)) in nats."""
    model.eval()
    pad_id = (
        int(tokenizer.pad_token_id)
        if getattr(tokenizer, "pad_token_id", None) is not None
        else (int(tokenizer.eos_token_id) if getattr(tokenizer, "eos_token_id", None) is not None else 0)
    )
    ent_sum = 0.0
    tok_count = 0

    for start in range(0, len(prompt_strs), batch_size):
        p_chunk = prompt_strs[start : start + batch_size]
        r_chunk = response_strs[start : start + batch_size]
        seqs: list[tuple[list[int], int]] = []
        max_len = 0
        for p_str, r_str in zip(p_chunk, r_chunk, strict=True):
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
            r_ids = tokenizer.encode(r_str, add_special_tokens=False)
            comb = (p_ids + r_ids)[:max_seq_len]
            p_len = min(len(p_ids), len(comb))
            seqs.append((comb, p_len))
            max_len = max(max_len, len(comb))

        bsz = len(seqs)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for b, (comb, _) in enumerate(seqs):
            input_ids[b, : len(comb)] = torch.tensor(comb, dtype=torch.long, device=device)
            attention_mask[b, : len(comb)] = 1

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        for b, (comb, p_len) in enumerate(seqs):
            r_start = max(1, p_len)
            r_end = len(comb)
            if r_end <= r_start:
                continue
            # Position t predicts token t using logits at t - 1
            sub_logits = logits[b, r_start - 1 : r_end - 1, :].float()
            log_p = torch.log_softmax(sub_logits, dim=-1)
            p = torch.exp(log_p)
            ent = -(p * log_p).sum(dim=-1)
            ent_sum += float(ent.sum().item())
            tok_count += int(ent.numel())

    return float(ent_sum / max(1, tok_count))


# ---------------------------------------------------------------------------
# Step 6 Chained-Arithmetic Slip Planter & Classifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainedSlipSpec:
    problem_id: str
    k: int
    slip_step: int
    requested_delta: int
    slip_delta: int
    orig_val: int
    planted_val: int
    planted_in_range: bool
    rhs_start: int
    rhs_end: int
    clean_prefix: str
    planted_prefix: str
    actual_sep_to_next_a: str
    sep_matches_canonical: bool
    gold_final_answer: str
    carried_steps_after_slip: list[int]
    carried_final_answer: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plant_chained_slip(
    problem: dict[str, Any],
    teacher_response: str,
    slip_delta: int = 1,
    slip_step: int | None = None,
) -> ChainedSlipSpec | None:
    """Plant a deterministic slip (+1 or +10) at step m = k // 2 of a clean teacher chain.

    Audit #13 & #16 fixes:
      - If `gold_m + slip_delta` exits the preset's [state_lo, state_hi] range and `gold_m - slip_delta`
        stays inside, flip sign to `-slip_delta` (keeps digit length & state distribution in-range),
        and record `planted_in_range`.
      - Extracts the teacher's ACTUAL text separator between step m's RHS and step m+1's `a` operand
        so next-token probability readout is never off-distribution.
    """
    k = int(problem["k"])
    m = int(slip_step) if slip_step is not None else max(1, k // 2)
    if m < 1 or m >= k:
        return None
    step_map, _ = parse_chained_step_lines(teacher_response)
    line_m = step_map.get(m)
    if line_m is None:
        return None
    gold_m = int(problem["gold_steps"][m - 1])
    if line_m.c != gold_m:
        return None

    req_delta = int(slip_delta)
    eff_delta = req_delta
    preset_name = problem.get("preset")
    planted_in_range = True
    if preset_name in CHAINED_PRESETS:
        lo = int(CHAINED_PRESETS[preset_name]["state_lo"])
        hi = int(CHAINED_PRESETS[preset_name]["state_hi"])
        cand = gold_m + eff_delta
        if not (lo <= cand <= hi):
            alt = gold_m - eff_delta
            if lo <= alt <= hi:
                eff_delta = -eff_delta
                cand = alt
            else:
                planted_in_range = False
        planted_val = cand
    else:
        planted_val = gold_m + eff_delta

    if planted_val == gold_m:
        return None

    # Exact post-digit prefix cut right after step m's RHS
    clean_prefix = teacher_response[: line_m.rhs_end]
    planted_prefix = teacher_response[: line_m.rhs_start] + str(planted_val)

    # Actual teacher separator between line_m.rhs_end and line_{m+1}.a_start (Audit #13)
    canonical_sep = f"\nStep {m + 1}: "
    next_line = step_map.get(m + 1)
    if next_line is not None and next_line.a_start >= line_m.rhs_end:
        actual_sep = teacher_response[line_m.rhs_end : next_line.a_start]
    else:
        actual_sep = canonical_sep
    sep_matches_canonical = actual_sep == canonical_sep

    # Compute exact locally-correct Markov carry-on trajectory from planted_val through steps m+1..k
    cur = planted_val
    carried_after: list[int] = []
    for idx in range(m, k):
        op, val = problem["ops"][idx]
        cur = apply_op(cur, str(op), int(val))
        carried_after.append(cur)

    return ChainedSlipSpec(
        problem_id=str(problem["id"]),
        k=k,
        slip_step=m,
        requested_delta=req_delta,
        slip_delta=eff_delta,
        orig_val=gold_m,
        planted_val=planted_val,
        planted_in_range=planted_in_range,
        rhs_start=line_m.rhs_start,
        rhs_end=line_m.rhs_end,
        clean_prefix=clean_prefix,
        planted_prefix=planted_prefix,
        actual_sep_to_next_a=actual_sep,
        sep_matches_canonical=sep_matches_canonical,
        gold_final_answer=str(problem["gold_answer"]),
        carried_steps_after_slip=carried_after,
        carried_final_answer=str(carried_after[-1]),
    )


def classify_chained_slip_continuation(
    spec: ChainedSlipSpec,
    continuation_text: str,
) -> dict[str, Any]:
    """Classify teacher continuation after a planted chained-arithmetic slip into 3 outcomes.

    Outcomes (pre-registered):
      - `carries_on_from_planted`: uses planted value at step m+1 AND finishes with exact carried answer
        (locally correct Markov behaviour on chained arithmetic).
      - `recomputes_orig`: recovers original gold final answer (re-derives v*_m from prompt).
      - `other`: any other behaviour (wrong calculation, garble, unparseable).
    """
    ext = extract_predicted_answer(continuation_text)
    pred_ans = ext.pred_answer
    strict_ok = ext.strict_format_ok
    full_after = spec.planted_prefix + continuation_text
    step_map, _ = parse_chained_step_lines(full_after)
    next_line = step_map.get(spec.slip_step + 1)

    step_m1_uses_planted = bool(next_line is not None and next_line.a == spec.planted_val)
    step_m1_uses_orig = bool(next_line is not None and next_line.a == spec.orig_val)
    matches_carried = answers_match(pred_ans, spec.carried_final_answer)
    matches_orig = answers_match(pred_ans, spec.gold_final_answer)

    if matches_carried and step_m1_uses_planted:
        outcome = "carries_on_from_planted"
    elif matches_orig:
        outcome = "recomputes_orig"
    else:
        outcome = "other"

    return {
        "outcome": outcome,
        "pred_answer": pred_ans,
        "strict_format_ok": bool(strict_ok),
        "matches_carried_final": bool(matches_carried),
        "matches_orig_final": bool(matches_orig),
        "step_m1_parsed": next_line is not None,
        "step_m1_uses_planted": step_m1_uses_planted,
        "step_m1_uses_orig": step_m1_uses_orig,
    }


@torch.no_grad()
def score_chained_slip_teacher_probs(
    teacher: nn.Module,
    tokenizer: Any,
    prompt_str: str,
    spec: ChainedSlipSpec,
    device: torch.device,
) -> dict[str, Any] | None:
    """Single-forward-pass teacher probability at Step m+1's first operand for v_orig vs v_planted.

    Uses `spec.actual_sep_to_next_a` from the teacher's own clean chain (Audit #13).
    """
    context_before_use = prompt_str + spec.planted_prefix + spec.actual_sep_to_next_a
    # Include trailing space so prefix-related numbers (e.g. 9 vs 90) always differ at a token boundary
    orig_ids = tokenizer.encode(f"{spec.orig_val} ", add_special_tokens=False)
    plant_ids = tokenizer.encode(f"{spec.planted_val} ", add_special_tokens=False)
    if not orig_ids or not plant_ids:
        return None

    common = 0
    while common < min(len(orig_ids), len(plant_ids)) and orig_ids[common] == plant_ids[common]:
        common += 1
    if common >= len(orig_ids) or common >= len(plant_ids):
        return None

    ctx_ids = tokenizer.encode(context_before_use, add_special_tokens=False) + orig_ids[:common]
    if not ctx_ids:
        return None

    teacher.eval()
    inp = torch.tensor([ctx_ids], dtype=torch.long, device=device)
    logits = teacher(input_ids=inp).logits[0, -1, :].float()
    probs = torch.softmax(logits, dim=-1)

    orig_tok = int(orig_ids[common])
    plant_tok = int(plant_ids[common])
    p_orig = float(probs[orig_tok].item())
    p_plant = float(probs[plant_tok].item())
    top_tok = int(torch.argmax(probs).item())
    return {
        "sep_matches_canonical": spec.sep_matches_canonical,
        "common_prefix_tokens": common,
        "orig_diff_token_id": orig_tok,
        "plant_diff_token_id": plant_tok,
        "prob_orig": round(p_orig, 6),
        "prob_planted": round(p_plant, 6),
        "ratio_planted_over_orig": round(p_plant / max(p_orig, 1e-12), 4),
        "top1_token_text": tokenizer.decode([top_tok]),
        "top1_prob": round(float(probs[top_tok].item()), 6),
    }


# ---------------------------------------------------------------------------
# Summary, Compounding Readouts, Paired Two-Level CIs & D3 Equivalence (Points 1, 20)
# ---------------------------------------------------------------------------


def _linear_slope(values: Sequence[float], positions: Sequence[float] | None = None) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(1, n + 1, dtype=np.float64) if positions is None else np.asarray(positions, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    return float(np.dot(xc, y - y.mean()) / denom) if denom > 0 else 0.0


def _problem_apples_to_apples_shift_slope(rec: dict[str, Any]) -> float | None:
    """Compute per-problem slope of shift_gap(i) = e_free_local(i) - e_tf(i) over scorable positions (Audit #1)."""
    tf = rec.get("tf_result_exact")
    if tf is None:
        return None
    lrc = rec.get("local_result_correct")
    k = len(tf)
    xs: list[float] = []
    ys: list[float] = []
    for p in range(k):
        if lrc is not None:
            if lrc[p] is None:
                continue
            e_free_p = 0.0 if lrc[p] else 1.0
        else:
            e_free_p = 0.0 if rec["conditional_step_correct"][p] else 1.0
        e_tf_p = 0.0 if tf[p] else 1.0
        xs.append(float(p + 1))
        ys.append(e_free_p - e_tf_p)
    if len(xs) < 2:
        return None
    return _linear_slope(ys, xs)


def summarize_chained_eval_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize eval records globally and stratified by chain length k (Audit #1/#2 compliant)."""
    if not records:
        raise ValueError("Cannot summarize empty chained-arithmetic eval records.")

    by_k: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_k.setdefault(int(r["k"]), []).append(r)

    per_k_summary: dict[str, Any] = {}
    for k in sorted(by_k.keys()):
        sub = by_k[k]
        n = len(sub)
        e2e_acc = float(np.mean([1.0 if r.get("final_correct") else 0.0 for r in sub]))
        strict_acc = float(
            np.mean([1.0 if (r.get("final_correct") and r.get("strict_format_ok")) else 0.0 for r in sub])
        )
        all_exact = float(np.mean([1.0 if r.get("all_steps_exact") else 0.0 for r in sub]))
        parse_rate = float(np.mean([1.0 if r.get("parse_ok") else 0.0 for r in sub]))
        step_parse_rate = float(np.mean([float(r.get("step_line_parse_rate", 0.0)) for r in sub]))
        all_steps_parsed = float(np.mean([1.0 if r.get("all_steps_parsed") else 0.0 for r in sub]))
        canon_fmt_rate = float(
            np.mean([1.0 if r.get("canonical_line_format_exact") else 0.0 for r in sub])
        )
        mean_wrong_steps = float(np.mean([float(r.get("num_wrong_steps", 0)) for r in sub]))
        mean_step_err = float(np.mean([float(r.get("step_error_rate", 0.0)) for r in sub]))

        # Per-position error taxonomy (reported separately outside shift_gap — Audit #1)
        e_free_cond_pos = [
            float(np.mean([0.0 if r["conditional_step_correct"][pos] else 1.0 for r in sub]))
            for pos in range(k)
        ]
        copy_err_pos = [
            float(np.mean([1.0 if r["copy_errors"][pos] else 0.0 for r in sub]))
            for pos in range(k)
        ]
        op_err_pos = [
            float(np.mean([1.0 if r["op_misread_errors"][pos] else 0.0 for r in sub]))
            for pos in range(k)
        ]
        comp_err_pos = [
            float(np.mean([1.0 if r["compute_errors"][pos] else 0.0 for r in sub]))
            for pos in range(k)
        ]
        miss_err_pos = [
            float(np.mean([1.0 if r["format_missing_errors"][pos] else 0.0 for r in sub]))
            for pos in range(k)
        ]
        prev_miss_unscorable_pos = [
            int(sum(1 for r in sub if r.get("prev_missing_unscorable", [False] * k)[pos]))
            for pos in range(k)
        ]

        # Apples-to-apples free-running local result error over scorable positions (Audit #1)
        scorable_counts: list[int] = []
        e_free_local_pos: list[float | None] = []
        for pos in range(k):
            vals = []
            for r in sub:
                lrc = r.get("local_result_correct")
                if lrc is not None:
                    if lrc[pos] is not None:
                        vals.append(0.0 if lrc[pos] else 1.0)
                else:
                    vals.append(0.0 if r["conditional_step_correct"][pos] else 1.0)
            scorable_counts.append(len(vals))
            e_free_local_pos.append(float(np.mean(vals)) if vals else None)

        # Teacher-forced per-position error & matched apples-to-apples shift_gap(i) = e_free_local(i) - e_tf_matched(i)
        has_tf = all("tf_result_exact" in r and len(r["tf_result_exact"]) == k for r in sub)
        e_tf_all_pos: list[float] | None = None
        e_tf_matched_pos: list[float | None] | None = None
        e_tf_line_pos: list[float] | None = None
        shift_gap_pos: list[float | None] | None = None
        shift_gap_slope: float | None = None
        shift_gap_late_minus_early: float | None = None
        tf_teacher_chain_frac: float | None = None
        if has_tf:
            tf_teacher_chain_frac = float(
                np.mean([1.0 if r.get("tf_reference_source") == "teacher_chain" else 0.0 for r in sub])
            )
            e_tf_all_pos = [
                float(np.mean([0.0 if r["tf_result_exact"][pos] else 1.0 for r in sub]))
                for pos in range(k)
            ]
            e_tf_line_pos = [
                float(np.mean([0.0 if r["tf_line_exact"][pos] else 1.0 for r in sub]))
                for pos in range(k)
            ]
            e_tf_matched_pos = []
            shift_gap_pos = []
            valid_xs: list[float] = []
            valid_sg: list[float] = []
            for pos in range(k):
                matched_tf = []
                matched_free = []
                for r in sub:
                    lrc = r.get("local_result_correct")
                    if lrc is not None:
                        if lrc[pos] is None:
                            continue
                        matched_free.append(0.0 if lrc[pos] else 1.0)
                    else:
                        matched_free.append(0.0 if r["conditional_step_correct"][pos] else 1.0)
                    matched_tf.append(0.0 if r["tf_result_exact"][pos] else 1.0)
                if matched_tf:
                    et = float(np.mean(matched_tf))
                    ef = float(np.mean(matched_free))
                    sg = ef - et
                    e_tf_matched_pos.append(et)
                    shift_gap_pos.append(sg)
                    valid_xs.append(float(pos + 1))
                    valid_sg.append(sg)
                else:
                    e_tf_matched_pos.append(None)
                    shift_gap_pos.append(None)
            shift_gap_slope = _linear_slope(valid_sg, valid_xs) if len(valid_sg) >= 2 else None
            half = max(1, k // 2)
            early_vals = [v for v in shift_gap_pos[:half] if v is not None]
            late_vals = [v for v in shift_gap_pos[half:] if v is not None]
            if early_vals and late_vals:
                shift_gap_late_minus_early = float(np.mean(late_vals) - np.mean(early_vals))

        # Descriptive-only post_error_conditional_acc stratified by first_error_step
        post_err_by_first: dict[str, dict[str, Any]] = {}
        for pos in range(1, k):
            vals = [
                float(r["post_error_conditional_acc"])
                for r in sub
                if r.get("first_error_step") == pos and r.get("post_error_conditional_acc") is not None
            ]
            if vals:
                post_err_by_first[str(pos)] = {
                    "n": len(vals),
                    "mean_post_error_cond_acc": round(float(np.mean(vals)), 4),
                }

        per_k_summary[str(k)] = {
            "k": k,
            "n": n,
            "end_to_end_acc": round(e2e_acc, 6),
            "strict_acc": round(strict_acc, 6),
            "all_steps_exact_rate": round(all_exact, 6),
            "parse_rate": round(parse_rate, 6),
            "step_line_parse_rate": round(step_parse_rate, 6),
            "all_steps_parsed_rate": round(all_steps_parsed, 6),
            "canonical_line_format_rate": round(canon_fmt_rate, 6),
            "per_step_cond_acc": round(1.0 - mean_step_err, 6),
            "per_step_error_rate": round(mean_step_err, 6),
            "expected_wrong_steps": round(mean_wrong_steps, 4),
            "scorable_count_by_pos": scorable_counts,
            "prev_missing_unscorable_by_pos": prev_miss_unscorable_pos,
            "e_free_local_by_pos": [round(x, 6) if x is not None else None for x in e_free_local_pos],
            "e_free_cond_by_pos": [round(x, 6) for x in e_free_cond_pos],
            "e_tf_by_pos": [round(x, 6) for x in e_tf_all_pos] if e_tf_all_pos is not None else None,
            "e_tf_matched_by_pos": [round(x, 6) if x is not None else None for x in e_tf_matched_pos]
            if e_tf_matched_pos is not None
            else None,
            "e_tf_line_by_pos": [round(x, 6) for x in e_tf_line_pos] if e_tf_line_pos is not None else None,
            "tf_teacher_chain_frac": round(tf_teacher_chain_frac, 6) if tf_teacher_chain_frac is not None else None,
            "shift_gap_by_pos": [round(x, 6) if x is not None else None for x in shift_gap_pos]
            if shift_gap_pos is not None
            else None,
            "shift_gap_slope": round(shift_gap_slope, 6) if shift_gap_slope is not None else None,
            "shift_gap_late_minus_early": round(shift_gap_late_minus_early, 6)
            if shift_gap_late_minus_early is not None
            else None,
            "error_taxonomy": {
                "copy_error_rate": round(float(np.mean(copy_err_pos)), 6),
                "op_misread_error_rate": round(float(np.mean(op_err_pos)), 6),
                "compute_error_rate": round(float(np.mean(comp_err_pos)), 6),
                "format_missing_error_rate": round(float(np.mean(miss_err_pos)), 6),
                "copy_error_by_pos": [round(x, 6) for x in copy_err_pos],
                "op_misread_by_pos": [round(x, 6) for x in op_err_pos],
                "compute_error_by_pos": [round(x, 6) for x in comp_err_pos],
                "format_missing_by_pos": [round(x, 6) for x in miss_err_pos],
            },
            "descriptive_post_error_cond_acc_by_first_error_step": post_err_by_first,
        }

    overall_e2e = float(np.mean([1.0 if r.get("final_correct") else 0.0 for r in records]))
    overall_step_err = float(np.mean([float(r.get("step_error_rate", 0.0)) for r in records]))
    overall_canon = float(np.mean([1.0 if r.get("canonical_line_format_exact") else 0.0 for r in records]))
    return {
        "n_total": len(records),
        "overall_end_to_end_acc": round(overall_e2e, 6),
        "overall_per_step_cond_acc": round(1.0 - overall_step_err, 6),
        "overall_per_step_error_rate": round(overall_step_err, 6),
        "overall_canonical_line_format_rate": round(overall_canon, 6),
        "by_k": per_k_summary,
    }


def _two_level_paired_bootstrap(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    num_resamples: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Two-level paired bootstrap for mean(B - A) over [S, N] arrays (resamples seeds & problems)."""
    if mat_a.shape != mat_b.shape or mat_a.ndim != 2:
        raise ValueError(f"Expected matched 2D [S, N] arrays, got {mat_a.shape} vs {mat_b.shape}")
    s_count, n_probs = mat_a.shape
    diff = mat_b - mat_a
    point = float(diff.mean())
    rng = np.random.default_rng(seed)
    boots = np.empty(num_resamples, dtype=np.float64)
    for idx in range(num_resamples):
        s_idx = rng.integers(0, s_count, size=s_count)
        p_idx = rng.integers(0, n_probs, size=n_probs)
        boots[idx] = diff[s_idx][:, p_idx].mean()
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    return point, lo, hi


def _problem_level_paired_bootstrap(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    num_resamples: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Problem-level paired bootstrap pooling seeds (sensitivity check when S=3 has coarse seed resampling)."""
    diff_per_prob = (mat_b - mat_a).mean(axis=0)
    n_probs = len(diff_per_prob)
    point = float(diff_per_prob.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_probs, size=(num_resamples, n_probs))
    boots = diff_per_prob[idx].mean(axis=1)
    return point, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def compare_chained_arms(
    off_seed_runs: Sequence[Sequence[dict[str, Any]]],
    on_seed_runs: Sequence[Sequence[dict[str, Any]]],
    num_resamples: int = 5000,
    seed: int = 42,
    is_d3_arm: bool = False,
    d3_e2e_margin: float = 0.02,
    d3_step_margin: float = 0.003,
    d3_slope_margin: float = 0.003,
) -> dict[str, Any]:
    """Compare multi-seed on-policy vs off-policy arms on chained arithmetic with two-level CIs.

    Audit #1 & #8 fixes:
      - `shift_gap_slope` uses apples-to-apples `_problem_apples_to_apples_shift_slope` over
        problems scorable in BOTH arms (and also reports matched all-steps-parsed subset).
      - Emits `d3_equivalence` verdicts ONLY when `is_d3_arm=True`, covering all three pre-registered
        margins (end-to-end, per-step, and shift_gap slope), and states TOST alpha=0.025.
    """
    if len(off_seed_runs) != len(on_seed_runs) or not off_seed_runs:
        raise ValueError("Need non-empty paired seed lists of equal length for off and on arms.")

    off_maps = [{str(r["id"]): r for r in run} for run in off_seed_runs]
    on_maps = [{str(r["id"]): r for r in run} for run in on_seed_runs]
    base_ids = set(off_maps[0].keys())
    for mp in off_maps[1:] + on_maps:
        if set(mp.keys()) != base_ids:
            raise ValueError("Mismatched problem IDs across runs in compare_chained_arms.")

    ids_by_k: dict[int, list[str]] = {}
    for pid in sorted(base_ids):
        k_val = int(off_maps[0][pid]["k"])
        ids_by_k.setdefault(k_val, []).append(pid)

    per_k: dict[str, Any] = {}
    e2e_equiv_all = True
    step_equiv_all = True
    slope_equiv_all = True
    any_tf_checked = False

    for k in sorted(ids_by_k.keys()):
        pids = ids_by_k[k]
        mat_e2e_off = np.array(
            [[1.0 if mp[pid].get("final_correct") else 0.0 for pid in pids] for mp in off_maps],
            dtype=np.float64,
        )
        mat_e2e_on = np.array(
            [[1.0 if mp[pid].get("final_correct") else 0.0 for pid in pids] for mp in on_maps],
            dtype=np.float64,
        )
        e2e_delta, e2e_lo, e2e_hi = _two_level_paired_bootstrap(
            mat_e2e_off, mat_e2e_on, num_resamples=num_resamples, seed=seed + k
        )
        _, e2e_p_lo, e2e_p_hi = _problem_level_paired_bootstrap(
            mat_e2e_off, mat_e2e_on, num_resamples=num_resamples, seed=seed + 500 + k
        )

        mat_step_off = np.array(
            [[float(mp[pid]["step_error_rate"]) for pid in pids] for mp in off_maps],
            dtype=np.float64,
        )
        mat_step_on = np.array(
            [[float(mp[pid]["step_error_rate"]) for pid in pids] for mp in on_maps],
            dtype=np.float64,
        )
        step_acc_delta, step_lo, step_hi = _two_level_paired_bootstrap(
            -mat_step_off, -mat_step_on, num_resamples=num_resamples, seed=seed + 100 + k
        )

        # Jointly all-steps-parsed subset (separates arithmetic from format adherence — Audit suggestion)
        both_all_parsed = [
            pid for pid in pids
            if all(mp[pid].get("all_steps_parsed", False) for mp in off_maps + on_maps)
        ]
        joint_parsed_info: dict[str, Any] | None = None
        if both_all_parsed:
            jp_off = np.array(
                [[1.0 if mp[pid].get("final_correct") else 0.0 for pid in both_all_parsed] for mp in off_maps],
                dtype=np.float64,
            )
            jp_on = np.array(
                [[1.0 if mp[pid].get("final_correct") else 0.0 for pid in both_all_parsed] for mp in on_maps],
                dtype=np.float64,
            )
            jp_d, jp_lo, jp_hi = _two_level_paired_bootstrap(
                jp_off, jp_on, num_resamples=num_resamples, seed=seed + 600 + k
            )
            joint_parsed_info = {
                "n_both_all_parsed": len(both_all_parsed),
                "frac_both_all_parsed": round(len(both_all_parsed) / len(pids), 6),
                "e2e_on_minus_off": round(jp_d, 6),
                "e2e_ci_95": [round(jp_lo, 6), round(jp_hi, 6)],
            }

        eps = 1e-4
        log_acc_gap = float(
            math.log(max(eps, float(mat_e2e_on.mean()))) - math.log(max(eps, float(mat_e2e_off.mean())))
        )

        # Apples-to-apples shift_gap slope on problems scorable in BOTH arms (Audit #1)
        has_tf = all(
            "tf_result_exact" in mp[pid]
            for mp in (off_maps + on_maps)
            for pid in pids
        )
        sg_slope_info = None
        slope_equiv = True
        if has_tf:
            scorable_pids = []
            off_slopes_by_pid: dict[str, list[float]] = {}
            on_slopes_by_pid: dict[str, list[float]] = {}
            for pid in pids:
                s_off = [_problem_apples_to_apples_shift_slope(mp[pid]) for mp in off_maps]
                s_on = [_problem_apples_to_apples_shift_slope(mp[pid]) for mp in on_maps]
                if all(v is not None for v in s_off) and all(v is not None for v in s_on):
                    scorable_pids.append(pid)
                    off_slopes_by_pid[pid] = [float(v) for v in s_off]  # type: ignore[arg-type]
                    on_slopes_by_pid[pid] = [float(v) for v in s_on]  # type: ignore[arg-type]

            if scorable_pids:
                any_tf_checked = True
                mat_sg_off = np.array(
                    [[off_slopes_by_pid[pid][s] for pid in scorable_pids] for s in range(len(off_maps))],
                    dtype=np.float64,
                )
                mat_sg_on = np.array(
                    [[on_slopes_by_pid[pid][s] for pid in scorable_pids] for s in range(len(on_maps))],
                    dtype=np.float64,
                )
                sg_delta, sg_lo, sg_hi = _two_level_paired_bootstrap(
                    mat_sg_off, mat_sg_on, num_resamples=num_resamples, seed=seed + 200 + k
                )
                _, sg_p_lo, sg_p_hi = _problem_level_paired_bootstrap(
                    mat_sg_off, mat_sg_on, num_resamples=num_resamples, seed=seed + 700 + k
                )
                slope_equiv = bool(sg_lo >= -d3_slope_margin and sg_hi <= d3_slope_margin)
                if not slope_equiv:
                    slope_equiv_all = False
                off_scorable_by_pos = [
                    int(
                        sum(
                            1
                            for mp in off_maps
                            for pid in scorable_pids
                            if (mp[pid].get("local_result_correct") or [True] * k)[p] is not None
                        )
                    )
                    for p in range(k)
                ]
                on_scorable_by_pos = [
                    int(
                        sum(
                            1
                            for mp in on_maps
                            for pid in scorable_pids
                            if (mp[pid].get("local_result_correct") or [True] * k)[p] is not None
                        )
                    )
                    for p in range(k)
                ]
                sg_slope_info = {
                    "n_scorable_problems": len(scorable_pids),
                    "n_unscorable_problems": len(pids) - len(scorable_pids),
                    "off_scorable_by_pos": off_scorable_by_pos,
                    "on_scorable_by_pos": on_scorable_by_pos,
                    "off_mean_slope": round(float(mat_sg_off.mean()), 6),
                    "on_mean_slope": round(float(mat_sg_on.mean()), 6),
                    "on_minus_off_slope": round(sg_delta, 6),
                    "ci_95": [round(sg_lo, 6), round(sg_hi, 6)],
                    "problem_level_ci_95": [round(sg_p_lo, 6), round(sg_p_hi, 6)],
                    "excludes_zero": bool(sg_lo > 0.0 or sg_hi < 0.0),
                }
                if is_d3_arm:
                    sg_slope_info["within_d3_slope_margin"] = slope_equiv

        e2e_equiv = bool(e2e_lo >= -d3_e2e_margin and e2e_hi <= d3_e2e_margin)
        step_equiv = bool(step_lo >= -d3_step_margin and step_hi <= d3_step_margin)
        if not e2e_equiv:
            e2e_equiv_all = False
        if not step_equiv:
            step_equiv_all = False

        entry: dict[str, Any] = {
            "k": k,
            "n_problems": len(pids),
            "n_seeds": len(off_maps),
            "off_e2e_mean": round(float(mat_e2e_off.mean()), 6),
            "on_e2e_mean": round(float(mat_e2e_on.mean()), 6),
            "e2e_on_minus_off": round(e2e_delta, 6),
            "e2e_ci_95": [round(e2e_lo, 6), round(e2e_hi, 6)],
            "e2e_problem_level_ci_95": [round(e2e_p_lo, 6), round(e2e_p_hi, 6)],
            "e2e_excludes_zero": bool(e2e_lo > 0.0 or e2e_hi < 0.0),
            "off_step_err_mean": round(float(mat_step_off.mean()), 6),
            "on_step_err_mean": round(float(mat_step_on.mean()), 6),
            "step_acc_on_minus_off": round(step_acc_delta, 6),
            "step_acc_ci_95": [round(step_lo, 6), round(step_hi, 6)],
            "step_acc_excludes_zero": bool(step_lo > 0.0 or step_hi < 0.0),
            "log_acc_on_minus_off": round(log_acc_gap, 6),
            "shift_gap_slope": sg_slope_info,
            "jointly_all_steps_parsed": joint_parsed_info,
        }
        if is_d3_arm:
            entry["e2e_within_d3_margin"] = e2e_equiv
            entry["step_within_d3_margin"] = step_equiv
        per_k[str(k)] = entry

    out: dict[str, Any] = {
        "n_seeds": len(off_maps),
        "is_d3_arm": bool(is_d3_arm),
        "by_k": per_k,
    }
    if is_d3_arm:
        out["d3_equivalence"] = {
            "ci_note": "95% two-sided CI corresponds to TOST at alpha=0.025 (conservative).",
            "margins": {
                "e2e_margin": d3_e2e_margin,
                "step_margin": d3_step_margin,
                "slope_margin": d3_slope_margin,
            },
            "e2e_equivalent_all_k": e2e_equiv_all,
            "step_equivalent_all_k": step_equiv_all,
            "slope_equivalent_all_k": slope_equiv_all if any_tf_checked else False,
            "all_d3_margins_passed": bool(
                e2e_equiv_all and step_equiv_all and any_tf_checked and slope_equiv_all
            ),
        }
    return out


def compare_interaction_contrast(
    arm1_off_runs: Sequence[Sequence[dict[str, Any]]],
    arm1_on_runs: Sequence[Sequence[dict[str, Any]]],
    arm2_off_runs: Sequence[Sequence[dict[str, Any]]],
    arm2_on_runs: Sequence[Sequence[dict[str, Any]]],
    num_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Difference-in-differences interaction contrast: (Arm1_on - Arm1_off) - (Arm2_on - Arm2_off).

    Audit #1 & #8 fixes:
      - Pre-registers ONE primary headline statistic: `primary_pooled_shift_gap_slope_interaction`,
        pooling all scorable problems across all evaluated k equally, with BOTH two-level
        hierarchical 95% CI and problem-level pooled sensitivity 95% CI.
      - Uses apples-to-apples `_problem_apples_to_apples_shift_slope` (zero format-missing bias).
    """
    n_seeds = len(arm1_off_runs)
    if not (n_seeds and len(arm1_on_runs) == n_seeds and len(arm2_off_runs) == n_seeds and len(arm2_on_runs) == n_seeds):
        raise ValueError("All four arm run lists must be non-empty and share the same number of paired seeds.")

    m1_off = [{str(r["id"]): r for r in run} for run in arm1_off_runs]
    m1_on = [{str(r["id"]): r for r in run} for run in arm1_on_runs]
    m2_off = [{str(r["id"]): r for r in run} for run in arm2_off_runs]
    m2_on = [{str(r["id"]): r for r in run} for run in arm2_on_runs]
    base_ids = set(m1_off[0].keys())
    for mp in m1_off[1:] + m1_on + m2_off + m2_on:
        if set(mp.keys()) != base_ids:
            raise ValueError("Mismatched problem IDs across runs in compare_interaction_contrast.")

    ids_by_k: dict[int, list[str]] = {}
    for pid in sorted(base_ids):
        ids_by_k.setdefault(int(m1_off[0][pid]["k"]), []).append(pid)

    per_k: dict[str, Any] = {}
    pooled_d1_sg: list[np.ndarray] = []
    pooled_d2_sg: list[np.ndarray] = []
    pooled_scorable_total = 0

    for k in sorted(ids_by_k.keys()):
        pids = ids_by_k[k]
        d1_e2e = np.array(
            [
                [(1.0 if m1_on[s][pid].get("final_correct") else 0.0) - (1.0 if m1_off[s][pid].get("final_correct") else 0.0) for pid in pids]
                for s in range(n_seeds)
            ],
            dtype=np.float64,
        )
        d2_e2e = np.array(
            [
                [(1.0 if m2_on[s][pid].get("final_correct") else 0.0) - (1.0 if m2_off[s][pid].get("final_correct") else 0.0) for pid in pids]
                for s in range(n_seeds)
            ],
            dtype=np.float64,
        )
        e2e_did, e2e_lo, e2e_hi = _two_level_paired_bootstrap(
            d2_e2e, d1_e2e, num_resamples=num_resamples, seed=seed + k
        )

        d1_step = np.array(
            [
                [float(m1_off[s][pid]["step_error_rate"]) - float(m1_on[s][pid]["step_error_rate"]) for pid in pids]
                for s in range(n_seeds)
            ],
            dtype=np.float64,
        )
        d2_step = np.array(
            [
                [float(m2_off[s][pid]["step_error_rate"]) - float(m2_on[s][pid]["step_error_rate"]) for pid in pids]
                for s in range(n_seeds)
            ],
            dtype=np.float64,
        )
        step_did, step_lo, step_hi = _two_level_paired_bootstrap(
            d2_step, d1_step, num_resamples=num_resamples, seed=seed + 100 + k
        )

        has_tf = all(
            "tf_result_exact" in mp[pid]
            for mp in (m1_off + m1_on + m2_off + m2_on)
            for pid in pids
        )
        sg_did_info = None
        if has_tf:
            scorable_pids = []
            d1_cols: list[list[float]] = [[] for _ in range(n_seeds)]
            d2_cols: list[list[float]] = [[] for _ in range(n_seeds)]
            for pid in pids:
                v1_off = [_problem_apples_to_apples_shift_slope(m1_off[s][pid]) for s in range(n_seeds)]
                v1_on = [_problem_apples_to_apples_shift_slope(m1_on[s][pid]) for s in range(n_seeds)]
                v2_off = [_problem_apples_to_apples_shift_slope(m2_off[s][pid]) for s in range(n_seeds)]
                v2_on = [_problem_apples_to_apples_shift_slope(m2_on[s][pid]) for s in range(n_seeds)]
                if all(v is not None for v in (v1_off + v1_on + v2_off + v2_on)):
                    scorable_pids.append(pid)
                    for s in range(n_seeds):
                        # Positive (off_slope - on_slope) => on-policy reduced compounding slope
                        d1_cols[s].append(float(v1_off[s]) - float(v1_on[s]))  # type: ignore[arg-type]
                        d2_cols[s].append(float(v2_off[s]) - float(v2_on[s]))  # type: ignore[arg-type]
            if scorable_pids:
                d1_sg = np.array(d1_cols, dtype=np.float64)
                d2_sg = np.array(d2_cols, dtype=np.float64)
                pooled_d1_sg.append(d1_sg)
                pooled_d2_sg.append(d2_sg)
                pooled_scorable_total += len(scorable_pids)
                sg_did, sg_lo, sg_hi = _two_level_paired_bootstrap(
                    d2_sg, d1_sg, num_resamples=num_resamples, seed=seed + 200 + k
                )
                _, sg_p_lo, sg_p_hi = _problem_level_paired_bootstrap(
                    d2_sg, d1_sg, num_resamples=num_resamples, seed=seed + 800 + k
                )
                sg_did_info = {
                    "n_scorable_problems": len(scorable_pids),
                    "n_unscorable_problems": len(pids) - len(scorable_pids),
                    "arm1_off_minus_on_slope": round(float(d1_sg.mean()), 6),
                    "arm2_off_minus_on_slope": round(float(d2_sg.mean()), 6),
                    "interaction_contrast": round(sg_did, 6),
                    "ci_95": [round(sg_lo, 6), round(sg_hi, 6)],
                    "problem_level_ci_95": [round(sg_p_lo, 6), round(sg_p_hi, 6)],
                    "excludes_zero": bool(sg_lo > 0.0 or sg_hi < 0.0),
                }

        per_k[str(k)] = {
            "k": k,
            "n_problems": len(pids),
            "n_seeds": n_seeds,
            "e2e_interaction_contrast": round(e2e_did, 6),
            "e2e_ci_95": [round(e2e_lo, 6), round(e2e_hi, 6)],
            "e2e_excludes_zero": bool(e2e_lo > 0.0 or e2e_hi < 0.0),
            "step_acc_interaction_contrast": round(step_did, 6),
            "step_acc_ci_95": [round(step_lo, 6), round(step_hi, 6)],
            "step_acc_excludes_zero": bool(step_lo > 0.0 or step_hi < 0.0),
            "shift_gap_slope_interaction": sg_did_info,
        }

    # Pre-registered SINGLE primary interaction statistic pooled across all evaluated k (Audit #8)
    primary_pooled: dict[str, Any] | None = None
    if pooled_d1_sg:
        mat1 = np.concatenate(pooled_d1_sg, axis=1)
        mat2 = np.concatenate(pooled_d2_sg, axis=1)
        p_did, p_lo, p_hi = _two_level_paired_bootstrap(mat2, mat1, num_resamples=num_resamples, seed=seed + 999)
        _, p_prob_lo, p_prob_hi = _problem_level_paired_bootstrap(
            mat2, mat1, num_resamples=num_resamples, seed=seed + 1000
        )
        primary_pooled = {
            "statistic": "pooled_shift_gap_slope_interaction",
            "n_scorable_problems_total": pooled_scorable_total,
            "n_seeds": n_seeds,
            "arm1_off_minus_on_slope": round(float(mat1.mean()), 6),
            "arm2_off_minus_on_slope": round(float(mat2.mean()), 6),
            "interaction_contrast": round(p_did, 6),
            "two_level_ci_95": [round(p_lo, 6), round(p_hi, 6)],
            "problem_level_sensitivity_ci_95": [round(p_prob_lo, 6), round(p_prob_hi, 6)],
            "excludes_zero": bool(p_lo > 0.0 or p_hi < 0.0),
        }

    return {
        "n_seeds": n_seeds,
        "primary_pooled_shift_gap_slope_interaction": primary_pooled,
        "by_k": per_k,
    }


def check_stage_c1b_gate(
    r4_dev_records: Sequence[dict[str, Any]],
    r64_dev_records: Sequence[dict[str, Any]],
    r4_dev_fkl: float | None = None,
    r64_dev_fkl: float | None = None,
    min_r4_step_err: float = 0.01,
    max_r4_k16_e2e: float = 0.92,
) -> dict[str, Any]:
    """Programmatic Stage C1b trained ceiling gate."""
    s4 = summarize_chained_eval_records(r4_dev_records)
    s64 = summarize_chained_eval_records(r64_dev_records)
    max_k = str(max(int(k) for k in s4["by_k"].keys()))

    r4_step_err = float(s4["overall_per_step_error_rate"])
    r4_kmax_e2e = float(s4["by_k"][max_k]["end_to_end_acc"])
    r64_kmax_e2e = float(s64["by_k"][max_k]["end_to_end_acc"])

    r4_worse_acc = r4_kmax_e2e < r64_kmax_e2e
    r4_worse_kl = (r4_dev_fkl > r64_dev_fkl) if (r4_dev_fkl is not None and r64_dev_fkl is not None) else None

    checks = {
        "r4_non_zero_step_err": r4_step_err >= min_r4_step_err,
        "r4_below_ceiling_at_k_max": r4_kmax_e2e <= max_r4_k16_e2e,
        "r4_worse_than_r64": bool(r4_worse_acc or (r4_worse_kl is True)),
    }
    checks["passes_stage_c1b"] = all(checks.values())
    return {
        "k_max": int(max_k),
        "r4_overall_step_err": round(r4_step_err, 6),
        "r4_kmax_e2e": round(r4_kmax_e2e, 6),
        "r64_kmax_e2e": round(r64_kmax_e2e, 6),
        "r4_dev_fkl_nats": r4_dev_fkl,
        "r64_dev_fkl_nats": r64_dev_fkl,
        "r4_worse_on_acc": r4_worse_acc,
        "r4_worse_on_kl": r4_worse_kl,
        "checks": checks,
    }
