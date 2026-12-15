"""Paired statistical comparisons for single-run and multi-seed GSM8K evaluations."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant counts (n10, n01)."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"Discordant counts must be non-negative, got n10={n10}, n01={n01}")
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    log2_n = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_prob = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n
        tail += math.exp(log_prob)
    return float(min(1.0, 2.0 * tail))


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    num_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Deterministic paired bootstrap CI for mean(vals_b - vals_a) over aligned problems."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"vals_a and vals_b must be non-empty 1D arrays of same shape, got {a.shape} vs {b.shape}")

    diffs = b - a
    n = len(diffs)
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    boot_means = np.empty(num_resamples, dtype=np.float64)
    chunk = 1000
    for start in range(0, num_resamples, chunk):
        size = min(chunk, num_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        boot_means[start : start + size] = diffs[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_diff, lo, hi


def _index_records(records: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for rec in records:
        pid = str(rec["id"])
        if pid in by_id:
            raise ValueError(f"Duplicate problem id {pid!r} in {label}")
        by_id[pid] = rec
    return by_id


def _summarize_single_records(
    records: list[dict[str, Any]],
    example_answer: str = "11",
    echo_keywords: tuple[str, ...] = ("muffin", "bakery"),
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        raise ValueError("Cannot summarize empty eval records.")
    corr = sum(1 for r in records if r.get("correct"))
    strict_corr = sum(1 for r in records if r.get("correct") and r.get("strict_format_ok"))
    parsed = sum(1 for r in records if r.get("pred_answer") is not None)
    trunc = sum(1 for r in records if r.get("truncated"))
    lens = [int(r.get("response_token_len", 0)) for r in records]

    non_ex_gold = [r for r in records if str(r.get("gold_answer", "")) != example_answer]
    echo_ans_count = sum(1 for r in non_ex_gold if str(r.get("pred_answer")) == example_answer)
    kw_lower = tuple(k.lower() for k in echo_keywords)
    non_kw_q = [
        r
        for r in records
        if not any(kw in str(r.get("question", "")).lower() for kw in kw_lower)
    ]
    echo_kw_count = sum(
        1
        for r in non_kw_q
        if any(kw in str(r.get("response", "")).lower() for kw in kw_lower)
    )

    return {
        "n": n,
        "pass_at_1": corr / n,
        "strict_pass_at_1": strict_corr / n,
        "parse_rate": parsed / n,
        "truncation_rate": trunc / n,
        "mean_len": float(np.mean(lens)),
        "median_len": float(np.median(lens)),
        "echo_answer_count": echo_ans_count,
        "echo_answer_denom": len(non_ex_gold),
        "echo_answer_rate": (echo_ans_count / len(non_ex_gold)) if non_ex_gold else 0.0,
        "echo_keyword_count": echo_kw_count,
        "echo_keyword_denom": len(non_kw_q),
    }


def compare_eval_runs(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    example_answer: str = "11",
    echo_keywords: tuple[str, ...] = ("muffin", "bakery"),
    num_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired statistical comparison between two aligned single-seed eval runs (B minus A)."""
    map_a = _index_records(records_a, "run_a")
    map_b = _index_records(records_b, "run_b")
    if set(map_a.keys()) != set(map_b.keys()):
        raise ValueError(
            f"Cannot compare runs with different problem IDs: "
            f"len(A)={len(map_a)}, len(B)={len(map_b)}, "
            f"symmetric_diff={len(set(map_a) ^ set(map_b))}"
        )

    ids = sorted(map_a.keys())
    vals_a = [1.0 if map_a[pid].get("correct") else 0.0 for pid in ids]
    vals_b = [1.0 if map_b[pid].get("correct") else 0.0 for pid in ids]

    n11 = sum(1 for a, b in zip(vals_a, vals_b) if a == 1.0 and b == 1.0)
    n10 = sum(1 for a, b in zip(vals_a, vals_b) if a == 1.0 and b == 0.0)
    n01 = sum(1 for a, b in zip(vals_a, vals_b) if a == 0.0 and b == 1.0)
    n00 = sum(1 for a, b in zip(vals_a, vals_b) if a == 0.0 and b == 0.0)

    delta, ci_lo, ci_hi = paired_bootstrap_ci(vals_a, vals_b, num_resamples=num_resamples, seed=seed)
    mcnemar_p = exact_mcnemar_pvalue(n10, n01)

    both_parse = [
        pid
        for pid in ids
        if map_a[pid].get("pred_answer") is not None and map_b[pid].get("pred_answer") is not None
    ]
    bp_a = sum(1 for pid in both_parse if map_a[pid].get("correct"))
    bp_b = sum(1 for pid in both_parse if map_b[pid].get("correct"))

    return {
        "n": len(ids),
        "a": _summarize_single_records([map_a[pid] for pid in ids], example_answer, echo_keywords),
        "b": _summarize_single_records([map_b[pid] for pid in ids], example_answer, echo_keywords),
        "delta": delta,
        "ci_95": (ci_lo, ci_hi),
        "excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "contingency": {"n11": n11, "n10": n10, "n01": n01, "n00": n00},
        "mcnemar_p": mcnemar_p,
        "diagnostic_jointly_parseable": {
            "n": len(both_parse),
            "a_correct": bp_a,
            "b_correct": bp_b,
            "a_acc": (bp_a / len(both_parse)) if both_parse else 0.0,
            "b_acc": (bp_b / len(both_parse)) if both_parse else 0.0,
        },
    }


def compare_eval_groups(
    group_a_runs: list[list[dict[str, Any]]],
    group_b_runs: list[list[dict[str, Any]]],
    num_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap over problems comparing multi-seed groups (B minus A)."""
    if not group_a_runs or not group_b_runs:
        raise ValueError("Both groups must contain at least one run.")

    maps_a = [_index_records(r, f"group_a[{i}]") for i, r in enumerate(group_a_runs)]
    maps_b = [_index_records(r, f"group_b[{i}]") for i, r in enumerate(group_b_runs)]
    base_ids = set(maps_a[0].keys())
    for idx, mp in enumerate(maps_a[1:], start=1):
        if set(mp.keys()) != base_ids:
            raise ValueError(f"group_a[{idx}] has mismatched problem IDs.")
    for idx, mp in enumerate(maps_b):
        if set(mp.keys()) != base_ids:
            raise ValueError(f"group_b[{idx}] has mismatched problem IDs.")

    ids = sorted(base_ids)
    mat_a = np.array(
        [[1.0 if mp[pid].get("correct") else 0.0 for pid in ids] for mp in maps_a],
        dtype=np.float64,
    )  # [S_a, N]
    mat_b = np.array(
        [[1.0 if mp[pid].get("correct") else 0.0 for pid in ids] for mp in maps_b],
        dtype=np.float64,
    )  # [S_b, N]

    # Problem-only paired bootstrap (treats seeds as fixed)
    delta, prob_lo, prob_hi = paired_bootstrap_ci(
        mat_a.mean(axis=0), mat_b.mean(axis=0), num_resamples=num_resamples, seed=seed
    )

    # Two-level hierarchical bootstrap (resamples seeds within each group AND problems)
    s_a, n_probs = mat_a.shape
    s_b = mat_b.shape[0]
    rng = np.random.default_rng(seed + 1)
    hier_means = np.empty(num_resamples, dtype=np.float64)
    chunk = 500
    for start in range(0, num_resamples, chunk):
        sz = min(chunk, num_resamples - start)
        p_idx = rng.integers(0, n_probs, size=(sz, n_probs))
        sa_idx = rng.integers(0, s_a, size=(sz, s_a))
        sb_idx = rng.integers(0, s_b, size=(sz, s_b))
        for k in range(sz):
            sub_a = mat_a[sa_idx[k]][:, p_idx[k]].mean()
            sub_b = mat_b[sb_idx[k]][:, p_idx[k]].mean()
            hier_means[start + k] = sub_b - sub_a
    hier_lo = float(np.quantile(hier_means, 0.025))
    hier_hi = float(np.quantile(hier_means, 0.975))

    # Gate conservatively on the wider of problem-only vs hierarchical CI
    gate_lo = min(prob_lo, hier_lo)
    gate_hi = max(prob_hi, hier_hi)

    seed_pass_a = [float(x) for x in mat_a.mean(axis=1)]
    seed_pass_b = [float(x) for x in mat_b.mean(axis=1)]
    seed_strict_a = [
        sum(1 for pid in ids if mp[pid].get("correct") and mp[pid].get("strict_format_ok")) / len(ids)
        for mp in maps_a
    ]
    seed_strict_b = [
        sum(1 for pid in ids if mp[pid].get("correct") and mp[pid].get("strict_format_ok")) / len(ids)
        for mp in maps_b
    ]
    seed_parse_a = [sum(1 for pid in ids if mp[pid].get("pred_answer") is not None) / len(ids) for mp in maps_a]
    seed_parse_b = [sum(1 for pid in ids if mp[pid].get("pred_answer") is not None) / len(ids) for mp in maps_b]

    # Step 3 gate check: paired CI restricted to problems where group A (baseline) produced a parseable answer
    base_parse_idx = [
        i for i, pid in enumerate(ids) if all(mp[pid].get("pred_answer") is not None for mp in maps_a)
    ]
    if base_parse_idx:
        bp_mat_a = mat_a[:, base_parse_idx]
        bp_mat_b = mat_b[:, base_parse_idx]
        bp_delta, bp_p_lo, bp_p_hi = paired_bootstrap_ci(
            bp_mat_a.mean(axis=0), bp_mat_b.mean(axis=0), num_resamples=num_resamples, seed=seed
        )
        rng_bp = np.random.default_rng(seed + 2)
        n_bp = len(base_parse_idx)
        bp_hier = np.empty(num_resamples, dtype=np.float64)
        for start in range(0, num_resamples, chunk):
            sz = min(chunk, num_resamples - start)
            p_idx = rng_bp.integers(0, n_bp, size=(sz, n_bp))
            sa_idx = rng_bp.integers(0, s_a, size=(sz, s_a))
            sb_idx = rng_bp.integers(0, s_b, size=(sz, s_b))
            for k in range(sz):
                bp_hier[start + k] = (
                    bp_mat_b[sb_idx[k]][:, p_idx[k]].mean() - bp_mat_a[sa_idx[k]][:, p_idx[k]].mean()
                )
        bp_h_lo = float(np.quantile(bp_hier, 0.025))
        bp_h_hi = float(np.quantile(bp_hier, 0.975))
        bp_lo, bp_hi = min(bp_p_lo, bp_h_lo), max(bp_p_hi, bp_h_hi)
    else:
        bp_delta, bp_lo, bp_hi = 0.0, 0.0, 0.0

    return {
        "n": len(ids),
        "num_seeds_a": len(maps_a),
        "num_seeds_b": len(maps_b),
        "mean_pass_a": float(np.mean(seed_pass_a)),
        "mean_pass_b": float(np.mean(seed_pass_b)),
        "mean_strict_pass_a": float(np.mean(seed_strict_a)),
        "mean_strict_pass_b": float(np.mean(seed_strict_b)),
        "sd_pass_a": float(np.std(seed_pass_a, ddof=1)) if len(seed_pass_a) > 1 else 0.0,
        "sd_pass_b": float(np.std(seed_pass_b, ddof=1)) if len(seed_pass_b) > 1 else 0.0,
        "seed_pass_a": seed_pass_a,
        "seed_pass_b": seed_pass_b,
        "mean_parse_a": float(np.mean(seed_parse_a)),
        "mean_parse_b": float(np.mean(seed_parse_b)),
        "delta": delta,
        "ci_95": (gate_lo, gate_hi),
        "ci_95_problem_only": (prob_lo, prob_hi),
        "ci_95_hierarchical": (hier_lo, hier_hi),
        "excludes_zero": bool(gate_lo > 0.0 or gate_hi < 0.0),
        "ci_lo_gt_zero": bool(gate_lo > 0.0),
        "all_b_beat_a": bool(all(b > float(np.mean(seed_pass_a)) for b in seed_pass_b)),
        "base_parseable": {
            "n": len(base_parse_idx),
            "delta": bp_delta,
            "ci_95": (bp_lo, bp_hi),
            "excludes_zero": bool(bp_lo > 0.0 or bp_hi < 0.0),
            "ci_lo_gt_zero": bool(bp_lo > 0.0),
        },
    }
