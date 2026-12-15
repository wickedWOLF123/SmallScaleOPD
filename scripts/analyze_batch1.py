#!/usr/bin/env python3
"""Step 4 Batch 1 Statistical Analysis (CPU-only, eval_full N=1,319 only).

Computes the Batch 1 report:
  1. Per-seed accuracy, mean, SD, and parse rate for ce_off, fkl_off, fkl_on, rkl_off, rkl_on (+ base 0.5B / 3B).
  2. Paired on-policy minus off-policy with two-level 95% CI for FKL and RKL, on all 1,319
     and on the baseline-parseable 1,283 subset.
  3. Paired reverse KL minus forward KL (both off-policy and on-policy), same format.
  4. Paired on-minus-off gap split by GSM8K gold step count (calculator steps `<<...>>`
     and non-empty gold reasoning lines before `####` cross-check).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.data import load_gsm8k_split
from distill.stats import compare_eval_groups
from distill.utils import load_config, read_jsonl, resolve_path

_CALC_STEP_RE = re.compile(r"<<[^>]+>>")


def count_gold_steps(gold_solution: str) -> tuple[int, int]:
    """Return (num_calc_tags, num_reasoning_lines) for a GSM8K gold solution."""
    body = gold_solution.split("####")[0].strip()
    calc_n = len(_CALC_STEP_RE.findall(body))
    line_n = len([ln for ln in body.splitlines() if ln.strip()])
    return calc_n, line_n


def step_bucket(n_steps: int) -> str:
    if n_steps <= 2:
        return "1-2"
    if n_steps == 3:
        return "3"
    if n_steps == 4:
        return "4"
    if n_steps == 5:
        return "5"
    return "6+"


def _load_eval_records(run_dir_or_file: str) -> list[dict[str, Any]]:
    p = resolve_path(run_dir_or_file)
    if p.is_dir():
        p = p / "eval.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Missing eval.jsonl: {p}")
    return read_jsonl(p)


def _filter_by_ids(runs: list[list[dict[str, Any]]], keep_ids: set[str]) -> list[list[dict[str, Any]]]:
    return [[r for r in run if str(r["id"]) in keep_ids] for run in runs]


def _summarize_arm(runs: list[list[dict[str, Any]]]) -> dict[str, Any]:
    accs = [float(np.mean([1.0 if r.get("correct") else 0.0 for r in run])) for run in runs]
    stricts = [
        float(np.mean([1.0 if (r.get("correct") and r.get("strict_format_ok")) else 0.0 for r in run]))
        for run in runs
    ]
    parses = [float(np.mean([1.0 if r.get("pred_answer") is not None else 0.0 for r in run])) for run in runs]
    return {
        "n_seeds": len(runs),
        "per_seed_acc": [round(a, 6) for a in accs],
        "mean_acc": round(float(np.mean(accs)), 6),
        "sd_acc": round(float(np.std(accs, ddof=1)), 6) if len(accs) > 1 else 0.0,
        "mean_strict_acc": round(float(np.mean(stricts)), 6),
        "per_seed_parse": [round(p, 6) for p in parses],
        "mean_parse": round(float(np.mean(parses)), 6),
    }


def _extract_pair_ci(res: dict[str, Any]) -> dict[str, Any]:
    lo, hi = res["ci_95"]
    return {
        "n": res["n"],
        "delta": round(float(res["delta"]), 6),
        "ci_95": [round(float(lo), 6), round(float(hi), 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "problem_ci_95": [round(float(res["ci_95_problem_only"][0]), 6), round(float(res["ci_95_problem_only"][1]), 6)],
        "hierarchical_ci_95": [
            round(float(res["ci_95_hierarchical"][0]), 6),
            round(float(res["ci_95_hierarchical"][1]), 6),
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Step 4 Batch 1 eval_full results.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--base-05b", type=str, default="outputs/base_0.5b_v2_boxed_full_261206-1012")
    parser.add_argument("--base-3b", type=str, default="outputs/base_3b_v2_boxed_full_261206-1012")
    parser.add_argument("--ce-off", nargs="+", required=True)
    parser.add_argument("--fkl-off", nargs="+", required=True)
    parser.add_argument("--fkl-on", nargs="+", default=[])
    parser.add_argument("--rkl-off", nargs="+", default=[])
    parser.add_argument("--rkl-on", nargs="+", default=[])
    parser.add_argument("--out-json", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    base_05b = _load_eval_records(args.base_05b)
    base_3b = _load_eval_records(args.base_3b)
    base_parseable_ids = {str(r["id"]) for r in base_05b if r.get("pred_answer") is not None}

    # Gold step count mapping from GSM8K eval_full
    gold_rows = load_gsm8k_split(cfg, split="eval_full")
    calc_steps_by_id: dict[str, int] = {}
    line_steps_by_id: dict[str, int] = {}
    for row in gold_rows:
        c_n, l_n = count_gold_steps(row["gold_solution"])
        calc_steps_by_id[str(row["id"])] = c_n
        line_steps_by_id[str(row["id"])] = l_n

    arms: dict[str, list[list[dict[str, Any]]]] = {
        "ce_off": [_load_eval_records(p) for p in args.ce_off],
        "fkl_off": [_load_eval_records(p) for p in args.fkl_off],
    }
    if args.fkl_on:
        arms["fkl_on"] = [_load_eval_records(p) for p in args.fkl_on]
    if args.rkl_off:
        arms["rkl_off"] = [_load_eval_records(p) for p in args.rkl_off]
    if args.rkl_on:
        arms["rkl_on"] = [_load_eval_records(p) for p in args.rkl_on]

    report: dict[str, Any] = {
        "n_all": len(base_05b),
        "n_baseline_parseable": len(base_parseable_ids),
        "baselines": {
            "base_0.5b": _summarize_arm([base_05b]),
            "base_3b": _summarize_arm([base_3b]),
        },
        "arms": {name: _summarize_arm(runs) for name, runs in arms.items()},
        "paired_contrasts": {},
        "on_minus_off_by_gold_step_bucket": {},
        "on_minus_off_by_gold_line_bucket": {},
    }

    contrast_pairs = [
        ("fkl_on_minus_off", "fkl_off", "fkl_on"),
        ("rkl_on_minus_off", "rkl_off", "rkl_on"),
        ("rkl_minus_fkl_off", "fkl_off", "rkl_off"),
        ("rkl_minus_fkl_on", "fkl_on", "rkl_on"),
    ]
    for label, a_key, b_key in contrast_pairs:
        if a_key in arms and b_key in arms:
            all_cmp = compare_eval_groups(arms[a_key], arms[b_key])
            bp_cmp = compare_eval_groups(
                _filter_by_ids(arms[a_key], base_parseable_ids),
                _filter_by_ids(arms[b_key], base_parseable_ids),
            )
            report["paired_contrasts"][label] = {
                "all_1319": _extract_pair_ci(all_cmp),
                "baseline_parseable": _extract_pair_ci(bp_cmp),
            }

    # Gold step count stratification (both calculator-tag step count and reasoning-line count)
    bucket_order = ["1-2", "3", "4", "5", "6+"]
    for strat_key, step_map in [
        ("on_minus_off_by_gold_step_bucket", calc_steps_by_id),
        ("on_minus_off_by_gold_line_bucket", line_steps_by_id),
    ]:
        buckets: dict[str, set[str]] = {b: set() for b in bucket_order}
        for pid, n_st in step_map.items():
            buckets[step_bucket(n_st)].add(pid)

        for loss_label, off_k, on_k in [("fkl", "fkl_off", "fkl_on"), ("rkl", "rkl_off", "rkl_on")]:
            if off_k not in arms or on_k not in arms:
                continue
            by_b: dict[str, Any] = {}
            for b in bucket_order:
                b_ids = buckets[b]
                if not b_ids:
                    continue
                off_sub = _filter_by_ids(arms[off_k], b_ids)
                on_sub = _filter_by_ids(arms[on_k], b_ids)
                cmp_b = compare_eval_groups(off_sub, on_sub)
                by_b[b] = {
                    "n": len(b_ids),
                    "off_mean": _summarize_arm(off_sub)["mean_acc"],
                    "on_mean": _summarize_arm(on_sub)["mean_acc"],
                    **_extract_pair_ci(cmp_b),
                }
            report[strat_key][loss_label] = by_b

    text = json.dumps(report, indent=2)
    if args.out_json:
        out_p = resolve_path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote Batch 1 analysis to {out_p}")
    else:
        print(text)


if __name__ == "__main__":
    main()
