#!/usr/bin/env python3
"""Step 4 Part B Decomposition Analysis (CPU-only, eval_full N=1,319).

Primary output:
  - Per-seed scores, mean, SD, and parse rate for every arm (ce_off, fkl_off, arm3, arm5,
    optional arm4, fkl_on, rkl_off, rkl_on).
  - For each decomposition arm: paired difference from `fkl_off` AND paired difference from `fkl_on`,
    with conservative two-level 95% CIs on all 1,319 problems and baseline-parseable 1,283.
  - Direct paired comparison `arm5 - arm3` (plus `arm4` contrasts if present) with two-level 95% CIs.
  - Gold step-count breakdown (`1-2`, `3`, `4`, `5`, `6+`).

Secondary / exploratory output (clearly separated; NOT headline):
  - Bootstrap 95% CI for `(arm - fkl_off) / (fkl_on - fkl_off)` (labelled unreliable at ~2.5 pp gap / +-2 pp CIs).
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


def _gold_step_bucket(gold_solution: str) -> str:
    body = gold_solution.split("####")[0].strip()
    n = len(_CALC_STEP_RE.findall(body))
    if n <= 2:
        return "1-2"
    if n == 3:
        return "3"
    if n == 4:
        return "4"
    if n == 5:
        return "5"
    return "6+"


def _load_eval(path_str: str) -> list[dict[str, Any]]:
    p = resolve_path(path_str)
    if p.is_dir():
        p = p / "eval.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Missing eval.jsonl: {p}")
    return read_jsonl(p)


def _filter_ids(runs: list[list[dict[str, Any]]], keep_ids: set[str]) -> list[list[dict[str, Any]]]:
    return [[r for r in run if str(r["id"]) in keep_ids] for run in runs]


def _summarize_arm(runs: list[list[dict[str, Any]]]) -> dict[str, Any]:
    accs = [float(np.mean([1.0 if r.get("correct") else 0.0 for r in run])) for run in runs]
    parses = [float(np.mean([1.0 if r.get("pred_answer") is not None else 0.0 for r in run])) for run in runs]
    return {
        "n_seeds": len(runs),
        "per_seed_acc": [round(a, 6) for a in accs],
        "mean_acc": round(float(np.mean(accs)), 6),
        "sd_acc": round(float(np.std(accs, ddof=1)), 6) if len(accs) > 1 else 0.0,
        "per_seed_parse": [round(p, 6) for p in parses],
        "mean_parse": round(float(np.mean(parses)), 6),
    }


def _pack_ci(res: dict[str, Any]) -> dict[str, Any]:
    lo, hi = res["ci_95"]
    return {
        "n": res["n"],
        "delta": round(float(res["delta"]), 6),
        "ci_95": [round(float(lo), 6), round(float(hi), 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "problem_ci_95": [round(float(res["ci_95_problem_only"][0]), 6), round(float(res["ci_95_problem_only"][1]), 6)],
        "hierarchical_ci_95": [round(float(res["ci_95_hierarchical"][0]), 6), round(float(res["ci_95_hierarchical"][1]), 6)],
    }


def _secondary_fraction_of_gap_ci(
    off_runs: list[list[dict[str, Any]]],
    arm_runs: list[list[dict[str, Any]]],
    on_runs: list[list[dict[str, Any]]],
    num_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Secondary/exploratory two-level bootstrap CI for (arm - off) / (on - off)."""
    off_m = [{str(r["id"]): (1.0 if r.get("correct") else 0.0) for r in run} for run in off_runs]
    arm_m = [{str(r["id"]): (1.0 if r.get("correct") else 0.0) for r in run} for run in arm_runs]
    on_m = [{str(r["id"]): (1.0 if r.get("correct") else 0.0) for r in run} for run in on_runs]
    ids = sorted(off_m[0].keys())
    m_off = np.array([[mp[pid] for pid in ids] for mp in off_m], dtype=np.float64)
    m_arm = np.array([[mp[pid] for pid in ids] for mp in arm_m], dtype=np.float64)
    m_on = np.array([[mp[pid] for pid in ids] for mp in on_m], dtype=np.float64)

    num_pt = float((m_arm - m_off).mean())
    den_pt = float((m_on - m_off).mean())
    pt_frac = (num_pt / den_pt) if abs(den_pt) > 1e-9 else None

    s_off, n_p = m_off.shape
    s_arm = m_arm.shape[0]
    s_on = m_on.shape[0]
    rng = np.random.default_rng(seed)
    fracs: list[float] = []
    nonpos_den = 0
    for _ in range(num_resamples):
        p_idx = rng.integers(0, n_p, size=n_p)
        io = rng.integers(0, s_off, size=s_off)
        ia = rng.integers(0, s_arm, size=s_arm)
        in_ = rng.integers(0, s_on, size=s_on)
        b_off = m_off[io][:, p_idx].mean()
        b_arm = m_arm[ia][:, p_idx].mean()
        b_on = m_on[in_][:, p_idx].mean()
        den = b_on - b_off
        if den <= 1e-4:
            nonpos_den += 1
            continue
        fracs.append(float((b_arm - b_off) / den))

    arr = np.asarray(fracs, dtype=np.float64)
    return {
        "warning": "Secondary/exploratory only: ratio CIs are wide at a ~2.5 pp gap with +-2 pp intervals; do not headline.",
        "point_fraction": round(pt_frac, 4) if pt_frac is not None else None,
        "ci_95": [round(float(np.quantile(arr, 0.025)), 4), round(float(np.quantile(arr, 0.975)), 4)] if len(arr) else [None, None],
        "nonpositive_denom_resamples": nonpos_den,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Step 4 Part B decomposition arms on eval_full.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--base-05b", type=str, default="outputs/base_0.5b_v2_boxed_full_261206-1012")
    parser.add_argument("--ce-off", nargs="+", default=[])
    parser.add_argument("--fkl-off", nargs="+", required=True)
    parser.add_argument("--fkl-on", nargs="+", required=True)
    parser.add_argument("--rkl-off", nargs="+", default=[])
    parser.add_argument("--rkl-on", nargs="+", default=[])
    parser.add_argument("--arm3", nargs="+", default=[])
    parser.add_argument("--arm4", nargs="+", default=[])
    parser.add_argument("--arm5", nargs="+", default=[])
    parser.add_argument("--out-json", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    base_05b = _load_eval(args.base_05b)
    bp_ids = {str(r["id"]) for r in base_05b if r.get("pred_answer") is not None}

    gold_rows = load_gsm8k_split(cfg, split="eval_full")
    buckets_order = ("1-2", "3", "4", "5", "6+")
    ids_by_bucket: dict[str, set[str]] = {b: set() for b in buckets_order}
    for row in gold_rows:
        ids_by_bucket[_gold_step_bucket(row["gold_solution"])].add(str(row["id"]))

    arms: dict[str, list[list[dict[str, Any]]]] = {
        "fkl_off": [_load_eval(p) for p in args.fkl_off],
        "fkl_on": [_load_eval(p) for p in args.fkl_on],
    }
    for name, paths in [
        ("ce_off", args.ce_off),
        ("rkl_off", args.rkl_off),
        ("rkl_on", args.rkl_on),
        ("arm3", args.arm3),
        ("arm4", args.arm4),
        ("arm5", args.arm5),
    ]:
        if paths:
            arms[name] = [_load_eval(p) for p in paths]

    def _pair_report(a_key: str, b_key: str) -> dict[str, Any]:
        return {
            "all_1319": _pack_ci(compare_eval_groups(arms[a_key], arms[b_key])),
            "baseline_parseable": _pack_ci(
                compare_eval_groups(_filter_ids(arms[a_key], bp_ids), _filter_ids(arms[b_key], bp_ids))
            ),
        }

    primary_vs_endpoints: dict[str, Any] = {}
    secondary_fractions: dict[str, Any] = {}
    by_bucket: dict[str, Any] = {}

    decomp_arms = [k for k in ("arm3", "arm4", "arm5") if k in arms]
    for d_arm in decomp_arms:
        primary_vs_endpoints[d_arm] = {
            "minus_fkl_off": _pair_report("fkl_off", d_arm),
            "minus_fkl_on": _pair_report("fkl_on", d_arm),
        }
        secondary_fractions[d_arm] = _secondary_fraction_of_gap_ci(arms["fkl_off"], arms[d_arm], arms["fkl_on"])
        by_bucket[d_arm] = {
            b: {
                "n": len(ids_by_bucket[b]),
                "arm_mean": _summarize_arm(_filter_ids(arms[d_arm], ids_by_bucket[b]))["mean_acc"],
                "minus_fkl_off": _pack_ci(
                    compare_eval_groups(
                        _filter_ids(arms["fkl_off"], ids_by_bucket[b]),
                        _filter_ids(arms[d_arm], ids_by_bucket[b]),
                    )
                ),
                "minus_fkl_on": _pack_ci(
                    compare_eval_groups(
                        _filter_ids(arms["fkl_on"], ids_by_bucket[b]),
                        _filter_ids(arms[d_arm], ids_by_bucket[b]),
                    )
                ),
            }
            for b in buckets_order
        }

    inter_arm: dict[str, Any] = {}
    if "arm3" in arms and "arm5" in arms:
        inter_arm["arm5_minus_arm3"] = _pair_report("arm3", "arm5")
    if "arm4" in arms and "arm3" in arms:
        inter_arm["arm4_minus_arm3"] = _pair_report("arm3", "arm4")
    if "arm4" in arms and "arm5" in arms:
        inter_arm["arm4_minus_arm5"] = _pair_report("arm5", "arm4")

    report = {
        "n_all": len(base_05b),
        "n_baseline_parseable": len(bp_ids),
        "arms": {name: _summarize_arm(runs) for name, runs in arms.items()},
        "reference_fkl_on_minus_off": _pair_report("fkl_off", "fkl_on"),
        "primary_decomposition_vs_endpoints": primary_vs_endpoints,
        "inter_arm_contrasts": inter_arm,
        "by_gold_step_bucket": by_bucket,
        "secondary_exploratory_fraction_of_gap": secondary_fractions,
    }

    text = json.dumps(report, indent=2)
    if args.out_json:
        out_p = resolve_path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote Step 4 Part B analysis to {out_p}")
    else:
        print(text)


if __name__ == "__main__":
    main()
