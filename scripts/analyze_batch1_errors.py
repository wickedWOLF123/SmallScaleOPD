#!/usr/bin/env python3
"""Descriptive Batch 1 Error-Mode Analysis (CPU-only, eval_full N=1,319, pooled across 3 seeds).

PRE-SPECIFIED ERROR CATEGORIES (mutually exclusive, exhaustive over wrong responses `correct == False`):
  1. `truncation_or_loop`:
       Response hit max_new_tokens (`truncated == True`) OR exhibits degenerate repetition
       (identical normalized line >= 30 chars repeated >= 3 times, or identical 12-word phrase repeated >= 3 times).
  2. `format_unparseable`:
       Not `truncation_or_loop`, and `pred_answer is None`.
  3. `arithmetic_equation_error`:
       Parsed cleanly (not truncated/looping, `pred_answer is not None`) AND contains >= 1
       mathematically invalid standalone equation (`is_valid == False`) parsed by
       `src/distill/slips.py:parse_latex_equations` in the reasoning body.
       Also records the 1-indexed ordinal and relative character position of the FIRST wrong equation.
  4. `final_copy_or_extraction_slip`:
       Parsed cleanly, zero invalid equations (`>= 1` valid equation), AND the gold answer matches
       the RHS of at least one valid equation in the response (computed the right number, then boxed another).
  5. `reasoning_or_setup_error`:
       Parsed cleanly, zero invalid equations, and the gold answer was never produced as the RHS of a
       valid equation (locally valid arithmetic on a wrong setup, dropped constraint, or misread problem).

STRICTLY DESCRIPTIVE: reports pooled 3-seed counts with per-seed [min, max] ranges, first wrong equation
position, and gold step-count splits. Does not run hypothesis tests.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.data import load_gsm8k_split
from distill.prompts import answers_match
from distill.slips import _canonical_num, _reasoning_body_end_offset, parse_latex_equations
from distill.utils import load_config, read_jsonl, resolve_path

CATEGORIES: tuple[str, ...] = (
    "truncation_or_loop",
    "format_unparseable",
    "arithmetic_equation_error",
    "final_copy_or_extraction_slip",
    "reasoning_or_setup_error",
)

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


def _has_repetition_loop(text: str) -> bool:
    lines = [re.sub(r"\s+", " ", ln.strip()) for ln in (text or "").splitlines() if len(ln.strip()) >= 30]
    if lines:
        c = Counter(lines)
        if any(v >= 3 for v in c.values()):
            return True
    words = re.findall(r"\S+", text or "")
    if len(words) >= 36:
        ngrams = Counter(" ".join(words[i : i + 12]) for i in range(len(words) - 11))
        if any(v >= 3 for v in ngrams.values()):
            return True
    return False


def classify_wrong_response(rec: dict[str, Any]) -> dict[str, Any]:
    """Classify a single wrong eval record into one of the 5 pre-specified categories."""
    resp = str(rec.get("response", ""))
    gold_ans = str(rec.get("gold_answer", ""))
    pred_ans = rec.get("pred_answer")
    truncated = bool(rec.get("truncated", False))

    if truncated or _has_repetition_loop(resp):
        return {
            "category": "truncation_or_loop",
            "truncated": truncated,
            "has_loop": _has_repetition_loop(resp),
            "num_eqs": 0,
            "num_invalid_eqs": 0,
            "first_wrong_eq_ordinal": None,
            "first_wrong_eq_rel_pos": None,
            "first_wrong_eq_text": None,
        }

    if pred_ans is None:
        return {
            "category": "format_unparseable",
            "truncated": False,
            "has_loop": False,
            "num_eqs": 0,
            "num_invalid_eqs": 0,
            "first_wrong_eq_ordinal": None,
            "first_wrong_eq_rel_pos": None,
            "first_wrong_eq_text": None,
        }

    body_end = _reasoning_body_end_offset(resp)
    body = resp[:body_end]
    eqs = parse_latex_equations(body)
    invalid = [(idx + 1, e) for idx, e in enumerate(eqs) if not e.is_valid]

    if invalid:
        first_ord, first_eq = invalid[0]
        rel = float(first_eq.span_start) / max(1, len(body))
        return {
            "category": "arithmetic_equation_error",
            "truncated": False,
            "has_loop": False,
            "num_eqs": len(eqs),
            "num_invalid_eqs": len(invalid),
            "first_wrong_eq_ordinal": first_ord,
            "first_wrong_eq_rel_pos": round(rel, 4),
            "first_wrong_eq_text": first_eq.raw_text,
        }

    # Zero invalid equations: check if gold answer was computed by a valid equation
    valid_eqs = [e for e in eqs if e.is_valid]
    gold_in_valid_rhs = any(answers_match(_canonical_num(e.stated_rhs), gold_ans) for e in valid_eqs)
    if valid_eqs and gold_in_valid_rhs:
        return {
            "category": "final_copy_or_extraction_slip",
            "truncated": False,
            "has_loop": False,
            "num_eqs": len(eqs),
            "num_invalid_eqs": 0,
            "first_wrong_eq_ordinal": None,
            "first_wrong_eq_rel_pos": None,
            "first_wrong_eq_text": None,
        }

    return {
        "category": "reasoning_or_setup_error",
        "truncated": False,
        "has_loop": False,
        "num_eqs": len(eqs),
        "num_invalid_eqs": 0,
        "first_wrong_eq_ordinal": None,
        "first_wrong_eq_rel_pos": None,
        "first_wrong_eq_text": None,
    }


def _ord_bin(o: int) -> str:
    return str(o) if o <= 3 else "4+"


def _rel_bin(r: float) -> str:
    if r < 1.0 / 3.0:
        return "early_[0,0.33)"
    if r < 2.0 / 3.0:
        return "mid_[0.33,0.67)"
    return "late_[0.67,1.0]"


def _pool_and_range(per_seed_counts: list[dict[str, int]], keys: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k in keys:
        vals = [c.get(k, 0) for c in per_seed_counts]
        out[k] = {
            "pooled_3seeds": int(sum(vals)),
            "per_seed_mean": round(sum(vals) / len(vals), 1),
            "per_seed_range": [int(min(vals)), int(max(vals))],
            "per_seed": vals,
        }
    return out


def _load_eval(path_str: str) -> list[dict[str, Any]]:
    p = resolve_path(path_str)
    if p.is_dir():
        p = p / "eval.jsonl"
    return read_jsonl(p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descriptive Batch 1 error-mode analysis.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--out-json", type=str, default="outputs/s4_batch1_error_modes_261206.json")
    parser.add_argument("--handcheck-out", type=str, required=True, help="Path to write 30 sorted examples for manual check.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gold_rows = load_gsm8k_split(cfg, split="eval_full")
    gold_by_id = {str(r["id"]): r for r in gold_rows}
    bucket_by_id = {pid: _gold_step_bucket(r["gold_solution"]) for pid, r in gold_by_id.items()}

    arm_paths: dict[str, list[str]] = {
        "fkl_off": [
            "outputs/s3_0.5b_fkl_off_lr2e4_e3_s42_261206-1035_full_eval",
            "outputs/s3_0.5b_fkl_off_lr2e4_e3_s43_261206-1520_full_eval",
            "outputs/s3_0.5b_fkl_off_lr2e4_e3_s44_261206-1520_full_eval",
        ],
        "fkl_on": [
            "outputs/s3_0.5b_fkl_on_lr2e4_e3_s42_261206-1308_full_eval",
            "outputs/s4_0.5b_fkl_on_lr2e4_e3_s43_261206-1712_full_eval",
            "outputs/s4_0.5b_fkl_on_lr2e4_e3_s44_261206-1712_full_eval",
        ],
        "rkl_off": [
            "outputs/s4_0.5b_rkl_off_lr2e4_e3_s42_261206-1744_full_eval",
            "outputs/s4_0.5b_rkl_off_lr2e4_e3_s43_261206-1744_full_eval",
            "outputs/s4_0.5b_rkl_off_lr2e4_e3_s44_261206-1744_full_eval",
        ],
        "rkl_on": [
            "outputs/s4_0.5b_rkl_on_lr2e4_e3_s42_261206-1712_full_eval",
            "outputs/s4_0.5b_rkl_on_lr2e4_e3_s43_261206-1720_full_eval",
            "outputs/s4_0.5b_rkl_on_lr2e4_e3_s44_261206-1720_full_eval",
        ],
    }

    buckets = ("1-2", "3", "4", "5", "6+")
    ord_bins = ("1", "2", "3", "4+")
    rel_bins = ("early_[0,0.33)", "mid_[0.33,0.67)", "late_[0.67,1.0]")

    classified: dict[str, list[dict[str, dict[str, Any]]]] = {}
    raw_by_arm: dict[str, list[dict[str, dict[str, Any]]]] = {}
    arm_summaries: dict[str, Any] = {}

    for arm, paths in arm_paths.items():
        seed_cat_counts: list[dict[str, int]] = []
        seed_wrong_totals: list[int] = []
        seed_ord_counts: list[dict[str, int]] = []
        seed_rel_counts: list[dict[str, int]] = []
        seed_bucket_cats: dict[str, list[dict[str, int]]] = {b: [] for b in buckets}
        arm_cls_list: list[dict[str, dict[str, Any]]] = []
        arm_raw_list: list[dict[str, dict[str, Any]]] = []

        for p in paths:
            recs = _load_eval(p)
            rmap = {str(r["id"]): r for r in recs}
            arm_raw_list.append(rmap)
            cmap: dict[str, dict[str, Any]] = {}
            cat_c: Counter[str] = Counter()
            ord_c: Counter[str] = Counter()
            rel_c: Counter[str] = Counter()
            b_cats: dict[str, Counter[str]] = {b: Counter() for b in buckets}
            wrong_n = 0

            for pid, r in rmap.items():
                if r.get("correct"):
                    continue
                wrong_n += 1
                info = classify_wrong_response(r)
                cmap[pid] = info
                cat = info["category"]
                cat_c[cat] += 1
                b_cats[bucket_by_id[pid]][cat] += 1
                if cat == "arithmetic_equation_error":
                    ord_c[_ord_bin(int(info["first_wrong_eq_ordinal"]))] += 1
                    rel_c[_rel_bin(float(info["first_wrong_eq_rel_pos"]))] += 1

            arm_cls_list.append(cmap)
            seed_cat_counts.append(dict(cat_c))
            seed_wrong_totals.append(wrong_n)
            seed_ord_counts.append(dict(ord_c))
            seed_rel_counts.append(dict(rel_c))
            for b in buckets:
                seed_bucket_cats[b].append(dict(b_cats[b]))

        classified[arm] = arm_cls_list
        raw_by_arm[arm] = arm_raw_list
        arm_summaries[arm] = {
            "total_wrong": {
                "pooled_3seeds": int(sum(seed_wrong_totals)),
                "per_seed_mean": round(sum(seed_wrong_totals) / 3.0, 1),
                "per_seed_range": [min(seed_wrong_totals), max(seed_wrong_totals)],
                "per_seed": seed_wrong_totals,
            },
            "by_category": _pool_and_range(seed_cat_counts, CATEGORIES),
            "first_wrong_eq_ordinal": _pool_and_range(seed_ord_counts, ord_bins),
            "first_wrong_eq_rel_pos": _pool_and_range(seed_rel_counts, rel_bins),
            "by_gold_step_bucket": {
                b: _pool_and_range(seed_bucket_cats[b], CATEGORIES) for b in buckets
            },
        }

    # Discordant paired breakdown (off wrong -> on right vs off right -> on wrong) pooled across seeds 42, 43, 44
    discordant: dict[str, Any] = {}
    for loss_label, off_k, on_k in [("fkl", "fkl_off", "fkl_on"), ("rkl", "rkl_off", "rkl_on")]:
        win_cats_seeds: list[dict[str, int]] = []
        loss_cats_seeds: list[dict[str, int]] = []
        win_totals: list[int] = []
        loss_totals: list[int] = []
        for s_idx in range(3):
            wc: Counter[str] = Counter()
            lc: Counter[str] = Counter()
            for pid in sorted(gold_by_id.keys()):
                off_ok = bool(raw_by_arm[off_k][s_idx][pid].get("correct"))
                on_ok = bool(raw_by_arm[on_k][s_idx][pid].get("correct"))
                if (not off_ok) and on_ok:
                    wc[classified[off_k][s_idx][pid]["category"]] += 1
                elif off_ok and (not on_ok):
                    lc[classified[on_k][s_idx][pid]["category"]] += 1
            win_cats_seeds.append(dict(wc))
            loss_cats_seeds.append(dict(lc))
            win_totals.append(sum(wc.values()))
            loss_totals.append(sum(lc.values()))

        net_by_cat: dict[str, dict[str, Any]] = {}
        for cat in CATEGORIES:
            nets = [win_cats_seeds[s].get(cat, 0) - loss_cats_seeds[s].get(cat, 0) for s in range(3)]
            net_by_cat[cat] = {
                "pooled_net_on_wins": int(sum(nets)),
                "per_seed_range": [min(nets), max(nets)],
                "per_seed": nets,
            }
        discordant[loss_label] = {
            "on_wins_total": {"pooled_3seeds": sum(win_totals), "per_seed_range": [min(win_totals), max(win_totals)]},
            "on_losses_total": {"pooled_3seeds": sum(loss_totals), "per_seed_range": [min(loss_totals), max(loss_totals)]},
            "on_wins_by_off_error_cat": _pool_and_range(win_cats_seeds, CATEGORIES),
            "on_losses_by_on_error_cat": _pool_and_range(loss_cats_seeds, CATEGORIES),
            "net_on_minus_off_error_reduction_by_cat": net_by_cat,
        }

    # Export 30 sorted examples spanning all 5 categories from seed-42 fkl_off & fkl_on (6 per category if available, filled deterministically)
    pool_items: list[dict[str, Any]] = []
    for arm in ("fkl_off", "fkl_on"):
        for pid in sorted(classified[arm][0].keys()):
            info = classified[arm][0][pid]
            pool_items.append(
                {
                    "arm": arm,
                    "seed": 42,
                    "id": pid,
                    "gold_step_bucket": bucket_by_id[pid],
                    "auto_category": info["category"],
                    "auto_info": info,
                    "question": gold_by_id[pid]["question"],
                    "gold_solution": gold_by_id[pid]["gold_solution"],
                    "gold_answer": gold_by_id[pid]["gold_answer"],
                    "pred_answer": raw_by_arm[arm][0][pid].get("pred_answer"),
                    "truncated": raw_by_arm[arm][0][pid].get("truncated"),
                    "response": raw_by_arm[arm][0][pid].get("response"),
                }
            )

    by_cat_pool: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for it in pool_items:
        by_cat_pool[it["auto_category"]].append(it)
    for c in CATEGORIES:
        by_cat_pool[c].sort(key=lambda x: (x["id"], x["arm"]))

    # Stratified deterministic selection: target 6 per category (evenly spaced through sorted list), fill remainder from largest category
    selected_30: list[dict[str, Any]] = []
    used_keys: set[tuple[str, str]] = set()
    for c in CATEGORIES:
        lst = by_cat_pool[c]
        take = min(6, len(lst))
        if take > 0:
            step = max(1, len(lst) // take)
            for idx in range(0, len(lst), step):
                if len([x for x in selected_30 if x["auto_category"] == c]) >= take:
                    break
                it = lst[idx]
                key = (it["arm"], it["id"])
                if key not in used_keys:
                    used_keys.add(key)
                    selected_30.append(it)
    # Top up to exactly 30 from remaining sorted items (prioritizing arithmetic_equation_error & reasoning_or_setup_error)
    for c in ("reasoning_or_setup_error", "arithmetic_equation_error", "final_copy_or_extraction_slip", "truncation_or_loop", "format_unparseable"):
        for it in by_cat_pool[c]:
            if len(selected_30) >= 30:
                break
            key = (it["arm"], it["id"])
            if key not in used_keys:
                used_keys.add(key)
                selected_30.append(it)
    selected_30.sort(key=lambda x: (x["auto_category"], x["id"], x["arm"]))

    hc_path = Path(args.handcheck_out)
    hc_path.parent.mkdir(parents=True, exist_ok=True)
    hc_path.write_text(json.dumps(selected_30, indent=2) + "\n", encoding="utf-8")

    out = {
        "note": "Descriptive analysis only (not a statistical hypothesis test). Pooled across seeds 42, 43, 44 on eval_full (N=1,319 per seed; 3,957 total evaluations per arm).",
        "categories": list(CATEGORIES),
        "arms": arm_summaries,
        "discordant_paired_on_vs_off": discordant,
        "handcheck_30_file": str(hc_path),
    }
    out_p = resolve_path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
