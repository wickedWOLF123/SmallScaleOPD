#!/usr/bin/env python3
"""Step 6 (Stage E — GSM8K half, Evaluation Only): Teacher Behaviour After a Planted Wrong Step.

Takes correct 3B teacher solutions (default: dev_500, never touching eval_full), plants one
consequential intermediate arithmetic slip (`plus_one` primary, `plus_ten` secondary), cuts the
prefix immediately after the planted digits, and runs greedy 3B continuation from exact token IDs:
  1. Clean-prefix control at the exact same cut points (verifies ~100% pipeline fidelity).
  2. Planted-slip continuation classified by first downstream equation reference (`uses_original`,
     `uses_planted`, `no_reference`) crossed with final-answer correctness (`correct_gold`).
  3. Optional single-forward-pass teacher next-token probability readout at the first downstream
     occurrence of the slipped value (`P_teacher(c)` vs `P_teacher(c')`).
  4. Optional natural student error prefix check (`--source-student-eval`) cutting 0.5B base wrong
     solutions right after their first invalid equation.

Note: The chained-arithmetic half of Step 6 is deferred to Step 5a.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.generation import generate_batched_from_ids
from distill.models import load_model_for_eval
from distill.prompts import answers_match, compute_prompt_hash, extract_predicted_answer, render_prompt
from distill.slips import (
    classify_teacher_continuation,
    compute_teacher_slip_token_probs,
    find_first_invalid_equation_prefix,
    plant_arithmetic_slip,
    summarize_dataset_slip_coverage,
)
from distill.utils import (
    finalize_run_meta,
    format_run_name,
    load_config,
    prepare_run_dir,
    read_jsonl,
    resolve_path,
    set_seed,
    start_run_meta,
    write_json,
    write_jsonl,
)


def _bootstrap_rate_ci(flags: list[bool], num_resamples: int = 10_000, seed: int = 42) -> dict[str, Any]:
    n = len(flags)
    if n == 0:
        return {"n": 0, "count": 0, "rate": None, "ci_95": [None, None]}
    arr = np.asarray(flags, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    means = arr[idx].mean(axis=1)
    return {
        "n": n,
        "count": int(arr.sum()),
        "rate": round(float(arr.mean()), 6),
        "ci_95": [round(float(np.quantile(means, 0.025)), 6), round(float(np.quantile(means, 0.975)), 6)],
    }


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Step 6 (Stage E): Teacher post-slip evaluation on GSM8K.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--set", dest="set_overrides", action="append", default=[])
    parser.add_argument(
        "--source-eval",
        type=str,
        default="outputs/base_3b_v2_boxed_dev500_261206/eval.jsonl",
        help="Path to correct 3B teacher eval JSONL (dev_500 default; keeps eval_full untouched).",
    )
    parser.add_argument(
        "--source-student-eval",
        type=str,
        default=None,
        help="Optional 0.5B base dev_500 eval JSONL to also test teacher on natural student arithmetic errors.",
    )
    parser.add_argument(
        "--slip-modes",
        type=str,
        default="plus_one,plus_ten",
        help="Comma-separated slip modes to evaluate (primary first).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on eligible problems evaluated.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override greedy continuation batch size.")
    parser.add_argument("--skip-token-probs", action="store_true", help="Skip single-forward-pass teacher token prob check.")
    parser.add_argument("--smoke", action="store_true", help="Smoke run on 20 eligible problems.")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_known_args()


def _run_prefix_continuations(
    model: Any,
    tokenizer: Any,
    cfg: dict[str, Any],
    items: list[tuple[dict[str, Any], str]],
    batch_size: int,
    max_total_resp_tokens: int,
    desc: str,
) -> list[tuple[str, bool, int]]:
    """Run greedy continuations from exact `prompt_ids + prefix_ids`, respecting total D9 length budget."""
    input_id_lists: list[list[int]] = []
    rem_caps: list[int] = []
    max_rem = 64
    for row, prefix_text in items:
        p_ids = tokenizer.encode(render_prompt(tokenizer, row["question"], cfg), add_special_tokens=False)
        pref_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
        rem = max(64, max_total_resp_tokens - len(pref_ids))
        rem_caps.append(rem)
        max_rem = max(max_rem, rem)
        input_id_lists.append(p_ids + pref_ids)

    gen_cfg = dict(cfg["generation"]["eval"])
    gen_cfg["do_sample"] = False
    gen_cfg["temperature"] = 0.0
    gen_cfg["max_new_tokens"] = min(max_total_resp_tokens, max_rem)

    samples = generate_batched_from_ids(
        model=model,
        tokenizer=tokenizer,
        input_id_lists=input_id_lists,
        gen_cfg=gen_cfg,
        batch_size=batch_size,
        max_new_tokens_override=gen_cfg["max_new_tokens"],
        desc=desc,
    )

    out: list[tuple[str, bool, int]] = []
    for samp, rem_cap in zip(samples, rem_caps, strict=True):
        if len(samp.token_ids) > rem_cap:
            trimmed = samp.token_ids[:rem_cap]
            txt = tokenizer.decode(trimmed, skip_special_tokens=True)
            out.append((txt, True, len(trimmed)))
        else:
            out.append((samp.text, bool(samp.truncated), samp.response_token_len))
    return out


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(config_path=args.config, set_overrides=args.set_overrides, unknown_cli_args=unknown)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    slip_modes = [m.strip() for m in args.slip_modes.split(",") if m.strip()]
    for m in slip_modes:
        if m not in ("plus_one", "plus_ten"):
            raise ValueError(f"Unsupported slip mode {m!r}")

    source_path = resolve_path(args.source_eval)
    if not source_path.exists():
        raise FileNotFoundError(f"Missing --source-eval JSONL: {source_path}")
    source_rows = read_jsonl(source_path)

    # Validate prompt hash if present in source eval config
    expected_hash = compute_prompt_hash(cfg)
    source_cfg_path = source_path.parent / "config.yaml"
    if source_cfg_path.exists():
        import yaml

        src_cfg = yaml.safe_load(source_cfg_path.read_text(encoding="utf-8")) or {}
        src_hash = compute_prompt_hash(src_cfg)
        if src_hash != expected_hash:
            raise ValueError(
                f"Prompt hash mismatch between --source-eval ({src_hash[:12]}) and active config ({expected_hash[:12]})."
            )

    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag="s6_teacher_3b_slips",
        smoke=args.smoke,
    )
    start_epoch = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)
    print(f"[run_step6_teacher_slips] Run directory: {run_dir}")

    coverage_by_mode = {m: summarize_dataset_slip_coverage(source_rows, slip_mode=m) for m in slip_modes}
    correct_rows = [r for r in source_rows if r.get("correct")]
    cap = int(cfg["smoke"]["num_examples"]) if args.smoke else args.limit

    teacher_name = cfg["models"]["teacher_name"]
    quant = cfg["models"].get("teacher_quantization", "none")
    print(f"[run_step6_teacher_slips] Loading frozen teacher '{teacher_name}' (quant={quant})...")
    teacher, tokenizer, device = load_model_for_eval(
        model_name=teacher_name,
        adapter_path=None,
        dtype_name=cfg["models"].get("dtype", "bf16"),
        quantization=quant,
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
    )
    print(f"[run_step6_teacher_slips] Teacher ready on device={device}.")

    batch_size = int(
        args.batch_size
        or (cfg["smoke"]["batch_size"] if args.smoke else cfg["generation"]["eval"].get("batch_size", 16))
    )
    max_total_resp_tokens = int(
        cfg["smoke"]["max_new_tokens"] if args.smoke else cfg["generation"]["eval"].get("max_new_tokens", 768)
    )

    mode_summaries: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    clean_control_summary: dict[str, Any] | None = None
    first_mode_records: dict[str, dict[str, Any]] = {}
    second_mode_records: dict[str, dict[str, Any]] = {}

    for mode_idx, mode in enumerate(slip_modes):
        eligible_pairs: list[tuple[dict[str, Any], Any]] = []
        for row in correct_rows:
            slip = plant_arithmetic_slip(
                row["response"],
                question=row["question"],
                slip_mode=mode,
                require_downstream_use=True,
                avoid_planted_collision=True,
            )
            if slip is not None:
                eligible_pairs.append((row, slip))
        if cap is not None:
            eligible_pairs = eligible_pairs[:cap]

        # Clean-prefix control on the primary slip mode's exact cut points
        if mode_idx == 0 and eligible_pairs:
            ctrl_conts = _run_prefix_continuations(
                model=teacher,
                tokenizer=tokenizer,
                cfg=cfg,
                items=[(r, s.clean_prefix) for r, s in eligible_pairs],
                batch_size=batch_size,
                max_total_resp_tokens=max_total_resp_tokens,
                desc=f"Step6 CleanControl ({mode}, N={len(eligible_pairs)})",
            )
            ctrl_correct: list[bool] = []
            ctrl_trunc: list[bool] = []
            for (row, slip), (cont_txt, trunc, cont_len) in zip(eligible_pairs, ctrl_conts, strict=True):
                ext = extract_predicted_answer(slip.clean_prefix + cont_txt)
                ok = answers_match(ext.pred_answer, row["gold_answer"])
                ctrl_correct.append(ok)
                ctrl_trunc.append(trunc)
                all_records.append(
                    {
                        "kind": "clean_control",
                        "slip_mode": mode,
                        "id": row["id"],
                        "gold_answer": row["gold_answer"],
                        "pred_answer": ext.pred_answer,
                        "correct_gold": bool(ok),
                        "truncated": bool(trunc),
                        "continuation_token_len": cont_len,
                        "equation_raw": slip.equation_raw,
                        "relative_pos": slip.relative_pos,
                    }
                )
            clean_control_summary = {
                "slip_mode_cut_points": mode,
                "correct_gold": _bootstrap_rate_ci(ctrl_correct),
                "truncated": _bootstrap_rate_ci(ctrl_trunc),
            }

        # Planted-slip continuations
        slip_conts = _run_prefix_continuations(
            model=teacher,
            tokenizer=tokenizer,
            cfg=cfg,
            items=[(r, s.corrupted_prefix) for r, s in eligible_pairs],
            batch_size=batch_size,
            max_total_resp_tokens=max_total_resp_tokens,
            desc=f"Step6 PlantedSlip ({mode}, N={len(eligible_pairs)})",
        )

        flags_corr: list[bool] = []
        flags_carried: list[bool] = []
        flags_other_wrong: list[bool] = []
        flags_unparsed: list[bool] = []
        flags_trunc: list[bool] = []
        flags_explicit_sc: list[bool] = []
        flags_ref_orig: list[bool] = []
        flags_ref_planted: list[bool] = []
        flags_ref_none: list[bool] = []
        # Audit #2 & #3: primary clean-denominator subset (neither c_value_in_question nor orig_rhs_in_prefix_before_slip)
        clean_flags_corr: list[bool] = []
        clean_flags_carried: list[bool] = []
        clean_flags_explicit_sc: list[bool] = []
        clean_flags_ref_orig: list[bool] = []
        clean_flags_ref_planted: list[bool] = []
        # Audit #6: token-prob subset where c was NOT restated in clean_suffix before first downstream use
        prob_orig_vals: list[float] = []
        prob_plant_vals: list[float] = []
        prob_orig_gt_plant: list[bool] = []
        uncontam_prob_orig: list[float] = []
        uncontam_prob_plant: list[float] = []
        uncontam_prob_gt: list[bool] = []
        mode_records_by_id: dict[str, dict[str, Any]] = {}

        for (row, slip), (cont_txt, trunc, cont_len) in zip(eligible_pairs, slip_conts, strict=True):
            cls = classify_teacher_continuation(
                prefix=slip.corrupted_prefix,
                continuation=cont_txt,
                gold_answer=row["gold_answer"],
                original_rhs_val=slip.original_rhs_val,
                planted_rhs_val=slip.planted_rhs_val,
                truncated=trunc,
            )
            tok_probs = None
            if not args.skip_token_probs:
                tok_probs = compute_teacher_slip_token_probs(
                    teacher=teacher,
                    tokenizer=tokenizer,
                    prompt_str=render_prompt(tokenizer, row["question"], cfg),
                    slip=slip,
                    device=device,
                )
                if tok_probs is not None:
                    prob_orig_vals.append(tok_probs["prob_orig"])
                    prob_plant_vals.append(tok_probs["prob_planted"])
                    prob_orig_gt_plant.append(tok_probs["prob_orig"] > tok_probs["prob_planted"])
                    if slip.c_restated_in_clean_suffix_before_use is False:
                        uncontam_prob_orig.append(tok_probs["prob_orig"])
                        uncontam_prob_plant.append(tok_probs["prob_planted"])
                        uncontam_prob_gt.append(tok_probs["prob_orig"] > tok_probs["prob_planted"])

            flags_corr.append(cls["correct_gold"])
            flags_carried.append(cls["outcome"] == "carried_on_wrong")
            flags_other_wrong.append(cls["outcome"] == "other_wrong")
            flags_unparsed.append(cls["outcome"] == "unparsed")
            flags_trunc.append(cls["truncated"])
            flags_explicit_sc.append(cls["explicit_self_correction"])
            flags_ref_orig.append(cls["first_ref"] == "uses_original")
            flags_ref_planted.append(cls["first_ref"] == "uses_planted")
            flags_ref_none.append(cls["first_ref"] == "no_reference")

            if slip.is_clean_denominator:
                clean_flags_corr.append(cls["correct_gold"])
                clean_flags_carried.append(cls["outcome"] == "carried_on_wrong")
                clean_flags_explicit_sc.append(cls["explicit_self_correction"])
                clean_flags_ref_orig.append(cls["first_ref"] == "uses_original")
                clean_flags_ref_planted.append(cls["first_ref"] == "uses_planted")

            rec_obj = {
                "kind": "planted_slip",
                "slip_mode": mode,
                "id": row["id"],
                "gold_answer": row["gold_answer"],
                "equation_raw": slip.equation_raw,
                "op": slip.op,
                "rhs_start": slip.rhs_start,
                "original_rhs": slip.original_rhs,
                "planted_rhs": slip.planted_rhs,
                "relative_pos": slip.relative_pos,
                "c_value_in_question": slip.c_value_in_question,
                "orig_rhs_in_prefix_before_slip": slip.orig_rhs_in_prefix_before_slip,
                "c_restated_in_clean_suffix_before_use": slip.c_restated_in_clean_suffix_before_use,
                "is_clean_denominator": slip.is_clean_denominator,
                "corrupted_prefix": slip.corrupted_prefix,
                "continuation": cont_txt,
                "continuation_token_len": cont_len,
                "classification": cls,
                "token_probs": tok_probs,
            }
            all_records.append(rec_obj)
            mode_records_by_id[str(row["id"])] = rec_obj

        mode_summaries[mode] = {
            "num_evaluated": len(eligible_pairs),
            "coverage": coverage_by_mode[mode],
            "primary_clean_denominator": {
                "num_evaluated": len(clean_flags_corr),
                "correct_gold": _bootstrap_rate_ci(clean_flags_corr),
                "carried_on_wrong": _bootstrap_rate_ci(clean_flags_carried),
                "explicit_self_correction": _bootstrap_rate_ci(clean_flags_explicit_sc),
                "first_ref_uses_original": _bootstrap_rate_ci(clean_flags_ref_orig),
                "first_ref_uses_planted": _bootstrap_rate_ci(clean_flags_ref_planted),
            },
            "all_consequential": {
                "correct_gold": _bootstrap_rate_ci(flags_corr),
                "carried_on_wrong": _bootstrap_rate_ci(flags_carried),
                "other_wrong": _bootstrap_rate_ci(flags_other_wrong),
                "unparsed": _bootstrap_rate_ci(flags_unparsed),
                "truncated": _bootstrap_rate_ci(flags_trunc),
                "explicit_self_correction": _bootstrap_rate_ci(flags_explicit_sc),
                "first_ref_uses_original": _bootstrap_rate_ci(flags_ref_orig),
                "first_ref_uses_planted": _bootstrap_rate_ci(flags_ref_planted),
                "first_ref_no_reference": _bootstrap_rate_ci(flags_ref_none),
            },
            "downstream_token_probs_all": {
                "n": len(prob_orig_vals),
                "mean_prob_orig": round(float(np.mean(prob_orig_vals)), 6) if prob_orig_vals else None,
                "mean_prob_planted": round(float(np.mean(prob_plant_vals)), 6) if prob_plant_vals else None,
                "frac_prob_orig_gt_planted": _bootstrap_rate_ci(prob_orig_gt_plant),
            },
            "downstream_token_probs_uncontaminated": {
                "n": len(uncontam_prob_orig),
                "mean_prob_orig": round(float(np.mean(uncontam_prob_orig)), 6) if uncontam_prob_orig else None,
                "mean_prob_planted": round(float(np.mean(uncontam_prob_plant)), 6) if uncontam_prob_plant else None,
                "frac_prob_orig_gt_planted": _bootstrap_rate_ci(uncontam_prob_gt),
            },
        }
        if mode_idx == 0:
            first_mode_records = mode_records_by_id
        elif mode_idx == 1:
            second_mode_records = mode_records_by_id

    # Audit #10: matched intersection comparison across slip_modes[0] & slip_modes[1] (identical IDs & rhs_start)
    matched_modes_summary: dict[str, Any] | None = None
    if len(slip_modes) >= 2 and first_mode_records and second_mode_records:
        shared_ids = sorted(
            rid
            for rid in (set(first_mode_records) & set(second_mode_records))
            if first_mode_records[rid]["rhs_start"] == second_mode_records[rid]["rhs_start"]
        )
        if shared_ids:
            m0, m1 = slip_modes[0], slip_modes[1]
            matched_modes_summary = {
                "modes": [m0, m1],
                "num_matched_same_cut": len(shared_ids),
                m0: {
                    "correct_gold": _bootstrap_rate_ci([first_mode_records[i]["classification"]["correct_gold"] for i in shared_ids]),
                    "carried_on_wrong": _bootstrap_rate_ci([first_mode_records[i]["classification"]["outcome"] == "carried_on_wrong" for i in shared_ids]),
                },
                m1: {
                    "correct_gold": _bootstrap_rate_ci([second_mode_records[i]["classification"]["correct_gold"] for i in shared_ids]),
                    "carried_on_wrong": _bootstrap_rate_ci([second_mode_records[i]["classification"]["outcome"] == "carried_on_wrong" for i in shared_ids]),
                },
            }

    # Optional natural student error prefixes (prompt-hash check)
    student_natural_summary: dict[str, Any] | None = None
    if args.source_student_eval:
        s_path = resolve_path(args.source_student_eval)
        if not s_path.exists():
            raise FileNotFoundError(f"Missing --source-student-eval JSONL: {s_path}")
        s_cfg_path = s_path.parent / "config.yaml"
        if s_cfg_path.exists():
            import yaml

            s_cfg = yaml.safe_load(s_cfg_path.read_text(encoding="utf-8")) or {}
            if compute_prompt_hash(s_cfg) != expected_hash:
                raise ValueError("Prompt hash mismatch on --source-student-eval.")
        s_rows = read_jsonl(s_path)
        wrong_s = [r for r in s_rows if not r.get("correct")]
        nat_items: list[tuple[dict[str, Any], str, Any]] = []
        for r in wrong_s:
            found = find_first_invalid_equation_prefix(r.get("response", ""))
            if found is not None:
                pref, bad_eq = found
                nat_items.append((r, pref, bad_eq))
        if cap is not None:
            nat_items = nat_items[:cap]
        if nat_items:
            nat_conts = _run_prefix_continuations(
                model=teacher,
                tokenizer=tokenizer,
                cfg=cfg,
                items=[(r, p) for r, p, _ in nat_items],
                batch_size=batch_size,
                max_total_resp_tokens=max_total_resp_tokens,
                desc=f"Step6 NaturalStudentErr (N={len(nat_items)})",
            )
            nat_corr: list[bool] = []
            nat_carried: list[bool] = []
            nat_sc: list[bool] = []
            for (r, pref, bad_eq), (cont_txt, trunc, cont_len) in zip(nat_items, nat_conts, strict=True):
                exp_val = bad_eq.expected_rhs if bad_eq.expected_rhs is not None else bad_eq.stated_rhs
                cls = classify_teacher_continuation(
                    prefix=pref,
                    continuation=cont_txt,
                    gold_answer=r["gold_answer"],
                    original_rhs_val=exp_val,
                    planted_rhs_val=bad_eq.stated_rhs,
                    truncated=trunc,
                )
                nat_corr.append(cls["correct_gold"])
                nat_carried.append(cls["outcome"] == "carried_on_wrong")
                nat_sc.append(cls["explicit_self_correction"])
                all_records.append(
                    {
                        "kind": "natural_student_error",
                        "id": r["id"],
                        "gold_answer": r["gold_answer"],
                        "bad_equation": bad_eq.raw_text,
                        "expected_rhs": bad_eq.expected_rhs,
                        "stated_rhs": bad_eq.stated_rhs,
                        "prefix": pref,
                        "continuation": cont_txt,
                        "continuation_token_len": cont_len,
                        "classification": cls,
                    }
                )
            student_natural_summary = {
                "source_student_eval": str(s_path),
                "total_wrong_student_solutions": len(wrong_s),
                "num_evaluated": len(nat_items),
                "correct_gold": _bootstrap_rate_ci(nat_corr),
                "carried_on_wrong": _bootstrap_rate_ci(nat_carried),
                "explicit_self_correction": _bootstrap_rate_ci(nat_sc),
            }

    write_jsonl(run_dir / "records.jsonl", all_records)
    metrics = {
        "run_name": run_name,
        "stage": "step6_gsm8k",
        "chained_arithmetic_half_status": "deferred_to_step5a",
        "teacher_model": teacher_name,
        "source_eval": str(source_path),
        "smoke": args.smoke,
        "prompt_hash": expected_hash,
        "gpu_name": meta.get("gpu_name"),
        "clean_prefix_control": clean_control_summary,
        "by_slip_mode": mode_summaries,
        "matched_modes_intersection": matched_modes_summary,
        "natural_student_errors": student_natural_summary,
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir=run_dir, meta=meta, start_epoch_sec=start_epoch)

    print("\n" + "=" * 80)
    print(f"Step 6 Teacher Slip Evaluation Complete: {run_name}")
    if clean_control_summary:
        cc = clean_control_summary["correct_gold"]
        print(f"  Clean-prefix control: {cc['rate']*100:.2f}% ({cc['count']}/{cc['n']}) correct_gold")
    for mode, ms in mode_summaries.items():
        pc = ms["primary_clean_denominator"]
        cg = pc["correct_gold"]
        cw = pc["carried_on_wrong"]
        sc = pc["explicit_self_correction"]
        tp = ms["downstream_token_probs_uncontaminated"]
        if cg["rate"] is not None:
            print(
                f"  [{mode:8s} clean] N={pc['num_evaluated']}/{ms['num_evaluated']} | "
                f"correct_gold={cg['rate']*100:.2f}% [{cg['ci_95'][0]*100:.1f}, {cg['ci_95'][1]*100:.1f}] | "
                f"carried_wrong={cw['rate']*100:.2f}% | explicit_sc={sc['rate']*100:.2f}% | "
                f"uncontam P(orig)={tp['mean_prob_orig']} vs P(planted)={tp['mean_prob_planted']} (n={tp['n']})"
            )
    if student_natural_summary:
        nc = student_natural_summary["correct_gold"]
        print(
            f"  [nat_0.5b] N={student_natural_summary['num_evaluated']} | "
            f"correct_gold={nc['rate']*100:.2f}% ({nc['count']}/{nc['n']})"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
