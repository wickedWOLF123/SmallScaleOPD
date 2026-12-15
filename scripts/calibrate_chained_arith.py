#!/usr/bin/env python3
"""Step 5a Stage C1a (Evaluation Only): Calibrate Chained-Arithmetic Difficulty Presets.

Evaluates frozen teacher (Qwen2.5-3B-Instruct) and untrained student (Qwen2.5-0.5B-Instruct)
on the strictly disjoint `calib` split across candidate stationary presets and chain lengths
k in {4, 8, 12, 16}. Reports per-step conditional accuracy, end-to-end accuracy, error taxonomy,
step-line parse rate, 1-pass teacher-forced shift_gap(i), and positional stationarity checks.

Writes strictly under `outputs/<run_name>/`. No training is performed here.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.chained_arith import (
    CHAINED_PRESETS,
    compute_position_stationarity_stats,
    compute_split_fingerprint,
    default_split_specs,
    generate_chained_splits,
    score_chained_response,
    score_teacher_forced_steps_batch,
    summarize_chained_eval_records,
)
from distill.generation import generate_batched
from distill.models import load_model_for_eval
from distill.prompts import compute_prompt_hash, render_prompt
from distill.utils import (
    finalize_run_meta,
    format_run_name,
    load_config,
    prepare_run_dir,
    set_seed,
    start_run_meta,
    write_json,
    write_jsonl,
)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Step 5a Stage C1a: Eval-only chained-arithmetic calibration.")
    parser.add_argument("--config", type=str, default="configs/step5/chained_calib.yaml")
    parser.add_argument("--set", dest="set_overrides", action="append", default=[])
    parser.add_argument("--presets", type=str, default=None, help="Comma-separated preset subset override.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke run (4 problems per (preset, k)).")
    parser.add_argument("--skip-tf", action="store_true", help="Skip 1-pass teacher-forced scoring.")
    return parser.parse_known_args()


def _model_short_tag(model_name: str) -> str:
    low = model_name.lower()
    if "3b" in low:
        return "3b"
    if "1.5b" in low:
        return "1.5b"
    if "0.5b" in low:
        return "0.5b"
    return model_name.replace("/", "_")


def _check_preset_thresholds(
    teacher_sum: dict[str, Any],
    student_sum: dict[str, Any],
    thresholds: dict[str, Any],
    lengths: list[int],
) -> dict[str, Any]:
    """Check Stage C1a calibration thresholds aligned with Final Plan (Audit #7)."""
    t_min_step = float(thresholds.get("teacher_min_step_acc", 0.99))
    t_min_parse = float(thresholds.get("teacher_min_step_parse", 0.95))
    s_min_err = float(thresholds.get("student_min_step_err", 0.03))
    s_max_err = float(thresholds.get("student_max_step_err", 0.12))
    s_k4_min_e2e = float(thresholds.get("student_k4_min_e2e", 0.50))
    s_min_drop = float(thresholds.get("student_k4_minus_k16_min_drop", 0.15))
    s_min_parse = float(thresholds.get("student_min_parse", 0.95))

    k_min, k_max = min(lengths), max(lengths)
    t_min_k_step_acc = min(float(teacher_sum["by_k"][str(k)]["per_step_cond_acc"]) for k in lengths)
    t_e2e_by_k = {str(k): float(teacher_sum["by_k"][str(k)]["end_to_end_acc"]) for k in lengths}
    t_step_parse = min(float(teacher_sum["by_k"][str(k)]["step_line_parse_rate"]) for k in lengths)
    t_canon_fmt = float(teacher_sum.get("overall_canonical_line_format_rate", 0.0))

    s_step_err = float(student_sum["overall_per_step_error_rate"])
    s_kmin_e2e = float(student_sum["by_k"][str(k_min)]["end_to_end_acc"])
    s_kmax_e2e = float(student_sum["by_k"][str(k_max)]["end_to_end_acc"])
    s_drop = s_kmin_e2e - s_kmax_e2e
    s_parse = min(float(student_sum["by_k"][str(k)]["parse_rate"]) for k in lengths)
    s_step_parse = min(float(student_sum["by_k"][str(k)]["step_line_parse_rate"]) for k in lengths)
    s_canon_fmt = float(student_sum.get("overall_canonical_line_format_rate", 0.0))

    checks = {
        "teacher_min_k_step_acc_ok": t_min_k_step_acc >= t_min_step,
        "teacher_step_parse_ok": t_step_parse >= t_min_parse,
        "student_step_err_in_band": s_min_err <= s_step_err <= s_max_err,
        "student_k_min_e2e_ok": s_kmin_e2e >= s_k4_min_e2e,
        "student_length_drop_ok": s_drop >= s_min_drop,
        "student_parse_ok": s_parse >= s_min_parse,
        "student_step_parse_ok": s_step_parse >= s_min_parse,
    }
    checks["passes_stage_c1a"] = all(checks.values())
    return {
        "teacher_overall_step_acc": round(float(teacher_sum["overall_per_step_cond_acc"]), 6),
        "teacher_min_k_step_acc": round(t_min_k_step_acc, 6),
        "teacher_e2e_by_k": {k: round(v, 6) for k, v in t_e2e_by_k.items()},
        "teacher_min_k_step_parse": round(t_step_parse, 6),
        "teacher_canonical_line_format_rate": round(t_canon_fmt, 6),
        "student_overall_step_err": round(s_step_err, 6),
        "student_k_min_e2e": round(s_kmin_e2e, 6),
        "student_k_max_e2e": round(s_kmax_e2e, 6),
        "student_k_min_minus_k_max_drop": round(s_drop, 6),
        "student_min_k_parse": round(s_parse, 6),
        "student_min_k_step_parse": round(s_step_parse, 6),
        "student_canonical_line_format_rate": round(s_canon_fmt, 6),
        "checks": checks,
    }


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(args.config, set_overrides=args.set_overrides, unknown_cli_args=unknown)
    set_seed(int(cfg.get("seed", 42)))

    c_cfg = cfg["chained"]
    presets = (
        [p.strip() for p in args.presets.split(",") if p.strip()]
        if args.presets
        else list(c_cfg["presets"])
    )
    for p in presets:
        if p not in CHAINED_PRESETS:
            raise ValueError(f"Unknown preset {p!r}; available: {sorted(CHAINED_PRESETS)}")

    lengths = [int(k) for k in c_cfg.get("lengths", [4, 8, 12, 16])]
    base_seed = int(c_cfg.get("base_seed", 2026))
    calib_per_k = int(c_cfg.get("smoke_per_k", 4)) if args.smoke else int(c_cfg.get("calib_per_k", 100))
    model_names = list(c_cfg["models"])

    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=str(cfg.get("stage", "s5a_calib")),
        smoke=args.smoke,
    )
    t0 = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)

    # Build deterministic calib splits for each preset (canonical order keeps eval/dev untouched!)
    calib_by_preset: dict[str, list[dict[str, Any]]] = {}
    stationarity_by_preset: dict[str, Any] = {}
    fingerprints: dict[str, str] = {}
    max_k = max(lengths)
    for preset in presets:
        specs = default_split_specs(
            calib_per_k=calib_per_k,
            dev_per_k=int(c_cfg.get("dev_per_k", 200)),
            train_per_k=int(c_cfg.get("train_per_k", 500)),
            eval_per_k=int(c_cfg.get("eval_per_k", 500)),
            sft_teacher_per_k=int(c_cfg.get("sft_teacher_per_k", 1000)),
            eval_extrap_n=int(c_cfg.get("eval_extrap_n", 500)),
            lengths=lengths,
        )
        splits = generate_chained_splits(preset=preset, split_specs=specs, base_seed=base_seed)
        calib_rows = splits["calib"]
        calib_by_preset[preset] = calib_rows
        fingerprints[preset] = compute_split_fingerprint(calib_rows)
        stationarity_by_preset[preset] = compute_position_stationarity_stats(calib_rows, k=max_k)

    gen_cfg = dict(cfg["generation"]["eval"])
    batch_size = int(cfg["smoke"]["batch_size"]) if args.smoke else int(gen_cfg.get("batch_size", 16))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 768))
    prompt_hash = compute_prompt_hash(cfg)

    all_records: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {p: {} for p in presets}

    for model_name in model_names:
        mtag = _model_short_tag(model_name)
        print(f"[calibrate] Loading model: {model_name} (tag={mtag})")
        model, tokenizer, device = load_model_for_eval(
            model_name=model_name,
            adapter_path=None,
            dtype_name=cfg["models"].get("dtype", "bf16"),
            quantization="none",
            attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
            trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
        )

        for preset in presets:
            problems = calib_by_preset[preset]
            prompts = [render_prompt(tokenizer, r["question"], cfg) for r in problems]
            samples = generate_batched(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                gen_cfg=gen_cfg,
                batch_size=batch_size,
                max_new_tokens_override=max_new_tokens,
                show_progress=True,
            )

            tf_scores = None
            if not args.skip_tf:
                tf_scores = score_teacher_forced_steps_batch(
                    model=model,
                    tokenizer=tokenizer,
                    problems=problems,
                    cfg=cfg,
                    device=device,
                    batch_size=min(batch_size, 8),
                )

            preset_records: list[dict[str, Any]] = []
            for idx, (prob, samp) in enumerate(zip(problems, samples, strict=True)):
                sc = score_chained_response(prob, samp.text)
                rec: dict[str, Any] = {
                    "id": prob["id"],
                    "model_name": model_name,
                    "model_tag": mtag,
                    "preset": preset,
                    "task": prob["task"],
                    "k": prob["k"],
                    "gold_answer": prob["gold_answer"],
                    "response": samp.text,
                    "response_token_len": len(samp.token_ids),
                    "truncated": bool(samp.truncated),
                    **sc,
                }
                if tf_scores is not None:
                    rec.update(tf_scores[idx])
                preset_records.append(rec)
                all_records.append(rec)

            summaries[preset][mtag] = summarize_chained_eval_records(preset_records)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Evaluate preset pass/fail against consistent calibration criteria
    thresholds = dict(c_cfg.get("thresholds", {}))
    verdicts: dict[str, Any] = {}
    recommended: list[str] = []
    for preset in presets:
        if "3b" in summaries[preset] and "0.5b" in summaries[preset]:
            v = _check_preset_thresholds(
                summaries[preset]["3b"],
                summaries[preset]["0.5b"],
                thresholds=thresholds,
                lengths=lengths,
            )
            verdicts[preset] = v
            if v["checks"]["passes_stage_c1a"]:
                recommended.append(preset)

    write_jsonl(run_dir / "records.jsonl", all_records)
    metrics = {
        "run_name": run_name,
        "stage": cfg.get("stage", "s5a_calib"),
        "smoke": bool(args.smoke),
        "prompt_hash": prompt_hash,
        "presets": presets,
        "lengths": lengths,
        "calib_per_k": calib_per_k,
        "models": model_names,
        "calib_fingerprints": fingerprints,
        "thresholds": thresholds,
        "summaries": summaries,
        "verdicts": verdicts,
        "recommended_for_stage_c1b": recommended,
        "stationarity_k_max": stationarity_by_preset,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir, meta, start_epoch_sec=t0)

    # Compact calibration matrix printout
    print("\n=== Step 5a Stage C1a Calibration Matrix ===")
    for preset in presets:
        print(f"\nPreset: {preset} — {CHAINED_PRESETS[preset]['description']}")
        for mtag in [_model_short_tag(m) for m in model_names]:
            s = summaries[preset][mtag]
            parts = [
                f"k={k}: e2e={s['by_k'][str(k)]['end_to_end_acc']*100:.1f}% "
                f"step={s['by_k'][str(k)]['per_step_cond_acc']*100:.1f}% "
                f"sp={s['by_k'][str(k)]['step_line_parse_rate']*100:.1f}%"
                for k in lengths
            ]
            print(f"  {mtag:>4s} | overall step={s['overall_per_step_cond_acc']*100:.2f}% | " + " | ".join(parts))
        if preset in verdicts:
            print(f"  Verdict: passes_stage_c1a={verdicts[preset]['checks']['passes_stage_c1a']} -> {verdicts[preset]['checks']}")
    print(f"\nRecommended for Stage C1b (r=4 vs r=64 ceiling gate): {recommended}")


if __name__ == "__main__":
    main()
