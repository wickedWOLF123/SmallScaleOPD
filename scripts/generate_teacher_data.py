#!/usr/bin/env python3
"""Generate 3B teacher solutions on the 2,000-problem pilot train split.

Saves all teacher generations to `data/teacher_train_2k.jsonl` with a `correct`
boolean flag and logs exact retention rate in `outputs/<run_name>/metrics.json`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.data import load_gsm8k_split
from distill.generation import generate_batched
from distill.models import load_model_for_eval
from distill.prompts import (
    V1_PROMPT_HASH,
    answers_match,
    compute_prompt_hash,
    extract_predicted_answer,
    render_prompt,
)
from distill.utils import (
    finalize_run_meta,
    format_run_name,
    load_config,
    prepare_run_dir,
    resolve_path,
    set_seed,
    start_run_meta,
    write_json,
    write_jsonl,
)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-3B-Instruct on train_2k and cache rollouts with correctness flags."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML config file (merged over configs/base.yaml).",
    )
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        help="Dotted config override key=value (repeatable).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke run on 20 train problems; writes ONLY to outputs/smoke_* (leaves data/ untouched).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Explicit run folder name under outputs/.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default="step0_teacher_cache",
        help="Run tag prefix before _<YYMMDD-HHMM>.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Step 3 scaling: cache all 7,473 GSM8K train problems to data/teacher_train_full.jsonl.",
    )
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help="Allow overwriting an existing teacher cache JSONL file.",
    )
    return parser.parse_known_args()


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(
        config_path=args.config,
        set_overrides=args.set_overrides,
        unknown_cli_args=unknown,
    )
    set_seed(int(cfg.get("seed", 42)))

    if args.full:
        cur_cache = str(cfg["paths"]["teacher_cache_file"])
        if "train_2k" in cur_cache:
            cfg["paths"]["teacher_cache_file"] = cur_cache.replace("train_2k", "train_full")
        elif "train_full" not in cur_cache:
            raise ValueError(
                f"Cannot safely derive --full teacher cache path from {cur_cache!r}; "
                "pass an explicit --set paths.teacher_cache_file=data/teacher_train_full_v2.jsonl."
            )

    prompt_hash = compute_prompt_hash(cfg)
    raw_ver = str(cfg.get("prompt", {}).get("version", "v1"))
    if prompt_hash == V1_PROMPT_HASH:
        prompt_version = "v1"
    else:
        if raw_ver == "v1":
            raise ValueError(
                "Config sets prompt.version='v1' but rendered prompt hash differs from V1_PROMPT_HASH."
            )
        prompt_version = raw_ver

    cache_path = resolve_path(cfg["paths"]["teacher_cache_file"])
    if not args.smoke and cache_path.exists() and not args.overwrite_cache:
        raise FileExistsError(
            f"Refusing to overwrite existing teacher cache: {cache_path}. "
            "Pass --overwrite-cache if regeneration is intended."
        )

    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=f"{args.run_tag}_full" if args.full else args.run_tag,
        smoke=args.smoke,
    )
    start_epoch = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)
    print(f"[generate_teacher_data] Run directory: {run_dir}")

    split_name = "train_full" if args.full else "train_2k"
    limit = int(cfg["smoke"]["num_examples"]) if args.smoke else None
    problems = load_gsm8k_split(cfg, split=split_name, limit=limit)
    teacher_name = cfg["models"]["teacher_name"]
    quantization = cfg["models"].get("teacher_quantization", "none")

    print(
        f"[generate_teacher_data] Loaded {len(problems)} train problems. "
        f"Loading teacher '{teacher_name}' (quantization={quantization})..."
    )
    model, tokenizer, device = load_model_for_eval(
        model_name=teacher_name,
        adapter_path=None,
        dtype_name=cfg["models"].get("dtype", "bf16"),
        quantization=quantization,
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
    )
    print(f"[generate_teacher_data] Teacher ready on device={device}.")

    prompts = [render_prompt(tokenizer, p["question"], cfg) for p in problems]
    gen_cfg = dict(cfg["generation"]["teacher_cache"])
    batch_size = int(cfg["smoke"]["batch_size"]) if args.smoke else int(gen_cfg.get("batch_size", 16))
    max_new_tokens = (
        int(cfg["smoke"]["max_new_tokens"])
        if args.smoke
        else int(gen_cfg.get("max_new_tokens", 512))
    )

    samples = generate_batched(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        gen_cfg=gen_cfg,
        batch_size=batch_size,
        max_new_tokens_override=max_new_tokens,
        desc=f"TeacherGen ({run_name})",
    )

    records: list[dict] = []
    for prob, sample in zip(problems, samples, strict=True):
        ext = extract_predicted_answer(sample.text)
        is_correct = answers_match(ext.pred_answer, prob["gold_answer"])
        records.append(
            {
                "id": prob["id"],
                "index": prob["index"],
                "question": prob["question"],
                "gold_answer": prob["gold_answer"],
                "response": sample.text,
                "token_ids": sample.token_ids,
                "pred_answer": ext.pred_answer,
                "correct": is_correct,
                "strict_format_ok": ext.strict_format_ok,
                "extraction_source": ext.source,
                "response_token_len": sample.response_token_len,
                "truncated": sample.truncated,
                "prompt_version": prompt_version,
                "prompt_hash": prompt_hash,
            }
        )

    # Always write copy inside immutable run folder; write canonical cache file on full run
    run_jsonl = run_dir / (
        "teacher_train_smoke.jsonl" if args.smoke else f"teacher_{split_name}.jsonl"
    )
    write_jsonl(run_jsonl, records)
    if not args.smoke:
        write_jsonl(cache_path, records)

    total = len(records)
    correct_recs = [r for r in records if r["correct"]]
    correct_count = len(correct_recs)
    strict_fmt_count = sum(1 for r in records if r["strict_format_ok"])
    truncated_count = sum(1 for r in records if r["truncated"])
    correct_and_truncated_count = sum(1 for r in correct_recs if r["truncated"])
    all_lens = [r["response_token_len"] for r in records]
    corr_lens = [r["response_token_len"] for r in correct_recs]

    retention_rate = (correct_count / total) if total > 0 else 0.0
    metrics = {
        "split": f"{split_name}_smoke" if args.smoke else split_name,
        "teacher_model": teacher_name,
        "total_examples": total,
        "correct_examples": correct_count,
        "retention_rate": round(retention_rate, 6),
        "strict_format_rate": round(strict_fmt_count / total, 6) if total else 0.0,
        "truncation_rate": round(truncated_count / total, 6) if total else 0.0,
        "correct_and_truncated_count": correct_and_truncated_count,
        "mean_response_token_len_all": round(float(np.mean(all_lens)), 2) if all_lens else 0.0,
        "mean_response_token_len_correct": round(float(np.mean(corr_lens)), 2) if corr_lens else 0.0,
        "batch_size": batch_size,
        "gpu_name": meta.get("gpu_name"),
        "prompt_version": prompt_version,
        "prompt_hash": prompt_hash,
        "canonical_cache_path": None if args.smoke else str(cache_path),
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir=run_dir, meta=meta, start_epoch_sec=start_epoch)

    print("\n" + "=" * 80)
    print(f"Teacher generation complete: {run_name}")
    print(
        f"  Retention rate (correct == True): {retention_rate * 100:.2f}% "
        f"({correct_count}/{total})"
    )
    print(f"  Strict '####' format rate:        {metrics['strict_format_rate'] * 100:.1f}%")
    print(f"  Mean token len (correct):         {metrics['mean_response_token_len_correct']:.1f}")
    if args.smoke:
        print(f"  Smoke output written to:          {run_jsonl}")
    else:
        print(f"  Canonical cache written to:       {cache_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
