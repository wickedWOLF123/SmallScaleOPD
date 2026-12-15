#!/usr/bin/env python3
"""Step 1 & Step 3 CLI: Token-level Full-Vocab GKD Training.

Supports:
  - {fkl, rkl} x {off (lambda=0), on (lambda=1)} pilot runs (`configs/pilot/*.yaml`)
  - Step 3 interventions (`kl_truncation_threshold`, `off_policy_noise_prob`, LoRA rank sweeps)
  - Mandatory `--smoke` check (20 examples, 10 steps -> outputs/smoke_*)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.models import load_student_for_training, load_teacher_for_distillation, resolve_device
from distill.trainer import load_training_dataset_for_gkd, run_gkd_training
from distill.utils import (
    finalize_run_meta,
    format_run_name,
    load_config,
    prepare_run_dir,
    set_seed,
    start_run_meta,
)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Train Qwen2.5-0.5B-Instruct student with token-level GKD from 3B teacher."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to pilot/full YAML config (e.g. configs/pilot/rkl_on.yaml).",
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
        help="Smoke run: 20 examples, 10 steps, writes to outputs/smoke_*.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional explicit run folder name under outputs/.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional short prefix before _<YYMMDD-HHMM>.",
    )
    return parser.parse_known_args()


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(
        config_path=args.config,
        set_overrides=args.set_overrides,
        unknown_cli_args=unknown,
    )
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=args.run_tag,
        smoke=args.smoke,
    )
    start_epoch = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)

    train_rows, cache_stats = load_training_dataset_for_gkd(cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)
    print(f"[train_gkd] Run directory: {run_dir}")
    print(
        f"[train_gkd] Loaded {len(train_rows)} training prompts "
        f"(retention_rate={cache_stats.get('retention_rate', 0.0) * 100:.2f}%, "
        f"filter_correct={cache_stats.get('filter_correct')})."
    )

    device = resolve_device()
    print(
        f"[train_gkd] Loading student '{cfg['models']['student_name']}' + LoRA "
        f"(r={cfg['lora']['r']}, alpha={cfg['lora']['lora_alpha']}) on {device}..."
    )
    student, tokenizer, _ = load_student_for_training(cfg, device=device)
    student.print_trainable_parameters()

    loss_type = str(cfg.get("loss_type", "fkl")).lower()
    if loss_type == "ce":
        print("[train_gkd] loss_type='ce': skipping frozen teacher load (off-policy SFT reference).")
        teacher = None
    else:
        print(
            f"[train_gkd] Loading frozen teacher '{cfg['models']['teacher_name']}' "
            f"(dtype={cfg['models']['dtype']}, quant={cfg['models']['teacher_quantization']})..."
        )
        teacher = load_teacher_for_distillation(cfg, device=device)

    summary = run_gkd_training(
        cfg=cfg,
        run_dir=run_dir,
        run_name=run_name,
        student=student,
        teacher=teacher,
        tokenizer=tokenizer,
        device=device,
        train_rows=train_rows,
        cache_stats=cache_stats,
        smoke=args.smoke,
    )
    finalize_run_meta(run_dir=run_dir, meta=meta, start_epoch_sec=start_epoch)

    print("\n" + "=" * 80)
    print(f"GKD training complete: {run_name}")
    print(
        f"  Loss ({summary['loss_type']}, lambda={summary['lambda_on_policy']}): "
        f"{summary['initial_loss']} -> {summary['final_loss']} "
        f"(last-10 mean: {summary['mean_last_10_loss']})"
    )
    print(f"  Steps completed: {summary['completed_steps']} / {summary['target_steps']}")
    print(f"  LoRA adapter saved to: {summary['final_adapter_path']}")
    print(f"  Run logs written to:   {run_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
