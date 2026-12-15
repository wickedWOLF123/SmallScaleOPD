#!/usr/bin/env python3
"""Evaluate a base HuggingFace model or PEFT LoRA checkpoint on GSM8K.

FROZEN AFTER STEP 0 BASELINES: Any modification after running Step 0 baselines
requires an entry in the decision log (see README.md) and re-running all baselines.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.data import (
    compute_and_save_terciles,
    compute_eval_metrics,
    load_gsm8k_split,
    load_terciles_if_available,
)
from distill.generation import generate_batched
from distill.models import load_model_for_eval
from distill.prompts import answers_match, extract_predicted_answer, render_prompt
from distill.utils import (
    append_eval_to_brain,
    finalize_run_meta,
    format_results_markdown_row,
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


def _infer_default_run_tag(model_name: str, adapter_path: str | None, full: bool) -> str:
    split_suffix = "full_eval" if full else "eval"
    if adapter_path:
        ap = Path(adapter_path)
        adapter_tag = ap.parent.name if ap.name in ("final", "checkpoint") else ap.name
        return f"{adapter_tag}_{split_suffix}"
    low = model_name.lower()
    if "0.5b" in low:
        return f"base_0.5b_{split_suffix}"
    if "3b" in low:
        return f"base_3b_{split_suffix}"
    short = Path(model_name).name.lower().replace("-", "_")
    return f"{short}_{split_suffix}"


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Deterministic greedy GSM8K pass@1 evaluation."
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
        "--model",
        type=str,
        default=None,
        help="Override models.eval_model (e.g. Qwen/Qwen2.5-0.5B-Instruct or Qwen/Qwen2.5-3B-Instruct).",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Optional path to trained PEFT LoRA adapter directory.",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        help="Optional quantization override for eval model ('none' or 'nf4').",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Evaluate on all 1,319 GSM8K test problems instead of the 500-problem pilot split.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke check on 20 examples, writing to outputs/smoke_*.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Explicit run folder name under outputs/ (auto-prefixed with smoke_ if --smoke).",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Short run prefix before _<YYMMDD-HHMM> (e.g. base_0.5b_eval).",
    )
    parser.add_argument(
        "--save-terciles",
        action="store_true",
        help="Compute and save Short/Medium/Long length terciles to paths.terciles_file (use on 3B baseline).",
    )
    parser.add_argument(
        "--force-terciles",
        action="store_true",
        help="Allow overwriting an existing terciles_file when --save-terciles is set.",
    )
    parser.add_argument(
        "--update-brain",
        action="store_true",
        help="Append row to logs/RESULTS.md and entry to logs/JOURNAL.md (Mac only; omit on Colab).",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default="",
        help="Optional notes column text when logging to logs/RESULTS.md.",
    )
    parser.add_argument(
        "--log-existing",
        type=str,
        default=None,
        help="Mac helper: skip GPU eval and append an existing outputs/<run_name> folder to logs/*.md.",
    )
    parser.add_argument(
        "--recompute-metrics",
        type=str,
        default=None,
        help="Recompute metrics.json (e.g. after 3B terciles exist) from an existing outputs/<run_name>/eval.jsonl.",
    )
    return parser.parse_known_args()


def _handle_recompute_metrics(run_dir_arg: str, cfg: dict) -> None:
    run_dir = resolve_path(run_dir_arg)
    eval_jsonl = run_dir / "eval.jsonl"
    if not eval_jsonl.exists():
        raise FileNotFoundError(f"Missing {eval_jsonl}")
    records = read_jsonl(eval_jsonl)
    old_metrics_path = run_dir / "metrics.json"
    split_name = "eval_500"
    if old_metrics_path.exists():
        import json

        split_name = json.loads(old_metrics_path.read_text(encoding="utf-8")).get("split", "eval_500")
    terciles = load_terciles_if_available(cfg)
    metrics = compute_eval_metrics(records, split_name=split_name, terciles_data=terciles)
    write_json(old_metrics_path, metrics)
    print(f"[eval_gsm8k] Recomputed {old_metrics_path} (by_tercile={'yes' if metrics['by_tercile'] else 'no'}).")


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(
        config_path=args.config,
        set_overrides=args.set_overrides,
        unknown_cli_args=unknown,
    )

    if args.recompute_metrics:
        _handle_recompute_metrics(args.recompute_metrics, cfg)
        if not args.log_existing:
            return

    if args.log_existing:
        run_dir = resolve_path(args.log_existing)
        added, row = append_eval_to_brain(run_dir, notes=args.notes)
        status = "Appended" if added else "Already present"
        print(f"[eval_gsm8k] {status} in logs/RESULTS.md:\n{row}")
        return

    if args.model:
        cfg["models"]["eval_model"] = args.model
    if args.adapter:
        cfg["models"]["adapter_path"] = args.adapter

    eval_model_name = cfg["models"]["eval_model"]
    adapter_path = cfg["models"].get("adapter_path")
    quantization = args.quantization
    if quantization is None:
        if "3b" in eval_model_name.lower() and not adapter_path:
            quantization = cfg["models"].get("teacher_quantization", "none")
        else:
            quantization = "none"

    set_seed(int(cfg.get("seed", 42)))
    split_name = "eval_full" if args.full else "eval_500"
    limit = int(cfg["smoke"]["num_examples"]) if args.smoke else None

    default_tag = args.run_tag or _infer_default_run_tag(eval_model_name, adapter_path, args.full)
    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=default_tag,
        smoke=args.smoke,
    )

    start_epoch = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)
    print(f"[eval_gsm8k] Run directory: {run_dir}")

    problems = load_gsm8k_split(cfg, split=split_name, limit=limit)
    print(
        f"[eval_gsm8k] Loaded {len(problems)} problems from '{split_name}'. "
        f"Loading model '{eval_model_name}' (adapter={adapter_path}, quant={quantization})..."
    )

    model, tokenizer, device = load_model_for_eval(
        model_name=eval_model_name,
        adapter_path=adapter_path,
        dtype_name=cfg["models"].get("dtype", "bf16"),
        quantization=quantization,
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
    )
    print(f"[eval_gsm8k] Model ready on device={device}.")

    prompts = [render_prompt(tokenizer, p["question"], cfg) for p in problems]
    gen_cfg = dict(cfg["generation"]["eval"])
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
        desc=f"Eval ({run_name})",
    )

    eval_records: list[dict] = []
    for prob, sample in zip(problems, samples, strict=True):
        ext = extract_predicted_answer(sample.text)
        is_correct = answers_match(ext.pred_answer, prob["gold_answer"])
        eval_records.append(
            {
                "id": prob["id"],
                "question": prob["question"],
                "gold_answer": prob["gold_answer"],
                "response": sample.text,
                "pred_answer": ext.pred_answer,
                "correct": is_correct,
                "response_token_len": sample.response_token_len,
                "strict_pred_answer": ext.strict_pred_answer,
                "strict_format_ok": ext.strict_format_ok,
                "extraction_source": ext.source,
                "truncated": sample.truncated,
            }
        )

    write_jsonl(run_dir / "eval.jsonl", eval_records)

    if args.save_terciles:
        if args.smoke:
            terciles_out = run_dir / "smoke_terciles.json"
            terciles_data = compute_and_save_terciles(
                eval_records,
                terciles_path=terciles_out,
                source_run_name=run_name,
                force=True,
            )
            print(f"[eval_gsm8k] Smoke terciles written to {terciles_out} (canonical data/ untouched).")
        elif args.full:
            terciles_out = resolve_path(cfg["paths"]["splits_dir"]) / "eval_full_terciles.json"
            terciles_data = compute_and_save_terciles(
                eval_records,
                terciles_path=terciles_out,
                source_run_name=run_name,
                force=args.force_terciles,
            )
            print(f"[eval_gsm8k] Saved full-test length terciles to {terciles_out} (eval_500 terciles preserved).")
        else:
            terciles_out = resolve_path(cfg["paths"]["terciles_file"])
            terciles_data = compute_and_save_terciles(
                eval_records,
                terciles_path=terciles_out,
                source_run_name=run_name,
                force=args.force_terciles,
            )
            print(
                f"[eval_gsm8k] Saved frozen 3B length terciles to {terciles_out} "
                f"(q33={terciles_data['q33_token_len']}, q67={terciles_data['q67_token_len']})."
            )
    else:
        terciles_data = load_terciles_if_available(cfg)

    metrics = compute_eval_metrics(
        records=eval_records,
        split_name=f"{split_name}_smoke" if args.smoke else split_name,
        terciles_data=terciles_data,
    )
    metrics["eval_protocol"] = {
        "model": eval_model_name,
        "adapter_path": adapter_path,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "dtype": cfg["models"].get("dtype", "bf16"),
        "quantization": quantization,
        "gpu_name": meta.get("gpu_name"),
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir=run_dir, meta=meta, start_epoch_sec=start_epoch)

    md_row = format_results_markdown_row(run_name, cfg, metrics, notes=args.notes)
    print("\n" + "=" * 80)
    print(f"Run complete: {run_name}")
    print(
        f"  Pass@1:        {metrics['pass_at_1'] * 100:.2f}% "
        f"({metrics['correct_count']}/{metrics['num_examples']})"
    )
    print(f"  Strict Pass@1: {metrics['strict_pass_at_1'] * 100:.2f}% (strict fmt={metrics['strict_format_rate'] * 100:.1f}%)")
    print(f"  Mean Length:   {metrics['mean_response_token_len']:.1f} tokens (truncated={metrics['truncation_rate'] * 100:.1f}%)")
    if metrics.get("by_tercile"):
        bt = metrics["by_tercile"]
        print(
            f"  By Tercile:    Short={bt['short']['pass_at_1'] * 100:.1f}% | "
            f"Med={bt['medium']['pass_at_1'] * 100:.1f}% | "
            f"Long={bt['long']['pass_at_1'] * 100:.1f}%"
        )
    print(f"  Results row:   {md_row}")
    print("=" * 80)

    if args.update_brain and not args.smoke:
        added, _ = append_eval_to_brain(run_dir, notes=args.notes)
        if added:
            print("[eval_gsm8k] Updated logs/RESULTS.md and logs/JOURNAL.md.")


if __name__ == "__main__":
    main()
