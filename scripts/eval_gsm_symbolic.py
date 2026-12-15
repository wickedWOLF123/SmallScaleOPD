#!/usr/bin/env python3
"""Step 5b: Evaluation-only script for apple/GSM-Symbolic (main, p1, p2).

License compliance:
  - Streams `apple/GSM-Symbolic` directly via Hugging Face `datasets` in memory.
  - Selects a deterministic, template-stratified fixed sample per split (`N=500` default).
  - NEVER writes dataset questions, solutions, original GSM8K text, or model responses to disk.
    `records.jsonl` stores ONLY problem identifiers (`split`, `template_id`, `instance`,
    `original_id`) and scalar evaluation fields (`correct`, `parse_ok`, `strict_format_ok`,
    `extract_source`, `truncated`, `response_token_len`).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.generation import generate_batched
from distill.models import load_model_for_eval
from distill.prompts import (
    answers_match,
    compute_prompt_hash,
    extract_predicted_answer,
    normalize_number,
    render_prompt,
)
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

_HASH_GOLD_RE = re.compile(r"####\s*([^\n]+)")


def extract_symbolic_gold_answer(answer_text: str) -> str:
    """Extract canonical numerical gold answer from a GSM-Symbolic `#### <ans>` solution."""
    m = _HASH_GOLD_RE.search(answer_text)
    if not m:
        raise ValueError("GSM-Symbolic answer missing '#### <number>' marker.")
    norm = normalize_number(m.group(1).strip())
    if norm is None:
        raise ValueError("Could not normalize GSM-Symbolic gold answer (non-numeric token after ####).")
    return norm


def select_template_stratified_rows(
    rows: Sequence[dict[str, Any]],
    per_split: int,
) -> list[dict[str, Any]]:
    """Deterministically select `per_split` rows covering 100% of templates evenly.

    Groups rows by `id` (template ID, sorted ascending), sorts instances within each template
    by `instance` ascending, and draws evenly round-robin across templates until `per_split`
    rows are collected (e.g., 5 instances x 100 templates = 500 for `main`/`p1`,
    10 instances x 50 templates = 500 for `p2`).
    """
    if per_split <= 0:
        raise ValueError(f"per_split must be > 0, got {per_split}")
    by_template: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if "id" not in r or "instance" not in r:
            raise KeyError("GSM-Symbolic row missing required 'id' or 'instance' field.")
        tid = int(r["id"])
        by_template[tid].append(dict(r))

    template_ids = sorted(by_template.keys())
    if not template_ids:
        raise ValueError("No rows available in GSM-Symbolic split.")

    for tid in template_ids:
        by_template[tid].sort(key=lambda x: int(x["instance"]))

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < per_split:
        progressed = False
        for tid in template_ids:
            if len(selected) >= per_split:
                break
            bucket = by_template[tid]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                progressed = True
        if not progressed:
            break
        round_idx += 1

    # Stable ordering by (template_id, instance)
    selected.sort(key=lambda x: (int(x["id"]), int(x["instance"])))
    return selected


def build_safe_record(
    split_name: str,
    row: dict[str, Any],
    ext: Any,
    correct: bool,
    truncated: bool,
    response_token_len: int,
) -> dict[str, Any]:
    """Build a license-safe scalar record with ZERO dataset text or generated text."""
    return {
        "split": str(split_name),
        "template_id": int(row["id"]),
        "instance": int(row["instance"]),
        "original_id": int(row["original_id"]) if row.get("original_id") is not None else None,
        "correct": bool(correct),
        "strict_correct": bool(correct and ext.strict_format_ok),
        "parse_ok": bool(ext.pred_answer is not None),
        "strict_format_ok": bool(ext.strict_format_ok),
        "extract_source": str(ext.source),
        "truncated": bool(truncated),
        "response_token_len": int(response_token_len),
    }


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Eval-only apple/GSM-Symbolic (main, p1, p2) without saving derivatives.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--set", dest="set_overrides", action="append", default=[])
    parser.add_argument("--model", type=str, required=True, help="Base HuggingFace model ID.")
    parser.add_argument("--adapter", type=str, default=None, help="Optional PEFT LoRA adapter dir.")
    parser.add_argument("--splits", type=str, default="main,p1,p2", help="Comma-separated GSM-Symbolic configs.")
    parser.add_argument("--per-split", type=int, default=500, help="Template-stratified examples per split.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override eval batch size.")
    parser.add_argument("--smoke", action="store_true", help="Smoke run (20 examples per split).")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_known_args()


def main() -> None:
    from datasets import load_dataset

    args, unknown = parse_args()
    cfg = load_config(
        config_path=args.config,
        set_overrides=args.set_overrides,
        unknown_cli_args=unknown,
    )
    cfg["models"]["eval_model"] = args.model
    cfg["models"]["adapter_path"] = args.adapter
    set_seed(int(cfg.get("seed", 42)))

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    per_split = 20 if args.smoke else int(args.per_split)
    batch_size = int(args.batch_size or cfg["generation"]["eval"]["batch_size"])
    max_new_tokens = int(cfg["generation"]["eval"]["max_new_tokens"])
    prompt_hash = compute_prompt_hash(cfg)

    default_tag = "s5b_gsmsym"
    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=default_tag,
        smoke=args.smoke,
    )
    t0 = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)

    model, tokenizer, _device = load_model_for_eval(
        model_name=args.model,
        adapter_path=args.adapter,
        dtype_name=cfg["models"]["dtype"],
        quantization="none",
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
    )

    gen_cfg = dict(cfg["generation"]["eval"])
    gen_cfg["do_sample"] = False
    gen_cfg["temperature"] = 0.0
    gen_cfg["top_p"] = 1.0
    gen_cfg["max_new_tokens"] = max_new_tokens

    all_records: list[dict[str, Any]] = []
    by_split_summary: dict[str, dict[str, Any]] = {}

    for split_name in splits:
        ds = load_dataset("apple/GSM-Symbolic", name=split_name, split="test")
        selected = select_template_stratified_rows(list(ds), per_split=per_split)
        prompts = [render_prompt(tokenizer, str(r["question"]), cfg) for r in selected]
        golds = [extract_symbolic_gold_answer(str(r["answer"])) for r in selected]

        gens = generate_batched(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            gen_cfg=gen_cfg,
            batch_size=batch_size,
            max_new_tokens_override=max_new_tokens,
            desc=f"GSM-Symbolic:{split_name}",
        )

        split_recs: list[dict[str, Any]] = []
        for row, gold, g in zip(selected, golds, gens, strict=True):
            ext = extract_predicted_answer(g.text)
            ok = answers_match(ext.pred_answer, gold)
            rec = build_safe_record(
                split_name=split_name,
                row=row,
                ext=ext,
                correct=ok,
                truncated=bool(g.truncated),
                response_token_len=int(g.response_token_len),
            )
            split_recs.append(rec)
            all_records.append(rec)

        n = len(split_recs)
        n_templates = len({r["template_id"] for r in split_recs})
        by_split_summary[split_name] = {
            "n": n,
            "n_templates": n_templates,
            "pass_at_1": round(sum(1 for r in split_recs if r["correct"]) / n, 6),
            "strict_pass_at_1": round(sum(1 for r in split_recs if r["strict_correct"]) / n, 6),
            "parse_rate": round(sum(1 for r in split_recs if r["parse_ok"]) / n, 6),
            "truncation_rate": round(sum(1 for r in split_recs if r["truncated"]) / n, 6),
            "mean_response_len_tokens": round(sum(r["response_token_len"] for r in split_recs) / n, 2),
        }
        print(
            f"[eval_gsm_symbolic] {split_name}: N={n} ({n_templates} templates) "
            f"Pass@1={by_split_summary[split_name]['pass_at_1']*100:.2f}% "
            f"Parse={by_split_summary[split_name]['parse_rate']*100:.1f}% "
            f"Trunc={by_split_summary[split_name]['truncation_rate']*100:.1f}%"
        )

    write_jsonl(run_dir / "records.jsonl", all_records)
    metrics = {
        "run_name": run_name,
        "dataset": "apple/GSM-Symbolic",
        "license_no_derivatives_saved": True,
        "model": args.model,
        "adapter": args.adapter,
        "prompt_hash": prompt_hash,
        "prompt_version": cfg["prompt"]["version"],
        "smoke": bool(args.smoke),
        "per_split_requested": per_split,
        "splits": splits,
        "by_split": by_split_summary,
        "duration_sec": round(time.time() - t0, 2),
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir=run_dir, meta=meta, start_epoch_sec=t0)


if __name__ == "__main__":
    main()
