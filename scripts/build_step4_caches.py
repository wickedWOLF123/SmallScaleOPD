#!/usr/bin/env python3
"""Build Step 4 decomposition response caches (Arms 3, 5, and 4).

Modes:
  - arm3_teacher_sampled: Fresh 3B teacher sample per epoch (3 epochs, T=0.7, top_p=0.95),
    rejection-sampled to teacher-correct (max retries + greedy fallback) to isolate variety alone.
  - arm5_student_early: Fixed set of early 0.5B student samples (3 epochs from frozen base 0.5B,
    T=0.7, top_p=0.95, unfiltered) to isolate student-like text without online tracking.
  - arm4_teacher_slipped: Planted consequential arithmetic slip in greedy 3B teacher solutions
    followed by greedy 3B continuation generated directly from exact token IDs (`prompt_ids + prefix_ids`).

Writes strictly inside `outputs/<run_name>/` (`cache.jsonl`, `cache_meta.json`,
`metrics.json`, `config.yaml`, `meta.json`). Copy to `data/` on the Mac with SHA-256 logged.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.data import load_teacher_cache
from distill.generation import generate_batched, generate_batched_from_ids, resolve_eos_token_ids
from distill.models import load_model_for_eval
from distill.prompts import answers_match, compute_prompt_hash, extract_predicted_answer, render_prompt
from distill.slips import classify_teacher_continuation, plant_arithmetic_slip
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Build Step 4 response caches for Arms 3, 5, or 4.")
    parser.add_argument("--config", type=str, required=True, help="YAML config path.")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["arm3_teacher_sampled", "arm5_student_early", "arm4_teacher_slipped"],
        help="Which decomposition arm cache to build.",
    )
    parser.add_argument("--set", dest="set_overrides", action="append", default=[])
    parser.add_argument("--smoke", action="store_true", help="Smoke run on smoke.num_examples rows.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--num-epochs", type=int, default=None, help="Override number of cached epochs (default: cfg train.epochs for arms 3/5, 1 for arm 4).")
    parser.add_argument("--max-retries", type=int, default=4, help="Arm 3 rejection-sampling retry budget before greedy fallback.")
    parser.add_argument("--no-filter-correct", action="store_true", help="Arm 3 only: disable rejection-sampling to teacher-correct.")
    parser.add_argument("--slip-mode", type=str, default="plus_one", choices=["plus_one", "plus_ten"], help="Arm 4 slip magnitude.")
    parser.add_argument("--slip-fraction", type=float, default=1.0, help="Arm 4 fraction of eligible examples to slip (in (0, 1]).")
    parser.add_argument("--batch-size", type=int, default=None, help="Override generation batch size.")
    return parser.parse_known_args()


def _build_arm3_teacher_sampled(
    cfg: dict[str, Any],
    train_rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    prompt_hash: str,
    prompt_version: str,
    num_epochs: int,
    base_seed: int,
    batch_size: int,
    max_new_tokens: int,
    filter_correct_resample: bool,
    max_retries: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prompts = [render_prompt(tokenizer, r["question"], cfg) for r in train_rows]
    gen_cfg = dict(cfg["generation"]["rollout"])
    gen_cfg["do_sample"] = True
    gen_cfg["max_new_tokens"] = max_new_tokens

    all_records: list[dict[str, Any]] = []
    per_epoch_stats: list[dict[str, Any]] = []
    seen_texts_by_id: dict[str, set[str]] = {str(r["id"]): set() for r in train_rows}

    for ep in range(num_epochs):
        ep_seed = base_seed + 100 * ep
        set_seed(ep_seed)
        samples = generate_batched(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            gen_cfg=gen_cfg,
            batch_size=batch_size,
            max_new_tokens_override=max_new_tokens,
            desc=f"Arm3 TeacherSample ep={ep}",
        )

        chosen: list[dict[str, Any] | None] = [None] * len(train_rows)
        pending_idx: list[int] = []
        raw_correct_first_try = 0
        rejected_for_truncation = 0

        for idx, (row, samp) in enumerate(zip(train_rows, samples, strict=True)):
            ext = extract_predicted_answer(samp.text)
            ok = answers_match(ext.pred_answer, row["gold_answer"])
            if ok:
                raw_correct_first_try += 1
            # Audit #9: reject correct-but-truncated samples so EOS stop token parity with Arm 2 is preserved
            if ok and samp.truncated and filter_correct_resample:
                rejected_for_truncation += 1
            accept = (not filter_correct_resample) or (ok and not samp.truncated)
            if accept:
                chosen[idx] = {
                    "sample": samp,
                    "pred_answer": ext.pred_answer,
                    "correct": ok,
                    "strict_format_ok": ext.strict_format_ok,
                    "retry_count": 0,
                    "used_greedy_fallback": False,
                    "sample_seed": ep_seed,
                }
            else:
                pending_idx.append(idx)

        # Batched rejection-sampling retries for wrong initial samples
        if filter_correct_resample and pending_idx:
            for attempt in range(1, max_retries + 1):
                if not pending_idx:
                    break
                retry_seed = ep_seed + 10_000 * attempt
                set_seed(retry_seed)
                retry_prompts = [prompts[i] for i in pending_idx]
                retry_samples = generate_batched(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=retry_prompts,
                    gen_cfg=gen_cfg,
                    batch_size=batch_size,
                    max_new_tokens_override=max_new_tokens,
                    desc=f"Arm3 Retry ep={ep} try={attempt}/{max_retries} (N={len(pending_idx)})",
                )
                still_pending: list[int] = []
                for idx, samp in zip(pending_idx, retry_samples, strict=True):
                    ext = extract_predicted_answer(samp.text)
                    ok = answers_match(ext.pred_answer, train_rows[idx]["gold_answer"])
                    if ok and samp.truncated:
                        rejected_for_truncation += 1
                    if ok and not samp.truncated:
                        chosen[idx] = {
                            "sample": samp,
                            "pred_answer": ext.pred_answer,
                            "correct": True,
                            "strict_format_ok": ext.strict_format_ok,
                            "retry_count": attempt,
                            "used_greedy_fallback": False,
                            "sample_seed": retry_seed,
                        }
                    else:
                        still_pending.append(idx)
                pending_idx = still_pending

        fallbacks = 0
        ep_lens: list[int] = []
        ep_trunc = 0
        for idx, row in enumerate(train_rows):
            entry = chosen[idx]
            if entry is None:
                # Greedy fallback from locked teacher cache
                fallbacks += 1
                r_toks = list(row.get("token_ids") or [])
                rec = {
                    "id": str(row["id"]),
                    "epoch_idx": ep,
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "response": row["response"],
                    "token_ids": r_toks,
                    "response_token_len": len(r_toks) if r_toks else int(row.get("response_token_len", 0)),
                    "pred_answer": row.get("pred_answer"),
                    "correct": True,
                    "strict_format_ok": bool(row.get("strict_format_ok", True)),
                    "truncated": bool(row.get("truncated", False)),
                    "retry_count": max_retries,
                    "used_greedy_fallback": True,
                    "sample_seed": ep_seed,
                    "prompt_version": prompt_version,
                    "prompt_hash": prompt_hash,
                }
            else:
                samp = entry["sample"]
                rec = {
                    "id": str(row["id"]),
                    "epoch_idx": ep,
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "response": samp.text,
                    "token_ids": samp.token_ids,
                    "response_token_len": samp.response_token_len,
                    "pred_answer": entry["pred_answer"],
                    "correct": bool(entry["correct"]),
                    "strict_format_ok": bool(entry["strict_format_ok"]),
                    "truncated": bool(samp.truncated),
                    "retry_count": int(entry["retry_count"]),
                    "used_greedy_fallback": False,
                    "sample_seed": int(entry["sample_seed"]),
                    "prompt_version": prompt_version,
                    "prompt_hash": prompt_hash,
                }
            ep_lens.append(int(rec["response_token_len"]))
            if rec["truncated"]:
                ep_trunc += 1
            seen_texts_by_id[rec["id"]].add(rec["response"])
            all_records.append(rec)

        n = len(train_rows)
        per_epoch_stats.append(
            {
                "epoch_idx": ep,
                "raw_first_try_correct_rate": round(raw_correct_first_try / n, 6) if n else 0.0,
                "rejected_for_truncation_count": rejected_for_truncation,
                "greedy_fallback_count": fallbacks,
                "greedy_fallback_rate": round(fallbacks / n, 6) if n else 0.0,
                "truncation_rate": round(ep_trunc / n, 6) if n else 0.0,
                "mean_response_token_len": round(float(np.mean(ep_lens)), 2) if ep_lens else 0.0,
            }
        )

    mean_unique = float(np.mean([len(s) for s in seen_texts_by_id.values()])) if seen_texts_by_id else 0.0
    stats = {
        "num_prompts": len(train_rows),
        "num_epochs": num_epochs,
        "filter_correct_resample": filter_correct_resample,
        "max_retries": max_retries,
        "mean_unique_responses_per_prompt": round(mean_unique, 4),
        "per_epoch": per_epoch_stats,
    }
    return all_records, stats


def _build_arm5_student_early(
    cfg: dict[str, Any],
    train_rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    prompt_hash: str,
    prompt_version: str,
    num_epochs: int,
    base_seed: int,
    batch_size: int,
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prompts = [render_prompt(tokenizer, r["question"], cfg) for r in train_rows]
    gen_cfg = dict(cfg["generation"]["rollout"])
    gen_cfg["do_sample"] = True
    gen_cfg["max_new_tokens"] = max_new_tokens

    all_records: list[dict[str, Any]] = []
    per_epoch_stats: list[dict[str, Any]] = []
    seen_texts_by_id: dict[str, set[str]] = {str(r["id"]): set() for r in train_rows}

    for ep in range(num_epochs):
        ep_seed = base_seed + 100 * ep
        set_seed(ep_seed)
        samples = generate_batched(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            gen_cfg=gen_cfg,
            batch_size=batch_size,
            max_new_tokens_override=max_new_tokens,
            desc=f"Arm5 EarlyStudent ep={ep}",
        )
        ep_correct = 0
        ep_trunc = 0
        ep_lens: list[int] = []
        for row, samp in zip(train_rows, samples, strict=True):
            ext = extract_predicted_answer(samp.text)
            ok = answers_match(ext.pred_answer, row["gold_answer"])
            if ok:
                ep_correct += 1
            if samp.truncated:
                ep_trunc += 1
            ep_lens.append(samp.response_token_len)
            seen_texts_by_id[str(row["id"])].add(samp.text)
            all_records.append(
                {
                    "id": str(row["id"]),
                    "epoch_idx": ep,
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "response": samp.text,
                    "token_ids": samp.token_ids,
                    "response_token_len": samp.response_token_len,
                    "pred_answer": ext.pred_answer,
                    "correct": bool(ok),
                    "strict_format_ok": bool(ext.strict_format_ok),
                    "truncated": bool(samp.truncated),
                    "sample_seed": ep_seed,
                    "prompt_version": prompt_version,
                    "prompt_hash": prompt_hash,
                }
            )
        n = len(train_rows)
        per_epoch_stats.append(
            {
                "epoch_idx": ep,
                "student_sample_correct_rate": round(ep_correct / n, 6) if n else 0.0,
                "truncation_rate": round(ep_trunc / n, 6) if n else 0.0,
                "mean_response_token_len": round(float(np.mean(ep_lens)), 2) if ep_lens else 0.0,
            }
        )

    mean_unique = float(np.mean([len(s) for s in seen_texts_by_id.values()])) if seen_texts_by_id else 0.0
    stats = {
        "num_prompts": len(train_rows),
        "num_epochs": num_epochs,
        "unfiltered": True,
        "mean_unique_responses_per_prompt": round(mean_unique, 4),
        "per_epoch": per_epoch_stats,
    }
    return all_records, stats


def stitch_arm4_token_ids(
    clean_prefix_ids: list[int],
    corrupted_prefix_ids: list[int],
    generated_ids: list[int],
) -> tuple[list[int], int]:
    """Concatenate exact prefix + generated token IDs and compute first differing token index vs clean prefix."""
    common = 0
    while common < min(len(clean_prefix_ids), len(corrupted_prefix_ids)) and clean_prefix_ids[common] == corrupted_prefix_ids[common]:
        common += 1
    return list(corrupted_prefix_ids) + list(generated_ids), common


def _build_arm4_teacher_slipped(
    cfg: dict[str, Any],
    train_rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    prompt_hash: str,
    prompt_version: str,
    base_seed: int,
    batch_size: int,
    max_total_resp_tokens: int,
    slip_mode: str,
    slip_fraction: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not (0.0 < slip_fraction <= 1.0):
        raise ValueError(f"slip_fraction must be in (0, 1], got {slip_fraction}")

    rng = random.Random(base_seed + 40_000)
    eos_ids = resolve_eos_token_ids(model, tokenizer)
    primary_eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else sorted(eos_ids)[0]

    # Identify eligible consequential slips
    slips_by_idx: dict[int, Any] = {}
    for idx, row in enumerate(train_rows):
        slip = plant_arithmetic_slip(
            row["response"],
            question=row["question"],
            slip_mode=slip_mode,
            require_downstream_use=True,
            avoid_planted_collision=True,
        )
        if slip is not None:
            slips_by_idx[idx] = slip

    eligible_indices = sorted(slips_by_idx.keys())
    if slip_fraction < 1.0 and eligible_indices:
        k_select = max(1, int(round(len(eligible_indices) * slip_fraction)))
        selected_slip_set = set(rng.sample(eligible_indices, min(k_select, len(eligible_indices))))
    else:
        selected_slip_set = set(eligible_indices)

    # Prepare exact token-ID inputs (prompt_ids + corrupted_prefix_ids) for batched greedy continuation
    selected_sorted = sorted(selected_slip_set)
    input_id_lists: list[list[int]] = []
    prefix_id_lists: list[list[int]] = []
    clean_prefix_id_lists: list[list[int]] = []
    max_rem_tokens = 64

    for idx in selected_sorted:
        row = train_rows[idx]
        slip = slips_by_idx[idx]
        p_ids = tokenizer.encode(render_prompt(tokenizer, row["question"], cfg), add_special_tokens=False)
        corr_pref_ids = tokenizer.encode(slip.corrupted_prefix, add_special_tokens=False)
        clean_pref_ids = tokenizer.encode(slip.clean_prefix, add_special_tokens=False)
        rem = max(64, max_total_resp_tokens - len(corr_pref_ids))
        max_rem_tokens = max(max_rem_tokens, rem)
        input_id_lists.append(p_ids + corr_pref_ids)
        prefix_id_lists.append(corr_pref_ids)
        clean_prefix_id_lists.append(clean_pref_ids)

    gen_cfg = dict(cfg["generation"]["teacher_cache"])
    gen_cfg["do_sample"] = False
    gen_cfg["temperature"] = 0.0
    gen_cfg["max_new_tokens"] = min(max_total_resp_tokens, max_rem_tokens)

    cont_samples = generate_batched_from_ids(
        model=model,
        tokenizer=tokenizer,
        input_id_lists=input_id_lists,
        gen_cfg=gen_cfg,
        batch_size=batch_size,
        max_new_tokens_override=gen_cfg["max_new_tokens"],
        desc=f"Arm4 TeacherSlipCont ({slip_mode}, N={len(selected_sorted)})",
    )

    cont_by_idx: dict[int, tuple[Any, list[int], list[int]]] = {}
    for idx, samp, c_ids, cl_ids in zip(selected_sorted, cont_samples, prefix_id_lists, clean_prefix_id_lists, strict=True):
        cont_by_idx[idx] = (samp, c_ids, cl_ids)

    all_records: list[dict[str, Any]] = []
    slipped_correct_gold = 0
    slipped_explicit_sc = 0
    slipped_carried = 0
    roundtrip_mismatches = 0
    clean_prefix_token_matches = 0
    clean_prefix_token_checked = 0
    resp_lens: list[int] = []

    for idx, row in enumerate(train_rows):
        if idx in cont_by_idx:
            slip = slips_by_idx[idx]
            samp, corr_pref_ids, clean_pref_ids = cont_by_idx[idx]
            # Audit #8: check if re-encoded clean_pref_ids matches saved teacher token_ids prefix
            saved_t = row.get("token_ids")
            if isinstance(saved_t, list) and len(saved_t) >= len(clean_pref_ids):
                clean_prefix_token_checked += 1
                if [int(x) for x in saved_t[: len(clean_pref_ids)]] == clean_pref_ids:
                    clean_prefix_token_matches += 1

            # Audit #7: decode & classify AFTER capping at rem_cap so stored text/labels match stored token_ids
            rem_cap = max(1, max_total_resp_tokens - len(corr_pref_ids))
            gen_ids = samp.token_ids[:rem_cap]
            was_trunc = bool(samp.truncated or len(samp.token_ids) > rem_cap)
            cont_text = tokenizer.decode([t for t in gen_ids if t not in eos_ids], skip_special_tokens=True)
            full_tok_ids, slip_tok_start = stitch_arm4_token_ids(clean_pref_ids, corr_pref_ids, gen_ids)

            full_text = slip.corrupted_prefix + cont_text
            decoded_check = tokenizer.decode(
                [t for t in full_tok_ids if t not in eos_ids], skip_special_tokens=True
            )
            if decoded_check.strip() != full_text.strip():
                roundtrip_mismatches += 1

            cls = classify_teacher_continuation(
                prefix=slip.corrupted_prefix,
                continuation=cont_text,
                gold_answer=row["gold_answer"],
                original_rhs_val=slip.original_rhs_val,
                planted_rhs_val=slip.planted_rhs_val,
                truncated=was_trunc,
            )
            if cls["correct_gold"]:
                slipped_correct_gold += 1
            if cls["explicit_self_correction"]:
                slipped_explicit_sc += 1
            if cls["outcome"] == "carried_on_wrong":
                slipped_carried += 1
            resp_lens.append(len(full_tok_ids))
            all_records.append(
                {
                    "id": str(row["id"]),
                    "epoch_idx": 0,
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "response": full_text,
                    "token_ids": full_tok_ids,
                    "response_token_len": len(full_tok_ids),
                    "pred_answer": cls["pred_answer"],
                    "correct": bool(cls["correct_gold"]),
                    "strict_format_ok": bool(cls["strict_format_ok"]),
                    "truncated": was_trunc,
                    "was_slipped": True,
                    "slip_mode": slip_mode,
                    "slip_token_start": slip_tok_start,
                    "original_rhs": slip.original_rhs,
                    "planted_rhs": slip.planted_rhs,
                    "continuation_correct_gold": bool(cls["correct_gold"]),
                    "continuation_explicit_sc": bool(cls["explicit_self_correction"]),
                    "continuation_first_ref": cls["first_ref"],
                    "continuation_outcome": cls["outcome"],
                    "prompt_version": prompt_version,
                    "prompt_hash": prompt_hash,
                }
            )
        else:
            saved_toks = row.get("token_ids")
            if isinstance(saved_toks, list) and saved_toks:
                r_toks = [int(t) for t in saved_toks]
            else:
                r_toks = tokenizer.encode(row["response"], add_special_tokens=False)
                if not row.get("truncated", False) and (not r_toks or r_toks[-1] not in eos_ids):
                    r_toks.append(primary_eos_id)
            resp_lens.append(len(r_toks))
            all_records.append(
                {
                    "id": str(row["id"]),
                    "epoch_idx": 0,
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "response": row["response"],
                    "token_ids": r_toks,
                    "response_token_len": len(r_toks),
                    "pred_answer": row.get("pred_answer"),
                    "correct": True,
                    "strict_format_ok": bool(row.get("strict_format_ok", True)),
                    "truncated": bool(row.get("truncated", False)),
                    "was_slipped": False,
                    "slip_mode": slip_mode,
                    "slip_token_start": None,
                    "original_rhs": None,
                    "planted_rhs": None,
                    "continuation_correct_gold": True,
                    "continuation_explicit_sc": False,
                    "continuation_first_ref": None,
                    "continuation_outcome": "clean_fallback",
                    "prompt_version": prompt_version,
                    "prompt_hash": prompt_hash,
                }
            )

    n_total = len(train_rows)
    n_slipped = len(selected_sorted)
    stats = {
        "num_prompts": n_total,
        "num_epochs": 1,
        "eligible_consequential_count": len(eligible_indices),
        "slipped_count": n_slipped,
        "slipped_fraction_actual": round(n_slipped / n_total, 6) if n_total else 0.0,
        "slip_mode": slip_mode,
        "slip_fraction_requested": slip_fraction,
        "slipped_continuation_correct_gold_rate": round(slipped_correct_gold / n_slipped, 6) if n_slipped else 0.0,
        "slipped_continuation_carried_wrong_rate": round(slipped_carried / n_slipped, 6) if n_slipped else 0.0,
        "slipped_continuation_explicit_sc_rate": round(slipped_explicit_sc / n_slipped, 6) if n_slipped else 0.0,
        "token_roundtrip_mismatches": roundtrip_mismatches,
        "clean_prefix_token_matches": clean_prefix_token_matches,
        "clean_prefix_token_checked": clean_prefix_token_checked,
        "mean_response_token_len": round(float(np.mean(resp_lens)), 2) if resp_lens else 0.0,
    }
    return all_records, stats


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(config_path=args.config, set_overrides=args.set_overrides, unknown_cli_args=unknown)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    prompt_hash = compute_prompt_hash(cfg)
    prompt_version = str(cfg.get("prompt", {}).get("version", "v2_boxed"))

    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=f"s4_cache_{args.mode}_s{seed}",
        smoke=args.smoke,
    )
    start_epoch = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)
    print(f"[build_step4_caches] mode={args.mode} run_dir={run_dir}")

    limit = int(cfg["smoke"]["num_examples"]) if args.smoke else None
    train_rows, teacher_cache_stats = load_teacher_cache(
        cfg,
        filter_correct=bool(cfg["train"].get("filter_teacher_correct", True)),
        limit=limit,
    )
    # Validate prompt_hash on source teacher cache
    for idx, row in enumerate(train_rows):
        if str(row.get("prompt_hash")) != prompt_hash:
            raise ValueError(
                f"Source teacher cache row {idx} prompt_hash={row.get('prompt_hash')} != {prompt_hash}."
            )

    if args.mode == "arm5_student_early":
        model_name = cfg["models"]["student_name"]
        quant = "none"
    else:
        model_name = cfg["models"]["teacher_name"]
        quant = cfg["models"].get("teacher_quantization", "none")

    print(f"[build_step4_caches] Loaded {len(train_rows)} locked prompts. Loading model '{model_name}'...")
    model, tokenizer, device = load_model_for_eval(
        model_name=model_name,
        adapter_path=None,
        dtype_name=cfg["models"].get("dtype", "bf16"),
        quantization=quant,
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
    )
    print(f"[build_step4_caches] Model ready on device={device}.")

    default_bsz = int(cfg["smoke"]["batch_size"]) if args.smoke else int(cfg["generation"]["rollout"].get("batch_size", 32))
    batch_size = int(args.batch_size or default_bsz)
    max_new_tokens = int(cfg["smoke"]["max_new_tokens"]) if args.smoke else int(cfg["generation"]["rollout"].get("max_new_tokens", 768))

    if args.mode == "arm3_teacher_sampled":
        num_epochs = int(args.num_epochs or cfg["train"].get("epochs", 3))
        records, stats = _build_arm3_teacher_sampled(
            cfg=cfg,
            train_rows=train_rows,
            model=model,
            tokenizer=tokenizer,
            prompt_hash=prompt_hash,
            prompt_version=prompt_version,
            num_epochs=num_epochs,
            base_seed=seed,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            filter_correct_resample=not args.no_filter_correct,
            max_retries=args.max_retries,
        )
    elif args.mode == "arm5_student_early":
        num_epochs = int(args.num_epochs or cfg["train"].get("epochs", 3))
        records, stats = _build_arm5_student_early(
            cfg=cfg,
            train_rows=train_rows,
            model=model,
            tokenizer=tokenizer,
            prompt_hash=prompt_hash,
            prompt_version=prompt_version,
            num_epochs=num_epochs,
            base_seed=seed,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )
    else:
        records, stats = _build_arm4_teacher_slipped(
            cfg=cfg,
            train_rows=train_rows,
            model=model,
            tokenizer=tokenizer,
            prompt_hash=prompt_hash,
            prompt_version=prompt_version,
            base_seed=seed,
            batch_size=batch_size,
            max_total_resp_tokens=max_new_tokens,
            slip_mode=args.slip_mode,
            slip_fraction=args.slip_fraction,
        )

    # Write strictly inside outputs/<run_name>/; Audit #4 & #15: named sidecar with all arm params
    cache_out = run_dir / "cache.jsonl"
    write_jsonl(cache_out, records)
    cache_sha256 = _sha256_file(cache_out)

    from distill.utils import resolve_path as _resolve_path

    src_teacher_path = _resolve_path(str(cfg["paths"]["teacher_cache_file"]))
    src_teacher_sha256 = _sha256_file(src_teacher_path) if src_teacher_path.exists() else None

    if args.mode == "arm4_teacher_slipped" and not args.smoke and int(stats.get("token_roundtrip_mismatches", 0)) > 0:
        raise RuntimeError(
            f"Arm 4 non-smoke build failed round-trip check: {stats['token_roundtrip_mismatches']} mismatches."
        )

    cache_meta = {
        "mode": args.mode,
        "model_name": model_name,
        "seed": seed,
        "dtype": cfg["models"].get("dtype", "bf16"),
        "gpu_name": meta.get("gpu_name"),
        "temperature": 0.0 if args.mode == "arm4_teacher_slipped" else float(cfg["generation"]["rollout"].get("temperature", 0.7)),
        "top_p": 1.0 if args.mode == "arm4_teacher_slipped" else float(cfg["generation"]["rollout"].get("top_p", 0.95)),
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "num_epochs": int(stats.get("num_epochs", 1)),
        "filter_correct_resample": bool(stats.get("filter_correct_resample")) if args.mode == "arm3_teacher_sampled" else None,
        "max_retries": int(stats["max_retries"]) if args.mode == "arm3_teacher_sampled" else None,
        "slip_mode": args.slip_mode if args.mode == "arm4_teacher_slipped" else None,
        "slip_fraction": float(args.slip_fraction) if args.mode == "arm4_teacher_slipped" else None,
        "prompt_version": prompt_version,
        "prompt_hash": prompt_hash,
        "cache_sha256": cache_sha256,
        "smoke": args.smoke,
        "source_teacher_cache_file": str(cfg["paths"]["teacher_cache_file"]),
        "source_teacher_cache_sha256": src_teacher_sha256,
        "source_teacher_cache_stats": teacher_cache_stats,
    }
    write_json(cache_out.with_suffix(".meta.json"), cache_meta)

    metrics = {
        "run_name": run_name,
        "mode": args.mode,
        "smoke": args.smoke,
        "cache_path": str(cache_out),
        "cache_sha256": cache_sha256,
        "total_rows": len(records),
        "stats": stats,
        "cache_meta": cache_meta,
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir=run_dir, meta=meta, start_epoch_sec=start_epoch)

    print("\n" + "=" * 80)
    print(f"Step 4 cache build complete: {run_name} (mode={args.mode})")
    print(f"  Rows written: {len(records)} | SHA-256: {cache_sha256[:16]}...")
    print(f"  Output file:  {cache_out}")
    print("=" * 80)


if __name__ == "__main__":
    main()
