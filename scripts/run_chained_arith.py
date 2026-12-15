#!/usr/bin/env python3
"""Step 5a Unified CLI: Chained-Arithmetic Data, Teacher Caches, Distillation, Eval & Step 6 Slips.

Modes:
  - build_splits: Generate all 6 strictly disjoint, globally deduplicated splits under outputs/<run_name>/splits/.
  - build_teacher_cache: Generate greedy teacher cache (3B base OR unmerged frozen D3 0.5B PeftModel)
      tagged with `task: chained_arith:<preset>`, logging per-k accuracy and mean token entropy.
  - train_distill: Run full-vocab GKD via `distill.trainer.run_gkd_training` with automatic `expected_task`
      isolation (forbids GSM8K smoke fallback), fixed `max_steps`, `lora_alpha == 2 * r` check, and
      support for unmerged frozen PeftModel teacher (D3).
  - eval: Evaluate any base model or LoRA adapter on `dev`, `eval`, or `eval_extrap` with BOTH
      free-running per-step scoring AND 1-pass teacher-forced scoring (`shift_gap(i) = e_free(i) - e_tf(i)`),
      plus optional held-out forward KL to the teacher on `dev` teacher text (capacity x-axis).
  - step6_teacher_slips: Step 6 chained-arithmetic half — plant +1 and +10 slips at m = k // 2
      on clean teacher chains (k in {8, 12}), run clean-prefix control + planted continuations from
      exact token IDs, classify into carries_on_from_planted / recomputes_orig / other, and score
      teacher next-token probability at `Step {m+1}: `.
  - analyze: CPU-only multi-seed paired two-level 95% CI, interaction contrast, and D3 equivalence check.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.chained_arith import (
    CHAINED_PRESETS,
    check_stage_c1b_gate,
    classify_chained_slip_continuation,
    compare_chained_arms,
    compare_interaction_contrast,
    compute_mean_token_entropy,
    compute_position_stationarity_stats,
    compute_split_fingerprint,
    default_split_specs,
    generate_chained_splits,
    plant_chained_slip,
    score_chained_response,
    score_chained_slip_teacher_probs,
    score_teacher_forced_steps_batch,
    summarize_chained_eval_records,
    task_tag_for_preset,
)
from distill.generation import generate_batched, generate_batched_from_ids, resolve_eos_token_ids
from distill.losses import chunked_lm_head_gkd_loss, compute_token_kl_from_logits
from distill.models import (
    _resolve_adapter_dir,
    load_model_for_eval,
    load_student_for_training,
    load_teacher_for_distillation,
)
from distill.prompts import compute_prompt_hash, render_prompt
from distill.trainer import (
    collate_prompt_and_response_ids,
    load_training_dataset_for_gkd,
    run_gkd_training,
    unwrap_backbone_and_head,
)
from distill.utils import (
    finalize_run_meta,
    format_run_name,
    load_config,
    prepare_run_dir,
    read_json,
    read_jsonl,
    resolve_path,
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


def _adapter_weights_sha256(adapter_dir: Path | None) -> str | None:
    if adapter_dir is None:
        return None
    for fname in ("adapter_model.safetensors", "adapter_model.bin"):
        cand = adapter_dir / fname
        if cand.exists():
            return _sha256_file(cand)
    return None


def _teacher_short_tag(cfg: dict[str, Any]) -> str:
    """Short teacher tag distinguishing D1 (3B) vs D3 (0.5B adapter) in run names (Audit #9)."""
    if cfg["models"].get("teacher_adapter_path"):
        return "td3"
    tname = str(cfg["models"].get("teacher_name", "")).lower()
    if "3b" in tname:
        return "t3b"
    if "1.5b" in tname:
        return "t1p5b"
    if "0.5b" in tname:
        return "t0p5b"
    return "tbase"


@torch.no_grad()
def _compute_token_kls_from_cached_rows(
    student: Any,
    teacher: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    device: torch.device,
    max_seq_len: int = 1024,
    chunk_size: int = 64,
) -> list[dict[str, list[float]]]:
    """Compute per-token FKL and RKL using exact cached `token_ids` when available (Audit #12)."""
    eos_ids = resolve_eos_token_ids(student, tokenizer)
    primary_eos = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else sorted(eos_ids)[0]
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else primary_eos

    p_id_lists: list[list[int]] = []
    r_id_lists: list[list[int]] = []
    for row in rows:
        p_str = render_prompt(tokenizer, row["question"], cfg)
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        saved_toks = row.get("token_ids")
        if isinstance(saved_toks, list) and saved_toks:
            r_ids = [int(t) for t in saved_toks]
        else:
            r_ids = tokenizer.encode(str(row["response"]), add_special_tokens=False)
            if not row.get("truncated", False) and (not r_ids or r_ids[-1] not in eos_ids):
                r_ids.append(primary_eos)
        p_id_lists.append(p_ids)
        r_id_lists.append(r_ids)

    collated = collate_prompt_and_response_ids(
        prompt_id_lists=p_id_lists,
        resp_id_lists=r_id_lists,
        pad_token_id=pad_id,
        eos_token_id=primary_eos,
        max_seq_len=max_seq_len,
        device=device,
    )
    input_ids = collated["input_ids"]
    attention_mask = collated["attention_mask"]
    response_mask = collated["response_mask"]

    s_backbone, s_head = unwrap_backbone_and_head(student)
    t_backbone, t_head = unwrap_backbone_and_head(teacher)
    if s_backbone is not None and s_head is not None and t_backbone is not None and t_head is not None:
        s_hidden = s_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        t_hidden = t_backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        _, fkl_mat = chunked_lm_head_gkd_loss(
            s_hidden, s_head, t_hidden, t_head, response_mask, loss_type="fkl", chunk_size=chunk_size
        )
        _, rkl_mat = chunked_lm_head_gkd_loss(
            s_hidden, s_head, t_hidden, t_head, response_mask, loss_type="rkl", chunk_size=chunk_size
        )
    else:
        s_logits = student(input_ids=input_ids, attention_mask=attention_mask).logits
        t_logits = teacher(input_ids=input_ids, attention_mask=attention_mask).logits
        fkl_mat = compute_token_kl_from_logits(s_logits, t_logits, loss_type="fkl", chunk_size=chunk_size)
        rkl_mat = compute_token_kl_from_logits(s_logits, t_logits, loss_type="rkl", chunk_size=chunk_size)

    fkl_cpu = fkl_mat.cpu().tolist()
    rkl_cpu = rkl_mat.cpu().tolist()
    mask_cpu = response_mask.cpu().tolist()
    return [
        {
            "fkl": [v for v, m in zip(fkl_cpu[b], mask_cpu[b], strict=True) if m],
            "rkl": [v for v, m in zip(rkl_cpu[b], mask_cpu[b], strict=True) if m],
        }
        for b in range(len(rows))
    ]


def _build_step6_prefix_ids(
    tokenizer: Any,
    prompt_str: str,
    row: dict[str, Any],
    spec: Any,
    planted: bool,
) -> list[int]:
    """Build exact token-ID prefix using cached teacher `token_ids` when aligned (Audit #12)."""
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    saved_toks = row.get("token_ids")
    resp = str(row.get("response", ""))
    if isinstance(saved_toks, list) and saved_toks:
        try:
            enc = tokenizer(resp, add_special_tokens=False, return_offsets_mapping=True)
            offsets = enc.get("offset_mapping")
            enc_ids = [int(t) for t in enc.get("input_ids", [])]
            if offsets and enc_ids == [int(t) for t in saved_toks[: len(enc_ids)]]:
                cut_char = spec.rhs_start if planted else spec.rhs_end
                n_tok = 0
                for tidx, (a, b) in enumerate(offsets):
                    if b <= cut_char:
                        n_tok = tidx + 1
                    elif a < cut_char:
                        # Char boundary falls inside a single token; fall back to clean re-encode
                        n_tok = -1
                        break
                    else:
                        break
                if n_tok >= 0:
                    pref_ids = [int(t) for t in saved_toks[:n_tok]]
                    if planted:
                        return prompt_ids + pref_ids + tokenizer.encode(str(spec.planted_val), add_special_tokens=False)
                    return prompt_ids + pref_ids
        except Exception:
            pass
    pref_str = spec.planted_prefix if planted else spec.clean_prefix
    return prompt_ids + tokenizer.encode(pref_str, add_special_tokens=False)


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


def _build_all_splits_from_cfg(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    c_cfg = cfg["chained"]
    preset = str(c_cfg["preset"])
    specs = default_split_specs(
        calib_per_k=int(c_cfg.get("calib_per_k", 100)),
        dev_per_k=int(c_cfg.get("dev_per_k", 200)),
        train_per_k=int(c_cfg.get("train_per_k", 500)),
        eval_per_k=int(c_cfg.get("eval_per_k", 500)),
        sft_teacher_per_k=int(c_cfg.get("sft_teacher_per_k", 1000)),
        eval_extrap_n=int(c_cfg.get("eval_extrap_n", 500)),
        lengths=[int(k) for k in c_cfg.get("lengths", [4, 8, 12, 16])],
        extrap_k=int(c_cfg.get("extrap_k", 20)),
    )
    return generate_chained_splits(
        preset=preset,
        split_specs=specs,
        base_seed=int(c_cfg.get("base_seed", 2026)),
    )


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Step 5a chained-arithmetic experiment CLI.")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "build_splits",
            "build_teacher_cache",
            "train_distill",
            "eval",
            "step6_teacher_slips",
            "analyze",
            "c1b_gate",
        ],
    )
    parser.add_argument("--config", type=str, default="configs/step5/chained_distill.yaml")
    parser.add_argument("--set", dest="set_overrides", action="append", default=[])
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Required for build_teacher_cache and eval modes (no default to prevent accidental eval leakage).",
    )
    parser.add_argument(
        "--final-report",
        action="store_true",
        help="Required explicit opt-in to evaluate on held-out reporting splits (`eval` / `eval_extrap`).",
    )
    parser.add_argument(
        "--role",
        type=str,
        default="student",
        choices=["student", "d3_teacher"],
        help="Training role for train_distill: 'student' requires split=='train'; 'd3_teacher' requires split=='sft_teacher'.",
    )
    parser.add_argument("--split-file", type=str, default=None, help="Optional pre-materialized split JSONL.")
    parser.add_argument("--teacher-cache", type=str, default=None, help="Path to teacher cache JSONL.")
    parser.add_argument(
        "--tf-reference-cache",
        type=str,
        default=None,
        help="Teacher cache on the scored split used for teacher-forced prefix scoring (Audit #2).",
    )
    parser.add_argument(
        "--allow-canonical-tf-fallback",
        action="store_true",
        help="Explicit opt-in to score adapter eval TF on canonical gold chains when --tf-reference-cache is omitted.",
    )
    parser.add_argument(
        "--teacher-cache-for-kl",
        type=str,
        default=None,
        help="Optional dev teacher cache JSONL for held-out KL-to-teacher capacity measurement in eval mode.",
    )
    parser.add_argument(
        "--allow-non-dev-cache",
        action="store_true",
        help="Explicit opt-in if using a non-dev cache for Step 6 or KL check.",
    )
    parser.add_argument("--adapter-path", type=str, default=None, help="Student LoRA adapter path for eval.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-tf", action="store_true", help="Skip 1-pass teacher-forced eval.")
    parser.add_argument("--skip-entropy", action="store_true", help="Skip teacher entropy readout in cache mode.")
    parser.add_argument(
        "--allow-nonstandard-lora-alpha",
        action="store_true",
        help="Allow lora_alpha != 2 * lora_r in train_distill.",
    )
    # Analyze & C1b gate arguments
    parser.add_argument("--off-runs", nargs="*", default=None, help="Paths to off-policy eval records.jsonl (paired seeds).")
    parser.add_argument("--on-runs", nargs="*", default=None, help="Paths to on-policy eval records.jsonl (paired seeds).")
    parser.add_argument("--arm1-is-d3", action="store_true", help="Emit D3 equivalence verdicts for arm 1.")
    parser.add_argument("--arm2-off-runs", nargs="*", default=None, help="Optional second arm (e.g. D3) off runs for DiD.")
    parser.add_argument("--arm2-on-runs", nargs="*", default=None, help="Optional second arm (e.g. D3) on runs for DiD.")
    parser.add_argument("--arm2-is-d3", action="store_true", help="Emit D3 equivalence verdicts for arm 2.")
    parser.add_argument("--r4-eval-dir", type=str, default=None, help="Stage C1b gate: r=4 off-policy dev eval dir.")
    parser.add_argument("--r64-eval-dir", type=str, default=None, help="Stage C1b gate: r=64 off-policy dev eval dir.")
    return parser.parse_known_args()


def _load_split_rows(cfg: dict[str, Any], split_name: str, split_file: str | None) -> list[dict[str, Any]]:
    preset = str(cfg["chained"]["preset"])
    expected_task = task_tag_for_preset(preset)
    if split_file:
        path = resolve_path(split_file)
        if not path.exists():
            raise FileNotFoundError(f"Split file not found: {path}")
        rows = read_jsonl(path)
        for idx, r in enumerate(rows):
            if str(r.get("task")) != expected_task:
                raise ValueError(f"Row {idx} in {path} has task={r.get('task')!r}, expected {expected_task!r}")
        return rows
    all_splits = _build_all_splits_from_cfg(cfg)
    if split_name not in all_splits:
        raise ValueError(f"Unknown split {split_name!r}; expected one of {sorted(all_splits)}")
    return all_splits[split_name]


# ---------------------------------------------------------------------------
# Mode 1: build_splits
# ---------------------------------------------------------------------------


def mode_build_splits(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    preset = str(cfg["chained"]["preset"])
    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=f"s5a_splits_{preset}",
        smoke=args.smoke,
    )
    t0 = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)

    all_splits = _build_all_splits_from_cfg(cfg)
    splits_out = run_dir / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)

    # Double-check global deduplication invariant across all splits
    seen_keys: set[tuple[int, tuple[tuple[str, int], ...]]] = set()
    manifest_splits: dict[str, Any] = {}
    for split_name, rows in all_splits.items():
        for r in rows:
            key = (int(r["start_value"]), tuple((str(op), int(val)) for op, val in r["ops"]))
            if key in seen_keys:
                raise RuntimeError(f"Duplicate problem detected across splits in {split_name}: {r['id']}")
            seen_keys.add(key)
        out_path = splits_out / f"{split_name}.jsonl"
        write_jsonl(out_path, rows)
        k_hist: dict[str, int] = {}
        for r in rows:
            k_hist[str(r["k"])] = k_hist.get(str(r["k"]), 0) + 1
        manifest_splits[split_name] = {
            "path": str(out_path),
            "count": len(rows),
            "by_k": k_hist,
            "fingerprint": compute_split_fingerprint(rows),
            "sha256": _sha256_file(out_path),
        }

    max_k = max(int(k) for k in cfg["chained"].get("lengths", [4, 8, 12, 16]))
    stationarity = compute_position_stationarity_stats(all_splits["eval"], k=max_k)
    metrics = {
        "run_name": run_name,
        "preset": preset,
        "task": task_tag_for_preset(preset),
        "total_unique_problems": len(seen_keys),
        "splits": manifest_splits,
        "eval_stationarity_k_max": stationarity,
    }
    write_json(run_dir / "manifest.json", metrics)
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir, meta, start_epoch_sec=t0)
    print(f"[build_splits] Wrote {len(seen_keys)} globally unique problems across {len(all_splits)} splits to {splits_out}")


# ---------------------------------------------------------------------------
# Mode 2: build_teacher_cache (supports base 3B OR unmerged frozen D3 PeftModel)
# ---------------------------------------------------------------------------


def mode_build_teacher_cache(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    if not args.split:
        raise ValueError("--split is required for `--mode build_teacher_cache` (e.g. --split train, dev, or sft_teacher).")
    preset = str(cfg["chained"]["preset"])
    expected_task = task_tag_for_preset(preset)
    split_name = args.split
    rows = _load_split_rows(cfg, split_name, args.split_file)
    if args.smoke:
        # Balanced small slice across k
        per_k: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            per_k.setdefault(int(r["k"]), []).append(r)
        limit_per_k = max(2, int(cfg["smoke"]["num_examples"]) // max(1, len(per_k)))
        rows = [item for k in sorted(per_k) for item in per_k[k][:limit_per_k]]

    ttag = _teacher_short_tag(cfg)
    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=f"s5a_cache_{preset}_{ttag}_{split_name}",
        smoke=args.smoke,
    )
    t0 = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)

    teacher_name = str(cfg["models"]["teacher_name"])
    teacher_adapter = cfg["models"].get("teacher_adapter_path")
    ckpt_root = cfg.get("paths", {}).get("checkpoints_dir")
    resolved_t_adapter = _resolve_adapter_dir(teacher_adapter, checkpoints_dir=ckpt_root) if teacher_adapter else None
    t_adapter_sha = _adapter_weights_sha256(resolved_t_adapter)
    model, tokenizer, device = load_model_for_eval(
        model_name=teacher_name,
        adapter_path=teacher_adapter,
        dtype_name=cfg["models"].get("dtype", "bf16"),
        quantization=cfg["models"].get("teacher_quantization", "none"),
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
        checkpoints_dir=ckpt_root,
    )

    gen_cfg = dict(cfg["generation"]["teacher_cache"])
    batch_size = int(cfg["smoke"]["batch_size"]) if args.smoke else int(gen_cfg.get("batch_size", 16))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 768))
    prompt_hash = compute_prompt_hash(cfg)

    prompts = [render_prompt(tokenizer, r["question"], cfg) for r in rows]
    samples = generate_batched(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        gen_cfg=gen_cfg,
        batch_size=batch_size,
        max_new_tokens_override=max_new_tokens,
        show_progress=True,
    )

    cache_rows: list[dict[str, Any]] = []
    eval_like_records: list[dict[str, Any]] = []
    for prob, samp in zip(rows, samples, strict=True):
        sc = score_chained_response(prob, samp.text)
        rec = {
            **prob,
            "task": expected_task,
            "split": split_name,
            "prompt_hash": prompt_hash,
            "teacher_name": teacher_name,
            "teacher_adapter_path": str(resolved_t_adapter) if resolved_t_adapter else None,
            "teacher_adapter_sha256": t_adapter_sha,
            "response": samp.text,
            "token_ids": [int(t) for t in samp.token_ids],
            "response_token_len": len(samp.token_ids),
            "truncated": bool(samp.truncated),
            "pred_answer": sc["pred_answer"],
            "strict_format_ok": sc["strict_format_ok"],
            "correct": bool(sc["final_correct"]),
            "all_steps_exact": bool(sc["all_steps_exact"]),
            "step_line_parse_rate": sc["step_line_parse_rate"],
        }
        cache_rows.append(rec)
        eval_like_records.append({**prob, **sc, "response": samp.text, "truncated": bool(samp.truncated)})

    mean_entropy: float | None = None
    if not args.skip_entropy and cache_rows:
        mean_entropy = round(
            compute_mean_token_entropy(
                model=model,
                tokenizer=tokenizer,
                prompt_strs=prompts,
                response_strs=[r["response"] for r in cache_rows],
                device=device,
                batch_size=min(batch_size, 8),
                max_seq_len=int(cfg["train"].get("max_seq_len", 1024)),
            ),
            6,
        )

    cache_path = run_dir / "cache.jsonl"
    write_jsonl(cache_path, cache_rows)
    cache_sha = _sha256_file(cache_path)
    summary = summarize_chained_eval_records(eval_like_records)

    cache_meta = {
        "run_name": run_name,
        "task": expected_task,
        "preset": preset,
        "split": split_name,
        "prompt_hash": prompt_hash,
        "cache_path": str(cache_path),
        "cache_sha256": cache_sha,
        "teacher_name": teacher_name,
        "teacher_adapter_path": str(resolved_t_adapter) if resolved_t_adapter else None,
        "teacher_adapter_sha256": t_adapter_sha,
        "num_rows": len(cache_rows),
        "truncated_count": sum(1 for r in cache_rows if r["truncated"]),
        "mean_teacher_token_entropy_nats": mean_entropy,
        "summary": summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(run_dir / "cache.meta.json", cache_meta)
    write_json(run_dir / "metrics.json", cache_meta)
    finalize_run_meta(run_dir, meta, start_epoch_sec=t0)
    print(
        f"[build_teacher_cache] {len(cache_rows)} rows written to {cache_path} | "
        f"e2e={summary['overall_end_to_end_acc']*100:.2f}% | "
        f"step_acc={summary['overall_per_step_cond_acc']*100:.2f}% | "
        f"entropy={mean_entropy} nats"
    )


# ---------------------------------------------------------------------------
# Mode 3: train_distill (reuses src/distill/trainer.py:run_gkd_training)
# ---------------------------------------------------------------------------


def _validate_train_cache_provenance(
    cfg: dict[str, Any],
    cache_path: Path,
    train_rows: list[dict[str, Any]],
    role: str,
) -> tuple[str, dict[str, int]]:
    """Audit #3: verify teacher provenance (name + adapter sha256) and role split (`train` vs `sft_teacher`)."""
    preset = str(cfg["chained"]["preset"])
    expected_split = "train" if role == "student" else "sft_teacher"
    expected_teacher = str(cfg["models"]["teacher_name"])
    teacher_adapter = cfg["models"].get("teacher_adapter_path")
    ckpt_root = cfg.get("paths", {}).get("checkpoints_dir")
    resolved_adapter = _resolve_adapter_dir(teacher_adapter, checkpoints_dir=ckpt_root) if teacher_adapter else None
    expected_adapter_sha = _adapter_weights_sha256(resolved_adapter)

    id_prefix = f"ca_{preset}_"
    split_hist: dict[str, int] = {}
    for idx, row in enumerate(train_rows):
        if not str(row.get("id", "")).startswith(id_prefix):
            raise ValueError(
                f"Row {idx} id={row.get('id')!r} does not match expected chained prefix {id_prefix!r}."
            )
        r_split = str(row.get("split", ""))
        split_hist[r_split] = split_hist.get(r_split, 0) + 1
        if r_split != expected_split:
            raise ValueError(
                f"Split mismatch for --role {role!r} at row {idx} (id={row.get('id')}): "
                f"expected split={expected_split!r}, got {r_split!r}."
            )
        # Teacher provenance check (prevent silent D1/D3 cache mix-up)
        row_tname = row.get("teacher_name")
        if row_tname is not None and str(row_tname) != expected_teacher:
            raise ValueError(
                f"Teacher cache mismatch at row {idx}: cache teacher_name={row_tname!r} != configured {expected_teacher!r}."
            )
        row_tadapt = row.get("teacher_adapter_path")
        row_tsha = row.get("teacher_adapter_sha256")
        if expected_adapter_sha is not None:
            if row_tsha is None or str(row_tsha) != expected_adapter_sha:
                raise ValueError(
                    f"Teacher adapter SHA mismatch at row {idx}: cache has {row_tsha!r}, "
                    f"configured adapter ({resolved_adapter}) has {expected_adapter_sha!r}. "
                    "Refusing to mix D1 and D3 caches!"
                )
        else:
            if row_tadapt is not None or row_tsha is not None:
                raise ValueError(
                    f"Teacher adapter mismatch at row {idx}: configured teacher has NO adapter, "
                    f"but cache was built with adapter={row_tadapt!r} (sha={row_tsha!r})."
                )

    cache_sha = _sha256_file(cache_path)
    meta_path = cache_path.with_suffix(".meta.json")
    if meta_path.exists():
        cmeta = read_json(meta_path)
        if cmeta.get("cache_sha256") and str(cmeta["cache_sha256"]) != cache_sha:
            raise ValueError(f"Cache SHA-256 mismatch vs {meta_path.name}!")
        if cmeta.get("teacher_name") and str(cmeta["teacher_name"]) != expected_teacher:
            raise ValueError(
                f"Cache meta teacher_name={cmeta['teacher_name']!r} != configured {expected_teacher!r}."
            )
        meta_sha = cmeta.get("teacher_adapter_sha256")
        if expected_adapter_sha is not None:
            if str(meta_sha) != expected_adapter_sha:
                raise ValueError(
                    f"Cache meta teacher_adapter_sha256={meta_sha!r} != configured {expected_adapter_sha!r}."
                )
        elif meta_sha is not None or cmeta.get("teacher_adapter_path") is not None:
            raise ValueError(
                f"Cache meta has teacher_adapter={cmeta.get('teacher_adapter_path')!r}, but configured teacher has none."
            )
    return cache_sha, split_hist


def mode_train_distill(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    preset = str(cfg["chained"]["preset"])
    expected_task = task_tag_for_preset(preset)
    cfg["train"]["expected_task"] = expected_task

    if args.teacher_cache:
        cfg["paths"]["teacher_cache_file"] = args.teacher_cache

    # Enforce lora_alpha == 2 * lora_r across capacity sweep r in {4, 16, 64}
    lora_r = int(cfg["lora"]["r"])
    lora_alpha = int(cfg["lora"]["lora_alpha"])
    if not args.allow_nonstandard_lora_alpha and lora_alpha != 2 * lora_r:
        raise ValueError(
            f"Expected lora.lora_alpha == 2 * lora.r ({2 * lora_r}), got r={lora_r}, lora_alpha={lora_alpha}. "
            "Pass --set lora.lora_alpha=<2*r> (or --allow-nonstandard-lora-alpha to override)."
        )

    # Strict pre-flight check: cache must exist, match expected_task, role split, and configured teacher
    cache_path = resolve_path(cfg["paths"]["teacher_cache_file"])
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing chained-arithmetic teacher cache for task={expected_task!r}: {cache_path}. "
            "Build it first via `--mode build_teacher_cache` (refusing GSM8K fallback even in --smoke)."
        )

    train_rows, cache_stats = load_training_dataset_for_gkd(cfg, smoke=args.smoke)
    cache_sha, split_hist = _validate_train_cache_provenance(
        cfg=cfg, cache_path=cache_path, train_rows=train_rows, role=args.role
    )

    policy_str = "on" if float(cfg.get("lambda_on_policy", 0.0)) >= 1.0 else "off"
    cfg["policy"] = policy_str
    ttag = _teacher_short_tag(cfg)
    role_prefix = "d3teacher" if args.role == "d3_teacher" else str(cfg.get("stage", "s5a"))
    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=f"{role_prefix}_{preset}_{ttag}_r{lora_r}_{cfg.get('loss_type', 'fkl')}_{policy_str}_s{cfg.get('seed', 42)}",
        smoke=args.smoke,
    )
    t0 = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)

    student, tokenizer, device = load_student_for_training(cfg)
    loss_type = str(cfg.get("loss_type", "fkl")).lower()
    teacher = None if loss_type == "ce" else load_teacher_for_distillation(cfg, device=device)

    metrics = run_gkd_training(
        cfg=cfg,
        student=student,
        teacher=teacher,
        tokenizer=tokenizer,
        train_rows=train_rows,
        cache_stats=cache_stats,
        run_dir=run_dir,
        run_name=run_name,
        device=device,
        smoke=args.smoke,
    )
    # Enrich metrics.json with Step 5a provenance (Audit #3/#9)
    metrics["role"] = args.role
    metrics["chained_preset"] = preset
    metrics["expected_task"] = expected_task
    metrics["lora_r"] = lora_r
    metrics["lora_alpha"] = lora_alpha
    metrics["teacher_name"] = cfg["models"]["teacher_name"]
    metrics["teacher_adapter_path"] = cfg["models"].get("teacher_adapter_path")
    metrics["teacher_cache_sha256"] = cache_sha
    metrics["train_split_histogram"] = split_hist
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir, meta, start_epoch_sec=t0)
    print(
        f"[train_distill] Completed {run_name} (role={args.role}) | steps={metrics['completed_steps']}/{metrics['target_steps']} | "
        f"loss={metrics['initial_loss']} -> {metrics['final_loss']} | adapter={metrics.get('final_adapter_path')}"
    )


# ---------------------------------------------------------------------------
# Mode 4: eval (free-running + 1-pass TF shift_gap + optional held-out KL to teacher)
# ---------------------------------------------------------------------------


def mode_eval(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    if not args.split:
        raise ValueError("--split is required for `--mode eval` (e.g. --split dev, or --split eval --final-report).")
    split_name = args.split
    if split_name in ("eval", "eval_extrap") and not args.final_report:
        raise ValueError(
            f"Refusing to evaluate on held-out reporting split {split_name!r} without --final-report! "
            "Use --split dev for development, C1b ceiling gate, and D3 teacher verification."
        )
    preset = str(cfg["chained"]["preset"])
    expected_task = task_tag_for_preset(preset)
    rows = _load_split_rows(cfg, split_name, args.split_file)
    if args.smoke:
        per_k: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            per_k.setdefault(int(r["k"]), []).append(r)
        limit_per_k = max(2, int(cfg["smoke"]["num_examples"]) // max(1, len(per_k)))
        rows = [item for k in sorted(per_k) for item in per_k[k][:limit_per_k]]

    adapter_path = args.adapter_path or cfg["models"].get("adapter_path")
    eval_model_name = str(cfg["models"].get("eval_model") or cfg["models"]["student_name"])
    ckpt_root = cfg.get("paths", {}).get("checkpoints_dir")
    ttag = _teacher_short_tag(cfg)
    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=f"s5a_eval_{preset}_{ttag}_{split_name}",
        smoke=args.smoke,
    )
    t0 = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)

    model, tokenizer, device = load_model_for_eval(
        model_name=eval_model_name,
        adapter_path=adapter_path,
        dtype_name=cfg["models"].get("dtype", "bf16"),
        quantization="none",
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
        checkpoints_dir=ckpt_root,
    )

    gen_cfg = dict(cfg["generation"]["eval"])
    batch_size = int(cfg["smoke"]["batch_size"]) if args.smoke else int(gen_cfg.get("batch_size", 16))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 768))
    prompts = [render_prompt(tokenizer, r["question"], cfg) for r in rows]

    samples = generate_batched(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        gen_cfg=gen_cfg,
        batch_size=batch_size,
        max_new_tokens_override=max_new_tokens,
        show_progress=True,
    )

    # Audit #2: load teacher's own exact chains on scored split for teacher-forced prefix scoring
    tf_ref_responses: list[str | None] | None = None
    tf_ref_cache_file: str | None = None
    if not args.skip_tf and adapter_path and not args.tf_reference_cache and not args.allow_canonical_tf_fallback:
        raise ValueError(
            "Evaluating a trained adapter without --tf-reference-cache would silently fall back to canonical gold "
            "prefixes for teacher-forced scoring. Pass --tf-reference-cache <teacher_cache_on_same_split.jsonl> "
            "(or pass --allow-canonical-tf-fallback / --skip-tf explicitly)."
        )
    if not args.skip_tf and args.tf_reference_cache:
        tf_path = resolve_path(args.tf_reference_cache)
        if not tf_path.exists():
            raise FileNotFoundError(f"Missing --tf-reference-cache file: {tf_path}")
        tf_ref_cache_file = str(tf_path)
        tf_rows = read_jsonl(tf_path)
        ref_by_id: dict[str, str] = {}
        for idx, r in enumerate(tf_rows):
            if str(r.get("task")) != expected_task:
                raise ValueError(f"TF reference cache row {idx} task={r.get('task')!r} != {expected_task!r}")
            if str(r.get("split", "")) != split_name:
                raise ValueError(
                    f"TF reference cache row {idx} split={r.get('split')!r} != eval split {split_name!r}."
                )
            if bool(r.get("all_steps_exact")):
                ref_by_id[str(r["id"])] = str(r["response"])
        tf_ref_responses = [ref_by_id.get(str(p["id"])) for p in rows]

    tf_scores = None
    if not args.skip_tf:
        tf_scores = score_teacher_forced_steps_batch(
            model=model,
            tokenizer=tokenizer,
            problems=rows,
            cfg=cfg,
            device=device,
            batch_size=min(batch_size, 8),
            reference_responses=tf_ref_responses,
        )

    records: list[dict[str, Any]] = []
    for idx, (prob, samp) in enumerate(zip(rows, samples, strict=True)):
        sc = score_chained_response(prob, samp.text)
        rec: dict[str, Any] = {
            "id": prob["id"],
            "task": expected_task,
            "preset": preset,
            "split": split_name,
            "k": prob["k"],
            "gold_answer": prob["gold_answer"],
            "response": samp.text,
            "response_token_len": len(samp.token_ids),
            "truncated": bool(samp.truncated),
            **sc,
        }
        if tf_scores is not None:
            rec.update(tf_scores[idx])
        records.append(rec)

    summary = summarize_chained_eval_records(records)

    # Optional empirical capacity check: held-out forward KL to teacher on dev teacher text (Audit #12 & #15)
    heldout_kl_to_teacher: dict[str, Any] | None = None
    if args.teacher_cache_for_kl:
        kl_cache_path = resolve_path(args.teacher_cache_for_kl)
        if not kl_cache_path.exists():
            raise FileNotFoundError(f"Missing --teacher-cache-for-kl file: {kl_cache_path}")
        kl_rows = read_jsonl(kl_cache_path)
        if args.smoke:
            kl_rows = kl_rows[: int(cfg["smoke"]["num_examples"])]
        kl_split_hist: dict[str, int] = {}
        for idx, r in enumerate(kl_rows):
            if str(r.get("task")) != expected_task:
                raise ValueError(f"KL cache row {idx} task={r.get('task')!r} != expected {expected_task!r}")
            rs = str(r.get("split", ""))
            kl_split_hist[rs] = kl_split_hist.get(rs, 0) + 1
            if not args.allow_non_dev_cache and rs != "dev":
                raise ValueError(
                    f"KL cache row {idx} (id={r.get('id')}) has split={rs!r}; expected 'dev' for held-out KL "
                    "(pass --allow-non-dev-cache to override)."
                )

        teacher = load_teacher_for_distillation(cfg, device=device)
        kl_bsz = min(4, batch_size)
        max_seq_len = int(cfg["train"].get("max_seq_len", 1024))
        kl_chunk = int(cfg["train"].get("kl_chunk_size", 64))
        fkl_by_k: dict[int, list[float]] = {}
        rkl_by_k: dict[int, list[float]] = {}
        all_fkl: list[float] = []
        all_rkl: list[float] = []

        for start in range(0, len(kl_rows), kl_bsz):
            sub = kl_rows[start : start + kl_bsz]
            batch_kls = _compute_token_kls_from_cached_rows(
                student=model,
                teacher=teacher,
                tokenizer=tokenizer,
                rows=sub,
                cfg=cfg,
                device=device,
                max_seq_len=max_seq_len,
                chunk_size=kl_chunk,
            )
            for row, kl_d in zip(sub, batch_kls, strict=True):
                if kl_d["fkl"]:
                    mf = float(np.mean(kl_d["fkl"]))
                    mr = float(np.mean(kl_d["rkl"]))
                    all_fkl.append(mf)
                    all_rkl.append(mr)
                    fkl_by_k.setdefault(int(row["k"]), []).append(mf)
                    rkl_by_k.setdefault(int(row["k"]), []).append(mr)

        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        heldout_kl_to_teacher = {
            "kl_cache_file": str(kl_cache_path),
            "kl_cache_split_histogram": kl_split_hist,
            "n_examples": len(all_fkl),
            "teacher_name": cfg["models"]["teacher_name"],
            "teacher_adapter_path": cfg["models"].get("teacher_adapter_path"),
            "mean_fkl_nats": round(float(np.mean(all_fkl)), 6) if all_fkl else None,
            "mean_rkl_nats": round(float(np.mean(all_rkl)), 6) if all_rkl else None,
            "by_k": {
                str(k): {
                    "n": len(fkl_by_k[k]),
                    "mean_fkl_nats": round(float(np.mean(fkl_by_k[k])), 6),
                    "mean_rkl_nats": round(float(np.mean(rkl_by_k[k])), 6),
                }
                for k in sorted(fkl_by_k)
            },
        }

    write_jsonl(run_dir / "records.jsonl", records)
    metrics = {
        "run_name": run_name,
        "stage": cfg.get("stage", "s5a"),
        "task": expected_task,
        "preset": preset,
        "split": split_name,
        "smoke": bool(args.smoke),
        "eval_model": eval_model_name,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "tf_reference_cache": tf_ref_cache_file,
        "prompt_hash": compute_prompt_hash(cfg),
        "summary": summary,
        "heldout_kl_to_teacher": heldout_kl_to_teacher,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir, meta, start_epoch_sec=t0)
    print(
        f"[eval] {run_name} ({split_name}) | e2e={summary['overall_end_to_end_acc']*100:.2f}% | "
        f"step_acc={summary['overall_per_step_cond_acc']*100:.2f}% | "
        f"heldout_fkl={heldout_kl_to_teacher['mean_fkl_nats'] if heldout_kl_to_teacher else None}"
    )


# ---------------------------------------------------------------------------
# Mode 5: step6_teacher_slips (Chained-Arithmetic half of Step 6)
# ---------------------------------------------------------------------------


def mode_step6_teacher_slips(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    preset = str(cfg["chained"]["preset"])
    expected_task = task_tag_for_preset(preset)
    if not args.teacher_cache:
        raise ValueError("--teacher-cache is required for `--mode step6_teacher_slips` (use dev teacher cache).")
    cache_path = resolve_path(args.teacher_cache)
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing teacher cache for Step 6: {cache_path}")

    raw_rows = read_jsonl(cache_path)
    split_hist: dict[str, int] = {}
    for idx, r in enumerate(raw_rows):
        rs = str(r.get("split", ""))
        split_hist[rs] = split_hist.get(rs, 0) + 1
        if not args.allow_non_dev_cache and rs != "dev":
            raise ValueError(
                f"Step 6 teacher cache row {idx} (id={r.get('id')}) has split={rs!r}; expected 'dev' "
                "(pass --allow-non-dev-cache to override)."
            )
    target_ks = {int(k) for k in cfg["chained"].get("step6_lengths", [8, 12])}
    deltas = [int(d) for d in cfg["chained"].get("step6_deltas", [1, 10])]
    eligible_rows = [
        r for r in raw_rows
        if str(r.get("task")) == expected_task
        and int(r.get("k", 0)) in target_ks
        and bool(r.get("correct"))
        and bool(r.get("all_steps_exact"))
    ]
    if args.smoke:
        eligible_rows = eligible_rows[: max(4, int(cfg["smoke"]["num_examples"]))]
    if not eligible_rows:
        raise ValueError(f"No exact teacher chains found for k in {sorted(target_ks)} in {cache_path}")

    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=f"s6_chained_{preset}",
        smoke=args.smoke,
    )
    t0 = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)

    teacher_name = str(cfg["models"]["teacher_name"])
    teacher_adapter = cfg["models"].get("teacher_adapter_path")
    ckpt_root = cfg.get("paths", {}).get("checkpoints_dir")
    model, tokenizer, device = load_model_for_eval(
        model_name=teacher_name,
        adapter_path=teacher_adapter,
        dtype_name=cfg["models"].get("dtype", "bf16"),
        quantization=cfg["models"].get("teacher_quantization", "none"),
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
        checkpoints_dir=ckpt_root,
    )

    gen_cfg = dict(cfg["generation"]["eval"])
    batch_size = int(cfg["smoke"]["batch_size"]) if args.smoke else int(gen_cfg.get("batch_size", 16))
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 512))

    # Build clean-prefix controls once per problem (same m = k // 2 across deltas)
    clean_specs = []
    clean_rows = []
    for row in eligible_rows:
        sp = plant_chained_slip(row, str(row["response"]), slip_delta=deltas[0])
        if sp is not None:
            clean_specs.append(sp)
            clean_rows.append(row)

    clean_prompt_strs = [render_prompt(tokenizer, r["question"], cfg) for r in clean_rows]
    clean_id_inputs = [
        _build_step6_prefix_ids(tokenizer, p_str, row, sp, planted=False)
        for p_str, row, sp in zip(clean_prompt_strs, clean_rows, clean_specs, strict=True)
    ]
    clean_conts = generate_batched_from_ids(
        model=model,
        tokenizer=tokenizer,
        input_id_lists=clean_id_inputs,
        gen_cfg=gen_cfg,
        batch_size=batch_size,
        max_new_tokens_override=max_new_tokens,
        show_progress=True,
    )
    clean_ok_flags: list[bool] = []
    for row, sp, cont in zip(clean_rows, clean_specs, clean_conts, strict=True):
        sc = score_chained_response(row, sp.clean_prefix + cont.text)
        clean_ok_flags.append(bool(sc["final_correct"]))

    all_slip_records: list[dict[str, Any]] = []
    delta_summaries: dict[str, Any] = {}

    for delta in deltas:
        specs_d = []
        rows_d = []
        pstrs_d = []
        for row, p_str in zip(clean_rows, clean_prompt_strs, strict=True):
            sp = plant_chained_slip(row, str(row["response"]), slip_delta=delta)
            if sp is not None:
                specs_d.append(sp)
                rows_d.append(row)
                pstrs_d.append(p_str)

        planted_id_inputs = [
            _build_step6_prefix_ids(tokenizer, p_str, row, sp, planted=True)
            for p_str, row, sp in zip(pstrs_d, rows_d, specs_d, strict=True)
        ]
        planted_conts = generate_batched_from_ids(
            model=model,
            tokenizer=tokenizer,
            input_id_lists=planted_id_inputs,
            gen_cfg=gen_cfg,
            batch_size=batch_size,
            max_new_tokens_override=max_new_tokens,
            show_progress=True,
        )

        rec_d: list[dict[str, Any]] = []
        for row, p_str, sp, cont in zip(rows_d, pstrs_d, specs_d, planted_conts, strict=True):
            cls = classify_chained_slip_continuation(sp, cont.text)
            prob_readout = score_chained_slip_teacher_probs(
                teacher=model,
                tokenizer=tokenizer,
                prompt_str=p_str,
                spec=sp,
                device=device,
            )
            rec = {
                "id": sp.problem_id,
                "k": sp.k,
                "slip_step": sp.slip_step,
                "requested_delta": sp.requested_delta,
                "slip_delta": sp.slip_delta,
                "orig_val": sp.orig_val,
                "planted_val": sp.planted_val,
                "planted_in_range": sp.planted_in_range,
                "sep_matches_canonical": sp.sep_matches_canonical,
                "gold_final_answer": sp.gold_final_answer,
                "carried_final_answer": sp.carried_final_answer,
                "continuation": cont.text,
                "truncated": bool(cont.truncated),
                **cls,
                "teacher_step_m1_probs": prob_readout,
            }
            rec_d.append(rec)
            all_slip_records.append(rec)

        p_orig_vals = [
            r["teacher_step_m1_probs"]["prob_orig"]
            for r in rec_d
            if r["teacher_step_m1_probs"] is not None
        ]
        p_plant_vals = [
            r["teacher_step_m1_probs"]["prob_planted"]
            for r in rec_d
            if r["teacher_step_m1_probs"] is not None
        ]
        delta_summaries[f"delta_{delta:+d}"] = {
            "slip_delta": delta,
            "n": len(rec_d),
            "planted_in_range_rate": round(float(np.mean([1.0 if r["planted_in_range"] else 0.0 for r in rec_d])), 6) if rec_d else 0.0,
            "sep_matches_canonical_rate": round(float(np.mean([1.0 if r["sep_matches_canonical"] else 0.0 for r in rec_d])), 6) if rec_d else 0.0,
            "carries_on_from_planted": _bootstrap_rate_ci([r["outcome"] == "carries_on_from_planted" for r in rec_d]),
            "recomputes_orig": _bootstrap_rate_ci([r["outcome"] == "recomputes_orig" for r in rec_d]),
            "other": _bootstrap_rate_ci([r["outcome"] == "other" for r in rec_d]),
            "step_m1_uses_planted": _bootstrap_rate_ci([bool(r["step_m1_uses_planted"]) for r in rec_d]),
            "step_m1_uses_orig": _bootstrap_rate_ci([bool(r["step_m1_uses_orig"]) for r in rec_d]),
            "mean_prob_orig_at_step_m1": round(float(np.mean(p_orig_vals)), 6) if p_orig_vals else None,
            "mean_prob_planted_at_step_m1": round(float(np.mean(p_plant_vals)), 6) if p_plant_vals else None,
            "by_k": {
                str(kv): {
                    "n": sum(1 for r in rec_d if r["k"] == kv),
                    "carries_on_rate": round(
                        float(np.mean([1.0 if r["outcome"] == "carries_on_from_planted" else 0.0 for r in rec_d if r["k"] == kv])),
                        6,
                    ),
                    "recomputes_orig_rate": round(
                        float(np.mean([1.0 if r["outcome"] == "recomputes_orig" else 0.0 for r in rec_d if r["k"] == kv])),
                        6,
                    ),
                    "other_rate": round(
                        float(np.mean([1.0 if r["outcome"] == "other" else 0.0 for r in rec_d if r["k"] == kv])),
                        6,
                    ),
                }
                for kv in sorted({r["k"] for r in rec_d})
            },
        }

    write_jsonl(run_dir / "records.jsonl", all_slip_records)
    metrics = {
        "run_name": run_name,
        "stage": "step6_chained_arith",
        "task": expected_task,
        "preset": preset,
        "teacher_name": teacher_name,
        "teacher_adapter_path": str(teacher_adapter) if teacher_adapter else None,
        "source_teacher_cache": str(cache_path),
        "source_cache_split_histogram": split_hist,
        "interpretation_note": (
            "On chained arithmetic, `carries_on_from_planted` is the locally correct Markov step "
            "(unlike GSM8K where recovery to original gold is desired). `teacher_step_m1_probs` "
            "measures the exact FKL training signal at Step m+1."
        ),
        "clean_prefix_control": _bootstrap_rate_ci(clean_ok_flags),
        "by_delta": delta_summaries,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir, meta, start_epoch_sec=t0)
    print(f"[step6_teacher_slips] Clean control={metrics['clean_prefix_control']['rate']*100:.1f}%")
    for k_d, dsum in delta_summaries.items():
        print(
            f"  {k_d}: carries_on={dsum['carries_on_from_planted']['rate']*100:.1f}% | "
            f"recomputes={dsum['recomputes_orig']['rate']*100:.1f}% | "
            f"other={dsum['other']['rate']*100:.1f}% | "
            f"P(planted)={dsum['mean_prob_planted_at_step_m1']} vs P(orig)={dsum['mean_prob_orig_at_step_m1']}"
        )


# ---------------------------------------------------------------------------
# Mode 6: analyze (CPU-only multi-seed paired two-level CIs & D3 equivalence)
# ---------------------------------------------------------------------------


def mode_analyze(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    if not args.off_runs or not args.on_runs:
        raise ValueError("--off-runs and --on-runs are required for `--mode analyze`.")
    off_runs = [read_jsonl(resolve_path(p)) for p in args.off_runs]
    on_runs = [read_jsonl(resolve_path(p)) for p in args.on_runs]

    c_cfg = cfg["chained"]
    e2e_m = float(c_cfg.get("d3_e2e_margin", 0.02))
    step_m = float(c_cfg.get("d3_step_margin", 0.003))
    slope_m = float(c_cfg.get("d3_slope_margin", 0.003))
    res: dict[str, Any] = {
        "arm1_comparison": compare_chained_arms(
            off_seed_runs=off_runs,
            on_seed_runs=on_runs,
            is_d3_arm=bool(args.arm1_is_d3),
            d3_e2e_margin=e2e_m,
            d3_step_margin=step_m,
            d3_slope_margin=slope_m,
        )
    }
    if args.arm2_off_runs and args.arm2_on_runs:
        a2_off = [read_jsonl(resolve_path(p)) for p in args.arm2_off_runs]
        a2_on = [read_jsonl(resolve_path(p)) for p in args.arm2_on_runs]
        res["arm2_comparison"] = compare_chained_arms(
            off_seed_runs=a2_off,
            on_seed_runs=a2_on,
            is_d3_arm=bool(args.arm2_is_d3),
            d3_e2e_margin=e2e_m,
            d3_step_margin=step_m,
            d3_slope_margin=slope_m,
        )
        res["interaction_contrast_arm1_minus_arm2"] = compare_interaction_contrast(
            arm1_off_runs=off_runs,
            arm1_on_runs=on_runs,
            arm2_off_runs=a2_off,
            arm2_on_runs=a2_on,
        )

    if args.run_name:
        t0 = time.time()
        meta = start_run_meta(run_name=args.run_name, cfg=cfg, smoke=args.smoke)
        run_dir = prepare_run_dir(cfg, run_name=args.run_name)
        write_json(run_dir / "metrics.json", res)
        finalize_run_meta(run_dir, meta, start_epoch_sec=t0)
        print(f"[analyze] Wrote analysis to {run_dir / 'metrics.json'}")
    else:
        import json
        print(json.dumps(res, indent=2))


def mode_c1b_gate(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Programmatic Stage C1b trained ceiling gate (r=4 vs r=64 off-policy on dev)."""
    if not args.r4_eval_dir or not args.r64_eval_dir:
        raise ValueError("--r4-eval-dir and --r64-eval-dir are required for `--mode c1b_gate`.")
    d4 = resolve_path(args.r4_eval_dir)
    d64 = resolve_path(args.r64_eval_dir)
    r4_recs = read_jsonl(d4 / "records.jsonl")
    r64_recs = read_jsonl(d64 / "records.jsonl")
    m4 = read_json(d4 / "metrics.json") if (d4 / "metrics.json").exists() else {}
    m64 = read_json(d64 / "metrics.json") if (d64 / "metrics.json").exists() else {}
    kl4 = (m4.get("heldout_kl_to_teacher") or {}).get("mean_fkl_nats")
    kl64 = (m64.get("heldout_kl_to_teacher") or {}).get("mean_fkl_nats")
    verdict = check_stage_c1b_gate(r4_recs, r64_recs, r4_dev_fkl=kl4, r64_dev_fkl=kl64)
    if args.run_name:
        t0 = time.time()
        meta = start_run_meta(run_name=args.run_name, cfg=cfg, smoke=args.smoke)
        run_dir = prepare_run_dir(cfg, run_name=args.run_name)
        write_json(run_dir / "metrics.json", verdict)
        finalize_run_meta(run_dir, meta, start_epoch_sec=t0)
        print(f"[c1b_gate] Wrote verdict to {run_dir / 'metrics.json'}")
    else:
        import json
        print(json.dumps(verdict, indent=2))


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(args.config, set_overrides=args.set_overrides, unknown_cli_args=unknown)
    set_seed(int(cfg.get("seed", 42)))

    if args.mode == "build_splits":
        mode_build_splits(cfg, args)
    elif args.mode == "build_teacher_cache":
        mode_build_teacher_cache(cfg, args)
    elif args.mode == "train_distill":
        mode_train_distill(cfg, args)
    elif args.mode == "eval":
        mode_eval(cfg, args)
    elif args.mode == "step6_teacher_slips":
        mode_step6_teacher_slips(cfg, args)
    elif args.mode == "analyze":
        mode_analyze(cfg, args)
    elif args.mode == "c1b_gate":
        mode_c1b_gate(cfg, args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
