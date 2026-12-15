#!/usr/bin/env python3
"""Step 6 (Item 7, Eval-Only): Teacher Behaviour After REAL Student Mistakes on GSM8K dev_500.

Takes wrong `0.5B fkl_off` solutions on `dev_500` (verified strictly against `data/splits/dev_500_ids.json`,
restricted to problems where frozen `3B` succeeds on `dev_500`), scans pre-`\\boxed{}` equations in a
SINGLE forward pass, and stops at the FIRST equation failing either:
  1. `not eq.is_valid` (`arith_slip`: LHS != RHS), OR
  2. normalized RHS absent from the union of GSM8K gold `<<...=val>>` intermediate values, gold answer,
     and `3B` correct solution equation RHS values (`reasoning_divergent_step`).

Evaluates frozen `3B` greedy continuation from exact token IDs (`prompt_ids + prefix_ids`) on:
  - **Primary same-problem clean-prefix control (`pre_error_control`):** the exact same wrong student
    solution cut right BEFORE the first wrong equation (`student_response[:eq.span_start]`), verifying
    that `3B` solves the problem cleanly from the student's prefix just before the mistake.
  - **Post-error continuation (`post_error`):** the exact same student solution cut right AFTER the
    first wrong equation's RHS (`student_response[:eq.rhs_end]`).

Reports both `all_real_student_mistakes` and `strictly_intermediate_only` (`eq_index < num_pre_boxed_eqs - 1`),
plus splits by `arith_slip` vs `reasoning_divergent_step`.
"""

from __future__ import annotations

import argparse
import json
import re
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
from distill.prompts import (
    answers_match,
    compute_prompt_hash,
    extract_predicted_answer,
    normalize_number,
    render_prompt,
)
from distill.slips import (
    extract_standalone_numbers,
    parse_latex_equations,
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

_GOLD_CALC_RE = re.compile(r"<<[^=<>]+=\s*([^<>]+)>>")
_SELF_CORRECTION_RE = re.compile(
    r"\b(?:wait|actually|sorry|mistake|error|incorrect|wrong|recalculate|recheck|let(?:'s| us) re|correction|oops|instead)\b",
    flags=re.IGNORECASE,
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


def extract_gold_and_teacher_values(gold_solution_text: str, teacher_row: dict[str, Any]) -> set[str]:
    """Union of normalized intermediate values from GSM8K `<<...=val>>`, gold answer, and 3B equations."""
    vals: set[str] = set()
    for m in _GOLD_CALC_RE.finditer(gold_solution_text or ""):
        n = normalize_number(m.group(1))
        if n is not None:
            vals.add(n)
    for eq in parse_latex_equations(str(teacher_row.get("response", ""))):
        n = normalize_number(eq.rhs_raw)
        if n is not None:
            vals.add(n)
    gn = normalize_number(str(teacher_row.get("gold_answer", "")))
    if gn is not None:
        vals.add(gn)
    return vals


def find_first_wrong_student_step(
    student_response: str,
    valid_target_values: set[str],
) -> dict[str, Any] | None:
    """Single-pass forward scan of pre-`\\boxed{}` equations; stops at the FIRST wrong equation.

    Returns both `pre_error_prefix` (just before `eq.span_start` — same-problem clean control)
    and `post_error_prefix` (just after `eq.rhs_end`).
    """
    boxed_idx = student_response.find("\\boxed")
    cutoff = boxed_idx if boxed_idx != -1 else len(student_response)
    pre_boxed = student_response[:cutoff]

    eqs = [eq for eq in parse_latex_equations(pre_boxed) if eq.rhs_end <= cutoff]
    if not eqs:
        return None

    for idx, eq in enumerate(eqs):
        rn = normalize_number(eq.rhs_raw)
        if not eq.is_valid:
            err_type = "arith_slip"
        elif rn is not None and rn not in valid_target_values:
            err_type = "reasoning_divergent_step"
        else:
            continue
        return {
            "error_type": err_type,
            "eq_index": idx,
            "num_pre_boxed_eqs": len(eqs),
            "is_strictly_intermediate": idx < len(eqs) - 1,
            "pre_cut_char_idx": int(eq.span_start),
            "post_cut_char_idx": int(eq.rhs_end),
            "pre_error_prefix": student_response[: eq.span_start],
            "post_error_prefix": student_response[: eq.rhs_end],
            "wrong_rhs_raw": eq.rhs_raw,
            "wrong_rhs_norm": rn,
            "wrong_eq_text": eq.raw_text,
        }

    return None


def validate_dev_split_ids(
    rows: list[dict[str, Any]],
    dev_ids_path: Path,
    label: str,
    eval_path: Path | None = None,
    expected_prompt_hash: str | None = None,
) -> None:
    """Hard guard ensuring every row belongs to `data/splits/dev_500_ids.json` and prompt_hash matches."""
    allowed = set(json.loads(dev_ids_path.read_text(encoding="utf-8"))["ids"])
    bad = [str(r.get("id")) for r in rows if str(r.get("id")) not in allowed]
    if bad:
        raise ValueError(
            f"{label} contains {len(bad)} non-dev_500 IDs (first 3: {bad[:3]}); "
            "refusing to run Step 6 outside dev_500."
        )
    if eval_path is not None and expected_prompt_hash:
        meta_p = eval_path.parent / "meta.json"
        if meta_p.exists():
            meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
            got_hash = meta_obj.get("prompt_hash")
            if got_hash and got_hash != expected_prompt_hash:
                raise ValueError(
                    f"{label} prompt_hash mismatch: got {got_hash!r}, expected {expected_prompt_hash!r}."
                )


def _run_prefix_continuations(
    model: Any,
    tokenizer: Any,
    cfg: dict[str, Any],
    items: list[tuple[dict[str, Any], str]],
    batch_size: int,
    max_total_resp_tokens: int,
    desc: str,
) -> list[tuple[str, bool, int]]:
    if not items:
        return []
    input_id_lists: list[list[int]] = []
    rem_caps: list[int] = []
    max_rem = 64
    for row, prefix_text in items:
        p_ids = tokenizer.encode(render_prompt(tokenizer, row["question"], cfg), add_special_tokens=False)
        pref_ids = tokenizer.encode(prefix_text, add_special_tokens=False) if prefix_text else []
        rem = max(64, max_total_resp_tokens - len(pref_ids))
        rem_caps.append(rem)
        max_rem = max(max_rem, rem)
        input_id_lists.append(p_ids + pref_ids)

    gen_cfg = dict(cfg["generation"]["eval"])
    gen_cfg["do_sample"] = False
    gen_cfg["temperature"] = 0.0
    gen_cfg["top_p"] = 1.0
    gen_cfg["max_new_tokens"] = max_rem

    gens = generate_batched_from_ids(
        model=model,
        tokenizer=tokenizer,
        input_id_lists=input_id_lists,
        gen_cfg=gen_cfg,
        batch_size=batch_size,
        max_new_tokens_override=max_rem,
        desc=desc,
    )
    out: list[tuple[str, bool, int]] = []
    for g, cap in zip(gens, rem_caps, strict=True):
        if len(g.token_ids) > cap:
            trimmed_ids = g.token_ids[:cap]
            txt = tokenizer.decode(trimmed_ids, skip_special_tokens=True)
            out.append((txt, True, cap))
        else:
            out.append((g.text, bool(g.truncated), int(g.response_token_len)))
    return out


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Step 6 (Eval-Only): 3B teacher continuations on real 0.5B fkl_off mistakes (dev_500)."
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--set", dest="set_overrides", action="append", default=[])
    parser.add_argument(
        "--student-eval",
        type=str,
        default="outputs/s3_0.5b_fkl_off_lr2e4_e3_s42_261206-1035_dev500_eval/eval.jsonl",
        help="0.5B fkl_off dev_500 eval JSONL.",
    )
    parser.add_argument(
        "--teacher-eval",
        type=str,
        default="outputs/base_3b_v2_boxed_dev500_261206/eval.jsonl",
        help="3B base dev_500 eval JSONL (restricts to problems 3B solves).",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Smoke run on 20 eligible wrong examples.")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_known_args()


def _summarize_subset(recs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(recs),
        "recovered_gold": _bootstrap_rate_ci([bool(r["recovered_gold"]) for r in recs]),
        "carried_on_wrong": _bootstrap_rate_ci([bool(r["carried_on_wrong"]) for r in recs]),
        "pre_error_control_acc": _bootstrap_rate_ci([bool(r["pre_error_control_correct"]) for r in recs]),
        "uses_wrong_val_downstream": _bootstrap_rate_ci([bool(r["uses_wrong_val_downstream"]) for r in recs]),
        "matches_student_wrong_answer": _bootstrap_rate_ci([bool(r["matches_student_wrong_answer"]) for r in recs]),
        "explicit_self_correction": _bootstrap_rate_ci([bool(r["explicit_self_correction"]) for r in recs]),
        "truncated_rate": round(sum(1 for r in recs if r["truncated"]) / max(1, len(recs)), 6),
    }


def main() -> None:
    from datasets import load_dataset

    args, unknown = parse_args()
    cfg = load_config(config_path=args.config, set_overrides=args.set_overrides, unknown_cli_args=unknown)
    set_seed(int(cfg.get("seed", 42)))

    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag="s6_teacher_3b_real_student_errors_dev500",
        smoke=args.smoke,
    )
    t0 = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)

    dev_ids_path = resolve_path(cfg["paths"]["dev_split_file"])
    student_eval_path = resolve_path(args.student_eval)
    teacher_eval_path = resolve_path(args.teacher_eval)
    expected_phash = compute_prompt_hash(cfg)
    student_rows = read_jsonl(student_eval_path)
    teacher_rows = read_jsonl(teacher_eval_path)
    validate_dev_split_ids(
        student_rows, dev_ids_path, label="student_eval", eval_path=student_eval_path, expected_prompt_hash=expected_phash
    )
    validate_dev_split_ids(
        teacher_rows, dev_ids_path, label="teacher_eval", eval_path=teacher_eval_path, expected_prompt_hash=expected_phash
    )
    teacher_by_id = {str(r["id"]): r for r in teacher_rows}

    ds_train = load_dataset(cfg["data"]["dataset_name"], cfg["data"]["dataset_config"], split="train")
    gold_sol_by_id = {f"train_{i:04d}": str(ds_train[i]["answer"]) for i in range(len(ds_train))}

    wrong_cases: list[tuple[dict[str, Any], dict[str, Any]]] = []
    wrong_total_3b_ok = 0

    for sr in student_rows:
        pid = str(sr["id"])
        tr = teacher_by_id.get(pid)
        if tr is None or not bool(tr.get("correct")):
            continue
        if not bool(sr.get("correct")):
            wrong_total_3b_ok += 1
            gvals = extract_gold_and_teacher_values(gold_sol_by_id.get(pid, ""), tr)
            cut = find_first_wrong_student_step(str(sr.get("response", "")), gvals)
            if cut is not None:
                wrong_cases.append((sr, cut))

    if args.smoke:
        wrong_cases = wrong_cases[: int(cfg["smoke"]["num_examples"])]

    batch_size = int(args.batch_size or cfg["generation"]["eval"]["batch_size"])
    max_total_tok = int(cfg["generation"]["eval"]["max_new_tokens"])
    teacher_name = cfg["models"]["teacher_name"]
    model, tokenizer, _device = load_model_for_eval(
        model_name=teacher_name,
        adapter_path=None,
        dtype_name=cfg["models"]["dtype"],
        quantization=cfg["models"].get("teacher_quantization", "none"),
        attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
    )

    # 1. Primary same-problem clean-prefix control (cut JUST BEFORE the first wrong equation)
    pre_outs = _run_prefix_continuations(
        model,
        tokenizer,
        cfg,
        [(sr, cut["pre_error_prefix"]) for sr, cut in wrong_cases],
        batch_size=batch_size,
        max_total_resp_tokens=max_total_tok,
        desc="Step6-RealErr SameProbPreControl",
    )

    # 2. Post-error continuation (cut JUST AFTER the first wrong equation's RHS)
    post_outs = _run_prefix_continuations(
        model,
        tokenizer,
        cfg,
        [(sr, cut["post_error_prefix"]) for sr, cut in wrong_cases],
        batch_size=batch_size,
        max_total_resp_tokens=max_total_tok,
        desc="Step6-RealErr PostError",
    )

    records: list[dict[str, Any]] = []
    for (sr, cut), (pre_cont, pre_trunc, pre_ntok), (post_cont, post_trunc, post_ntok) in zip(
        wrong_cases, pre_outs, post_outs, strict=True
    ):
        pre_full = cut["pre_error_prefix"] + pre_cont
        pre_ext = extract_predicted_answer(pre_full)
        pre_ok = answers_match(pre_ext.pred_answer, str(sr["gold_answer"]))

        post_full = cut["post_error_prefix"] + post_cont
        post_ext = extract_predicted_answer(post_full)
        recov = answers_match(post_ext.pred_answer, str(sr["gold_answer"]))
        carried = not recov
        wrong_val = cut["wrong_rhs_norm"]
        uses_wrong_val = bool(wrong_val is not None and wrong_val in extract_standalone_numbers(post_cont))
        matches_stud = bool(
            sr.get("pred_answer") is not None
            and post_ext.pred_answer is not None
            and answers_match(post_ext.pred_answer, str(sr["pred_answer"]))
        )
        explicit_corr = bool(_SELF_CORRECTION_RE.search(post_cont))

        records.append(
            {
                "id": sr["id"],
                "gold_answer": sr["gold_answer"],
                "student_pred_answer": sr.get("pred_answer"),
                "error_type": cut["error_type"],
                "eq_index": cut["eq_index"],
                "num_pre_boxed_eqs": cut["num_pre_boxed_eqs"],
                "is_strictly_intermediate": cut["is_strictly_intermediate"],
                "wrong_eq_text": cut["wrong_eq_text"],
                "wrong_rhs_norm": wrong_val,
                "pre_error_control_pred": pre_ext.pred_answer,
                "pre_error_control_correct": bool(pre_ok),
                "pre_error_truncated": bool(pre_trunc),
                "pre_cont_tokens": int(pre_ntok),
                "teacher_pred_answer": post_ext.pred_answer,
                "recovered_gold": bool(recov),
                "carried_on_wrong": bool(carried),
                "uses_wrong_val_downstream": uses_wrong_val,
                "matches_student_wrong_answer": matches_stud,
                "explicit_self_correction": explicit_corr,
                "truncated": bool(post_trunc),
                "cont_tokens": int(post_ntok),
                "continuation": post_cont,
            }
        )

    write_jsonl(run_dir / "records.jsonl", records)

    arith_sub = [r for r in records if r["error_type"] == "arith_slip"]
    div_sub = [r for r in records if r["error_type"] == "reasoning_divergent_step"]
    inter_sub = [r for r in records if r["is_strictly_intermediate"]]
    clean_pre_sub = [r for r in records if r["pre_error_control_correct"]]
    clean_pre_inter_sub = [r for r in records if r["pre_error_control_correct"] and r["is_strictly_intermediate"]]

    metrics = {
        "run_name": run_name,
        "teacher_model": teacher_name,
        "student_eval_source": args.student_eval,
        "teacher_eval_source": args.teacher_eval,
        "prompt_hash": compute_prompt_hash(cfg),
        "smoke": bool(args.smoke),
        "wrong_student_total_where_3b_correct": wrong_total_3b_ok,
        "eligible_with_cut": len(records),
        "same_problem_pre_error_control": {
            **_bootstrap_rate_ci([bool(r["pre_error_control_correct"]) for r in records]),
            "truncated_rate": round(sum(1 for r in records if r["pre_error_truncated"]) / max(1, len(records)), 6),
        },
        "all_real_student_mistakes": _summarize_subset(records),
        "strictly_intermediate_only": _summarize_subset(inter_sub),
        "conditional_on_clean_pre_error_control": _summarize_subset(clean_pre_sub),
        "strictly_intermediate_conditional_on_clean_pre_error": _summarize_subset(clean_pre_inter_sub),
        "by_error_type": {
            "arith_slip": _summarize_subset(arith_sub),
            "reasoning_divergent_step": _summarize_subset(div_sub),
        },
        "duration_sec": round(time.time() - t0, 2),
    }
    write_json(run_dir / "metrics.json", metrics)
    finalize_run_meta(run_dir=run_dir, meta=meta, start_epoch_sec=t0)
    print(
        f"[step6_real_errors] same_prob_pre_ctrl={metrics['same_problem_pre_error_control']['rate']} (N={len(records)}) | "
        f"all_wrong recovered={metrics['all_real_student_mistakes']['recovered_gold']['rate']} "
        f"carried={metrics['all_real_student_mistakes']['carried_on_wrong']['rate']} | "
        f"strictly_inter recovered={metrics['strictly_intermediate_only']['recovered_gold']['rate']} (N={len(inter_sub)}) | "
        f"cond_on_pre_ctrl recovered={metrics['conditional_on_clean_pre_error_control']['recovered_gold']['rate']} (N={len(clean_pre_sub)})"
    )


if __name__ == "__main__":
    main()
