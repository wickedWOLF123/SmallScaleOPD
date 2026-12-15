"""Step 2 Eval-Only Diagnostic Probes:
  1. Controlled Drift Curve (Delta(t/H) = KL_student_prefix - KL_teacher_prefix)
  2. Length-Stratified Accuracy across 3B Short / Medium / Long terciles
  3. Natural Error Recovery (`a op b = c` arithmetic parser + self-correction detection)
  4. Mini Perturbation Test (50 problems: Stylistic vs. Arithmetic Cliff recovery + post-cliff 30-token KL)
"""

from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from distill.data import compute_eval_metrics
from distill.generation import generate_batched, resolve_eos_token_ids
from distill.losses import (
    build_shifted_response_mask,
    chunked_lm_head_gkd_loss,
    compute_token_kl_from_logits,
)
from distill.prompts import answers_match, extract_predicted_answer, render_prompt
from distill.trainer import collate_prompt_and_response_ids, unwrap_backbone_and_head


# ---------------------------------------------------------------------------
# Shared Sequence Per-Token KL Scorer (VRAM-safe chunked fp32)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_response_token_kls_batch(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    prompt_strs: list[str],
    response_strs: list[str],
    truncated_flags: list[bool],
    device: torch.device,
    max_seq_len: int = 768,
    chunk_size: int = 64,
) -> list[dict[str, list[float]]]:
    """Compute per-response-token FKL and RKL trajectories for a batch of (prompt, response) pairs."""
    eos_ids = resolve_eos_token_ids(student, tokenizer)
    primary_eos = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else sorted(eos_ids)[0]
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else primary_eos

    p_id_lists: list[list[int]] = []
    r_id_lists: list[list[int]] = []
    for p_str, r_str, is_trunc in zip(prompt_strs, response_strs, truncated_flags, strict=True):
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        r_ids = tokenizer.encode(r_str, add_special_tokens=False)
        if not is_trunc and (not r_ids or r_ids[-1] not in eos_ids):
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

    results: list[dict[str, list[float]]] = []
    for b in range(len(prompt_strs)):
        f_seq = [val for val, m in zip(fkl_cpu[b], mask_cpu[b], strict=True) if m]
        r_seq = [val for val, m in zip(rkl_cpu[b], mask_cpu[b], strict=True) if m]
        results.append({"fkl": f_seq, "rkl": r_seq})
    return results


# ---------------------------------------------------------------------------
# Probe 1: Controlled Drift Curve (Delta(t/H))
# ---------------------------------------------------------------------------


def interpolate_trajectory_to_bins(seq: list[float], num_bins: int = 20) -> np.ndarray:
    """Interpolate a variable-length token KL sequence onto normalized horizon centers u in (0, 1)."""
    bin_centers = (np.arange(num_bins, dtype=np.float64) + 0.5) / num_bins
    h = len(seq)
    if h == 0:
        return np.zeros(num_bins, dtype=np.float64)
    if h == 1:
        return np.full(num_bins, float(seq[0]), dtype=np.float64)
    token_u = (np.arange(h, dtype=np.float64) + 0.5) / h
    return np.interp(bin_centers, token_u, np.asarray(seq, dtype=np.float64))


def summarize_drift_curves(
    teacher_prefix_kls: list[list[float]],
    student_prefix_kls: list[list[float]],
    num_bins: int = 20,
    max_raw_t: int = 512,
) -> dict[str, Any]:
    """Aggregate raw-step t curves and normalized t/H curves + paired Delta = KL_student - KL_teacher."""
    if len(teacher_prefix_kls) != len(student_prefix_kls):
        raise ValueError("Mismatched problem counts between teacher and student prefix KLs.")

    n_probs = len(teacher_prefix_kls)
    bin_centers = ((np.arange(num_bins, dtype=np.float64) + 0.5) / num_bins).round(4).tolist()

    t_norm_mat = np.stack([interpolate_trajectory_to_bins(s, num_bins) for s in teacher_prefix_kls], axis=0)
    s_norm_mat = np.stack([interpolate_trajectory_to_bins(s, num_bins) for s in student_prefix_kls], axis=0)
    delta_mat = s_norm_mat - t_norm_mat  # [N, num_bins]

    denom = np.sqrt(max(1, n_probs))
    normalized_curve = {
        "num_problems": n_probs,
        "num_bins": num_bins,
        "u_centers": bin_centers,
        "kl_teacher_mean": np.mean(t_norm_mat, axis=0).round(6).tolist(),
        "kl_teacher_se": (np.std(t_norm_mat, axis=0, ddof=0) / denom).round(6).tolist(),
        "kl_student_mean": np.mean(s_norm_mat, axis=0).round(6).tolist(),
        "kl_student_se": (np.std(s_norm_mat, axis=0, ddof=0) / denom).round(6).tolist(),
        "delta_mean": np.mean(delta_mat, axis=0).round(6).tolist(),
        "delta_se": (np.std(delta_mat, axis=0, ddof=0) / denom).round(6).tolist(),
        "slope_delta_early_to_late": round(
            float(np.mean(delta_mat[:, -5:]) - np.mean(delta_mat[:, :5])), 6
        )
        if num_bins >= 10
        else round(float(delta_mat[:, -1].mean() - delta_mat[:, 0].mean()), 6),
    }

    # Raw token step t = 0 .. max_len - 1
    obs_max_t = min(
        max_raw_t,
        max(
            max((len(x) for x in teacher_prefix_kls), default=0),
            max((len(x) for x in student_prefix_kls), default=0),
        ),
    )
    raw_t: list[dict[str, Any]] = []
    for t in range(obs_max_t):
        t_vals = [seq[t] for seq in teacher_prefix_kls if len(seq) > t]
        s_vals = [seq[t] for seq in student_prefix_kls if len(seq) > t]
        raw_t.append(
            {
                "t": t,
                "n_teacher": len(t_vals),
                "kl_teacher_mean": round(float(np.mean(t_vals)), 6) if t_vals else None,
                "n_student": len(s_vals),
                "kl_student_mean": round(float(np.mean(s_vals)), 6) if s_vals else None,
            }
        )

    return {
        "normalized": normalized_curve,
        "raw_token_index": raw_t,
    }


def run_controlled_drift_probe(
    student: nn.Module,
    teacher: nn.Module,
    tokenizer: Any,
    cfg: dict[str, Any],
    teacher_eval_records: list[dict[str, Any]],
    student_eval_records: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 8,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Compute Controlled Drift Curve for both FKL and RKL across aligned eval problems."""
    s_by_id = {r["id"]: r for r in student_eval_records}
    aligned_pairs = [
        (t_rec, s_by_id[t_rec["id"]])
        for t_rec in teacher_eval_records
        if t_rec["id"] in s_by_id
    ]
    if not aligned_pairs:
        raise ValueError("No overlapping problem IDs between teacher and student eval records.")

    prompts = [render_prompt(tokenizer, t_rec["question"], cfg) for t_rec, _ in aligned_pairs]
    t_resps = [t_rec["response"] for t_rec, _ in aligned_pairs]
    t_truncs = [bool(t_rec.get("truncated", False)) for t_rec, _ in aligned_pairs]
    s_resps = [s_rec["response"] for _, s_rec in aligned_pairs]
    s_truncs = [bool(s_rec.get("truncated", False)) for _, s_rec in aligned_pairs]

    max_seq_len = int(cfg["train"].get("max_seq_len", 768))
    chunk_size = int(cfg["train"].get("kl_chunk_size", 64))
    num_bins = int(cfg.get("probes", {}).get("drift_num_bins", 20))

    t_fkl_all: list[list[float]] = []
    t_rkl_all: list[list[float]] = []
    s_fkl_all: list[list[float]] = []
    s_rkl_all: list[list[float]] = []

    rng_iter = range(0, len(aligned_pairs), batch_size)
    if show_progress:
        rng_iter = tqdm(rng_iter, desc="Probe1: Controlled Drift")

    for start in rng_iter:
        end = min(start + batch_size, len(aligned_pairs))
        t_batch = compute_response_token_kls_batch(
            student=student,
            teacher=teacher,
            tokenizer=tokenizer,
            prompt_strs=prompts[start:end],
            response_strs=t_resps[start:end],
            truncated_flags=t_truncs[start:end],
            device=device,
            max_seq_len=max_seq_len,
            chunk_size=chunk_size,
        )
        s_batch = compute_response_token_kls_batch(
            student=student,
            teacher=teacher,
            tokenizer=tokenizer,
            prompt_strs=prompts[start:end],
            response_strs=s_resps[start:end],
            truncated_flags=s_truncs[start:end],
            device=device,
            max_seq_len=max_seq_len,
            chunk_size=chunk_size,
        )
        for tb, sb in zip(t_batch, s_batch, strict=True):
            t_fkl_all.append(tb["fkl"])
            t_rkl_all.append(tb["rkl"])
            s_fkl_all.append(sb["fkl"])
            s_rkl_all.append(sb["rkl"])

    return {
        "num_problems": len(aligned_pairs),
        "fkl": summarize_drift_curves(t_fkl_all, s_fkl_all, num_bins=num_bins),
        "rkl": summarize_drift_curves(t_rkl_all, s_rkl_all, num_bins=num_bins),
    }


# ---------------------------------------------------------------------------
# Probe 2: Length-Stratified Accuracy Summary
# ---------------------------------------------------------------------------


def build_length_stratified_report(
    model_eval_map: dict[str, list[dict[str, Any]]],
    terciles_data: dict[str, Any],
    split_name: str = "eval_500",
) -> dict[str, Any]:
    """Build cross-model Short / Medium / Long greedy pass@1 comparison dictionary."""
    models_summary: dict[str, Any] = {}
    for label, records in model_eval_map.items():
        m = compute_eval_metrics(records, split_name=split_name, terciles_data=terciles_data)
        models_summary[label] = {
            "num_examples": m["num_examples"],
            "overall_pass_at_1": m["pass_at_1"],
            "overall_strict_pass_at_1": m["strict_pass_at_1"],
            "strict_format_rate": m["strict_format_rate"],
            "truncation_rate": m["truncation_rate"],
            "mean_response_token_len": m["mean_response_token_len"],
            "by_tercile": m["by_tercile"],
        }
    return {
        "split": split_name,
        "q33_token_len": terciles_data.get("q33_token_len"),
        "q67_token_len": terciles_data.get("q67_token_len"),
        "bucket_counts": terciles_data.get("bucket_counts"),
        "models": models_summary,
    }


# ---------------------------------------------------------------------------
# Probe 3: Natural Error Recovery (`a op b = c` Parser + Self-Correction)
# ---------------------------------------------------------------------------

# Standalone binary equation `a op b = c` (with negative lookbehind/lookahead to avoid
# matching the tail of chained expressions like `48 + 24 + 10 = 82`!).
_CALC_TAG_RE = re.compile(r"<<[^>]*>>")
_BINARY_EQ_RE = re.compile(
    r"(?<![\d.,+\-*/×÷^])"
    r"\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*([+\-*/×÷]|(?<=\s)x(?=\s))\s*"
    r"\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*=\s*"
    r"\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?!\s*[+\-*/×÷^]|\d)",
    flags=re.IGNORECASE,
)

_SELF_CORRECTION_RE = re.compile(
    r"\b(?:wait|actually|let\s+me\s+re(?:check|calculate)|recalculat(?:e|ing)|"
    r"mistake|oops|correction|let's\s+double[- ]check|sorry)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedEquation:
    lhs_a: float
    op: str
    lhs_b: float
    stated_rhs: float
    expected_rhs: float | None
    is_valid: bool
    span_end: int
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_binary_op(a: float, op: str, b: float) -> float | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op in ("*", "×", "x", "X"):
        return a * b
    if op in ("/", "÷"):
        if abs(b) < 1e-12:
            return None
        return a / b
    return None


def parse_arithmetic_equations(text: str, tol: float = 1e-2) -> list[ParsedEquation]:
    """Extract standalone `a op b = c` equations and verify numerical validity."""
    if not text:
        return []
    cleaned = _CALC_TAG_RE.sub("", text)
    equations: list[ParsedEquation] = []

    for m in _BINARY_EQ_RE.finditer(cleaned):
        # Guard against preceding arithmetic operator (e.g. `48 + 24 + 10 = 82`), allowing `Total = 10 / 3 = 3.3`
        prefix_slice = cleaned[max(0, m.start() - 6) : m.start()].rstrip(" $")
        if prefix_slice and prefix_slice[-1] in "+-*/×÷^":
            continue

        a_val = float(m.group(1).replace(",", ""))
        op_str = m.group(2).strip()
        b_val = float(m.group(3).replace(",", ""))
        c_raw = m.group(4).replace(",", "")
        c_val = float(c_raw)

        exp = _eval_binary_op(a_val, op_str, b_val)
        if exp is None:
            valid = False
        else:
            # Accept exact tolerance OR standard rounding to the decimal precision shown in `c` (AUDIT #16)
            if "." in c_raw:
                c_decimals = len(c_raw.split(".", 1)[1])
                rounded_match = abs(round(exp, c_decimals) - c_val) <= 10 ** (-(c_decimals + 1))
            else:
                rounded_match = False
            valid = rounded_match or (abs(exp - c_val) <= max(tol, 1e-4 * max(1.0, abs(exp))))

        equations.append(
            ParsedEquation(
                lhs_a=a_val,
                op=op_str,
                lhs_b=b_val,
                stated_rhs=c_val,
                expected_rhs=round(exp, 6) if exp is not None else None,
                is_valid=valid,
                span_end=m.end(),
                raw_text=m.group(0).strip(),
            )
        )
    return equations


def analyze_natural_error_recovery(eval_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate natural arithmetic error rate, conditional recovery rate, and self-correction."""
    n = len(eval_records)
    with_eq = 0
    total_eq = 0
    bad_eq = 0
    err_rollouts = 0
    recovered = 0
    explicit_sc_on_err = 0
    recovered_with_sc = 0
    per_problem: list[dict[str, Any]] = []

    for rec in eval_records:
        resp = rec.get("response", "")
        cleaned = _CALC_TAG_RE.sub("", resp)
        eqs = parse_arithmetic_equations(resp)
        if eqs:
            with_eq += 1
        total_eq += len(eqs)
        errors = [e for e in eqs if not e.is_valid]
        bad_eq += len(errors)

        has_err = len(errors) > 0
        is_correct = bool(rec.get("correct", False))
        explicit_sc = False
        if has_err:
            err_rollouts += 1
            first_err_end = errors[0].span_end
            tail_after_err = cleaned[first_err_end:]
            explicit_sc = bool(_SELF_CORRECTION_RE.search(tail_after_err))
            if explicit_sc:
                explicit_sc_on_err += 1
            if is_correct:
                recovered += 1
                if explicit_sc:
                    recovered_with_sc += 1

        per_problem.append(
            {
                "id": rec["id"],
                "correct": is_correct,
                "num_equations": len(eqs),
                "num_errors": len(errors),
                "has_arith_error": has_err,
                "recovered": has_err and is_correct,
                "explicit_self_correction": explicit_sc,
                "first_error": errors[0].raw_text if errors else None,
            }
        )

    return {
        "num_rollouts": n,
        "rollouts_with_parsed_equations": with_eq,
        "total_equations_parsed": total_eq,
        "total_erroneous_equations": bad_eq,
        "rollouts_with_error": err_rollouts,
        "error_rollout_rate": round(err_rollouts / n, 6) if n else 0.0,
        "recovered_count": recovered,
        "recovery_rate_given_error": round(recovered / err_rollouts, 6) if err_rollouts else None,
        "explicit_self_correction_count": explicit_sc_on_err,
        "explicit_self_correction_rate_given_error": round(
            explicit_sc_on_err / err_rollouts, 6
        )
        if err_rollouts
        else None,
        "recovered_with_explicit_self_correction": recovered_with_sc,
        "per_problem": per_problem,
    }


# ---------------------------------------------------------------------------
# Probe 4: Mini Perturbation Test (50 Problems: Stylistic vs. Arithmetic Cliff)
# ---------------------------------------------------------------------------

_STYLISTIC_FILLER = (
    "\nLet's keep track of this intermediate value carefully and continue step by step.\n"
)
_LIST_HEADER_END_RE = re.compile(r"(?:^|\n)\s*\d+\.\s*$")


def _strip_final_answer_line(response: str) -> str:
    """Remove trailing '#### ...' or concluding '\\boxed{...}'/'\\fbox{...}' answer block so truncation stays inside reasoning."""
    body = response
    idx_hash = body.rfind("####")
    if idx_hash != -1:
        body = body[:idx_hash]
    # Also strip any final paragraph/line containing \boxed{ or \fbox{ (D9 format)
    idx_box = max(body.rfind("\\boxed{"), body.rfind("\\fbox{"))
    if idx_box != -1:
        # Walk back to the start of the concluding paragraph or line containing the box
        para_start = body.rfind("\n\n", 0, idx_box)
        line_start = body.rfind("\n", 0, idx_box)
        cut = para_start if para_start != -1 else (line_start if line_start != -1 else idx_box)
        # Only cut back to paragraph start if the box is near the end (final ~35% of response); else line start
        if para_start != -1 and idx_box < int(len(body) * 0.65):
            cut = line_start if line_start != -1 else idx_box
        body = body[:cut]
    return body.strip()


def _truncate_at_midpoint_sentence(reasoning_body: str) -> str:
    """Truncate CoT near ~50% character length at a true sentence/line boundary (never after '2. ').

    Strips trailing whitespace so Qwen BPE never receives a degenerate lone trailing-space token.
    """
    n = len(reasoning_body)
    if n < 30:
        return reasoning_body.rstrip()

    target = n // 2
    low = max(15, int(n * 0.30))
    high = min(n - 5, int(n * 0.72))

    # Candidate sentence/newline boundaries excluding numbered-list prefixes like '\n2. ' (AUDIT #1)
    boundaries: list[int] = []
    for m in re.finditer(r"(?:\.\s+|\n+)", reasoning_body):
        end_pos = m.end()
        if not (low <= end_pos <= high):
            continue
        prefix_cand = reasoning_body[:end_pos]
        if _LIST_HEADER_END_RE.search(prefix_cand):
            continue
        boundaries.append(end_pos)

    if boundaries:
        best_cut = min(boundaries, key=lambda pos: abs(pos - target))
        return reasoning_body[:best_cut].rstrip()

    ws_pos = reasoning_body.find(" ", target)
    if ws_pos != -1 and ws_pos < n - 3:
        return reasoning_body[:ws_pos].rstrip()
    return reasoning_body[:target].rstrip()


def _perturb_last_equation_rhs_in_prefix(prefix_text: str) -> tuple[str, str, str, str] | None:
    """Perturb ONLY the RHS result of the last parsed `a op b = c` equation (never list labels, AUDIT #1)."""
    matches: list[re.Match[str]] = []
    for m in _BINARY_EQ_RE.finditer(prefix_text):
        # Guard against preceding arithmetic operator (chained expression)
        pre = prefix_text[max(0, m.start() - 6) : m.start()].rstrip(" $")
        if pre and pre[-1] in "+-*/×÷^":
            continue
        matches.append(m)
    if not matches:
        return None

    target_match = matches[-1]
    raw_num = target_match.group(4)
    clean = raw_num.replace(",", "")
    try:
        if "." in clean:
            val = float(clean)
            new_val = val + 1.0
            if abs(new_val) < 1e-9:
                new_val = val + 2.0
            decimals = len(clean.split(".")[1])
            new_str = f"{new_val:.{decimals}f}"
        else:
            ival = int(clean)
            new_ival = ival + 1 if (ival + 1) != 0 else ival + 2
            new_str = f"{new_ival:,}" if "," in raw_num else str(new_ival)
    except ValueError:
        return None

    perturbed_text = (
        prefix_text[: target_match.start(4)] + new_str + prefix_text[target_match.end(4) :]
    )
    ctx_start = max(0, target_match.start() - 25)
    ctx_end = min(len(prefix_text), target_match.end() + 25)
    context_snippet = prefix_text[ctx_start:ctx_end].replace("\n", " ")
    return perturbed_text.rstrip(), raw_num, new_str, context_snippet


def build_perturbation_prefix_set(
    teacher_eval_records: list[dict[str, Any]],
    num_problems: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically build 50 Clean + Stylistic + Arithmetic-Cliff prefix triplets from correct 3B CoTs."""
    eligible: list[dict[str, Any]] = []
    for rec in teacher_eval_records:
        if not rec.get("correct", False):
            continue
        body = _strip_final_answer_line(rec.get("response", ""))
        if len(body) < 40:
            continue
        cut_prefix = _truncate_at_midpoint_sentence(body)
        cliff_res = _perturb_last_equation_rhs_in_prefix(cut_prefix)
        if cliff_res is None:
            continue
        cliff_prefix, orig_num, new_num, cliff_ctx = cliff_res
        clean_prefix = cut_prefix.rstrip()
        stylistic_prefix = (clean_prefix + _STYLISTIC_FILLER).rstrip()
        eligible.append(
            {
                "id": rec["id"],
                "question": rec["question"],
                "gold_answer": rec["gold_answer"],
                "teacher_token_len": rec["response_token_len"],
                "clean_half_prefix": clean_prefix,
                "stylistic_prefix": stylistic_prefix,
                "arithmetic_cliff_prefix": cliff_prefix,
                "cliff_orig_number": orig_num,
                "cliff_perturbed_number": new_num,
                "cliff_context": cliff_ctx,
            }
        )

    rng = random.Random(seed)
    if len(eligible) > num_problems:
        chosen = rng.sample(eligible, num_problems)
        chosen.sort(key=lambda x: x["id"])
        return chosen
    return eligible


@torch.no_grad()
def evaluate_model_on_perturbations(
    model: nn.Module,
    teacher: nn.Module | None,
    tokenizer: Any,
    cfg: dict[str, Any],
    perturbation_items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 8,
    max_new_tokens: int = 384,
    post_kl_window: int = 30,
    compute_kl_to_teacher: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Generate completions from Clean, Stylistic, and Arithmetic-Cliff prefixes; measure recovery + 30-token KL."""
    if not perturbation_items:
        return {"num_problems": 0}

    gen_cfg = dict(cfg["generation"]["eval"])
    chunk_size = int(cfg["train"].get("kl_chunk_size", 64))
    max_seq_len = int(cfg["train"].get("max_seq_len", 768))

    eos_ids = resolve_eos_token_ids(model, tokenizer)
    primary_eos = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else sorted(eos_ids)[0]
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else primary_eos

    out: dict[str, Any] = {"num_problems": len(perturbation_items)}

    for mode_key, prefix_field in (
        ("clean", "clean_half_prefix"),
        ("stylistic", "stylistic_prefix"),
        ("arithmetic_cliff", "arithmetic_cliff_prefix"),
    ):
        chat_prompts = [render_prompt(tokenizer, it["question"], cfg) for it in perturbation_items]
        prefilled_prompts = [
            cp + it[prefix_field] for cp, it in zip(chat_prompts, perturbation_items, strict=True)
        ]

        completions = generate_batched(
            model=model,
            tokenizer=tokenizer,
            prompts=prefilled_prompts,
            gen_cfg=gen_cfg,
            batch_size=batch_size,
            max_new_tokens_override=max_new_tokens,
            desc=f"Probe4 ({mode_key})",
            show_progress=show_progress,
        )

        # Optional 30-token post-perturbation KL between student and 3B teacher (aligned 1-to-1 with items, AUDIT #15)
        post_fkl_means: list[float | None] = []
        post_rkl_means: list[float | None] = []
        do_kl = compute_kl_to_teacher and (teacher is not None) and (model is not teacher)

        if do_kl and teacher is not None:
            for start in range(0, len(perturbation_items), batch_size):
                end = min(start + batch_size, len(perturbation_items))
                p_id_lists = [
                    tokenizer.encode(prefilled_prompts[i], add_special_tokens=False)
                    for i in range(start, end)
                ]
                r_id_lists = [
                    completions[i].token_ids[: max(1, post_kl_window)]
                    for i in range(start, end)
                ]
                collated = collate_prompt_and_response_ids(
                    prompt_id_lists=p_id_lists,
                    resp_id_lists=r_id_lists,
                    pad_token_id=pad_id,
                    eos_token_id=primary_eos,
                    max_seq_len=max_seq_len,
                    device=device,
                )
                s_back, s_head = unwrap_backbone_and_head(model)
                t_back, t_head = unwrap_backbone_and_head(teacher)
                inp = collated["input_ids"]
                att = collated["attention_mask"]
                rmask = collated["response_mask"]

                if s_back is not None and s_head is not None and t_back is not None and t_head is not None:
                    sh = s_back(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
                    th = t_back(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
                    _, fkl_m = chunked_lm_head_gkd_loss(sh, s_head, th, t_head, rmask, loss_type="fkl", chunk_size=chunk_size)
                    _, rkl_m = chunked_lm_head_gkd_loss(sh, s_head, th, t_head, rmask, loss_type="rkl", chunk_size=chunk_size)
                else:
                    sl = model(input_ids=inp, attention_mask=att).logits
                    tl = teacher(input_ids=inp, attention_mask=att).logits
                    fkl_m = compute_token_kl_from_logits(sl, tl, loss_type="fkl", chunk_size=chunk_size)
                    rkl_m = compute_token_kl_from_logits(sl, tl, loss_type="rkl", chunk_size=chunk_size)

                for b in range(end - start):
                    active_fkl = fkl_m[b][rmask[b]].cpu().tolist()[:post_kl_window]
                    active_rkl = rkl_m[b][rmask[b]].cpu().tolist()[:post_kl_window]
                    if active_fkl:
                        post_fkl_means.append(float(np.mean(active_fkl)))
                        post_rkl_means.append(float(np.mean(active_rkl)))
                    else:
                        post_fkl_means.append(None)
                        post_rkl_means.append(None)

        records: list[dict[str, Any]] = []
        recovered_count = 0
        for idx, (it, comp) in enumerate(zip(perturbation_items, completions, strict=True)):
            full_assistant_text = it[prefix_field] + comp.text
            ext = extract_predicted_answer(full_assistant_text)
            is_corr = answers_match(ext.pred_answer, it["gold_answer"])
            if is_corr:
                recovered_count += 1
            f_val = post_fkl_means[idx] if idx < len(post_fkl_means) else None
            r_val = post_rkl_means[idx] if idx < len(post_rkl_means) else None
            records.append(
                {
                    "id": it["id"],
                    "gold_answer": it["gold_answer"],
                    "pred_answer": ext.pred_answer,
                    "recovered": is_corr,
                    "strict_format_ok": ext.strict_format_ok,
                    "continuation_token_len": comp.response_token_len,
                    "post_30tok_fkl": round(f_val, 6) if f_val is not None else None,
                    "post_30tok_rkl": round(r_val, 6) if r_val is not None else None,
                    "continuation": comp.text,
                }
            )

        valid_fkl = [x for x in post_fkl_means if x is not None]
        valid_rkl = [x for x in post_rkl_means if x is not None]
        n = len(perturbation_items)
        out[mode_key] = {
            "num_problems": n,
            "recovered_count": recovered_count,
            "recovery_rate": round(recovered_count / n, 6) if n else 0.0,
            "mean_post_30tok_fkl": round(float(np.mean(valid_fkl)), 6) if valid_fkl else None,
            "mean_post_30tok_rkl": round(float(np.mean(valid_rkl)), 6) if valid_rkl else None,
            "records": records,
        }

    return out
