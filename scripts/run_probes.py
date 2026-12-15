#!/usr/bin/env python3
"""Step 2 CLI: Eval-Only Diagnostic Probes (No New Training).

Runs up to all 4 probes on one or multiple student eval runs + 3B teacher:
  1. Controlled Drift Curve (`probes/drift_<label>.json`)
  2. Length-Stratified Accuracy (`probes/length_stratified.json`)
  3. Natural Error Recovery (`probes/error_recovery_<label>.json`)
  4. Mini Perturbation Test on 50 problems (`probes/perturbation_<label>.json`)

Flexible invocation:
  # Evaluate all 4 pilot runs + base 0.5B against base 3B teacher:
  python scripts/run_probes.py --config configs/base.yaml \
    --teacher-eval-dir outputs/base_3b_eval_... \
    --student label=base_0.5b,eval_dir=outputs/base_0.5b_eval_... \
    --student label=fkl_off,eval_dir=outputs/p1_fkl_off_...,adapter=../checkpoints/p1_fkl_off_.../final \
    --student label=fkl_on,eval_dir=outputs/p1_fkl_on_...,adapter=../checkpoints/p1_fkl_on_.../final \
    --student label=rkl_off,eval_dir=outputs/p1_rkl_off_...,adapter=../checkpoints/p1_rkl_off_.../final \
    --student label=rkl_on,eval_dir=outputs/p1_rkl_on_...,adapter=../checkpoints/p1_rkl_on_.../final

  # Fast standalone --smoke test (runs all 4 probes on 20 examples automatically!):
  python scripts/run_probes.py --config configs/base.yaml --smoke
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

from distill.data import (
    compute_and_save_terciles,
    load_gsm8k_split,
    load_terciles_if_available,
)
from distill.generation import generate_batched
from distill.models import load_model_for_eval, resolve_device
from distill.probes import (
    analyze_natural_error_recovery,
    build_length_stratified_report,
    build_perturbation_prefix_set,
    evaluate_model_on_perturbations,
    run_controlled_drift_probe,
)
from distill.prompts import answers_match, extract_predicted_answer, render_prompt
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


def parse_student_spec(raw: str) -> dict[str, str | None]:
    """Parse 'label=rkl_on,eval_dir=outputs/...,adapter=../checkpoints/.../final,model=...'."""
    parts: dict[str, str | None] = {
        "label": None,
        "eval_dir": None,
        "adapter": None,
        "model": None,
    }
    for kv in raw.split(","):
        kv = kv.strip()
        if not kv:
            continue
        if "=" not in kv:
            raise ValueError(
                f"Invalid --student spec token {kv!r} in {raw!r}; expected key=value pairs."
            )
        k, v = kv.split("=", 1)
        if k.strip() not in parts:
            raise ValueError(f"Unsupported --student key {k!r}; allowed: {sorted(parts)}")
        parts[k.strip()] = v.strip()
    if not parts["label"]:
        raise ValueError(f"--student spec must include label=<name>: {raw!r}")
    return parts


def _generate_eval_records_on_the_fly(
    model: Any,
    tokenizer: Any,
    cfg: dict[str, Any],
    problems: list[dict[str, Any]],
    smoke: bool,
    desc: str,
) -> list[dict[str, Any]]:
    prompts = [render_prompt(tokenizer, p["question"], cfg) for p in problems]
    gen_cfg = dict(cfg["generation"]["eval"])
    bsz = int(cfg["smoke"]["batch_size"]) if smoke else int(gen_cfg.get("batch_size", 16))
    max_tok = (
        int(cfg["smoke"]["max_new_tokens"])
        if smoke
        else int(gen_cfg.get("max_new_tokens", 512))
    )
    samples = generate_batched(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        gen_cfg=gen_cfg,
        batch_size=bsz,
        max_new_tokens_override=max_tok,
        desc=desc,
    )
    recs: list[dict[str, Any]] = []
    for p, s in zip(problems, samples, strict=True):
        ext = extract_predicted_answer(s.text)
        recs.append(
            {
                "id": p["id"],
                "question": p["question"],
                "gold_answer": p["gold_answer"],
                "response": s.text,
                "pred_answer": ext.pred_answer,
                "correct": answers_match(ext.pred_answer, p["gold_answer"]),
                "response_token_len": s.response_token_len,
                "strict_pred_answer": ext.strict_pred_answer,
                "strict_format_ok": ext.strict_format_ok,
                "extraction_source": ext.source,
                "truncated": s.truncated,
            }
        )
    return recs


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run Step 2 diagnostic probes on pilot checkpoints and 3B teacher."
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        help="Dotted config override key=value (repeatable).",
    )
    parser.add_argument(
        "--teacher-eval-dir",
        type=str,
        default=None,
        help="Path to base_3b_eval outputs/<run_name> containing eval.jsonl (generated on the fly if omitted in --smoke).",
    )
    parser.add_argument(
        "--student",
        dest="students",
        action="append",
        default=[],
        help="Repeatable student spec: 'label=<name>,eval_dir=<path>,adapter=<optional_lora_dir>,model=<optional_hf_id>'.",
    )
    parser.add_argument(
        "--probes",
        type=str,
        default="drift,terciles,recovery,perturbation",
        help="Comma-separated subset of {drift,terciles,recovery,perturbation}.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke run on 20 examples -> outputs/smoke_*.",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--run-tag", type=str, default="step2_probes")
    return parser.parse_known_args()


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(
        config_path=args.config,
        set_overrides=args.set_overrides,
        unknown_cli_args=unknown,
    )
    set_seed(int(cfg.get("seed", 42)))

    enabled_probes = {p.strip().lower() for p in args.probes.split(",") if p.strip()}
    valid_probes = {"drift", "terciles", "recovery", "perturbation"}
    if not enabled_probes.issubset(valid_probes):
        raise ValueError(f"Unknown probe(s): {enabled_probes - valid_probes}; valid={valid_probes}")

    run_name = format_run_name(
        cfg=cfg,
        run_name=args.run_name,
        run_tag=args.run_tag,
        smoke=args.smoke,
    )
    start_epoch = time.time()
    meta = start_run_meta(run_name=run_name, cfg=cfg, smoke=args.smoke)
    run_dir = prepare_run_dir(cfg, run_name=run_name)
    probes_dir = run_dir / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run_probes] Output directory: {probes_dir}")

    limit = int(cfg["smoke"]["num_examples"]) if args.smoke else None
    problems = load_gsm8k_split(cfg, split="eval_500", limit=limit)
    device = resolve_device()

    student_specs = [parse_student_spec(s) for s in args.students]
    if not student_specs:
        # Default to base student so `--smoke` works zero-config
        student_specs = [
            {
                "label": "base_0.5b",
                "eval_dir": None,
                "adapter": None,
                "model": cfg["models"]["student_name"],
            }
        ]

    need_live_models = bool(enabled_probes & {"drift", "perturbation"}) or (
        args.teacher_eval_dir is None
        or any(sp["eval_dir"] is None for sp in student_specs)
    )

    teacher_model = None
    teacher_tok = None
    if need_live_models:
        t_name = cfg["models"]["teacher_name"]
        t_quant = cfg["models"].get("teacher_quantization", "none")
        print(f"[run_probes] Loading teacher '{t_name}' on {device} (quant={t_quant})...")
        teacher_model, teacher_tok, _ = load_model_for_eval(
            model_name=t_name,
            adapter_path=None,
            dtype_name=cfg["models"].get("dtype", "bf16"),
            quantization=t_quant,
            attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
            trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
            device=device,
        )

    if args.teacher_eval_dir:
        t_eval_path = resolve_path(args.teacher_eval_dir) / "eval.jsonl"
        teacher_eval_records = read_jsonl(t_eval_path)
        if limit is not None:
            teacher_eval_records = teacher_eval_records[:limit]
    else:
        if not args.smoke:
            raise ValueError(
                "--teacher-eval-dir is required for full Step 2 runs (pass outputs/base_3b_eval_...)."
            )
        assert teacher_model is not None and teacher_tok is not None
        teacher_eval_records = _generate_eval_records_on_the_fly(
            teacher_model, teacher_tok, cfg, problems, smoke=True, desc="Smoke Teacher Eval"
        )

    terciles_data = load_terciles_if_available(cfg)
    if terciles_data is None:
        terciles_data = compute_and_save_terciles(
            teacher_eval_records,
            terciles_path=probes_dir / "derived_terciles.json",
            source_run_name="derived_from_teacher_eval",
            force=True,
        )

    # Prepare 50 perturbation prefixes once and evaluate 3B teacher upper-bound recovery
    perturbation_items: list[dict[str, Any]] = []
    perturbation_summary: dict[str, Any] = {}
    if "perturbation" in enabled_probes:
        num_pert = (
            min(10, int(cfg["smoke"]["num_examples"]))
            if args.smoke
            else int(cfg["probes"].get("num_perturbation_problems", 50))
        )
        perturbation_items = build_perturbation_prefix_set(
            teacher_eval_records=teacher_eval_records,
            num_problems=num_pert,
            seed=int(cfg["probes"].get("perturbation_seed", 42)),
        )
        write_jsonl(probes_dir / "perturbation_prefixes.jsonl", perturbation_items)
        print(f"[run_probes] Built {len(perturbation_items)} perturbation prefix pairs.")

        if teacher_model is not None and teacher_tok is not None and perturbation_items:
            bsz_p = int(cfg["smoke"]["batch_size"]) if args.smoke else 8
            max_new_p = int(cfg["smoke"]["max_new_tokens"]) if args.smoke else 384
            t_pert = evaluate_model_on_perturbations(
                model=teacher_model,
                teacher=None,
                tokenizer=teacher_tok,
                cfg=cfg,
                perturbation_items=perturbation_items,
                device=device,
                batch_size=bsz_p,
                max_new_tokens=max_new_p,
                post_kl_window=int(cfg["probes"].get("post_perturbation_kl_tokens", 30)),
                compute_kl_to_teacher=False,
                show_progress=True,
            )
            write_json(probes_dir / "perturbation_teacher_3b.json", t_pert)
            perturbation_summary["teacher_3b"] = {
                "clean_recovery_rate": t_pert.get("clean", {}).get("recovery_rate"),
                "stylistic_recovery_rate": t_pert.get("stylistic", {}).get("recovery_rate"),
                "cliff_recovery_rate": t_pert.get("arithmetic_cliff", {}).get("recovery_rate"),
            }

    model_eval_map: dict[str, list[dict[str, Any]]] = {"teacher_3b": teacher_eval_records}
    drift_summary: dict[str, Any] = {}
    recovery_summary: dict[str, Any] = {}

    # Also compute natural error recovery on 3B teacher as reference
    if "recovery" in enabled_probes:
        t_rec_res = analyze_natural_error_recovery(teacher_eval_records)
        write_json(probes_dir / "error_recovery_teacher_3b.json", t_rec_res)
        recovery_summary["teacher_3b"] = {
            k: v for k, v in t_rec_res.items() if k != "per_problem"
        }

    # Evaluate each student checkpoint sequentially (freeing student VRAM between checkpoints)
    for sp in student_specs:
        label = str(sp["label"])
        base_model_name = sp["model"] or cfg["models"]["student_name"]
        adapter_path = sp["adapter"]
        if adapter_path is None and sp["eval_dir"]:
            # Auto-discover adapter path if eval_dir came from a checkpoint or checkpoint_info.json
            eval_cfg_path = resolve_path(sp["eval_dir"]) / "config.yaml"
            if eval_cfg_path.exists():
                import yaml

                ecfg = yaml.safe_load(eval_cfg_path.read_text(encoding="utf-8")) or {}
                adapter_path = ecfg.get("models", {}).get("adapter_path")

        s_eval_records: list[dict[str, Any]] | None = None
        if sp["eval_dir"]:
            s_eval_path = resolve_path(sp["eval_dir"]) / "eval.jsonl"
            s_eval_records = read_jsonl(s_eval_path)
            if limit is not None:
                s_eval_records = s_eval_records[:limit]

        need_student_weights = (
            s_eval_records is None
            or ("drift" in enabled_probes)
            or ("perturbation" in enabled_probes and bool(perturbation_items))
        )

        s_model = None
        s_tok = None
        if need_student_weights:
            print(
                f"[run_probes] Loading student '{label}' ({base_model_name}, adapter={adapter_path})..."
            )
            s_model, s_tok, _ = load_model_for_eval(
                model_name=base_model_name,
                adapter_path=adapter_path,
                dtype_name=cfg["models"].get("dtype", "bf16"),
                quantization="none",
                attn_implementation=cfg["models"].get("attn_implementation", "sdpa"),
                trust_remote_code=bool(cfg["models"].get("trust_remote_code", False)),
                device=device,
            )

        if s_eval_records is None:
            assert s_model is not None and s_tok is not None
            s_eval_records = _generate_eval_records_on_the_fly(
                s_model, s_tok, cfg, problems, smoke=args.smoke, desc=f"Eval ({label})"
            )

        model_eval_map[label] = s_eval_records

        if "recovery" in enabled_probes:
            rec_out = analyze_natural_error_recovery(s_eval_records)
            write_json(probes_dir / f"error_recovery_{label}.json", rec_out)
            recovery_summary[label] = {k: v for k, v in rec_out.items() if k != "per_problem"}

        if "drift" in enabled_probes:
            assert s_model is not None and teacher_model is not None and s_tok is not None
            bsz_d = int(cfg["smoke"]["batch_size"]) if args.smoke else 8
            drift_out = run_controlled_drift_probe(
                student=s_model,
                teacher=teacher_model,
                tokenizer=s_tok,
                cfg=cfg,
                teacher_eval_records=teacher_eval_records,
                student_eval_records=s_eval_records,
                device=device,
                batch_size=bsz_d,
            )
            write_json(probes_dir / f"drift_{label}.json", drift_out)
            drift_summary[label] = {
                "fkl_slope_early_to_late": drift_out["fkl"]["normalized"]["slope_delta_early_to_late"],
                "rkl_slope_early_to_late": drift_out["rkl"]["normalized"]["slope_delta_early_to_late"],
                "fkl_delta_mean_overall": round(
                    float(sum(drift_out["fkl"]["normalized"]["delta_mean"]) / len(drift_out["fkl"]["normalized"]["delta_mean"])),
                    6,
                ),
                "rkl_delta_mean_overall": round(
                    float(sum(drift_out["rkl"]["normalized"]["delta_mean"]) / len(drift_out["rkl"]["normalized"]["delta_mean"])),
                    6,
                ),
            }

        if "perturbation" in enabled_probes and perturbation_items:
            assert s_model is not None and s_tok is not None
            bsz_p = int(cfg["smoke"]["batch_size"]) if args.smoke else 8
            max_new_p = int(cfg["smoke"]["max_new_tokens"]) if args.smoke else 384
            pert_out = evaluate_model_on_perturbations(
                model=s_model,
                teacher=teacher_model,
                tokenizer=s_tok,
                cfg=cfg,
                perturbation_items=perturbation_items,
                device=device,
                batch_size=bsz_p,
                max_new_tokens=max_new_p,
                post_kl_window=int(cfg["probes"].get("post_perturbation_kl_tokens", 30)),
                compute_kl_to_teacher=True,
            )
            write_json(probes_dir / f"perturbation_{label}.json", pert_out)
            perturbation_summary[label] = {
                "clean_recovery_rate": pert_out.get("clean", {}).get("recovery_rate"),
                "clean_post_30tok_fkl": pert_out.get("clean", {}).get("mean_post_30tok_fkl"),
                "stylistic_recovery_rate": pert_out.get("stylistic", {}).get("recovery_rate"),
                "stylistic_post_30tok_fkl": pert_out.get("stylistic", {}).get("mean_post_30tok_fkl"),
                "stylistic_post_30tok_rkl": pert_out.get("stylistic", {}).get("mean_post_30tok_rkl"),
                "cliff_recovery_rate": pert_out.get("arithmetic_cliff", {}).get("recovery_rate"),
                "cliff_post_30tok_fkl": pert_out.get("arithmetic_cliff", {}).get("mean_post_30tok_fkl"),
                "cliff_post_30tok_rkl": pert_out.get("arithmetic_cliff", {}).get("mean_post_30tok_rkl"),
            }

        if s_model is not None:
            del s_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    length_report: dict[str, Any] | None = None
    if "terciles" in enabled_probes:
        length_report = build_length_stratified_report(
            model_eval_map=model_eval_map,
            terciles_data=terciles_data,
            split_name="eval_500_smoke" if args.smoke else "eval_500",
        )
        write_json(probes_dir / "length_stratified.json", length_report)

    master_metrics = {
        "run_name": run_name,
        "smoke": args.smoke,
        "enabled_probes": sorted(enabled_probes),
        "length_stratified": length_report["models"] if length_report else None,
        "controlled_drift_summary": drift_summary or None,
        "natural_error_recovery": recovery_summary or None,
        "perturbation_summary": perturbation_summary or None,
    }
    write_json(run_dir / "metrics.json", master_metrics)
    finalize_run_meta(run_dir=run_dir, meta=meta, start_epoch_sec=start_epoch)

    print("\n" + "=" * 80)
    print(f"Step 2 probes complete: {run_name}")
    print(f"  Artifacts saved in: {probes_dir}")
    for lbl, ds in drift_summary.items():
        print(
            f"  [Drift {lbl}] FKL Delta slope={ds['fkl_slope_early_to_late']:+.4f}, "
            f"RKL Delta slope={ds['rkl_slope_early_to_late']:+.4f}"
        )
    for lbl, ps in perturbation_summary.items():
        print(
            f"  [Perturb {lbl}] Stylistic={ps.get('stylistic_recovery_rate')}, "
            f"Cliff={ps.get('cliff_recovery_rate')}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
