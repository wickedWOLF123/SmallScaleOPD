#!/usr/bin/env python3
"""Audit and summarize all run folders, probes, parity checks, and paired statistical comparisons.

Inspect experimental progress at a glance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.prompts import compute_prompt_hash
from distill.stats import compare_eval_groups, compare_eval_runs
from distill.utils import (
    append_eval_to_brain,
    load_config,
    read_json,
    read_jsonl,
    resolve_eval_split_label,
    resolve_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect outputs/, verify parity invariants, and run paired comparisons."
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument(
        "--include-smoke",
        action="store_true",
        help="Include smoke_* folders in the summary output.",
    )
    parser.add_argument(
        "--sync-brain",
        action="store_true",
        help="Append any completed non-smoke eval runs missing from logs/RESULTS.md.",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("RUN_A", "RUN_B"),
        action="append",
        default=[],
        help="Paired comparison (RUN_B minus RUN_A) by run folder name or path (repeatable).",
    )
    parser.add_argument(
        "--compare-group",
        nargs=2,
        metavar=("GROUP_A_CSV", "GROUP_B_CSV"),
        action="append",
        default=[],
        help="Paired multi-seed comparison (comma-separated run names/paths for group A and group B).",
    )
    parser.add_argument(
        "--parity-group",
        action="append",
        default=[],
        help="Comma-separated training run names/paths to verify exact recipe parity (ignoring seed).",
    )
    return parser.parse_args()


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:6.2f}%" if val is not None else "   —   "


def _extract_recipe_dict(m: dict[str, Any], rcfg: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical training recipe fields (excluding seed) for strict parity verification."""
    tcfg = rcfg.get("train") or {}
    lcfg = rcfg.get("lora") or {}
    pcfg = rcfg.get("paths") or {}
    mcfg = rcfg.get("models") or {}
    cmeta = m.get("epoch_response_cache_meta") or {}
    cache_recipe = (
        {
            "mode": cmeta.get("mode"),
            "model_name": cmeta.get("model_name"),
            "temperature": cmeta.get("temperature"),
            "top_p": cmeta.get("top_p"),
            "max_new_tokens": cmeta.get("max_new_tokens"),
            "num_epochs": cmeta.get("num_epochs"),
            "filter_correct_resample": cmeta.get("filter_correct_resample"),
            "max_retries": cmeta.get("max_retries"),
            "slip_mode": cmeta.get("slip_mode"),
            "slip_fraction": cmeta.get("slip_fraction"),
            "source_teacher_cache_sha256": cmeta.get("source_teacher_cache_sha256"),
        }
        if m.get("epoch_response_cache_file")
        else None
    )
    return {
        "target_steps": m.get("target_steps"),
        "effective_batch_size": m.get("effective_batch_size"),
        "per_device_batch_size": m.get("per_device_batch_size"),
        "grad_accum_steps": m.get("grad_accum_steps"),
        "gradient_checkpointing": bool(tcfg.get("gradient_checkpointing", False)),
        "selected_count": (m.get("teacher_cache_stats") or {}).get("selected_count"),
        "lr": tcfg.get("lr"),
        "epochs": tcfg.get("epochs"),
        "max_seq_len": tcfg.get("max_seq_len"),
        "warmup_ratio": tcfg.get("warmup_ratio"),
        "lr_scheduler": tcfg.get("lr_scheduler"),
        "filter_teacher_correct": bool(tcfg.get("filter_teacher_correct", True)),
        "lora_r": lcfg.get("r"),
        "lora_alpha": lcfg.get("lora_alpha"),
        "lora_dropout": lcfg.get("lora_dropout"),
        "lambda_on_policy": m.get("lambda_on_policy"),
        "loss_type": m.get("loss_type"),
        "student_name": mcfg.get("student_name"),
        "prompt_hash": compute_prompt_hash(rcfg)[:12] if rcfg else "none",
        "teacher_cache_file": pcfg.get("teacher_cache_file"),
        "epoch_cache_recipe": cache_recipe,
    }


def _resolve_train_dir(run_ref: str, outputs_dir: Path) -> Path:
    candidate = Path(run_ref)
    if candidate.is_dir() and (candidate / "metrics.json").exists():
        return candidate
    in_outputs = outputs_dir / run_ref
    if in_outputs.is_dir() and (in_outputs / "metrics.json").exists():
        return in_outputs
    raise FileNotFoundError(f"Could not find metrics.json for training run {run_ref!r} under {outputs_dir}")


def _resolve_run_dir(run_ref: str, outputs_dir: Path) -> Path:
    candidate = Path(run_ref)
    if candidate.is_dir() and (candidate / "eval.jsonl").exists():
        return candidate
    in_outputs = outputs_dir / run_ref
    if in_outputs.is_dir() and (in_outputs / "eval.jsonl").exists():
        return in_outputs
    raise FileNotFoundError(f"Could not find eval.jsonl for run {run_ref!r} under {outputs_dir}")


def _check_dev_split_consistency(run_name: str, rcfg: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Fail loudly if a run name claims dev500 while config points to eval_500_ids.json, or vice versa."""
    name_low = run_name.lower()
    eval_split_file = Path(str((rcfg.get("paths") or {}).get("eval_split_file", ""))).name
    split_raw = str(metrics.get("split", ""))
    is_full = split_raw.startswith("eval_full")
    if is_full:
        return
    name_says_dev = "dev500" in name_low or "dev_500" in name_low
    cfg_is_dev = eval_split_file == "dev_500_ids.json"
    if name_says_dev != cfg_is_dev:
        raise ValueError(
            f"Split mismatch in run {run_name!r}: run name implies dev_500={name_says_dev}, "
            f"but config paths.eval_split_file={eval_split_file!r}!"
        )


def _get_parse_rate(metrics: dict[str, Any]) -> float:
    if "parse_rate" in metrics and metrics["parse_rate"] is not None:
        return float(metrics["parse_rate"])
    return 1.0 - float(metrics.get("unparsed_rate", 0.0))


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"])
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    teacher_cache = resolve_path(cfg["paths"]["teacher_cache_file"])
    terciles_file = resolve_path(cfg["paths"]["terciles_file"])
    dev_split_file = resolve_path(cfg["paths"].get("dev_split_file", "data/splits/dev_500_ids.json"))

    print("=" * 116)
    print("DISTILL-GSM8K PIPELINE & RESULTS AUDIT")
    print("=" * 116)
    print(f"  train_2k split:       {'READY' if (splits_dir / 'train_2k_ids.json').exists() else 'MISSING'}")
    print(f"  dev_500 split:        {'READY' if dev_split_file.exists() else 'MISSING'}")
    print(f"  eval_500 split:       {'READY' if (splits_dir / 'eval_500_ids.json').exists() else 'MISSING'}")
    print(f"  eval_500 terciles:    {'READY (legacy v1)' if terciles_file.exists() else 'PENDING'}")
    print(f"  active teacher cache: {'READY' if teacher_cache.exists() else 'PENDING'} ({teacher_cache.name})")

    if not outputs_dir.exists():
        print("\nNo outputs/ directory yet.")
        return

    run_dirs = sorted(
        d
        for d in outputs_dir.iterdir()
        if d.is_dir()
        and (args.include_smoke or not d.name.startswith("smoke_"))
        and (d / "metrics.json").exists()
    )

    eval_runs: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
    train_runs: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
    cache_runs: list[tuple[Path, dict[str, Any]]] = []
    probe_runs: list[tuple[Path, dict[str, Any]]] = []

    for rdir in run_dirs:
        m = read_json(rdir / "metrics.json")
        rcfg = (
            yaml.safe_load((rdir / "config.yaml").read_text(encoding="utf-8"))
            if (rdir / "config.yaml").exists()
            else {}
        )
        if "pass_at_1" in m:
            _check_dev_split_consistency(rdir.name, rcfg, m)
            eval_runs.append((rdir, m, rcfg))
        elif "completed_steps" in m:
            train_runs.append((rdir, m, rcfg))
        elif "retention_rate" in m:
            cache_runs.append((rdir, m))
        elif "enabled_probes" in m:
            probe_runs.append((rdir, m))

    if cache_runs:
        print("\n--- Teacher Cache Runs ---")
        for rdir, m in cache_runs:
            pver = m.get("prompt_version", "v1")
            print(
                f"  {rdir.name:42s} | {pver:2s} | retention={_fmt_pct(m.get('retention_rate'))} "
                f"({m.get('correct_examples')}/{m.get('total_examples')}) "
                f"| strict_fmt={_fmt_pct(m.get('strict_format_rate'))}"
            )

    if train_runs:
        print("\n--- GKD Training Runs & Per-Stage Parity Check ---")
        stage_tuples: dict[tuple[str, Any], set[tuple[Any, ...]]] = {}
        for rdir, m, rcfg in train_runs:
            selected_n = (m.get("teacher_cache_stats") or {}).get("selected_count")
            tcfg = rcfg.get("train") or {}
            pcfg = rcfg.get("paths") or {}
            mcfg = rcfg.get("models") or {}
            lr_val = tcfg.get("lr")
            if not m.get("smoke"):
                st = str(m.get("stage", "unknown"))
                seed_val = rcfg.get("seed", 42)
                phash = compute_prompt_hash(rcfg)[:12] if rcfg else "none"
                stage_tuples.setdefault((st, seed_val), set()).add(
                    (
                        m.get("target_steps"),
                        m.get("effective_batch_size"),
                        selected_n,
                        lr_val,
                        tcfg.get("epochs"),
                        tcfg.get("max_seq_len"),
                        mcfg.get("student_name"),
                        phash,
                        pcfg.get("teacher_cache_file"),
                        (m.get("epoch_response_cache_sha256") or "none")[:12],
                    )
                )
            print(
                f"  {rdir.name:42s} | {str(m.get('loss_type')):3s} lambda={m.get('lambda_on_policy'):3.1f} "
                f"| steps={m.get('completed_steps')}/{m.get('target_steps')} "
                f"| bsz={m.get('effective_batch_size')} | N={selected_n} "
                f"| lr={lr_val} | loss: {m.get('initial_loss')} -> {m.get('final_loss')}"
            )
        for (st, seed_val), tuples in sorted(stage_tuples.items()):
            if len(tuples) > 1:
                print(f"  [INFO/MISMATCH stage={st} seed={seed_val}] Distinct settings count={len(tuples)}: {sorted(tuples)}")
            else:
                t0 = next(iter(tuples))
                print(
                    f"  [PARITY OK stage={st} seed={seed_val}] steps={t0[0]}, bsz={t0[1]}, N={t0[2]}, "
                    f"lr={t0[3]}, ep={t0[4]}, seq={t0[5]}, prompt={t0[7]}"
                )

    if eval_runs:
        print("\n--- GSM8K Evaluation Runs ---")
        print(
            f"  {'Run Name':42s} | {'Split':9s} | {'Prm':3s} | {'Pass@1':>7s} | {'Parse%':>7s} | {'Strict':>7s} "
            f"| {'Short':>7s} | {'Med':>7s} | {'Long':>7s} | {'AvgLen':>6s}"
        )
        print("  " + "-" * 112)
        for rdir, m, rcfg in eval_runs:
            bt = m.get("by_tercile") or {}
            s_p1 = (bt.get("short") or {}).get("pass_at_1")
            m_p1 = (bt.get("medium") or {}).get("pass_at_1")
            l_p1 = (bt.get("long") or {}).get("pass_at_1")
            split_lbl = resolve_eval_split_label(rcfg, m)
            pver = str((rcfg.get("prompt") or {}).get("version", "v1"))
            parse_r = _get_parse_rate(m)
            print(
                f"  {rdir.name:42s} | {split_lbl:9s} | {pver:3s} | {_fmt_pct(m.get('pass_at_1'))} "
                f"| {_fmt_pct(parse_r)} | {_fmt_pct(m.get('strict_pass_at_1'))} "
                f"| {_fmt_pct(s_p1)} | {_fmt_pct(m_p1)} | {_fmt_pct(l_p1)} "
                f"| {m.get('mean_response_token_len', 0.0):6.1f}"
            )
            if args.sync_brain and not rdir.name.startswith("smoke_"):
                added, _ = append_eval_to_brain(rdir)
                if added:
                    print(f"    -> Synced {rdir.name} to logs/RESULTS.md & logs/JOURNAL.md")

    if probe_runs:
        print("\n--- Diagnostic Probe Runs ---")
        for rdir, m in probe_runs:
            print(f"  Probe Run: {rdir.name} (probes={','.join(m.get('enabled_probes', []))})")
            drift = m.get("controlled_drift_summary") or {}
            for lbl, ds in drift.items():
                print(
                    f"    [Drift {lbl:12s}] FKL slope(late-early)={ds.get('fkl_slope_early_to_late'):+.4f}, "
                    f"RKL slope(late-early)={ds.get('rkl_slope_early_to_late'):+.4f}"
                )
            pert = m.get("perturbation_summary") or {}
            for lbl, ps in pert.items():
                print(
                    f"    [Perturb {lbl:10s}] stylistic_rec={_fmt_pct(ps.get('stylistic_recovery_rate'))}, "
                    f"cliff_rec={_fmt_pct(ps.get('cliff_recovery_rate'))}, "
                    f"cliff_30tok_fkl={ps.get('cliff_post_30tok_fkl')}"
                )
            rec = m.get("natural_error_recovery") or {}
            for lbl, rs in rec.items():
                print(
                    f"    [NatRec {lbl:11s}] err_rate={_fmt_pct(rs.get('error_rollout_rate'))}, "
                    f"P(corr|err)={_fmt_pct(rs.get('recovery_rate_given_error'))}, "
                    f"explicit_sc={_fmt_pct(rs.get('explicit_self_correction_rate_given_error'))}"
                )

    if args.compare:
        print("\n--- Paired Single-Run Comparisons (B minus A) ---")
        for run_a, run_b in args.compare:
            dir_a = _resolve_run_dir(run_a, outputs_dir)
            dir_b = _resolve_run_dir(run_b, outputs_dir)
            res = compare_eval_runs(read_jsonl(dir_a / "eval.jsonl"), read_jsonl(dir_b / "eval.jsonl"))
            a, b = res["a"], res["b"]
            ci_lo, ci_hi = res["ci_95"]
            c = res["contingency"]
            jp = res["diagnostic_jointly_parseable"]
            print(f"  Compare A={dir_a.name}  vs  B={dir_b.name}  (N={res['n']}):")
            print(
                f"    A: Pass@1={a['pass_at_1']*100:.2f}%, Parse={a['parse_rate']*100:.1f}%, "
                f"Strict={a['strict_pass_at_1']*100:.2f}%, MeanLen={a['mean_len']:.1f}, MedLen={a['median_len']:.1f}, "
                f"Trunc={a['truncation_rate']*100:.1f}%, Echo11={a['echo_answer_count']}/{a['echo_answer_denom']}, "
                f"EchoKW={a['echo_keyword_count']}/{a['echo_keyword_denom']}"
            )
            print(
                f"    B: Pass@1={b['pass_at_1']*100:.2f}%, Parse={b['parse_rate']*100:.1f}%, "
                f"Strict={b['strict_pass_at_1']*100:.2f}%, MeanLen={b['mean_len']:.1f}, MedLen={b['median_len']:.1f}, "
                f"Trunc={b['truncation_rate']*100:.1f}%, Echo11={b['echo_answer_count']}/{b['echo_answer_denom']}, "
                f"EchoKW={b['echo_keyword_count']}/{b['echo_keyword_denom']}"
            )
            print(
                f"    Headline Paired Bootstrap Delta (B-A): {res['delta']*100:+.2f} pp "
                f"[95% CI: {ci_lo*100:+.2f}, {ci_hi*100:+.2f}] (excludes_zero={res['excludes_zero']})"
            )
            print(
                f"    Secondary Exact McNemar: p={res['mcnemar_p']:.6f} "
                f"(n11={c['n11']}, n10[A only]={c['n10']}, n01[B only]={c['n01']}, n00={c['n00']})"
            )
            print(
                f"    [Diagnostic only — post-treatment selection] Jointly parseable N={jp['n']}: "
                f"A={jp['a_correct']}/{jp['n']} ({jp['a_acc']*100:.2f}%) vs "
                f"B={jp['b_correct']}/{jp['n']} ({jp['b_acc']*100:.2f}%)"
            )

    if args.parity_group:
        print("\n--- Explicit Training Recipe Parity Checks ---")
        for csv_runs in args.parity_group:
            names = [x.strip() for x in csv_runs.split(",") if x.strip()]
            dirs = [_resolve_train_dir(n, outputs_dir) for n in names]
            recipes = []
            seeds = []
            for d in dirs:
                m = read_json(d / "metrics.json")
                rcfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
                recipes.append((d.name, _extract_recipe_dict(m, rcfg)))
                seeds.append(rcfg.get("seed"))
            ref_name, ref_rec = recipes[0]
            diffs: list[str] = []
            for rname, rec in recipes[1:]:
                for k, v in ref_rec.items():
                    if rec.get(k) != v:
                        diffs.append(f"{rname}.{k}={rec.get(k)!r} != {ref_name}.{k}={v!r}")
            dup_seeds = len(set(seeds)) != len(seeds)
            if diffs:
                print(f"  [PARITY FAIL] ({', '.join(names)}): " + "; ".join(diffs))
            else:
                print(
                    f"  [PARITY OK] ({', '.join(names)}) | seeds={seeds} (distinct={not dup_seeds}) "
                    f"| steps={ref_rec['target_steps']}, layout={ref_rec['per_device_batch_size']}x{ref_rec['grad_accum_steps']}, "
                    f"gc={ref_rec['gradient_checkpointing']}, lr={ref_rec['lr']}, ep={ref_rec['epochs']}, "
                    f"loss={ref_rec['loss_type']}, lam={ref_rec['lambda_on_policy']}, prompt={ref_rec['prompt_hash']}"
                )

    if args.compare_group:
        print("\n--- Paired Multi-Seed Group Comparisons (Group B minus Group A) ---")
        for csv_a, csv_b in args.compare_group:
            names_a = [x.strip() for x in csv_a.split(",") if x.strip()]
            names_b = [x.strip() for x in csv_b.split(",") if x.strip()]
            dirs_a = [_resolve_run_dir(n, outputs_dir) for n in names_a]
            dirs_b = [_resolve_run_dir(n, outputs_dir) for n in names_b]
            if len({d.resolve() for d in dirs_a}) != len(dirs_a):
                raise ValueError(f"Duplicate run folder in Group A: {names_a}")
            if len({d.resolve() for d in dirs_b}) != len(dirs_b):
                raise ValueError(f"Duplicate run folder in Group B: {names_b}")

            protocols = set()
            for d in dirs_a + dirs_b:
                em = read_json(d / "metrics.json")
                ep = em.get("eval_protocol") or {}
                protocols.add((em.get("split"), ep.get("batch_size"), ep.get("max_new_tokens"), ep.get("gpu_name")))
            if len(protocols) > 1:
                print(f"  [EVAL PROTOCOL MISMATCH] Distinct (split, bsz, max_new_tokens, gpu): {sorted(protocols)}")

            recs_a = [read_jsonl(d / "eval.jsonl") for d in dirs_a]
            recs_b = [read_jsonl(d / "eval.jsonl") for d in dirs_b]
            res = compare_eval_groups(recs_a, recs_b)
            ci_lo, ci_hi = res["ci_95"]
            p_lo, p_hi = res["ci_95_problem_only"]
            h_lo, h_hi = res["ci_95_hierarchical"]
            bp = res["base_parseable"]
            bp_lo, bp_hi = bp["ci_95"]
            print(
                f"  Group A ({res['num_seeds_a']} runs: {', '.join(names_a)}) vs "
                f"Group B ({res['num_seeds_b']} runs: {', '.join(names_b)}) (N={res['n']}):"
            )
            print(
                f"    Group A: Mean Pass@1={res['mean_pass_a']*100:.2f}% (Strict={res['mean_strict_pass_a']*100:.2f}%, "
                f"SD={res['sd_pass_a']*100:.2f} pp, seeds={[round(x*100, 2) for x in res['seed_pass_a']]}), "
                f"Parse={res['mean_parse_a']*100:.1f}%"
            )
            print(
                f"    Group B: Mean Pass@1={res['mean_pass_b']*100:.2f}% (Strict={res['mean_strict_pass_b']*100:.2f}%, "
                f"SD={res['sd_pass_b']*100:.2f} pp, seeds={[round(x*100, 2) for x in res['seed_pass_b']]}), "
                f"Parse={res['mean_parse_b']*100:.1f}%"
            )
            print(
                f"    Headline Conservative Paired CI (B-A): {res['delta']*100:+.2f} pp "
                f"[95% CI: {ci_lo*100:+.2f}, {ci_hi*100:+.2f}] (ci_lo>0={res['ci_lo_gt_zero']})"
            )
            print(
                f"      problem-only CI=[{p_lo*100:+.2f}, {p_hi*100:+.2f}], "
                f"two-level (seed+problem) CI=[{h_lo*100:+.2f}, {h_hi*100:+.2f}]"
            )
            if res["num_seeds_a"] == 1:
                print(
                    f"      baseline-parseable subset (N={bp['n']}): {bp['delta']*100:+.2f} pp "
                    f"[95% CI: {bp_lo*100:+.2f}, {bp_hi*100:+.2f}] (ci_lo>0={bp['ci_lo_gt_zero']})"
                )
                c1 = res["ci_lo_gt_zero"]
                c2 = res["all_b_beat_a"]
                c3 = bp["ci_lo_gt_zero"]
                c4 = res["mean_parse_b"] >= 0.95
                verdict = "PASS" if (c1 and c2 and c3 and c4) else "FAIL"
                print(
                    f"    GATE: cond1(ci_lo>0)={'PASS' if c1 else 'FAIL'} | "
                    f"cond2(all_seeds>base)={'PASS' if c2 else 'FAIL'} | "
                    f"cond3(parseable_ci_lo>0)={'PASS' if c3 else 'FAIL'} | "
                    f"cond4(parse>=95%)={'PASS' if c4 else 'FAIL'} -> {verdict}"
                )

    print("=" * 116)


if __name__ == "__main__":
    main()
