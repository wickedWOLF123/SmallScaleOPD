"""Publication-ready matplotlib figure generators for Step 1–3 GSM8K distillation outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from distill.utils import read_json, read_jsonl


PALETTE = {
    "base_0.5b": "#7f8c8d",
    "fkl_off": "#2980b9",
    "fkl_on": "#1abc9c",
    "rkl_off": "#e67e22",
    "rkl_on": "#c0392b",
    "teacher_3b": "#2c3e50",
}


def _color_for(label: str, idx: int = 0) -> str:
    if label in PALETTE:
        return PALETTE[label]
    for k, c in PALETTE.items():
        if k in label.lower():
            return c
    fallback = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12", "#34495e"]
    return fallback[idx % len(fallback)]


def plot_length_stratified_accuracy(
    length_report: dict[str, Any],
    save_path: Path,
) -> Path:
    """Bar chart of Overall + Short / Medium / Long greedy pass@1 across models."""
    models_dict: dict[str, Any] = length_report.get("models", {})
    labels = list(models_dict.keys())
    if not labels:
        raise ValueError("No models found in length_stratified report.")

    groups = ["Overall", "Short", "Medium", "Long"]
    x = np.arange(len(groups))
    width = min(0.8 / max(1, len(labels)), 0.18)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
    for idx, lbl in enumerate(labels):
        m = models_dict[lbl]
        terc = m.get("by_tercile") or {}
        vals = [
            float(m.get("overall_pass_at_1", 0.0)) * 100.0,
            float((terc.get("short") or {}).get("pass_at_1", 0.0)) * 100.0,
            float((terc.get("medium") or {}).get("pass_at_1", 0.0)) * 100.0,
            float((terc.get("long") or {}).get("pass_at_1", 0.0)) * 100.0,
        ]
        offset = (idx - (len(labels) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=lbl, color=_color_for(lbl, idx))
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    h + 0.8,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=11)
    ax.set_ylabel("Greedy Pass@1 (%)", fontsize=11)
    ax.set_ylim(0, 105)
    q33 = length_report.get("q33_token_len")
    q67 = length_report.get("q67_token_len")
    subtitle = f" (3B Tercile Cutoffs: <= {q33:.0f} / <= {q67:.0f} tokens)" if q33 and q67 else ""
    ax.set_title(f"GSM8K Pass@1 Overall & Stratified by Teacher Horizon{subtitle}", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9, ncol=min(3, len(labels)))
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def plot_controlled_drift_curves(
    drift_files: dict[str, dict[str, Any]],
    save_path: Path,
    kl_kind: str = "fkl",
) -> Path:
    """Two-panel plot: (left) Student-prefix KL vs Teacher-prefix KL; (right) Delta(t/H)."""
    if not drift_files:
        raise ValueError("No drift probe dictionaries provided.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    for idx, (lbl, payload) in enumerate(drift_files.items()):
        norm = payload[kl_kind]["normalized"]
        u = np.asarray(norm["u_centers"], dtype=np.float64)
        kl_s = np.asarray(norm["kl_student_mean"], dtype=np.float64)
        kl_t = np.asarray(norm["kl_teacher_mean"], dtype=np.float64)
        delta = np.asarray(norm["delta_mean"], dtype=np.float64)
        delta_se = np.asarray(norm["delta_se"], dtype=np.float64)
        color = _color_for(lbl, idx)

        ax1.plot(u, kl_s, label=f"{lbl} (student prefix)", color=color, linewidth=2.0)
        ax1.plot(u, kl_t, linestyle="--", color=color, alpha=0.65, linewidth=1.4)

        ax2.plot(u, delta, label=lbl, color=color, linewidth=2.0)
        ax2.fill_between(u, delta - delta_se, delta + delta_se, color=color, alpha=0.18)

    ax1.set_xlabel("Normalized Position $t / H$", fontsize=10.5)
    ax1.set_ylabel(f"Per-Token {kl_kind.upper()} (nats)", fontsize=10.5)
    ax1.set_title("Prefix Divergence: Solid = Student, Dashed = Teacher", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.axhline(0.0, color="#333333", linestyle=":", linewidth=1.1)
    ax2.set_xlabel("Normalized Position $t / H$", fontsize=10.5)
    ax2.set_ylabel(r"Controlled Drift $\Delta(t/H) = \mathrm{KL}_{\mathrm{stu}} - \mathrm{KL}_{\mathrm{tea}}$", fontsize=10.5)
    ax2.set_title("Exposure-Bias Drift Across Reasoning Horizon", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def plot_perturbation_and_recovery(
    perturbation_summary: dict[str, Any],
    recovery_summary: dict[str, Any] | None,
    save_path: Path,
) -> Path:
    """Two-panel plot: (left) Stylistic vs Cliff recovery; (right) Post-30-token FKL or Natural Recovery."""
    labels = list(perturbation_summary.keys())
    if not labels:
        raise ValueError("Empty perturbation_summary.")

    x = np.arange(len(labels))
    width = 0.35
    stylistic = [
        float(perturbation_summary[k].get("stylistic_recovery_rate") or 0.0) * 100.0 for k in labels
    ]
    cliff = [
        float(perturbation_summary[k].get("cliff_recovery_rate") or 0.0) * 100.0 for k in labels
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    ax1.bar(x - width / 2, stylistic, width, label="Stylistic Prefix", color="#2980b9")
    ax1.bar(x + width / 2, cliff, width, label="Arithmetic Cliff (±1)", color="#c0392b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylabel("Final Answer Recovery (%)", fontsize=10.5)
    ax1.set_ylim(0, 105)
    ax1.set_title("50-Problem Perturbation Recovery Rate", fontsize=11)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=9)

    stu_labels = [k for k in labels if perturbation_summary[k].get("cliff_post_30tok_fkl") is not None]
    if stu_labels:
        sx = np.arange(len(stu_labels))
        s_fkl = [float(perturbation_summary[k]["stylistic_post_30tok_fkl"]) for k in stu_labels]
        c_fkl = [float(perturbation_summary[k]["cliff_post_30tok_fkl"]) for k in stu_labels]
        ax2.bar(sx - width / 2, s_fkl, width, label="Post-Stylistic 30-tok FKL", color="#1abc9c")
        ax2.bar(sx + width / 2, c_fkl, width, label="Post-Cliff 30-tok FKL", color="#e67e22")
        ax2.set_xticks(sx)
        ax2.set_xticklabels(stu_labels, rotation=20, ha="right")
        ax2.set_ylabel("Mean 30-Token FKL to Teacher (nats)", fontsize=10.5)
        ax2.set_title("Immediate Post-Perturbation Divergence", fontsize=11)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(fontsize=9)
    elif recovery_summary:
        r_labels = list(recovery_summary.keys())
        rx = np.arange(len(r_labels))
        rec_rates = [
            float(recovery_summary[k].get("recovery_rate_given_error") or 0.0) * 100.0
            for k in r_labels
        ]
        ax2.bar(rx, rec_rates, width=0.5, color="#8e44ad")
        ax2.set_xticks(rx)
        ax2.set_xticklabels(r_labels, rotation=20, ha="right")
        ax2.set_ylabel("P(Correct | Arith Error) (%)", fontsize=10.5)
        ax2.set_title("Natural Error Recovery Rate", fontsize=11)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def plot_training_loss_curves(
    train_run_dirs: list[Path],
    save_path: Path,
) -> Path:
    """Plot optimizer-step loss trajectories across GKD training folders."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    plotted = 0
    for idx, rdir in enumerate(train_run_dirs):
        log_file = rdir / "train_log.jsonl"
        if not log_file.exists():
            continue
        rows = read_jsonl(log_file)
        if not rows:
            continue
        steps = [int(r["step"]) for r in rows]
        losses = [float(r["loss"]) for r in rows]
        ax.plot(steps, losses, label=rdir.name, linewidth=1.8, color=_color_for(rdir.name, idx))
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        raise ValueError("No non-empty train_log.jsonl files found to plot.")

    ax.set_xlabel("Optimizer Step", fontsize=10.5)
    ax.set_ylabel("Masked Response Token KL Loss (nats)", fontsize=10.5)
    ax.set_title("Token-Level GKD Training Loss Curves", fontsize=11.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def generate_all_plots_for_probes_run(
    probes_run_dir: Path,
    outputs_root: Path | None = None,
) -> list[Path]:
    """Generate all available diagnostic figures from a Step 2 probes run folder."""
    probes_dir = probes_run_dir / "probes"
    plots_dir = probes_run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    len_file = probes_dir / "length_stratified.json"
    if len_file.exists():
        created.append(
            plot_length_stratified_accuracy(
                read_json(len_file), plots_dir / "fig1_length_stratified_pass1.png"
            )
        )

    drift_jsons = sorted(probes_dir.glob("drift_*.json"))
    if drift_jsons:
        drift_map = {p.stem.replace("drift_", ""): read_json(p) for p in drift_jsons}
        created.append(
            plot_controlled_drift_curves(
                drift_map, plots_dir / "fig2a_controlled_drift_fkl.png", kl_kind="fkl"
            )
        )
        created.append(
            plot_controlled_drift_curves(
                drift_map, plots_dir / "fig2b_controlled_drift_rkl.png", kl_kind="rkl"
            )
        )

    metrics_path = probes_run_dir / "metrics.json"
    if metrics_path.exists():
        mm = read_json(metrics_path)
        if mm.get("perturbation_summary"):
            created.append(
                plot_perturbation_and_recovery(
                    mm["perturbation_summary"],
                    mm.get("natural_error_recovery"),
                    plots_dir / "fig3_perturbation_and_recovery.png",
                )
            )

    if outputs_root and outputs_root.exists():
        train_dirs = [
            d
            for d in sorted(outputs_root.iterdir())
            if d.is_dir() and (d / "train_log.jsonl").exists() and not d.name.startswith("smoke_")
        ]
        if not train_dirs:
            train_dirs = [
                d for d in sorted(outputs_root.iterdir()) if d.is_dir() and (d / "train_log.jsonl").exists()
            ]
        if train_dirs:
            created.append(plot_training_loss_curves(train_dirs, plots_dir / "fig4_training_loss.png"))

    return created
