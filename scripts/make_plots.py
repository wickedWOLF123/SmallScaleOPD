#!/usr/bin/env python3
"""Generate publication-ready plots from Step 1 training logs and Step 2 probe outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.plotting import generate_all_plots_for_probes_run
from distill.utils import load_config, resolve_path


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Render diagnostic plots for Distill-GSM8K.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--probes-run-dir",
        type=str,
        required=True,
        help="Path to Step 2 run directory (e.g. outputs/step2_probes_261205-0500).",
    )
    return parser.parse_known_args()


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(args.config, args.set_overrides, unknown)
    probes_run_dir = resolve_path(args.probes_run_dir)
    outputs_root = resolve_path(cfg["paths"]["outputs_dir"])
    created = generate_all_plots_for_probes_run(probes_run_dir, outputs_root=outputs_root)
    print(f"[make_plots] Created {len(created)} figure(s):")
    for p in created:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
