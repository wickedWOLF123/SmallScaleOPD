#!/usr/bin/env python3
"""Create deterministic GSM8K pilot splits: train_2k_ids.json & eval_500_ids.json (seed=42)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python scripts/make_splits.py` without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from distill.data import create_and_save_dev_split, create_and_save_splits, load_gsm8k_split
from distill.utils import load_config


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Generate deterministic GSM8K train_2k and eval_500 split files."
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
        "--force-dev",
        action="store_true",
        help="Allow regenerating data/splits/dev_500_ids.json without touching frozen train_2k/eval_500 splits.",
    )
    parser.add_argument(
        "--i-know-splits-are-frozen",
        action="store_true",
        help="Explicitly allow overwriting frozen train_2k_ids.json and eval_500_ids.json.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Verify split loading on smoke.num_examples (20) items after ensuring splits exist.",
    )
    return parser.parse_known_args()


def main() -> None:
    args, unknown = parse_args()
    cfg = load_config(
        config_path=args.config,
        set_overrides=args.set_overrides,
        unknown_cli_args=unknown,
    )

    try:
        paths = create_and_save_splits(cfg, force=args.i_know_splits_are_frozen)
        print(f"[make_splits] Created train split: {paths['train_split']}")
        print(f"[make_splits] Created eval split:  {paths['eval_split']}")
    except FileExistsError as exc:
        if args.smoke:
            print(f"[make_splits] Existing splits found ({exc}); running --smoke verification.")
        else:
            print(f"[make_splits] {exc}")
            print("[make_splits] Verifying existing splits integrity...")

    try:
        dev_path = create_and_save_dev_split(cfg, force=args.force_dev)
        print(f"[make_splits] Created dev split:   {dev_path}")
    except FileExistsError as exc:
        if args.smoke:
            print(f"[make_splits] Existing dev split found ({exc}); running --smoke verification.")
        else:
            print(f"[make_splits] {exc}")
            print("[make_splits] Verifying existing dev split integrity...")

    limit = int(cfg["smoke"]["num_examples"]) if args.smoke else None
    train_recs = load_gsm8k_split(cfg, split="train_2k", limit=limit)
    dev_recs = load_gsm8k_split(cfg, split="dev_500", limit=limit)
    eval_recs = load_gsm8k_split(cfg, split="eval_500", limit=limit)
    if not args.smoke:
        train_ids = {r["id"] for r in train_recs}
        dev_ids = {r["id"] for r in dev_recs}
        if not train_ids.isdisjoint(dev_ids):
            raise RuntimeError("Integrity error: train_2k and dev_500 overlap!")
    print(
        f"[make_splits] Verified OK — loaded {len(train_recs)} train_2k "
        f"(first={train_recs[0]['id']}, gold={train_recs[0]['gold_answer']}), "
        f"{len(dev_recs)} dev_500 "
        f"(first={dev_recs[0]['id']}, gold={dev_recs[0]['gold_answer']}), and "
        f"{len(eval_recs)} eval_500 "
        f"(first={eval_recs[0]['id']}, gold={eval_recs[0]['gold_answer']})."
    )


if __name__ == "__main__":
    main()
