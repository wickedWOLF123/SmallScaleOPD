#!/usr/bin/env python3
"""Bundle code, configs, tests, and splits into a compact tar.gz for Colab IDE Extension VMs.

Usage on Mac before using the Colab IDE Extension (when not mounting Google Drive):
  python scripts/pack_for_colab.py
Then upload `distill_colab_bundle.tar.gz` to `/content/` in the Colab runtime; Cell 1
of every notebook automatically unpacks it and sets PROJECT_ROOT + CHECKPOINTS_DIR.
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path


INCLUDE_PATHS = (
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "configs",
    "src",
    "scripts",
    "tests",
    "data/splits",
    "data/teacher_train_2k.jsonl",
    "data/teacher_train_2k_v2.jsonl",
    "data/teacher_train_full_v2.jsonl",
    "data/teacher_train_2k_v2_boxed.jsonl",
    "data/teacher_train_full_v2_boxed.jsonl",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create compact bundle for remote Colab kernels.")
    parser.add_argument(
        "--output",
        type=str,
        default="distill_colab_bundle.tar.gz",
        help="Output archive path relative to distill-gsm8k/.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_path = (root / args.output).resolve()

    def _filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if any(part in ("__pycache__", ".pytest_cache", ".DS_Store") for part in Path(tarinfo.name).parts):
            return None
        if tarinfo.name.endswith((".pyc", ".pyo")):
            return None
        return tarinfo

    with tarfile.open(out_path, "w:gz") as tf:
        for rel in INCLUDE_PATHS:
            target = root / rel
            if target.exists():
                tf.add(target, arcname=f"distill-gsm8k/{rel}", filter=_filter)

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[pack_for_colab] Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
