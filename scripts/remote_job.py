#!/usr/bin/env python3
"""Run one experiment job on a remote GPU box (Colab, RunPod or Modal) and pack what it produced.

This file adds no experiment logic. It unpacks the code bundle, runs the shell command in
JOB_CMD from the project root (the normal scripts/*.py CLIs), then writes one archive holding
everything the job created so it can be copied back to the Mac:

  distill-gsm8k/outputs/<run_name>/...      new run folders
  checkpoints/<run_name>/final/...          final LoRA adapters of new training runs
  distill-gsm8k/data/...                    teacher cache / terciles, if the job (re)wrote them

Unpack on the Mac from distill-gsm8k/ with (-k never overwrites an existing file):
  tar -xkzf <archive> -C ..

Settings come from environment variables, so the same file works through `colab exec -f`
(which sends the file's text to the kernel: no argv, no __file__), plain `python`, and Modal:

  JOB_CMD      required. Shell command, run with bash from the project root. Use explicit
               --run-name values so later commands can find earlier outputs, and write
               "$CHECKPOINTS_DIR/<run_name>/final" for adapters.
  JOB_ID       label for the archive name (default: UTC timestamp).
  JOB_WORKDIR  folder holding distill_colab_bundle.tar.gz / distill-gsm8k (default: /content).
  JOB_INSTALL  "1" (default) pip-installs requirements.txt minus torch (Colab and RunPod images
               ship a CUDA torch); "0" skips it.

Optional: put checkpoints_bundle.tar.gz (made on the Mac with
`tar -czf checkpoints_bundle.tar.gz -C .. checkpoints/<run_name>/final ...`) next to the code
bundle to make earlier adapters available under $CHECKPOINTS_DIR.
"""

from __future__ import annotations

import datetime as _dt
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BUNDLE_NAME = "distill_colab_bundle.tar.gz"
CHECKPOINTS_BUNDLE_NAME = "checkpoints_bundle.tar.gz"
PROJECT_DIR_NAME = "distill-gsm8k"
DATA_FILES_TO_RETURN = (
    "data/teacher_train_2k.jsonl",
    "data/teacher_train_full.jsonl",
    "data/teacher_train_2k_v2.jsonl",
    "data/teacher_train_full_v2.jsonl",
    "data/teacher_train_2k_v2_boxed.jsonl",
    "data/teacher_train_full_v2_boxed.jsonl",
    "data/splits/eval_500_terciles.json",
)


def _subdirs(path: Path) -> set[str]:
    return {p.name for p in path.iterdir() if p.is_dir()} if path.is_dir() else set()


def _install_requirements(project_root: Path) -> None:
    lines = (project_root / "requirements.txt").read_text().splitlines()
    kept = [ln for ln in lines if ln.strip() and not ln.strip().startswith(("#", "torch=="))]
    filtered = project_root.parent / "requirements_no_torch.txt"
    filtered.write_text("\n".join(kept) + "\n")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", str(filtered)], check=True
    )


def run_job() -> Path:
    cmd = os.environ.get("JOB_CMD", "").strip()
    if not cmd:
        raise RuntimeError("JOB_CMD is empty: nothing to run.")
    job_id = os.environ.get("JOB_ID") or _dt.datetime.now(_dt.timezone.utc).strftime("%y%m%d-%H%M%S")
    workdir = Path(os.environ.get("JOB_WORKDIR", "/content")).resolve()
    project_root = workdir / PROJECT_DIR_NAME

    for name in (BUNDLE_NAME, CHECKPOINTS_BUNDLE_NAME):
        bundle = workdir / name
        if bundle.exists():
            with tarfile.open(bundle, "r:gz") as tf:
                tf.extractall(workdir)
            print(f"[remote_job] Unpacked {bundle}")
    if not (project_root / "configs" / "base.yaml").exists():
        raise FileNotFoundError(
            f"{project_root} has no configs/base.yaml. Upload {BUNDLE_NAME} to {workdir} first."
        )

    checkpoints_dir = Path(os.environ.get("CHECKPOINTS_DIR") or workdir / "checkpoints").resolve()
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = Path(os.environ.get("OUTPUTS_DIR") or project_root / "outputs").resolve()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if os.environ.get("JOB_INSTALL", "1") == "1":
        _install_requirements(project_root)

    env = dict(os.environ)
    env["PROJECT_ROOT"] = str(project_root)
    env["CHECKPOINTS_DIR"] = str(checkpoints_dir)
    env["OUTPUTS_DIR"] = str(outputs_dir)
    env["PYTHONUNBUFFERED"] = "1"
    # `python` in JOB_CMD must be the interpreter that has the packages.
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"

    outputs_before = _subdirs(outputs_dir)
    checkpoints_before = _subdirs(checkpoints_dir)
    started = time.time()

    print(f"[remote_job] job={job_id} cwd={project_root}\n[remote_job] $ {cmd}", flush=True)
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        cwd=project_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    returncode = proc.wait()
    minutes = (time.time() - started) / 60.0

    # Pack even when the command failed, so logs of the failed run come back too.
    archive = workdir / f"job_{job_id}.tar.gz"
    packed: list[str] = []
    with tarfile.open(archive, "w:gz") as tf:
        for name in sorted(_subdirs(outputs_dir) - outputs_before):
            tf.add(outputs_dir / name, arcname=f"{PROJECT_DIR_NAME}/outputs/{name}")
            packed.append(f"outputs/{name}")
        for name in sorted(_subdirs(checkpoints_dir) - checkpoints_before):
            final = checkpoints_dir / name / "final"
            if final.is_dir():
                tf.add(final, arcname=f"checkpoints/{name}/final")
                packed.append(f"../checkpoints/{name}/final")
        for rel in DATA_FILES_TO_RETURN:
            f = project_root / rel
            if f.exists() and f.stat().st_mtime >= started:
                tf.add(f, arcname=f"{PROJECT_DIR_NAME}/{rel}")
                packed.append(rel)

    size_mb = archive.stat().st_size / 1e6
    print(f"\n[remote_job] exit_code={returncode} minutes={minutes:.1f}")
    print(f"[remote_job] Packed {len(packed)} item(s) into {archive} ({size_mb:.1f} MB):")
    for item in packed:
        print(f"[remote_job]   {item}")
    if returncode != 0:
        raise RuntimeError(f"JOB_CMD failed with exit code {returncode} (archive still written).")
    return archive


if __name__ == "__main__":
    run_job()
