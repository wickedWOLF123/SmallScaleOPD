"""Run one experiment job on Modal (backup provider, $30 budget). NOT YET RUN LIVE: do a --smoke job first.

It ships this project folder, runs JOB_CMD through scripts/remote_job.py, and unpacks the
resulting archive into outputs/ and ../checkpoints/ on the Mac (existing files are never
overwritten). Final adapters also stay on the Modal volume, so a later Modal job can use
"$CHECKPOINTS_DIR/<run_name>/final".

Usage (from distill-gsm8k/):
  modal run scripts/modal_app.py --job-id p1-rkl-on-smoke \
    --cmd 'python scripts/train_gkd.py --config configs/pilot/rkl_on.yaml --smoke'

GPU and time cap are fixed when the app is launched, from the local environment:
  JOB_GPU=A100 JOB_TIMEOUT_MIN=180 modal run scripts/modal_app.py --job-id ... --cmd '...'
Defaults: L4, 120 minutes. The timeout is the hard stop on what one job can cost.
"""

import os
import pathlib
import subprocess

import modal

PROJECT = pathlib.Path(__file__).resolve().parent.parent  # distill-gsm8k/
WORKDIR = "/root/work"
VOL = "/vol"

GPU = os.environ.get("JOB_GPU", "L4")
TIMEOUT_MIN = int(os.environ.get("JOB_TIMEOUT_MIN", "120"))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(PROJECT / "requirements.txt"))
    .add_local_dir(
        str(PROJECT),
        remote_path=f"{WORKDIR}/distill-gsm8k",
        ignore=[
            ".venv", ".env", ".env.local", ".git", ".pytest_cache", "**/__pycache__",
            "outputs", "incoming", "notebooks", "plans", "audits", "*.tar.gz", "*.egg-info",
        ],
    )
)
volume = modal.Volume.from_name("distill-gsm8k", create_if_missing=True)


def _hf_secrets() -> list:
    """HF_TOKEN from the local environment or distill-gsm8k/.env, sent as a Modal secret (never baked into the image)."""
    token = os.environ.get("HF_TOKEN", "")
    env_file = PROJECT / ".env"
    if not token and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip().strip("'\"")
    return [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


app = modal.App("distill-gsm8k", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT_MIN * 60, volumes={VOL: volume}, secrets=_hf_secrets())
def run_job(cmd: str, job_id: str) -> str:
    """Runs the job; returns the archive's path inside the volume."""
    import shutil

    env = dict(
        os.environ,
        JOB_CMD=cmd,
        JOB_ID=job_id,
        JOB_WORKDIR=WORKDIR,
        JOB_INSTALL="0",
        CHECKPOINTS_DIR=f"{VOL}/checkpoints",
        HF_HOME=f"{VOL}/hf",
    )
    proc = subprocess.run(
        ["python", "scripts/remote_job.py"], cwd=f"{WORKDIR}/distill-gsm8k", env=env
    )
    archive = pathlib.Path(WORKDIR) / f"job_{job_id}.tar.gz"
    rel = f"jobs/{archive.name}"
    if archive.exists():
        (pathlib.Path(VOL) / "jobs").mkdir(parents=True, exist_ok=True)
        shutil.copy(archive, pathlib.Path(VOL) / rel)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Job {job_id} failed (exit {proc.returncode}); logs in {rel} if packed.")
    return rel


@app.local_entrypoint()
def main(cmd: str, job_id: str):
    print(f"[modal_app] gpu={GPU} timeout={TIMEOUT_MIN}min job={job_id} hf_token={'yes' if _hf_secrets() else 'no'}")
    rel = run_job.remote(cmd, job_id)
    incoming = PROJECT / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    local = incoming / pathlib.Path(rel).name
    with open(local, "wb") as f:
        for chunk in volume.read_file(rel):
            f.write(chunk)
    # -k: never overwrite an existing run folder, checkpoint or data file.
    subprocess.run(["tar", "-xkzf", str(local), "-C", str(PROJECT.parent)], check=True)
    print(f"[modal_app] Downloaded {local} and unpacked into outputs/ and ../checkpoints/")
