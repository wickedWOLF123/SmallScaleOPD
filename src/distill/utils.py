"""Utilities for configuration loading, seeding, immutable run folders, and logging."""

from __future__ import annotations

import copy
import datetime as dt
import importlib.metadata
import json
import os
import platform
import random
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


TRACKED_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "bitsandbytes",
    "pyyaml",
)


def get_project_root() -> Path:
    """Return PROJECT_ROOT from env or package relative location (distill-gsm8k/)."""
    env_root = os.environ.get("PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def resolve_path(path_like: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a path relative to PROJECT_ROOT without hard-coding machine paths."""
    p = Path(path_like).expanduser()
    if p.is_absolute():
        return p.resolve()
    root = project_root or get_project_root()
    return (root / p).resolve()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into a deep copy of base."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_override_value(raw: str) -> Any:
    """Parse CLI scalar/list/bool/null override strings safely."""
    stripped = raw.strip()
    if stripped == "":
        return ""
    # Prevent YAML 1.1 from turning 'on'/'off'/'yes'/'no' into booleans
    if stripped.lower() in ("on", "off", "yes", "no"):
        return stripped.lower()
    # Handle scientific notation like '5e-5' that PyYAML 1.1 treats as string
    try:
        if any(c in stripped for c in ("e", "E")) and not stripped.startswith(("'", '"')):
            return float(stripped)
    except ValueError:
        pass
    try:
        val = yaml.safe_load(stripped)
    except yaml.YAMLError:
        return raw
    return val


def apply_dotted_override(cfg: dict[str, Any], dotted_key: str, raw_value: str) -> None:
    """Apply 'a.b.c' = value onto nested config dictionary."""
    parts = [p for p in dotted_key.strip().split(".") if p]
    if not parts:
        raise ValueError(f"Invalid empty override key: {dotted_key!r}")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = parse_override_value(raw_value)


def parse_unknown_cli_overrides(unknown_args: list[str]) -> list[tuple[str, str]]:
    """Parse ['--models.dtype=fp16', '--seed', '123', 'train.lr=1e-4'] into (key, value) pairs."""
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(unknown_args):
        token = unknown_args[i]
        if token.startswith("--"):
            body = token[2:]
            if "=" in body:
                k, v = body.split("=", 1)
                pairs.append((k, v))
                i += 1
            else:
                if i + 1 >= len(unknown_args) or unknown_args[i + 1].startswith("--"):
                    pairs.append((body, "true"))
                    i += 1
                else:
                    pairs.append((body, unknown_args[i + 1]))
                    i += 2
        elif "=" in token and not token.startswith("-"):
            k, v = token.split("=", 1)
            pairs.append((k, v))
            i += 1
        else:
            raise ValueError(f"Unrecognized CLI override token: {token!r}")
    return pairs


def load_dotenv_if_present(project_root: Path | None = None) -> None:
    """Load key=value pairs from PROJECT_ROOT/.env into os.environ without overriding existing vars."""
    root = project_root or get_project_root()
    env_file = root / ".env"
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key and val and key not in os.environ:
            os.environ[key] = val


def load_config(
    config_path: str | Path | None = None,
    set_overrides: list[str] | None = None,
    unknown_cli_args: list[str] | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Load configs/base.yaml, merge optional --config file, and apply CLI + env overrides."""
    root = project_root or get_project_root()
    load_dotenv_if_present(root)
    base_yaml = resolve_path("configs/base.yaml", root)
    if not base_yaml.exists():
        raise FileNotFoundError(f"Missing base config at {base_yaml}")

    with base_yaml.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    if config_path is not None:
        custom_yaml = resolve_path(config_path, root)
        if not custom_yaml.exists():
            raise FileNotFoundError(f"Config file not found: {custom_yaml}")
        if custom_yaml.resolve() != base_yaml.resolve():
            with custom_yaml.open("r", encoding="utf-8") as f:
                override_cfg = yaml.safe_load(f) or {}
            cfg = deep_merge(cfg, override_cfg)

    # Environment overrides for external storage
    if os.environ.get("CHECKPOINTS_DIR"):
        cfg.setdefault("paths", {})["checkpoints_dir"] = os.environ["CHECKPOINTS_DIR"]
    if os.environ.get("OUTPUTS_DIR"):
        cfg.setdefault("paths", {})["outputs_dir"] = os.environ["OUTPUTS_DIR"]

    for item in set_overrides or []:
        if "=" not in item:
            raise ValueError(f"--set override must be 'key=value', got: {item!r}")
        k, v = item.split("=", 1)
        apply_dotted_override(cfg, k, v)

    for k, v in parse_unknown_cli_overrides(unknown_cli_args or []):
        apply_dotted_override(cfg, k, v)

    return cfg


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_timestamp(now: dt.datetime | None = None) -> str:
    """Format YYMMDD-HHMM timestamp per run naming convention."""
    ts = now or dt.datetime.now()
    return ts.strftime("%y%m%d-%H%M")


def format_run_name(
    cfg: dict[str, Any],
    run_name: str | None = None,
    run_tag: str | None = None,
    smoke: bool = False,
    now: dt.datetime | None = None,
) -> str:
    """Build canonical run name; prefix with 'smoke_' when smoke=True."""
    if run_name:
        name = run_name.strip()
    else:
        ts = make_timestamp(now)
        if run_tag:
            name = f"{run_tag}_{ts}"
        else:
            stage = cfg.get("stage", "step0")
            loss = cfg.get("loss_type", "none")
            policy = cfg.get("policy", "none")
            seed = cfg.get("seed", 42)
            name = f"{stage}_{loss}_{policy}_s{seed}_{ts}"

    if smoke and not name.startswith("smoke_"):
        name = f"smoke_{name}"
    return name


def prepare_run_dir(
    cfg: dict[str, Any],
    run_name: str,
    project_root: Path | None = None,
) -> Path:
    """Create outputs/<run_name>/; refuse to overwrite if it already exists."""
    root = project_root or get_project_root()
    outputs_dir = resolve_path(cfg["paths"]["outputs_dir"], root)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = outputs_dir / run_name
    if run_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing run folder: {run_dir}. "
            "Pass a distinct --run-name or wait for the next timestamp."
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    config_out = run_dir / "config.yaml"
    with config_out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir


def get_git_info(project_root: Path | None = None) -> dict[str, Any]:
    """Return git commit & dirty flag, falling back cleanly when not in a git repo."""
    root = project_root or get_project_root()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"git_commit": commit, "git_dirty": bool(status)}
    except Exception:
        return {"git_commit": "none", "git_dirty": None}


def get_hardware_and_packages() -> dict[str, Any]:
    """Capture runtime device/GPU information and installed package versions."""
    gpu_name = None
    gpu_count = 0
    gpu_vram_gb = None
    device_type = "cpu"
    if torch.cuda.is_available():
        device_type = "cuda"
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_vram_gb = round(props.total_memory / (1024**3), 2)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device_type = "mps"
        gpu_name = "Apple Silicon MPS"

    versions: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "device": device_type,
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "gpu_vram_gb": gpu_vram_gb,
        "package_versions": versions,
    }


def start_run_meta(
    run_name: str,
    cfg: dict[str, Any],
    smoke: bool = False,
    cli_args: list[str] | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Initialize metadata dictionary at run start and return it."""
    now_iso = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    meta: dict[str, Any] = {
        "run_name": run_name,
        "smoke": smoke,
        "seed": cfg.get("seed", 42),
        "start_time": now_iso,
        "end_time": None,
        "duration_sec": None,
        "cli_args": cli_args if cli_args is not None else sys.argv,
    }
    meta.update(get_git_info(project_root))
    meta.update(get_hardware_and_packages())
    return meta


def finalize_run_meta(run_dir: Path, meta: dict[str, Any], start_epoch_sec: float) -> dict[str, Any]:
    """Populate end_time/duration_sec and write meta.json into run_dir."""
    import time

    meta = copy.deepcopy(meta)
    meta["end_time"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    meta["duration_sec"] = round(time.time() - start_epoch_sec, 2)
    write_json(run_dir / "meta.json", meta)
    return meta


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def resolve_eval_split_label(cfg: dict[str, Any], metrics: dict[str, Any]) -> str:
    """Resolve human-readable split label, distinguishing dev_500 when eval_split_file was overridden."""
    split = str(metrics.get("split", "eval_500"))
    eval_split_file = str((cfg.get("paths") or {}).get("eval_split_file", ""))
    if split == "eval_500" and Path(eval_split_file).name == "dev_500_ids.json":
        return "dev_500"
    if split == "eval_500_smoke" and Path(eval_split_file).name == "dev_500_ids.json":
        return "dev_500_smoke"
    return split


def format_results_markdown_row(
    run_name: str,
    cfg: dict[str, Any],
    metrics: dict[str, Any],
    notes: str = "",
) -> str:
    """Format a single markdown table row for logs/RESULTS.md."""
    stage = cfg.get("stage", "step0")
    model_str = cfg.get("models", {}).get("eval_model", "")
    adapter = cfg.get("models", {}).get("adapter_path")
    if adapter:
        model_str = f"{Path(model_str).name}+{Path(adapter).name}"
    else:
        model_str = Path(model_str).name or str(model_str)

    loss = cfg.get("loss_type", "none")
    policy = cfg.get("policy", "none")
    split = resolve_eval_split_label(cfg, metrics)
    n = metrics.get("num_examples", 0)
    p1 = f"{metrics.get('pass_at_1', 0.0) * 100:.2f}%"
    if "parse_rate" in metrics and metrics["parse_rate"] is not None:
        parse_val = float(metrics["parse_rate"])
    else:
        parse_val = 1.0 - float(metrics.get("unparsed_rate", 0.0))
    parse_pct = f"{parse_val * 100:.1f}%"
    sp1 = f"{metrics.get('strict_pass_at_1', 0.0) * 100:.2f}%"
    sfmt = f"{metrics.get('strict_format_rate', 0.0) * 100:.1f}%"

    terc = metrics.get("by_tercile") or {}
    short_p1 = (
        f"{terc['short']['pass_at_1'] * 100:.1f}%"
        if "short" in terc and terc["short"].get("count", 0) > 0
        else "—"
    )
    med_p1 = (
        f"{terc['medium']['pass_at_1'] * 100:.1f}%"
        if "medium" in terc and terc["medium"].get("count", 0) > 0
        else "—"
    )
    long_p1 = (
        f"{terc['long']['pass_at_1'] * 100:.1f}%"
        if "long" in terc and terc["long"].get("count", 0) > 0
        else "—"
    )
    avg_tok = f"{metrics.get('mean_response_token_len', 0.0):.1f}"
    prompt_ver = str((cfg.get("prompt") or {}).get("version", "v1"))
    clean_notes = notes.replace("|", "/").strip()
    if f"prompt {prompt_ver}" not in clean_notes:
        clean_notes = f"prompt {prompt_ver}" + (f"; {clean_notes}" if clean_notes else "")
    return (
        f"| `{run_name}` | {stage} | `{model_str}` | {loss} | {policy} | "
        f"{split} | {n} | {p1} | {parse_pct} | {sp1} | {sfmt} | {short_p1} | {med_p1} | {long_p1} | "
        f"{avg_tok} | {clean_notes} |"
    )


def append_eval_to_brain(
    run_dir: Path,
    notes: str = "",
    project_root: Path | None = None,
) -> tuple[bool, str]:
    """Append eval results from outputs/<run_name>/ into logs/RESULTS.md and logs/JOURNAL.md."""
    root = project_root or get_project_root()
    with (run_dir / "config.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    metrics = read_json(run_dir / "metrics.json")
    meta_path = run_dir / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    run_name = meta.get("run_name", run_dir.name)

    row = format_results_markdown_row(run_name, cfg, metrics, notes=notes)
    results_md = resolve_path("logs/RESULTS.md", root)
    existing = results_md.read_text(encoding="utf-8") if results_md.exists() else ""
    if f"| `{run_name}` |" in existing:
        return False, row

    with results_md.open("a", encoding="utf-8") as f:
        if existing and not existing.endswith("\n"):
            f.write("\n")
        f.write(row + "\n")

    journal_md = resolve_path("logs/JOURNAL.md", root)
    today = dt.date.today().isoformat()
    p1_pct = metrics.get("pass_at_1", 0.0) * 100
    sp1_pct = metrics.get("strict_pass_at_1", 0.0) * 100
    parse_val = (
        float(metrics["parse_rate"])
        if "parse_rate" in metrics and metrics["parse_rate"] is not None
        else 1.0 - float(metrics.get("unparsed_rate", 0.0))
    )
    split_label = resolve_eval_split_label(cfg, metrics)
    journal_line = (
        f"\n## {today} — Eval Logged: `{run_name}`\n"
        f"- **Run folder:** `outputs/{run_name}/` | **Split:** `{split_label}` "
        f"(N={metrics.get('num_examples')})\n"
        f"- **Result:** Pass@1 = **{p1_pct:.2f}%** (Parse = {parse_val * 100:.1f}%, "
        f"Strict `####` Pass@1 = {sp1_pct:.2f}%, "
        f"mean response length = {metrics.get('mean_response_token_len', 0.0):.1f} tokens)."
        + (f" Notes: {notes}" if notes else "")
        + "\n"
    )
    with journal_md.open("a", encoding="utf-8") as f:
        f.write(journal_line)

    return True, row
