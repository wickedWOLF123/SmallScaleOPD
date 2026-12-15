"""Dataset split creation, integrity verification, loading, and length-tercile metrics."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np

from distill.prompts import extract_gold_answer
from distill.utils import read_json, read_jsonl, resolve_path, write_json


def make_problem_id(split_prefix: str, index: int) -> str:
    """Canonical GSM8K identifier (e.g. 'train_0042', 'test_0105')."""
    return f"{split_prefix}_{index:04d}"


def compute_questions_sha256(questions: list[str]) -> str:
    """Compute SHA-256 digest over ordered question texts to detect dataset drift."""
    joined = "\n<|GSM8K_SEP|>\n".join(q.strip() for q in questions)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def create_and_save_splits(
    cfg: dict[str, Any],
    force: bool = False,
    project_root: Path | None = None,
) -> dict[str, Path]:
    """Sample deterministic 2,000 train & 500 eval subsets (seed=42) and save IDs to disk."""
    from datasets import load_dataset

    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    train_split_path = resolve_path(paths_cfg["train_split_file"], project_root)
    eval_split_path = resolve_path(paths_cfg["eval_split_file"], project_root)

    for p in (train_split_path, eval_split_path):
        if p.exists() and not force:
            raise FileExistsError(
                f"Split file already exists: {p}. Pass --force to regenerate."
            )

    ds = load_dataset(data_cfg["dataset_name"], data_cfg["dataset_config"])
    train_ds = ds["train"]
    test_ds = ds["test"]

    seed = int(data_cfg.get("split_seed", 42))
    train_n = int(data_cfg.get("pilot_train_size", 2000))
    eval_n = int(data_cfg.get("pilot_eval_size", 500))

    if train_n > len(train_ds):
        raise ValueError(f"pilot_train_size={train_n} exceeds train split ({len(train_ds)})")
    if eval_n > len(test_ds):
        raise ValueError(f"pilot_eval_size={eval_n} exceeds test split ({len(test_ds)})")

    rng_train = random.Random(seed)
    train_indices = sorted(rng_train.sample(range(len(train_ds)), train_n))
    train_questions = [train_ds[i]["question"] for i in train_indices]

    rng_eval = random.Random(seed)
    eval_indices = sorted(rng_eval.sample(range(len(test_ds)), eval_n))
    eval_questions = [test_ds[i]["question"] for i in eval_indices]

    train_payload = {
        "dataset_name": data_cfg["dataset_name"],
        "dataset_config": data_cfg["dataset_config"],
        "hf_split": "train",
        "seed": seed,
        "total_size": len(train_ds),
        "subset_size": train_n,
        "sha256_questions": compute_questions_sha256(train_questions),
        "indices": train_indices,
        "ids": [make_problem_id("train", idx) for idx in train_indices],
    }
    eval_payload = {
        "dataset_name": data_cfg["dataset_name"],
        "dataset_config": data_cfg["dataset_config"],
        "hf_split": "test",
        "seed": seed,
        "total_size": len(test_ds),
        "subset_size": eval_n,
        "sha256_questions": compute_questions_sha256(eval_questions),
        "indices": eval_indices,
        "ids": [make_problem_id("test", idx) for idx in eval_indices],
    }

    write_json(train_split_path, train_payload)
    write_json(eval_split_path, eval_payload)
    return {"train_split": train_split_path, "eval_split": eval_split_path}


def create_and_save_dev_split(
    cfg: dict[str, Any],
    force: bool = False,
    project_root: Path | None = None,
) -> Path:
    """Sample deterministic 500-problem dev split from GSM8K train strictly disjoint from train_2k."""
    from datasets import load_dataset

    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    train_split_path = resolve_path(paths_cfg["train_split_file"], project_root)
    dev_split_path = resolve_path(
        paths_cfg.get("dev_split_file", "data/splits/dev_500_ids.json"),
        project_root,
    )

    if not train_split_path.exists():
        raise FileNotFoundError(
            f"Missing {train_split_path}; create train_2k_ids.json before creating dev_500_ids.json."
        )
    if dev_split_path.exists() and not force:
        raise FileExistsError(
            f"Dev split file already exists: {dev_split_path}. Pass --force to regenerate."
        )

    train_meta = read_json(train_split_path)
    train_2k_indices = set(int(i) for i in train_meta["indices"])

    ds = load_dataset(data_cfg["dataset_name"], data_cfg["dataset_config"])
    train_ds = ds["train"]
    seed = int(data_cfg.get("split_seed", 42))
    dev_n = int(data_cfg.get("dev_size", 500))

    remaining = [i for i in range(len(train_ds)) if i not in train_2k_indices]
    if dev_n > len(remaining):
        raise ValueError(
            f"dev_size={dev_n} exceeds non-train_2k train pool ({len(remaining)})"
        )

    rng_dev = random.Random(seed)
    dev_indices = sorted(rng_dev.sample(remaining, dev_n))
    assert len(dev_indices) == dev_n
    assert set(dev_indices).isdisjoint(train_2k_indices)

    dev_questions = [train_ds[i]["question"] for i in dev_indices]
    dev_payload = {
        "dataset_name": data_cfg["dataset_name"],
        "dataset_config": data_cfg["dataset_config"],
        "hf_split": "train",
        "seed": seed,
        "total_size": len(train_ds),
        "subset_size": dev_n,
        "disjoint_from": train_split_path.name,
        "sha256_questions": compute_questions_sha256(dev_questions),
        "indices": dev_indices,
        "ids": [make_problem_id("train", idx) for idx in dev_indices],
    }
    write_json(dev_split_path, dev_payload)
    return dev_split_path


def load_gsm8k_split(
    cfg: dict[str, Any],
    split: str = "eval_500",
    limit: int | None = None,
    project_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Load standardized GSM8K problem list for 'eval_500', 'eval_full', or 'train_2k'."""
    from datasets import load_dataset

    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    ds = load_dataset(data_cfg["dataset_name"], data_cfg["dataset_config"])

    if split == "eval_full":
        hf_split = ds["test"]
        indices = list(range(len(hf_split)))
        prefix = "test"
        expected_sha = None
    elif split == "train_full":
        hf_split = ds["train"]
        indices = list(range(len(hf_split)))
        dev_split_path = resolve_path(
            paths_cfg.get("dev_split_file", "data/splits/dev_500_ids.json"),
            project_root,
        )
        if not dev_split_path.exists():
            raise FileNotFoundError(
                f"Refusing to load train_full without {dev_split_path} to prevent dev-split leakage. "
                "Run `python scripts/make_splits.py --config configs/base.yaml` first."
            )
        dev_meta = read_json(dev_split_path)
        dev_indices = set(int(i) for i in dev_meta["indices"])
        indices = [i for i in indices if i not in dev_indices]
        if not set(indices).isdisjoint(dev_indices):
            raise RuntimeError("dev_500 indices leaked into train_full!")
        prefix = "train"
        expected_sha = None
    elif split == "dev_500":
        split_path = resolve_path(
            paths_cfg.get("dev_split_file", "data/splits/dev_500_ids.json"),
            project_root,
        )
        if not split_path.exists():
            raise FileNotFoundError(
                f"Missing {split_path}. Run `python scripts/make_splits.py --config configs/base.yaml` first."
            )
        meta = read_json(split_path)
        hf_split = ds[meta["hf_split"]]
        indices = meta["indices"]
        prefix = str(meta.get("hf_split", "train"))
        expected_sha = meta.get("sha256_questions")
    elif split == "eval_500":
        split_path = resolve_path(paths_cfg["eval_split_file"], project_root)
        if not split_path.exists():
            raise FileNotFoundError(
                f"Missing {split_path}. Run `python scripts/make_splits.py --config configs/base.yaml` first."
            )
        meta = read_json(split_path)
        hf_split = ds[meta["hf_split"]]
        indices = meta["indices"]
        prefix = str(meta.get("hf_split", "test"))
        expected_sha = meta.get("sha256_questions")
    elif split == "train_2k":
        split_path = resolve_path(paths_cfg["train_split_file"], project_root)
        if not split_path.exists():
            raise FileNotFoundError(
                f"Missing {split_path}. Run `python scripts/make_splits.py --config configs/base.yaml` first."
            )
        meta = read_json(split_path)
        hf_split = ds[meta["hf_split"]]
        indices = meta["indices"]
        prefix = str(meta.get("hf_split", "train"))
        expected_sha = meta.get("sha256_questions")
    else:
        raise ValueError(
            f"Unsupported split={split!r}. Expected 'eval_500', 'eval_full', 'dev_500', 'train_2k', or 'train_full'."
        )

    questions = [hf_split[i]["question"] for i in indices]
    if expected_sha is not None:
        actual_sha = compute_questions_sha256(questions)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch on {split}: expected {expected_sha}, got {actual_sha}!"
            )

    if limit is not None:
        indices = indices[:limit]

    records: list[dict[str, Any]] = []
    for idx in indices:
        row = hf_split[idx]
        records.append(
            {
                "id": make_problem_id(prefix, idx),
                "index": idx,
                "question": row["question"],
                "gold_solution": row["answer"],
                "gold_answer": extract_gold_answer(row["answer"]),
            }
        )
    return records


def load_teacher_cache(
    cfg: dict[str, Any],
    filter_correct: bool = True,
    limit: int | None = None,
    project_root: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load cached 3B teacher generations from configured paths.teacher_cache_file and guard against dev/test leaks."""
    cache_path = resolve_path(cfg["paths"]["teacher_cache_file"], project_root)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing teacher cache at {cache_path}. Run `scripts/generate_teacher_data.py` first."
        )
    all_rows = read_jsonl(cache_path)
    expected_task = cfg.get("train", {}).get("expected_task")

    if expected_task is not None:
        # Non-GSM8K task cache (e.g. Step 5a chained_arith): enforce task match & block held-out splits
        for idx, r in enumerate(all_rows):
            if str(r.get("task")) != str(expected_task):
                raise ValueError(
                    f"Task mismatch at teacher cache row {idx} (id={r.get('id')}): "
                    f"expected task={expected_task!r}, got {r.get('task')!r}."
                )
        forbidden_splits = {"eval", "eval_extrap", "dev", "calib"}
        leaked = [
            r.get("id")
            for r in all_rows
            if str(r.get("split", "")).lower() in forbidden_splits
            or any(f"_{fs}_" in str(r.get("id", "")) for fs in forbidden_splits)
        ]
        if leaked:
            raise ValueError(
                f"Teacher cache {cache_path} contains held-out split ID(s) (e.g. {leaked[:3]}); refusing to load."
            )
    else:
        # Guard against test-set or dev-split leakage in any GSM8K teacher cache file
        bad_prefix = [r.get("id") for r in all_rows if not str(r.get("id", "")).startswith("train_")]
        if bad_prefix:
            raise ValueError(
                f"Teacher cache {cache_path} contains non-train ID(s) (e.g. {bad_prefix[:3]}); refusing to load."
            )
        dev_split_path = resolve_path(
            cfg["paths"].get("dev_split_file", "data/splits/dev_500_ids.json"),
            project_root,
        )
        if dev_split_path.exists():
            dev_ids = set(read_json(dev_split_path).get("ids", []))
            overlap = {str(r["id"]) for r in all_rows} & dev_ids
            if overlap:
                raise ValueError(
                    f"Teacher cache {cache_path} overlaps with dev_500_ids.json ({len(overlap)} IDs, e.g. {sorted(overlap)[:3]})!"
                )
    total = len(all_rows)
    correct_rows = [r for r in all_rows if bool(r.get("correct", False))]
    retention_rate = (len(correct_rows) / total) if total > 0 else 0.0

    selected = correct_rows if filter_correct else all_rows
    if limit is not None:
        selected = selected[:limit]

    stats = {
        "total_cached": total,
        "correct_cached": len(correct_rows),
        "retention_rate": round(retention_rate, 6),
        "selected_count": len(selected),
        "filter_correct": filter_correct,
    }
    return selected, stats


def assign_tercile_bucket(length: int | float, q33: float, q67: float) -> str:
    """Assign 'short', 'medium', or 'long' given empirical 33.3% and 66.7% cutoffs."""
    if length <= q33:
        return "short"
    if length <= q67:
        return "medium"
    return "long"


def compute_and_save_terciles(
    eval_records: list[dict[str, Any]],
    terciles_path: Path,
    source_run_name: str = "",
    force: bool = False,
) -> dict[str, Any]:
    """Compute Short/Medium/Long terciles from 3B teacher response_token_len and save to disk."""
    if terciles_path.exists() and not force:
        raise FileExistsError(
            f"Terciles file already exists at {terciles_path}. Pass --force-terciles to overwrite."
        )
    if not eval_records:
        raise ValueError("Cannot compute terciles from empty eval_records.")

    lengths = np.array([int(r["response_token_len"]) for r in eval_records], dtype=np.float64)
    q33 = float(np.quantile(lengths, 1.0 / 3.0))
    q67 = float(np.quantile(lengths, 2.0 / 3.0))

    problem_buckets: dict[str, str] = {}
    teacher_token_lens: dict[str, int] = {}
    counts = {"short": 0, "medium": 0, "long": 0}
    for rec in eval_records:
        pid = str(rec["id"])
        tlen = int(rec["response_token_len"])
        bucket = assign_tercile_bucket(tlen, q33, q67)
        problem_buckets[pid] = bucket
        teacher_token_lens[pid] = tlen
        counts[bucket] += 1

    payload = {
        "source_run_name": source_run_name,
        "num_problems": len(eval_records),
        "q33_token_len": round(q33, 4),
        "q67_token_len": round(q67, 4),
        "bucket_counts": counts,
        "problem_buckets": problem_buckets,
        "teacher_token_lens": teacher_token_lens,
    }
    write_json(terciles_path, payload)
    return payload


def load_terciles_if_available(
    cfg: dict[str, Any],
    project_root: Path | None = None,
) -> dict[str, Any] | None:
    """Load data/splits/eval_500_terciles.json if present, else return None."""
    terciles_path = resolve_path(cfg["paths"]["terciles_file"], project_root)
    if not terciles_path.exists():
        return None
    return read_json(terciles_path)


def compute_eval_metrics(
    records: list[dict[str, Any]],
    split_name: str,
    terciles_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute overall and length-tercile pass@1, strict format rate, and token length stats."""
    n = len(records)
    if n == 0:
        return {"split": split_name, "num_examples": 0, "pass_at_1": 0.0}

    correct_count = sum(1 for r in records if r.get("correct"))
    strict_correct_count = sum(
        1 for r in records if r.get("correct") and r.get("strict_format_ok")
    )
    strict_fmt_count = sum(1 for r in records if r.get("strict_format_ok"))
    boxed_count = sum(1 for r in records if r.get("extraction_source") == "boxed_fallback")
    hash_fallback_count = sum(1 for r in records if r.get("extraction_source") == "hash_fallback")
    conclusion_count = sum(
        1 for r in records if r.get("extraction_source") == "conclusion_fallback"
    )
    unparsed_count = sum(1 for r in records if r.get("pred_answer") is None)
    truncated_count = sum(1 for r in records if r.get("truncated"))

    lengths = [int(r["response_token_len"]) for r in records]
    metrics: dict[str, Any] = {
        "split": split_name,
        "num_examples": n,
        "correct_count": correct_count,
        "pass_at_1": round(correct_count / n, 6),
        "strict_correct_count": strict_correct_count,
        "strict_pass_at_1": round(strict_correct_count / n, 6),
        "strict_format_rate": round(strict_fmt_count / n, 6),
        "boxed_fallback_rate": round(boxed_count / n, 6),
        "hash_fallback_rate": round(hash_fallback_count / n, 6),
        "conclusion_fallback_rate": round(conclusion_count / n, 6),
        "unparsed_rate": round(unparsed_count / n, 6),
        "parse_rate": round(1.0 - (unparsed_count / n), 6),
        "truncation_rate": round(truncated_count / n, 6),
        "mean_response_token_len": round(float(np.mean(lengths)), 2),
        "median_response_token_len": round(float(np.median(lengths)), 2),
        "min_response_token_len": int(min(lengths)),
        "max_response_token_len": int(max(lengths)),
        "by_tercile": None,
    }

    if terciles_data and "problem_buckets" in terciles_data:
        bucket_map: dict[str, str] = terciles_data["problem_buckets"]
        grouped: dict[str, list[dict[str, Any]]] = {"short": [], "medium": [], "long": []}
        for rec in records:
            b = bucket_map.get(str(rec["id"]))
            if b in grouped:
                grouped[b].append(rec)

        matched_total = sum(len(v) for v in grouped.values())
        if matched_total > 0:
            by_tercile: dict[str, Any] = {
                "source_run_name": terciles_data.get("source_run_name", ""),
                "q33_token_len": terciles_data.get("q33_token_len"),
                "q67_token_len": terciles_data.get("q67_token_len"),
            }
            for b_name in ("short", "medium", "long"):
                b_recs = grouped[b_name]
                b_n = len(b_recs)
                if b_n == 0:
                    by_tercile[b_name] = {
                        "count": 0,
                        "correct": 0,
                        "pass_at_1": 0.0,
                        "strict_pass_at_1": 0.0,
                        "mean_response_token_len": 0.0,
                    }
                else:
                    b_corr = sum(1 for r in b_recs if r.get("correct"))
                    b_scorr = sum(
                        1 for r in b_recs if r.get("correct") and r.get("strict_format_ok")
                    )
                    b_lens = [int(r["response_token_len"]) for r in b_recs]
                    by_tercile[b_name] = {
                        "count": b_n,
                        "correct": b_corr,
                        "pass_at_1": round(b_corr / b_n, 6),
                        "strict_pass_at_1": round(b_scorr / b_n, 6),
                        "mean_response_token_len": round(float(np.mean(b_lens)), 2),
                    }
            metrics["by_tercile"] = by_tercile

    return metrics
