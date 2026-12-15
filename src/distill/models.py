"""Model & tokenizer loading (bf16 / NF4) and LoRA-only adapter saving."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_device(preferred: str | None = None) -> torch.device:
    """Select best available accelerator ('cuda' -> 'mps' -> 'cpu')."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cuda_has_native_bf16() -> bool:
    """Return True only on Ampere+ (sm_80+) GPUs with hardware bf16 Tensor Cores (not T4 emulation)."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and torch.cuda.is_bf16_supported()


def resolve_torch_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Resolve config dtype string with hardware-capability safety checks."""
    key = (dtype_name or "bf16").lower()
    if key == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if _cuda_has_native_bf16() else torch.float16
        return torch.float32

    if key in ("bf16", "bfloat16"):
        if device.type == "cuda" and not _cuda_has_native_bf16():
            warnings.warn(
                "CUDA device lacks native hardware bf16 Tensor Cores (compute capability < 8.0, e.g. T4); "
                "falling back to fp16 for 4-6x faster native Tensor Core execution.",
                RuntimeWarning,
                stacklevel=2,
            )
            return torch.float16
        if device.type == "cpu":
            return torch.float32
        return torch.bfloat16

    if key in ("fp16", "float16"):
        return torch.float32 if device.type == "cpu" else torch.float16

    if key in ("fp32", "float32"):
        return torch.float32

    raise ValueError(f"Unsupported models.dtype={dtype_name!r}")


def load_tokenizer(
    model_name_or_path: str | Path,
    padding_side: str = "left",
    trust_remote_code: bool = False,
) -> Any:
    """Load tokenizer configured for left-padded batched generation by default."""
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_name_or_path),
        padding_side=padding_side,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _build_quantization_config(quantization: str, compute_dtype: torch.dtype) -> Any | None:
    q = (quantization or "none").lower()
    if q in ("none", "null", "false", ""):
        return None
    if q == "nf4":
        from transformers import BitsAndBytesConfig

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    raise ValueError(f"Unsupported quantization={quantization!r}; expected 'none' or 'nf4'.")


def _load_causal_lm(
    model_name: str,
    torch_dtype: torch.dtype,
    device: torch.device,
    quantization: str = "none",
    attn_implementation: str = "sdpa",
    trust_remote_code: bool = False,
) -> Any:
    quant_cfg = _build_quantization_config(quantization, torch_dtype)
    kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
    }
    if attn_implementation and device.type in ("cuda", "mps"):
        kwargs["attn_implementation"] = attn_implementation

    if quant_cfg is not None:
        if device.type != "cuda":
            raise RuntimeError("4-bit NF4 quantization requires a CUDA GPU.")
        kwargs["quantization_config"] = quant_cfg
        kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model = model.to(device)
    return model


def _resolve_adapter_dir(
    adapter_path: str | Path,
    checkpoints_dir: str | Path | None = None,
) -> Path:
    """Resolve LoRA adapter path relative to CWD, PROJECT_ROOT, or CHECKPOINTS_DIR."""
    from distill.utils import resolve_path

    raw = Path(str(adapter_path)).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    cand_proj = resolve_path(str(raw))
    if cand_proj.exists():
        return cand_proj
    if checkpoints_dir is not None:
        cand_ckpt = resolve_path(str(checkpoints_dir)) / raw
        if cand_ckpt.exists():
            return cand_ckpt.resolve()
    return cand_proj


def _verify_adapter_base_model(adapter_dir: Path, expected_model_name: str) -> None:
    """Verify adapter_config.json base_model_name_or_path matches the configured base model."""
    cfg_file = adapter_dir / "adapter_config.json"
    if not cfg_file.exists():
        return
    import json

    adapter_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    base_name = adapter_cfg.get("base_model_name_or_path")
    if base_name and str(base_name) != str(expected_model_name):
        raise ValueError(
            f"Adapter base model mismatch at {adapter_dir}: adapter was trained on "
            f"{base_name!r}, but active model is {expected_model_name!r}."
        )


def load_model_for_eval(
    model_name: str,
    adapter_path: str | Path | None = None,
    dtype_name: str = "bf16",
    quantization: str = "none",
    attn_implementation: str = "sdpa",
    trust_remote_code: bool = False,
    device: torch.device | None = None,
    checkpoints_dir: str | Path | None = None,
) -> tuple[Any, Any, torch.device]:
    """Load base CausalLM (plus optional PEFT LoRA adapter) in eval mode."""
    dev = device or resolve_device()
    torch_dtype = resolve_torch_dtype(dtype_name, dev)
    tokenizer = load_tokenizer(
        model_name,
        padding_side="left",
        trust_remote_code=trust_remote_code,
    )
    model = _load_causal_lm(
        model_name=model_name,
        torch_dtype=torch_dtype,
        device=dev,
        quantization=quantization,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
    )
    if adapter_path is not None:
        adapter_dir = _resolve_adapter_dir(adapter_path, checkpoints_dir=checkpoints_dir)
        if not adapter_dir.exists():
            raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_dir}")
        _verify_adapter_base_model(adapter_dir, model_name)
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)

    model.eval()
    return model, tokenizer, dev


def build_lora_config(cfg: dict[str, Any]) -> LoraConfig:
    """Create LoRA configuration matching fixed experimental setup (r=16, alpha=32)."""
    lora_cfg = cfg["lora"]
    return LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(lora_cfg["target_modules"]),
    )


def load_student_for_training(
    cfg: dict[str, Any],
    device: torch.device | None = None,
) -> tuple[PeftModel, Any, torch.device]:
    """Load Qwen2.5-0.5B-Instruct wrapped with trainable LoRA adapters."""
    models_cfg = cfg["models"]
    dev = device or resolve_device()
    torch_dtype = resolve_torch_dtype(models_cfg.get("dtype", "bf16"), dev)
    tokenizer = load_tokenizer(
        models_cfg["student_name"],
        padding_side="left",
        trust_remote_code=bool(models_cfg.get("trust_remote_code", False)),
    )
    base_model = _load_causal_lm(
        model_name=models_cfg["student_name"],
        torch_dtype=torch_dtype,
        device=dev,
        quantization="none",
        attn_implementation=models_cfg.get("attn_implementation", "sdpa"),
        trust_remote_code=bool(models_cfg.get("trust_remote_code", False)),
    )
    base_model.config.use_cache = False
    peft_cfg = build_lora_config(cfg)
    student = get_peft_model(base_model, peft_cfg)
    student.train()
    return student, tokenizer, dev


def load_teacher_for_distillation(
    cfg: dict[str, Any],
    device: torch.device | None = None,
) -> Any:
    """Load frozen teacher (base CausalLM or unmerged frozen PeftModel when teacher_adapter_path is set)."""
    models_cfg = cfg["models"]
    dev = device or resolve_device()
    torch_dtype = resolve_torch_dtype(models_cfg.get("dtype", "bf16"), dev)
    teacher = _load_causal_lm(
        model_name=models_cfg["teacher_name"],
        torch_dtype=torch_dtype,
        device=dev,
        quantization=models_cfg.get("teacher_quantization", "none"),
        attn_implementation=models_cfg.get("attn_implementation", "sdpa"),
        trust_remote_code=bool(models_cfg.get("trust_remote_code", False)),
    )
    teacher_adapter_path = models_cfg.get("teacher_adapter_path")
    if teacher_adapter_path:
        ckpt_root = cfg.get("paths", {}).get("checkpoints_dir")
        adapter_dir = _resolve_adapter_dir(teacher_adapter_path, checkpoints_dir=ckpt_root)
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Teacher LoRA adapter directory not found: {adapter_dir}")
        _verify_adapter_base_model(adapter_dir, str(models_cfg["teacher_name"]))
        teacher = PeftModel.from_pretrained(teacher, str(adapter_dir), is_trainable=False)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    return teacher


def save_lora_adapter(model: Any, save_dir: Path) -> Path:
    """Save ONLY PEFT LoRA adapter weights — strictly refuses full-model checkpoints."""
    if not isinstance(model, PeftModel):
        raise TypeError(
            f"Refusing to save non-PeftModel ({type(model).__name__}): "
            "project rules strictly forbid saving full model weights."
        )
    save_dir = save_dir.expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))

    adapter_cfg = save_dir / "adapter_config.json"
    if not adapter_cfg.exists():
        raise RuntimeError(f"Expected adapter_config.json missing after saving to {save_dir}")
    return save_dir
