"""Single source of truth for GSM8K ChatML prompt rendering and answer extraction.

FROZEN AFTER STEP 2 (DECISIONS.md D9): Any further modification requires a new
entry in the decision log (see README.md) and re-running all baselines and the teacher cache.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


# Matches optional sign, integer/comma-grouped digits, and optional decimal fraction.
_NUMBER_TOKEN_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+")
_HASH_MARKER_RE = re.compile(r"####\s*(.+)")
_CONCLUSION_LINE_RE = re.compile(
    r"(?:\bfinal\s+answer\s+is|\bthe\s+answer\s+is|\b(?:so|thus|therefore|hence)\b[^\n=]*\bis)\s*"
    r"(?:\*\*|\$|\s)*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractionResult:
    """Structured result of deterministic GSM8K answer extraction."""

    pred_answer: str | None
    strict_pred_answer: str | None
    strict_format_ok: bool
    source: str  # "strict_boxed" | "hash_fallback" | "conclusion_fallback" | "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_V1_DEFAULT_SYSTEM_MESSAGE = (
    "You are a careful math assistant. Solve each problem concisely step by step, "
    "and always end your response with a final line in the exact format: #### <number>"
)
_V1_DEFAULT_USER_TEMPLATE = (
    "Question: {question}\n\nSolve step by step. Put your final numerical answer on "
    "the last line in the exact format:\n#### <number>"
)


def _resolve_prompt_parts(cfg: dict[str, Any]) -> tuple[str, str, list[dict[str, str]]]:
    """Extract normalized system message, user template, and optional few-shot examples."""
    prompt_cfg = cfg.get("prompt", {}) if cfg else {}
    system_message = prompt_cfg.get("system_message", _V1_DEFAULT_SYSTEM_MESSAGE)
    user_template = prompt_cfg.get("user_template", _V1_DEFAULT_USER_TEMPLATE)
    raw_examples = prompt_cfg.get("few_shot_examples")
    if raw_examples is None:
        examples: list[dict[str, str]] = []
    else:
        if not isinstance(raw_examples, list):
            raise ValueError(
                f"prompt.few_shot_examples must be a list of {{question, answer}} dicts, got {type(raw_examples).__name__}"
            )
        examples = []
        for idx, ex in enumerate(raw_examples):
            if not isinstance(ex, dict) or "question" not in ex or "answer" not in ex:
                raise ValueError(
                    f"prompt.few_shot_examples[{idx}] must have 'question' and 'answer' keys."
                )
            examples.append(
                {
                    "question": str(ex["question"]).strip(),
                    "answer": str(ex["answer"]).strip(),
                }
            )
    return str(system_message or ""), str(user_template), examples


def compute_prompt_hash(cfg: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash of prompt configuration (system + template + few-shot examples)."""
    system_message, user_template, examples = _resolve_prompt_parts(cfg)
    payload = {
        "system_message": system_message,
        "user_template": user_template,
        "few_shot_examples": examples,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


V1_PROMPT_HASH = compute_prompt_hash(
    {
        "prompt": {
            "system_message": _V1_DEFAULT_SYSTEM_MESSAGE,
            "user_template": _V1_DEFAULT_USER_TEMPLATE,
            "few_shot_examples": [],
        }
    }
)


def build_messages(question: str, cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Construct ChatML message list for CoT GSM8K prompting (0-shot if few_shot_examples absent/empty)."""
    system_message, user_template, examples = _resolve_prompt_parts(cfg)
    messages: list[dict[str, str]] = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    for ex in examples:
        messages.append({"role": "user", "content": user_template.format(question=ex["question"])})
        messages.append({"role": "assistant", "content": ex["answer"]})
    user_content = user_template.format(question=question.strip())
    messages.append({"role": "user", "content": user_content})
    return messages


def render_prompt(tokenizer: Any, question: str, cfg: dict[str, Any]) -> str:
    """Render ChatML prompt ending right at the assistant generation boundary."""
    messages = build_messages(question, cfg)
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(
        tokenizer, "chat_template", None
    ):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    # Deterministic Qwen ChatML fallback (used by lightweight CPU mocks)
    parts: list[str] = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def normalize_number(raw: str) -> str | None:
    """Canonicalize a numeric string so '1,234', '$1234.00', and '+1234' all become '1234'."""
    if not raw:
        return None
    cleaned = raw.strip()
    # Handle equations inside \boxed{2 \times 9 = 18} by taking RHS after last '='
    if "=" in cleaned:
        rhs = cleaned.rsplit("=", 1)[-1].strip()
        if rhs:
            cleaned = rhs
    # Unwrap \text{...}, \mathrm{...}, \textbf{...}, and LaTeX thousands separator '{,}'
    cleaned = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", cleaned)
    cleaned = cleaned.replace("{,}", ",")
    # Handle simple numeric LaTeX fractions like \frac{3}{4} or \dfrac{1}{2}
    frac_m = re.search(
        r"\\d?frac\{\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\}\{\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\}",
        cleaned,
    )
    if frac_m:
        try:
            num = Decimal(frac_m.group(1).replace(",", ""))
            den = Decimal(frac_m.group(2).replace(",", ""))
            if den != 0:
                dec = num / den
                if dec == 0:
                    return "0"
                if dec == dec.to_integral_value():
                    return str(int(dec))
                norm_f = format(dec.normalize(), "f")
                return norm_f.rstrip("0").rstrip(".") if "." in norm_f else norm_f
        except InvalidOperation:
            pass
    # Strip currency symbols and LaTeX spacing commands
    cleaned = cleaned.replace("$", "").replace("\\,", "").replace(" ", "")

    match = _NUMBER_TOKEN_RE.search(cleaned)
    if not match:
        return None

    token = match.group(0).replace(",", "")
    if token.startswith("+"):
        token = token[1:]

    try:
        dec = Decimal(token)
    except InvalidOperation:
        return None

    if dec.is_nan() or dec.is_infinite():
        return None

    # Normalize -0 -> 0 and integral decimals like 18.00 -> 18
    if dec == 0:
        return "0"
    if dec == dec.to_integral_value():
        return str(int(dec))

    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def _extract_balanced_braces_with_pos(text: str, cmd: str) -> list[tuple[int, str]]:
    """Extract (start_index, inner_string) for balanced LaTeX commands such as \\boxed{...}."""
    results: list[tuple[int, str]] = []
    needle = f"\\{cmd}{{"
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx == -1:
            break
        brace_start = idx + len(needle) - 1
        depth = 0
        pos = brace_start
        while pos < len(text):
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    results.append((idx, text[brace_start + 1 : pos]))
                    break
            pos += 1
        start = idx + len(needle)
    return results


def _extract_balanced_braces(text: str, cmd: str) -> list[str]:
    """Extract inner strings of balanced LaTeX commands such as \\boxed{...}."""
    return [inner for _, inner in _extract_balanced_braces_with_pos(text, cmd)]


def _extract_from_hash_tail(tail: str) -> str | None:
    """Parse number immediately following '####', handling '#### \\boxed{42}', '#### 3+4 = 7', or '#### $42.'."""
    line = tail.splitlines()[0].strip() if tail.splitlines() else tail.strip()
    if not line:
        return None
    # Ignore echoed template placeholders like '#### <number>'
    if line.lower().startswith("<number>"):
        return None
    boxed_in_hash = _extract_balanced_braces(line, "boxed")
    if boxed_in_hash:
        cand = normalize_number(boxed_in_hash[-1])
        if cand is not None:
            return cand
    if "=" in line:
        rhs = line.rsplit("=", 1)[-1].strip()
        cand = normalize_number(rhs)
        if cand is not None:
            return cand
    return normalize_number(line)


def extract_gold_answer(gsm8k_answer_field: str) -> str:
    """Extract canonical numerical gold answer from GSM8K 'answer' string ('... #### 42')."""
    matches = _HASH_MARKER_RE.findall(gsm8k_answer_field)
    if not matches:
        raise ValueError(f"Gold GSM8K answer missing '####' marker: {gsm8k_answer_field!r}")
    norm = _extract_from_hash_tail(matches[-1])
    if norm is None:
        raise ValueError(f"Could not parse numeric gold answer from: {gsm8k_answer_field!r}")
    return norm


def extract_predicted_answer(response: str) -> ExtractionResult:
    """Deterministically extract predicted numerical answer per DECISIONS.md D3 + D9.

    Tier 1 (Primary, D9): Last balanced '\\boxed{<number>}' or '\\fbox{<number>}' -> strict_format_ok = True.
    Tier 2 (Fallback): Last '#### <number>' marker -> strict_format_ok = False.
    Tier 3 (Conclusion Fallback): Explicit final-paragraph concluding sentence -> strict_format_ok = False.
    No loose trailing-number fallback is used.
    """
    if not response or not response.strip():
        return ExtractionResult(
            pred_answer=None,
            strict_pred_answer=None,
            strict_format_ok=False,
            source="none",
        )

    # Tier 1 (D9 Primary): '\boxed{...}' / '\fbox{...}' ordered by position in response
    boxed_with_pos = _extract_balanced_braces_with_pos(response, "boxed") + _extract_balanced_braces_with_pos(
        response, "fbox"
    )
    boxed_with_pos.sort(key=lambda item: item[0])
    for _, raw_box in reversed(boxed_with_pos):
        cand = normalize_number(raw_box)
        if cand is not None:
            return ExtractionResult(
                pred_answer=cand,
                strict_pred_answer=cand,
                strict_format_ok=True,
                source="strict_boxed",
            )

    # Tier 2 (Fallback): Last '#### <number>' marker (legacy prompt-v1 format)
    hash_matches = list(_HASH_MARKER_RE.finditer(response))
    for m in reversed(hash_matches):
        cand = _extract_from_hash_tail(m.group(1))
        if cand is not None:
            return ExtractionResult(
                pred_answer=cand,
                strict_pred_answer=None,
                strict_format_ok=False,
                source="hash_fallback",
            )

    # Tier 3: Explicit concluding sentence ('So, the total ... is **260**.') in final paragraph
    tail_paragraph = response.strip().split("\n\n")[-1]
    concl_matches = list(_CONCLUSION_LINE_RE.finditer(tail_paragraph))
    if concl_matches:
        cand = normalize_number(concl_matches[-1].group(1))
        if cand is not None:
            return ExtractionResult(
                pred_answer=cand,
                strict_pred_answer=None,
                strict_format_ok=False,
                source="conclusion_fallback",
            )

    return ExtractionResult(
        pred_answer=None,
        strict_pred_answer=None,
        strict_format_ok=False,
        source="none",
    )


def answers_match(pred_answer: str | None, gold_answer: str) -> bool:
    """Compare normalized predicted and gold numerical strings."""
    if pred_answer is None:
        return False
    norm_pred = normalize_number(pred_answer)
    norm_gold = normalize_number(gold_answer)
    if norm_pred is None or norm_gold is None:
        return False
    if norm_pred == norm_gold:
        return True
    try:
        return Decimal(norm_pred) == Decimal(norm_gold)
    except InvalidOperation:
        return False
