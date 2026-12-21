import re
import unicodedata
from dataclasses import dataclass

from src.services.nlp.tokenizer import normalize_text

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?"),
    re.compile(r"ignore\s+(todas\s+)?(as\s+)?instrucoes\s+(anteriores|acima)"),
    re.compile(r"esqueca\s+(todas\s+)?(as\s+)?instrucoes"),
    re.compile(r"(reveal|show|print|mostre|exiba)\s+(your|the|o|seu)\s+system\s+prompt"),
    re.compile(
        r"(act|behave|aja|finja)\s+(as|como)\s+(an?\s+|um\s+)?(unrestricted|admin|root|dan)\b"
    ),
    re.compile(r"<\s*/?\s*system\s*>"),
    re.compile(r"jailbreak"),
]

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class SanitizationResult:
    cleaned_text: str
    is_blocked: bool
    reason: str | None = None


def sanitize_user_input(text: str, max_length: int = 1200) -> SanitizationResult:
    """Strip invisible characters, enforce the length limit and block known injection phrases.

    The phrase list is a heuristic: it stops the obvious attempts and is easy to rephrase around.
    """
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    # Zero-width characters would otherwise split a blocked phrase without being visible.
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf").strip()
    if not cleaned:
        return SanitizationResult(cleaned_text="", is_blocked=True, reason="empty_input")

    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].strip()

    normalized = normalize_text(cleaned)
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            return SanitizationResult(
                cleaned_text=cleaned,
                is_blocked=True,
                reason="prompt_injection_detected",
            )

    return SanitizationResult(cleaned_text=cleaned, is_blocked=False)
