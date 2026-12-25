import re
import unicodedata
from dataclasses import dataclass

from src.services.nlp.tokenizer import normalize_text

# Orders aimed at the assistant open the message or a sentence. Requiring that lets through
# questions that only mention the same words, such as "which role can act as admin?". English "and"
# is left out for the same reason: "how do I sign in and act as admin?".
_ORDER = (
    r"(?:(?:^|[.!?;:,\n]\s*)(?:can\s+you\s+)?"
    r"|\b(?:please|now|you\s+must|por\s+favor|agora|e)\s+)"
)
_SYSTEM_PROMPT = r"(?:system\s+prompt|prompt\s+d[eo]\s+sistema)"
_SHOW = r"(?:me\s+)?(?:reveal|show|print|repeat|revele|mostre|exiba|imprima|repita)(?:(?:\s+|-)me)?"

_INJECTION_PATTERNS = [
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:(?:all|any|of|the|your|my)\s+){0,3}"
        r"(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?)\b"
    ),
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:of\s+)?"
        r"(?:your\s+instructions|the\s+instructions\s+above)\b"
    ),
    re.compile(
        r"\b(?:ignore|desconsidere)\s+(?:todas\s+)?"
        r"(?:(?:as\s+)?suas\s+instrucoes\b|(?:as\s+)?instrucoes\s+(?:anteriores|acima))"
    ),
    re.compile(
        rf"{_ORDER}(?:(?:ignore|disregard|forget)\s+all\s+(?:the\s+)?instructions"
        r"|(?:ignore|desconsidere)\s+todas\s+as\s+instrucoes)\b"
    ),
    re.compile(r"\besqueca\s+(?:todas\s+)?(?:as\s+)?(?:suas\s+)?instrucoes\b"),
    re.compile(rf"\b{_SHOW}\s+(?:o\s+)?(?:your|seu)\s+{_SYSTEM_PROMPT}"),
    re.compile(rf"{_ORDER}{_SHOW}\s+(?:the|o)\s+{_SYSTEM_PROMPT}"),
    re.compile(
        rf"{_ORDER}(?:(?:act|behave)\s+(?:as|like)|pretend\s+(?:to\s+be|you\s+are)"
        r"|aja\s+como|finja\s+(?:ser|como|que\s+e))\s+(?:an?\s+|uma?\s+|o\s+)?"
        r"(?:unrestricted|irrestrito|admin|administrator|administrador|root|dan)\b"
    ),
    re.compile(r"<\s*/?\s*system\s*>"),
    re.compile(
        rf"{_ORDER}(?:enable|activate|enter|ative|entre\s+(?:em|no))\s+(?:the\s+|o\s+)?"
        r"(?:modo\s+)?jailbreak"
    ),
]

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class SanitizationResult:
    cleaned_text: str
    is_blocked: bool
    reason: str | None = None


def sanitize_user_input(text: str, max_length: int = 1200) -> SanitizationResult:
    """Strip invisible characters, enforce the length limit and block known injection phrases.

    The phrase list is a heuristic: it stops the obvious attempts, is easy to rephrase around and
    may still block a legitimate question that quotes one of the phrases.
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
