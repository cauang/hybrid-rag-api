import re
from enum import StrEnum

from src.services.nlp.tokenizer import normalize_text


class UserIntent(StrEnum):
    GREETING = "greeting"
    THANKS = "thanks"
    HELP = "help"
    QUESTION = "question"


_GREETING_RE = re.compile(
    r"^((oi|ola|bom dia|boa tarde|boa noite|tudo bem|e ai|fala|hello|hi|hey)\b[!\?\.,\s]*)+$"
)
_THANKS_RE = re.compile(r"^(obrigad[oa]|valeu|vlw|thanks|thank you|muito obrigad[oa])\b[!\.,\s]*$")
_HELP_RE = re.compile(r"^(ajuda|help|o que voce faz|como funciona|what can you do)\??[!\.,\s]*$")


def classify_intent(text: str) -> UserIntent:
    """Classify lightweight conversational intents before invoking retrieval."""
    normalized = normalize_text(text).strip()
    if _GREETING_RE.match(normalized):
        return UserIntent.GREETING
    if _THANKS_RE.match(normalized):
        return UserIntent.THANKS
    if _HELP_RE.match(normalized):
        return UserIntent.HELP
    return UserIntent.QUESTION
