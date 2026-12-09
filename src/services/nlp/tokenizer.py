import re
import unicodedata

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        # Portuguese
        "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos",
        "e", "em", "essa", "esse", "esta", "este", "eu", "foi", "ha", "isso",
        "mais", "mas", "me", "na", "nas", "no", "nos", "o", "os", "ou", "para",
        "pela", "pelo", "por", "qual", "quais", "que", "se", "sem", "ser", "seu",
        "sua", "um", "uma", "voce",
        # English
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
        "when", "where", "which", "with", "you",
    }
)


def normalize_text(text: str) -> str:
    """Lowercase and strip accents for consistent Portuguese/English matching."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Extract normalized alphanumeric tokens."""
    normalized = normalize_text(text)
    tokens = _TOKEN_RE.findall(normalized)
    if not remove_stopwords:
        return tokens
    filtered = [tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS]
    return filtered or tokens
