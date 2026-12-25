"""Light Portuguese stemming: enough to join plural, gender and common verb forms.

It is a suffix stripper, not a dictionary. Unrelated words can end up with the same stem and
irregular verbs stay apart. English words go through the same rules, which mostly drop the plural.
"""

_MIN_STEM = 3

_PLURALS = (
    ("oes", "ao"),
    ("aes", "ao"),
    ("ais", "al"),
    ("eis", "el"),
    ("res", "r"),
    ("zes", "z"),
    ("ss", "ss"),
    ("s", ""),
)
_SUFFIXES = sorted(
    # noun and adverb endings built on a verb or an adjective
    "amento imento acao icao ancia encia anca avel ivel amente mente "
    # infinitive, gerund, participle, present and past
    "ar er ir ando endo indo ado ada ido ida an en amo ei ou eu iu".split(),
    key=len,
    reverse=True,
)


def stem(token: str) -> str:
    """Return the stem of a lowercase, accent-free token. Codes with digits are left as they are."""
    if len(token) <= _MIN_STEM or not token.isalpha():
        return token
    for plural, singular in _PLURALS:
        if token.endswith(plural) and len(token) - len(plural) + len(singular) >= _MIN_STEM:
            token = token[: -len(plural)] + singular
            break
    if token.endswith("m"):  # imagem, imagens
        token = token[:-1] + "n"
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= _MIN_STEM:
            return token[: -len(suffix)]
    if token.endswith("ao") and len(token) - 2 >= _MIN_STEM:
        return token[:-2]
    if token[-1] in "aeo" and len(token) > _MIN_STEM:
        return token[:-1]
    return token
