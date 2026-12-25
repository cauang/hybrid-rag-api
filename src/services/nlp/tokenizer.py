import re
import unicodedata

from src.services.nlp.stemmer import stem

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Words that carry the form of a question, not its subject.
_STOPWORDS = frozenset(
    # Portuguese: articles, prepositions, conjunctions, pronouns and adverbs
    "a o as os um uma uns umas de do da dos das em no na nos nas num numa ao aos pelo pela pelos "
    "pelas por para pra com sem sob sobre entre ate desde apos antes depois e ou mas mais menos "
    "nem que se porque pois como quando onde aonde quem qual quais quanto quanta quantos quantas "
    "cujo cuja eu tu ele ela eles elas nos voce voces me te lhe lhes meu minha meus minhas seu "
    "sua seus suas nosso nossa nossos nossas este esta estes estas esse essa esses essas isto "
    "isso aquele aquela aquilo dele dela deles delas ja nao sim so tambem muito muita muitos "
    "muitas algum alguma alguns algumas cada todo toda todos todas aqui ai la entao ainda agora "
    # Portuguese: auxiliary and generic verbs
    "e sao sou somos era eram ser foi fui foram seja seria sendo esta estao estou estava estar "
    "fica ficam ficar ficou ha haver tem tenho temos ter tendo "
    "existe existem pode podem posso podemos poder poderia dever deve devem devo vai vao vou faz "
    "faco fazem fazer feito quero quer queria gostaria preciso precisa precisam precisar saber sei "
    # Portuguese: polite wording around a question
    "oi ola obrigado obrigada valeu favor gentileza explicar explica explique dizer diz diga "
    "ajudar ajuda ajude "
    # Portuguese: verbs that ask about any subject. One the documents never use would outweigh
    # the subject itself in a short question, such as "como funciona o rollback?"
    "funciona funcionam funcionar causa causam evitar evito tratar trato executar executo "
    "realizar realizo entender entendo fala fale falar "
    # English
    "a an and are at be by can could do does for from has have hello hi how i in is it me my of on "
    "or please should that the this to was we what when where which who why will with work works "
    "would you your help".split()
)
# Greetings made of words that mean something elsewhere, such as "dia" in "primeiro dia útil".
_PHRASES_RE = re.compile(r"\b(?:bom dia|boa (?:tarde|noite)|tudo (?:bem|bom))\b")

# Documents usually state a price as an amount, "R$ 10", without the word "preço". A bare "$" is
# left out because "$1" is common in shell examples.
_MONEY_RE = re.compile(r"(?:\b(?:r|us)\$|€)\s*(?=\d)")

# Same subject, but no suffix rule joins the words.
_EQUIVALENT_STEMS = {
    stem(word): stem(canonical)
    for word, canonical in (
        ("custa", "preco"),
        ("gratis", "gratuito"),
        ("mensal", "mes"),
        ("anual", "ano"),
    )
}


def normalize_text(text: str) -> str:
    """Lowercase and strip accents for consistent Portuguese/English matching."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Extract normalized, stemmed alphanumeric tokens."""
    normalized = _MONEY_RE.sub(" preco ", normalize_text(text))
    tokens = _TOKEN_RE.findall(_PHRASES_RE.sub(" ", normalized))
    if remove_stopwords:
        tokens = [tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS] or tokens
    stems = [stem(tok) for tok in tokens]
    return [_EQUIVALENT_STEMS.get(item, item) for item in stems]
