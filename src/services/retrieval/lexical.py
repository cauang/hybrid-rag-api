import math
from collections import Counter
from collections.abc import Mapping, Sequence


class LexicalIndex:
    """BM25 and sparse TF-IDF cosine over the same corpus. Immutable once built.

    Each document maps its terms to how often they occur. The numbers may be fractional: a term
    that only shows up in a less important field can count as less than one occurrence.
    """

    def __init__(
        self, documents: Sequence[Mapping[str, float]], k1: float = 1.5, b: float = 0.75
    ) -> None:
        self._k1 = k1
        self._b = b
        self._term_freqs = [dict(document) for document in documents]
        self._lengths = [sum(term_freq.values()) for term_freq in self._term_freqs]
        self._avg_length = sum(self._lengths) / len(documents) if documents else 0.0

        doc_freq: dict[str, float] = {}
        for term_freq in self._term_freqs:
            for term, count in term_freq.items():
                doc_freq[term] = doc_freq.get(term, 0.0) + min(count, 1.0)
        self._idf = {term: self._idf_for(df) for term, df in doc_freq.items()}
        self._unseen_idf = self._idf_for(0)

        self._vectors = [self._weigh(term_freq) for term_freq in self._term_freqs]
        self._norms = [_norm(vector) for vector in self._vectors]

    def _idf_for(self, doc_freq: float) -> float:
        return math.log(1.0 + (len(self._term_freqs) - doc_freq + 0.5) / (doc_freq + 0.5))

    def _weigh(self, term_freq: Mapping[str, float]) -> dict[str, float]:
        return {
            term: (1.0 + math.log(count) if count > 1 else count)
            * self._idf.get(term, self._unseen_idf)
            for term, count in term_freq.items()
        }

    def bm25_scores(self, query_tokens: list[str]) -> list[float]:
        scores = []
        for term_freq, length in zip(self._term_freqs, self._lengths, strict=True):
            total = 0.0
            for term in query_tokens:
                freq = term_freq.get(term, 0)
                if freq == 0:
                    continue
                length_norm = 1.0 - self._b + self._b * (length / self._avg_length)
                total += self._idf[term] * freq * (self._k1 + 1.0) / (freq + self._k1 * length_norm)
            scores.append(total)
        return scores

    def tfidf_scores(self, query_tokens: list[str]) -> list[float]:
        """Cosine similarity in [0, 1].

        Query terms missing from the corpus stay in the query norm. Without them, a question that
        shares a single word with the docs would score as if that word were the whole question.
        """
        query = self._weigh(Counter(query_tokens))
        query_norm = _norm(query)
        scores = []
        for vector, norm in zip(self._vectors, self._norms, strict=True):
            dot = sum(weight * vector.get(term, 0.0) for term, weight in query.items())
            scores.append(dot / (query_norm * norm) if dot else 0.0)
        return scores

    def coverage(self, query_tokens: list[str]) -> list[float]:
        """Share of the question found in each document, in [0, 1].

        Terms weigh by IDF, so rare words count more, and words the corpus has never seen count
        the most. Repeating a word changes nothing, and neither does the document length.
        """
        idf = {term: self._idf.get(term, self._unseen_idf) for term in set(query_tokens)}
        total = sum(idf.values())
        if not total:
            return [0.0] * len(self._term_freqs)
        return [
            sum(weight * min(term_freq.get(term, 0.0), 1.0) for term, weight in idf.items()) / total
            for term_freq in self._term_freqs
        ]


def _norm(vector: dict[str, float]) -> float:
    return math.sqrt(sum(value * value for value in vector.values()))
