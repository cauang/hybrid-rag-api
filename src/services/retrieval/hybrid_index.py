import math
from collections import Counter
from dataclasses import dataclass

from src.ingestion.loader import DocumentChunk
from src.services.nlp.tokenizer import tokenize


@dataclass(frozen=True)
class RetrievalHit:
    chunk: DocumentChunk
    bm25_score: float
    vector_score: float
    hybrid_score: float


class HybridIndex:
    """In-memory Hybrid Search index combining BM25 lexical matching and TF-IDF cosine vectors."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self._chunks: list[DocumentChunk] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avg_doc_len: float = 0.0
        self._idf: dict[str, float] = {}
        self._tfidf_vectors: list[dict[str, float]] = []
        self._tfidf_norms: list[float] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def build(self, chunks: list[DocumentChunk]) -> int:
        self._chunks = list(chunks)
        self._doc_tokens = [
            tokenize(f"{chunk.section} {chunk.content}") for chunk in self._chunks
        ]
        self._doc_term_freqs = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lengths = [len(tokens) for tokens in self._doc_tokens]
        n_docs = len(self._chunks)
        self._avg_doc_len = (sum(self._doc_lengths) / n_docs) if n_docs else 0.0

        doc_freq: Counter[str] = Counter()
        for tf in self._doc_term_freqs:
            doc_freq.update(tf.keys())

        self._idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

        self._tfidf_vectors = []
        self._tfidf_norms = []
        for tf in self._doc_term_freqs:
            vec: dict[str, float] = {}
            for term, count in tf.items():
                weight = (1.0 + math.log(count)) * self._idf.get(term, 0.0)
                vec[term] = weight
            norm = math.sqrt(sum(v * v for v in vec.values()))
            self._tfidf_vectors.append(vec)
            self._tfidf_norms.append(norm)

        return n_docs

    def _score_bm25(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self._chunks)
        if not self._chunks or not query_tokens or self._avg_doc_len == 0:
            return scores

        for idx, tf in enumerate(self._doc_term_freqs):
            doc_len = self._doc_lengths[idx]
            total = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_doc_len))
                total += idf * ((freq * (self.k1 + 1.0)) / denom)
            scores[idx] = total
        return scores

    def _score_vector(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self._chunks)
        if not self._chunks or not query_tokens:
            return scores

        q_tf = Counter(query_tokens)
        q_vec = {
            term: (1.0 + math.log(count)) * self._idf.get(term, 0.0)
            for term, count in q_tf.items()
            if term in self._idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0:
            return scores

        for idx, doc_vec in enumerate(self._tfidf_vectors):
            d_norm = self._tfidf_norms[idx]
            if d_norm == 0:
                continue
            dot = sum(weight * doc_vec.get(term, 0.0) for term, weight in q_vec.items())
            scores[idx] = dot / (q_norm * d_norm)
        return scores

    def search(self, query: str, top_k: int = 4) -> list[RetrievalHit]:
        if not self._chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        bm25_scores = self._score_bm25(query_tokens)
        vector_scores = self._score_vector(query_tokens)

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        bm25_order = sorted(
            range(len(self._chunks)), key=lambda i: bm25_scores[i], reverse=True
        )
        vec_order = sorted(
            range(len(self._chunks)), key=lambda i: vector_scores[i], reverse=True
        )

        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        vec_rank = {idx: rank + 1 for rank, idx in enumerate(vec_order)}

        max_rrf = 2.0 / (self.rrf_k + 1)
        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(self._chunks):
            bm25_raw = bm25_scores[idx]
            vec_raw = vector_scores[idx]
            if bm25_raw <= 0.0 and vec_raw <= 0.0:
                continue

            bm25_norm = (bm25_raw / max_bm25) if max_bm25 > 0 else 0.0
            rrf_norm = (
                (1.0 / (self.rrf_k + bm25_rank[idx])) + (1.0 / (self.rrf_k + vec_rank[idx]))
            ) / max_rrf
            # Combine normalized lexical/vector signal with RRF rank agreement
            hybrid = 0.45 * vec_raw + 0.35 * bm25_norm + 0.20 * rrf_norm

            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    bm25_score=round(bm25_raw, 4),
                    vector_score=round(vec_raw, 4),
                    hybrid_score=round(hybrid, 4),
                )
            )

        hits.sort(key=lambda h: h.hybrid_score, reverse=True)
        return hits[:top_k]
