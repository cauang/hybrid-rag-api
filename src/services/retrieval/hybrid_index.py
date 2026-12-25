import logging
import threading
from dataclasses import dataclass

from src.ingestion.loader import DocumentChunk
from src.services.nlp.tokenizer import tokenize
from src.services.retrieval.embeddings import Embedder
from src.services.retrieval.lexical import LexicalIndex

logger = logging.getLogger(__name__)

TFIDF_BACKEND = "tfidf"

# A section title says what the chunk is about. The headings above it are shared by its siblings,
# so they place the chunk in the document but must not outweigh its own text.
_SECTION_WEIGHT = 2.0
_PARENTS_WEIGHT = 0.5


@dataclass(frozen=True)
class RetrievalHit:
    chunk: DocumentChunk
    bm25_score: float
    vector_score: float  # cosine similarity, computed by `vector_backend`
    hybrid_score: float  # Reciprocal Rank Fusion of both rankings
    vector_backend: str = TFIDF_BACKEND
    term_coverage: float = 0.0  # share of the question's terms found in the chunk


@dataclass(frozen=True)
class _Snapshot:
    """Everything a search reads, replaced as a whole so a reindex never exposes partial state."""

    chunks: list[DocumentChunk]
    lexical: LexicalIndex
    embeddings: list[list[float]] | None
    generation: int


def _term_weights(chunk: DocumentChunk) -> dict[str, float]:
    fields = (
        (chunk.section, _SECTION_WEIGHT),
        (chunk.content, 1.0),
        (" ".join(chunk.parents), _PARENTS_WEIGHT),
    )
    weights: dict[str, float] = {}
    for text, weight in fields:
        for token in tokenize(text):
            weights[token] = weights.get(token, 0.0) + weight
    return weights


def rank_by_score(scores: list[float]) -> dict[int, int]:
    """Map document index to its 1-based rank. Documents with no signal are left unranked."""
    matched = [idx for idx, score in enumerate(scores) if score > 0]
    matched.sort(key=lambda idx: scores[idx], reverse=True)
    return {idx: rank for rank, idx in enumerate(matched, start=1)}


def reciprocal_rank_fusion(rankings: list[dict[int, int]], k: int = 60) -> dict[int, float]:
    """Sum 1 / (k + rank) over the rankings each document appears in (Cormack et al., 2009)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for idx, rank in ranking.items():
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


class HybridIndex:
    """In-memory index fusing BM25 with a cosine ranking through RRF.

    The cosine ranking is sparse TF-IDF unless a dense `embedder` is given. TF-IDF is always
    built, so it takes over whenever the embedder fails while indexing or while searching.
    """

    def __init__(self, embedder: Embedder | None = None, rrf_k: int = 60) -> None:
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._build_lock = threading.Lock()
        self._snapshot = _Snapshot([], LexicalIndex([]), None, generation=0)

    @property
    def size(self) -> int:
        return len(self._snapshot.chunks)

    @property
    def generation(self) -> int:
        """Changes on every build, so callers can discard results from an older index."""
        return self._snapshot.generation

    @property
    def vector_backend(self) -> str:
        """Backend of the current index. A single search may still fall back to TF-IDF."""
        if self._embedder is not None and self._snapshot.embeddings is not None:
            return self._embedder.name
        return TFIDF_BACKEND

    def build(self, chunks: list[DocumentChunk]) -> int:
        texts = [f"{chunk.heading_path} {chunk.content}" for chunk in chunks]
        with self._build_lock:
            self._snapshot = _Snapshot(
                chunks=list(chunks),
                lexical=LexicalIndex([_term_weights(chunk) for chunk in chunks]),
                embeddings=self._embed(texts) if texts else None,
                generation=self._snapshot.generation + 1,
            )
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[RetrievalHit]:
        snapshot = self._snapshot
        query_tokens = tokenize(query)
        bm25_scores = snapshot.lexical.bm25_scores(query_tokens)
        dense_scores = self._dense_scores(query, snapshot.embeddings)
        if self._embedder is not None and dense_scores is not None:
            vector_scores, backend = dense_scores, self._embedder.name
        else:
            vector_scores = snapshot.lexical.tfidf_scores(query_tokens)
            backend = TFIDF_BACKEND

        coverage = snapshot.lexical.coverage(query_tokens)
        fused = reciprocal_rank_fusion(
            [rank_by_score(bm25_scores), rank_by_score(vector_scores)], k=self._rrf_k
        )
        best = sorted(fused, key=lambda idx: (-fused[idx], idx))[:top_k]
        return [
            RetrievalHit(
                chunk=snapshot.chunks[idx],
                bm25_score=bm25_scores[idx],
                vector_score=vector_scores[idx],
                hybrid_score=fused[idx],
                vector_backend=backend,
                term_coverage=coverage[idx],
            )
            for idx in best
        ]

    def _embed(self, texts: list[str]) -> list[list[float]] | None:
        if self._embedder is None:
            return None
        try:
            return self._embedder.embed(texts)
        except Exception as exc:  # an optional backend must never take retrieval down
            logger.warning("%s failed, using TF-IDF: %s", self._embedder.name, exc)
            return None

    def _dense_scores(self, query: str, embeddings: list[list[float]] | None) -> list[float] | None:
        if embeddings is None:
            return None
        vectors = self._embed([query])
        if vectors is None:
            return None
        query_vector = vectors[0]
        if len(query_vector) != len(embeddings[0]):
            logger.warning("Embedding size changed since the last ingest, using TF-IDF")
            return None
        return [
            sum(q * d for q, d in zip(query_vector, vector, strict=True)) for vector in embeddings
        ]
