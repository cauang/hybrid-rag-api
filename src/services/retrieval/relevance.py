from dataclasses import dataclass

from src.services.retrieval.hybrid_index import TFIDF_BACKEND, RetrievalHit


@dataclass(frozen=True)
class RelevanceAssessment:
    is_relevant: bool
    filtered_hits: list[RetrievalHit]
    top_score: float


def evaluate_relevance(
    hits: list[RetrievalHit],
    min_score: float = 0.10,
    min_dense_score: float = 0.5,
) -> RelevanceAssessment:
    """Drop weak hits so that out-of-scope questions are refused instead of answered.

    The gate reads the cosine similarity, never the RRF score: RRF only encodes positions, so the
    best hit for an absurd question scores as high as the best hit for a perfect one. Raw BM25 is
    not used either, because it has no upper bound and grows with corpus size. Sparse and dense
    cosines live on different scales, hence the two thresholds.
    """
    filtered = [
        hit
        for hit in hits
        if hit.vector_score
        >= (min_score if hit.vector_backend == TFIDF_BACKEND else min_dense_score)
    ]
    return RelevanceAssessment(
        is_relevant=bool(filtered),
        filtered_hits=filtered,
        top_score=max((hit.vector_score for hit in hits), default=0.0),
    )
