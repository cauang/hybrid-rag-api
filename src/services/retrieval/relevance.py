from dataclasses import dataclass

from src.services.retrieval.hybrid_index import RetrievalHit


@dataclass(frozen=True)
class RelevanceAssessment:
    is_relevant: bool
    filtered_hits: list[RetrievalHit]
    top_score: float


def evaluate_relevance(
    hits: list[RetrievalHit],
    min_score: float = 0.12,
) -> RelevanceAssessment:
    """Gate out weak retrieval hits to reduce hallucinations on out-of-scope questions."""
    if not hits:
        return RelevanceAssessment(is_relevant=False, filtered_hits=[], top_score=0.0)

    filtered = [hit for hit in hits if hit.vector_score >= min_score or hit.bm25_score >= 1.0]
    top_score = hits[0].hybrid_score
    return RelevanceAssessment(
        is_relevant=bool(filtered),
        filtered_hits=filtered,
        top_score=top_score,
    )
