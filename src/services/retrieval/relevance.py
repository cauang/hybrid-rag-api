from dataclasses import dataclass

from src.services.retrieval.hybrid_index import TFIDF_BACKEND, RetrievalHit


@dataclass(frozen=True)
class RelevanceAssessment:
    is_relevant: bool
    filtered_hits: list[RetrievalHit]


def evaluate_relevance(
    hits: list[RetrievalHit],
    min_coverage: float = 0.45,
    min_dense_score: float = 0.5,
) -> RelevanceAssessment:
    """Drop weak hits so that out-of-scope questions are refused instead of answered.

    A hit stays when it holds enough of the question's own words, or when a dense embedder finds
    it close enough. Either signal is sufficient: embeddings catch paraphrases, and exact terms
    such as an error code must not be lost because their cosine is low.

    The other scores do not measure relevance. RRF only encodes positions, raw BM25 has no upper
    bound, and the TF-IDF cosine also falls with the length of the chunk.
    """
    filtered = [
        hit
        for hit in hits
        if hit.term_coverage >= min_coverage
        or (hit.vector_backend != TFIDF_BACKEND and hit.vector_score >= min_dense_score)
    ]
    return RelevanceAssessment(is_relevant=bool(filtered), filtered_hits=filtered)
