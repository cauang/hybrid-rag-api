from pathlib import Path

from src.ingestion.loader import chunk_text, load_directory
from src.services.retrieval.hybrid_index import HybridIndex
from src.services.retrieval.relevance import evaluate_relevance


def test_chunk_text_preserves_overlap():
    text = " ".join(f"palavra{i}" for i in range(120))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30)
    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)


def test_hybrid_search_returns_relevant_document():
    docs_dir = Path(__file__).resolve().parent.parent / "sample_docs"
    chunks = load_directory(docs_dir)
    assert len(chunks) >= 4

    index = HybridIndex()
    index.build(chunks)

    hits = index.search("Quanto tempo dura o token JWT e como renovar?")
    assert hits
    assert hits[0].chunk.source == "authentication.md"
    assert hits[0].bm25_score > 0
    assert hits[0].vector_score > 0

    assessment = evaluate_relevance(hits)
    assert assessment.is_relevant is True


def test_relevance_gate_rejects_unrelated_query():
    docs_dir = Path(__file__).resolve().parent.parent / "sample_docs"
    index = HybridIndex()
    index.build(load_directory(docs_dir))

    hits = index.search("receita de bolo de cenoura com cobertura de chocolate")
    assessment = evaluate_relevance(hits, min_score=0.2)
    assert assessment.is_relevant is False
