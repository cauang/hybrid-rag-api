"""Measure retrieval and relevance-gate quality on the labelled questions over sample_docs.

Usage: python -m evaluation.run [--embeddings tfidf|ollama]
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from src.core.config import Settings
from src.ingestion.loader import load_directory
from src.services.retrieval.embeddings import build_embedder
from src.services.retrieval.hybrid_index import HybridIndex, RetrievalHit
from src.services.retrieval.relevance import evaluate_relevance

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "sample_docs"
QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.json"
GATE_TOP_K = 4  # the gate only sees what the API retrieves, TOP_K by default
GATE_THRESHOLDS = (0.01, 0.05, 0.10, 0.15, 0.20)


@dataclass(frozen=True)
class Question:
    id: str
    kind: str  # direct | paraphrase | out_of_scope
    question: str
    relevant: list[str]  # "<source>#<section>"; empty when out of scope


def load_questions() -> list[Question]:
    return [Question(**item) for item in json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))]


def section_id(hit: RetrievalHit) -> str:
    return f"{hit.chunk.source}#{hit.chunk.section}"


def recall_at_k(ranked: list[str], relevant: list[str], k: int) -> float:
    """Fraction of the relevant sections found in the first k results."""
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: list[str]) -> float:
    return next((1 / rank for rank, item in enumerate(ranked, start=1) if item in relevant), 0.0)


def rank_hits(hits: list[RetrievalHit], score: Callable[[RetrievalHit], float]) -> list[str]:
    """Order sections by one score. Hits without signal are misses, chunks collapse to sections."""
    matched = sorted((hit for hit in hits if score(hit) > 0), key=score, reverse=True)
    return list(dict.fromkeys(section_id(hit) for hit in matched))


def _passes_gate(hits: list[RetrievalHit], threshold: float) -> bool:
    return evaluate_relevance(hits, threshold, threshold).is_relevant


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", choices=("tfidf", "ollama"), default="tfidf")
    args = parser.parse_args()

    # Only the embedding connection comes from the environment, so results are reproducible.
    settings = Settings(embedding_provider=args.embeddings)
    index = HybridIndex(embedder=build_embedder(settings))
    chunk_count = index.build(load_directory(DOCS_DIR))

    questions = load_questions()
    all_hits = {q.id: index.search(q.question, top_k=chunk_count) for q in questions}
    backends = {hit.vector_backend for hits in all_hits.values() for hit in hits}
    if args.embeddings == "ollama" and backends != {f"ollama:{settings.ollama_embedding_model}"}:
        raise SystemExit("Ollama embeddings unavailable: refusing to report TF-IDF numbers as such")

    kinds = {
        kind: [q for q in questions if q.kind == kind]
        for kind in ("direct", "paraphrase", "out_of_scope")
    }
    counts = ", ".join(f"{len(items)} {kind}" for kind, items in kinds.items())
    print(f"{chunk_count} chunks, {len(questions)} questions ({counts})\n")

    methods: dict[str, Callable[[RetrievalHit], float]] = {
        "BM25": lambda hit: hit.bm25_score,
        index.vector_backend: lambda hit: hit.vector_score,
        "hybrid (RRF)": lambda hit: hit.hybrid_score,
    }
    print("| Method | Questions | Recall@1 | Recall@3 | MRR |")
    print("|---|---|---|---|---|")
    for name, score in methods.items():
        groups = {
            "direct": kinds["direct"],
            "paraphrase": kinds["paraphrase"],
            "all": kinds["direct"] + kinds["paraphrase"],
        }
        for label, group in groups.items():
            ranked = [(rank_hits(all_hits[q.id], score), q.relevant) for q in group]
            print(
                f"| {name} | {label} "
                f"| {_mean([recall_at_k(r, rel, 1) for r, rel in ranked]):.2f} "
                f"| {_mean([recall_at_k(r, rel, 3) for r, rel in ranked]):.2f} "
                f"| {_mean([reciprocal_rank(r, rel) for r, rel in ranked]):.2f} |"
            )

    def passing(kind: str, accept: Callable[[list[RetrievalHit]], bool]) -> int:
        return sum(accept(all_hits[q.id][:GATE_TOP_K]) for q in kinds[kind])

    def gate_row(label: str, accept: Callable[[list[RetrievalHit]], bool]) -> str:
        n_direct, n_para, n_oos = (len(items) for items in kinds.values())
        return (
            f"| {label} | {passing('direct', accept)}/{n_direct} "
            f"| {passing('paraphrase', accept)}/{n_para} "
            f"| {n_oos - passing('out_of_scope', accept)}/{n_oos} |"
        )

    print("\n| Gate | Direct accepted | Paraphrase accepted | Out-of-scope rejected |")
    print("|---|---|---|---|")
    print(gate_row("BM25 > 0", lambda hits: any(hit.bm25_score > 0 for hit in hits)))
    for threshold in GATE_THRESHOLDS:
        accept = partial(_passes_gate, threshold=threshold)
        print(gate_row(f"cosine >= {threshold:.2f}", accept))


if __name__ == "__main__":
    main()
