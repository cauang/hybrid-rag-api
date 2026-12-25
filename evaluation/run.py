"""Measure retrieval and relevance-gate quality on the labelled questions over sample_docs.

The `tuning` questions may guide changes to the code and to the thresholds. The `held_out` ones
must not: they are only reported, at the default threshold.

Usage: python -m evaluation.run [--embeddings tfidf|ollama]
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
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
COVERAGE_GRID = (0.30, 0.40, 0.50, 0.60, 0.70)
DENSE_GRID = (0.30, 0.40, 0.50, 0.60, 0.70)
IN_SCOPE = {"direct": "Direct", "paraphrase": "Paraphrase", "everyday": "Everyday"}
OUT_OF_SCOPE = {"out_of_scope": "Out of scope", "near_domain": "Near domain"}

Hits = dict[str, list[RetrievalHit]]  # question id -> ranked hits
Gate = Callable[[list[RetrievalHit]], list[RetrievalHit]]  # keeps the hits it accepts


@dataclass(frozen=True)
class Question:
    id: str
    kind: str  # a key of IN_SCOPE or OUT_OF_SCOPE
    question: str
    relevant: list[str]  # "<source>#<section>"; empty when out of scope
    split: str = "tuning"  # tuning | held_out


@dataclass(frozen=True)
class GateOutcome:
    total: int
    accepted: int
    right: int  # accepted with a relevant section among the sources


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


def _default(setting: str) -> float:
    """The value in the code, whatever the environment says."""
    return float(Settings.model_fields[setting].default)


DEFAULT_COVERAGE = _default("min_term_coverage")
DEFAULT_DENSE = _default("min_dense_relevance_score")


def threshold_gate(coverage: float = DEFAULT_COVERAGE, dense: float = DEFAULT_DENSE) -> Gate:
    return lambda hits: evaluate_relevance(hits, coverage, dense).filtered_hits


def build_gates(embeddings: str) -> dict[str, Gate]:
    """One gate per grid value. The configured default is always there, marked as such."""
    if embeddings == "tfidf":
        return {
            f"coverage >= {value:.2f}{' (default)' * (value == DEFAULT_COVERAGE)}": threshold_gate(
                coverage=value
            )
            for value in sorted({*COVERAGE_GRID, DEFAULT_COVERAGE})
        }
    return {
        f"coverage >= {DEFAULT_COVERAGE:.2f} or cosine >= {value:.2f}"
        f"{' (default)' * (value == DEFAULT_DENSE)}": threshold_gate(dense=value)
        for value in sorted({*DENSE_GRID, DEFAULT_DENSE})
    }


def gate_outcome(questions: list[Question], hits: Hits, gate: Gate) -> GateOutcome:
    sources = [
        ({section_id(hit) for hit in gate(hits[q.id][:GATE_TOP_K])}, set(q.relevant))
        for q in questions
    ]
    return GateOutcome(
        total=len(questions),
        accepted=sum(bool(found) for found, _ in sources),
        right=sum(bool(found & relevant) for found, relevant in sources),
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _by_kind(questions: list[Question], kinds: dict[str, str]) -> dict[str, list[Question]]:
    groups = {label: [q for q in questions if q.kind == kind] for kind, label in kinds.items()}
    return {label: group for label, group in groups.items() if group}


def ranking_table(questions: list[Question], hits: Hits, vector_backend: str) -> str:
    methods: dict[str, Callable[[RetrievalHit], float]] = {
        "BM25": lambda hit: hit.bm25_score,
        vector_backend: lambda hit: hit.vector_score,
        "hybrid (RRF)": lambda hit: hit.hybrid_score,
    }
    lines = ["| Method | Questions | Recall@1 | Recall@3 | MRR |", "|---|---|---|---|---|"]
    for name, score in methods.items():
        for label, group in _by_kind(questions, IN_SCOPE).items():
            ranked = [(rank_hits(hits[q.id], score), q.relevant) for q in group]
            lines.append(
                f"| {name} | {label} "
                f"| {_mean([recall_at_k(r, rel, 1) for r, rel in ranked]):.2f} "
                f"| {_mean([recall_at_k(r, rel, 3) for r, rel in ranked]):.2f} "
                f"| {_mean([reciprocal_rank(r, rel) for r, rel in ranked]):.2f} |"
            )
    return "\n".join(lines)


def gate_table(questions: list[Question], hits: Hits, gates: dict[str, Gate]) -> str:
    """In-scope cells read `accepted / right section among the sources`."""
    in_scope = _by_kind(questions, IN_SCOPE)
    out_of_scope = _by_kind(questions, OUT_OF_SCOPE)
    header = [f"{label} ({len(group)})" for label, group in in_scope.items()]
    header += [f"{label} refused ({len(group)})" for label, group in out_of_scope.items()]
    lines = ["| Gate | " + " | ".join(header) + " |", "|---" * (len(header) + 1) + "|"]
    for name, gate in gates.items():
        answered = [gate_outcome(group, hits, gate) for group in in_scope.values()]
        refused = [gate_outcome(group, hits, gate) for group in out_of_scope.values()]
        cells = [f"{outcome.accepted} / {outcome.right}" for outcome in answered]
        cells += [str(outcome.total - outcome.accepted) for outcome in refused]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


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

    any_term: dict[str, Gate] = {
        "any shared term": lambda hits: [hit for hit in hits if hit.bm25_score > 0]
    }
    gates = build_gates(args.embeddings)
    default_gate = {name: gate for name, gate in gates.items() if name.endswith("(default)")}
    tuning = [q for q in questions if q.split == "tuning"]
    held_out = [q for q in questions if q.split == "held_out"]

    print(f"{chunk_count} chunks, {len(questions)} questions\n")
    print("Gate cells for in-scope questions: accepted / right section among the sources\n")
    print(f"## Tuning questions ({len(tuning)})\n")
    print(ranking_table(tuning, all_hits, index.vector_backend), end="\n\n")
    print(gate_table(tuning, all_hits, any_term | gates), end="\n\n")
    print(f"## Held-out questions ({len(held_out)}), default gate only\n")
    print(ranking_table(held_out, all_hits, index.vector_backend), end="\n\n")
    print(gate_table(held_out, all_hits, default_gate))


if __name__ == "__main__":
    main()
