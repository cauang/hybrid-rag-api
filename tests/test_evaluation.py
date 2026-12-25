import pytest

import evaluation.run as run
from evaluation.run import (
    IN_SCOPE,
    OUT_OF_SCOPE,
    GateOutcome,
    Question,
    gate_outcome,
    load_questions,
    main,
    rank_hits,
    recall_at_k,
    reciprocal_rank,
    section_id,
    threshold_gate,
)
from src.core.config import Settings
from src.ingestion.loader import load_directory
from src.services.retrieval.hybrid_index import HybridIndex
from tests.conftest import SAMPLE_DOCS


def test_metrics():
    assert recall_at_k(["a", "b", "c"], ["c"], 1) == 0
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 1) == 0.5
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 3) == 1
    assert reciprocal_rank(["a", "b"], ["b"]) == pytest.approx(0.5)
    assert reciprocal_rank(["a"], ["z"]) == 0


def test_every_label_points_to_an_existing_section():
    sections = {f"{c.source}#{c.section}" for c in load_directory(SAMPLE_DOCS)}
    questions = load_questions()
    assert len({q.id for q in questions}) == len(questions)
    for question in questions:
        assert set(question.relevant) <= sections, question.id
        assert question.kind in (IN_SCOPE if question.relevant else OUT_OF_SCOPE), question.id
        assert question.split in ("tuning", "held_out"), question.id


@pytest.fixture(scope="module")
def sample_index() -> HybridIndex:
    index = HybridIndex()
    index.build(load_directory(SAMPLE_DOCS))
    return index


def _tuning(kind: str) -> list[Question]:
    return [q for q in load_questions() if q.split == "tuning" and q.kind == kind]


def test_an_answer_from_the_wrong_section_counts_as_accepted_but_not_right(sample_index):
    hits = {"q": sample_index.search("erro 429")}
    found = section_id(hits["q"][0])

    def outcome(relevant: list[str], coverage: float) -> GateOutcome:
        question = Question("q", "everyday", "erro 429", relevant)
        return gate_outcome([question], hits, threshold_gate(coverage))

    assert outcome([found], 0.1) == GateOutcome(total=1, accepted=1, right=1)
    assert outcome(["other.md#Outra"], 0.1) == GateOutcome(total=1, accepted=1, right=0)
    assert outcome([found], 1.1) == GateOutcome(total=1, accepted=0, right=0)


# Measured values: a change that lowers one has to be deliberate. Held-out questions have no
# minimum on purpose, because a failing one would invite tuning against them.
@pytest.mark.parametrize(
    "kind, recall_at_3, right",
    [("direct", 1.0, 10), ("paraphrase", 0.6, 0), ("everyday", 0.94, 35)],
)
def test_minimum_quality_on_answerable_questions(sample_index, kind, recall_at_3, right):
    questions = _tuning(kind)
    hits = {q.id: sample_index.search(q.question) for q in questions}
    recalls = [
        recall_at_k(rank_hits(hits[q.id], lambda hit: hit.hybrid_score), q.relevant, 3)
        for q in questions
    ]
    assert sum(recalls) / len(recalls) >= recall_at_3
    assert gate_outcome(questions, hits, threshold_gate()).right >= right


@pytest.mark.parametrize("kind, refused", [("out_of_scope", 13), ("near_domain", 24)])
def test_minimum_refusals(sample_index, kind, refused):
    questions = _tuning(kind)
    hits = {q.id: sample_index.search(q.question) for q in questions}
    outcome = gate_outcome(questions, hits, threshold_gate())
    assert outcome.total - outcome.accepted >= refused


def test_report_keeps_held_out_questions_apart(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run"])
    main()
    tuning, held_out = capsys.readouterr().out.split("## Held-out")
    assert "hybrid (RRF)" in tuning and "hybrid (RRF)" in held_out
    assert tuning.count("| coverage >=") > held_out.count("| coverage >=") == 1


class FakeDenseEmbedder:
    name = "ollama:bge-m3"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def test_dense_report_covers_the_configured_threshold(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run", "--embeddings", "ollama"])
    monkeypatch.setattr(run, "build_embedder", lambda _: FakeDenseEmbedder())
    main()
    report = capsys.readouterr().out
    default = Settings.model_fields["min_dense_relevance_score"].default
    assert f"cosine >= {default:.2f} (default)" in report
    assert "cosine >= 0.70" in report


def test_dense_report_refuses_to_print_tfidf_numbers(monkeypatch):
    monkeypatch.setattr("sys.argv", ["run", "--embeddings", "ollama"])
    monkeypatch.setattr(run, "build_embedder", lambda _: None)
    with pytest.raises(SystemExit, match="unavailable"):
        main()
