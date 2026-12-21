import pytest

from evaluation.run import load_questions, main, recall_at_k, reciprocal_rank
from src.ingestion.loader import load_directory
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
        assert bool(question.relevant) == (question.kind != "out_of_scope"), question.id


def test_report_runs(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["run"])
    main()
    assert "hybrid (RRF)" in capsys.readouterr().out
