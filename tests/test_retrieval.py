import json
import threading
from collections import Counter

import httpx
import pytest

from src.ingestion.loader import DocumentChunk, load_directory
from src.services.retrieval.embeddings import OllamaEmbedder, build_embedder
from src.services.retrieval.hybrid_index import (
    HybridIndex,
    RetrievalHit,
    rank_by_score,
    reciprocal_rank_fusion,
)
from src.services.retrieval.lexical import LexicalIndex
from src.services.retrieval.relevance import evaluate_relevance
from tests.conftest import SAMPLE_DOCS


def _chunk(name: str, content: str) -> DocumentChunk:
    return DocumentChunk(chunk_id=name, source=name, section="", content=content)


CHUNKS = [_chunk("cat", "gato dorme"), _chunk("dog", "cachorro late"), _chunk("car", "carro")]


class FakeEmbedder:
    """Maps known words to fixed vectors, so 'felino' is close to 'gato' without sharing terms."""

    name = "fake"
    vectors = {"gato": [1.0, 0.0], "felino": [0.96, 0.28], "cachorro": [0.6, 0.8]}

    def __init__(self) -> None:
        self.fail = False

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise httpx.ConnectError("down")
        return [
            next((v for word, v in self.vectors.items() if word in text), [-1.0, 0.0])
            for text in texts
        ]


@pytest.fixture
def sample_index() -> HybridIndex:
    index = HybridIndex()
    index.build(load_directory(SAMPLE_DOCS))
    return index


def test_rrf_matches_the_published_formula():
    fused = reciprocal_rank_fusion([{0: 1, 1: 2}, {1: 1, 2: 2}], k=60)
    assert fused == pytest.approx({0: 1 / 61, 1: 1 / 62 + 1 / 61, 2: 1 / 62})


def test_documents_without_signal_are_not_ranked():
    assert rank_by_score([0.0, 0.2, 0.9, -0.3]) == {2: 1, 1: 2}


def test_bm25_matches_a_hand_computed_value():
    index = LexicalIndex([Counter("ab"), Counter("bc")], k1=1.5, b=0.75)
    # df=1, N=2: idf = ln(1 + 1.5/1.5) = ln 2; tf=1 at average length: weight = 2.5/2.5 = 1
    assert index.bm25_scores(["a"]) == pytest.approx([0.693147, 0.0], abs=1e-6)


def test_bm25_prefers_the_shorter_of_two_documents_with_the_same_match():
    index = LexicalIndex([Counter("a"), Counter("abc")])
    # df=2, N=2: idf = ln 1.2; average length 2, so K = 1.5 * (0.25 + 0.75 * length / 2)
    expected = [0.182322 * 2.5 / (1 + 0.9375), 0.182322 * 2.5 / (1 + 2.0625)]
    assert index.bm25_scores(["a"]) == pytest.approx(expected, abs=1e-6)


def test_unknown_query_terms_lower_the_cosine_but_not_the_ranking():
    index = LexicalIndex([Counter(["plano", "pro"]), Counter(["plano", "starter", "gratis"])])
    known = index.tfidf_scores(["plano", "pro"])
    diluted = index.tfidf_scores(["plano", "pro", "saude", "familiar"])
    assert known[0] == pytest.approx(1.0)
    assert 0 < diluted[0] < known[0]
    assert diluted[0] > diluted[1]


def test_search_scores_hits_with_rrf_and_finds_the_right_document(sample_index):
    hits = sample_index.search("Quanto tempo dura o token JWT e como renovar?")
    assert hits[0].chunk.source == "authentication.md"
    assert hits[0].hybrid_score == pytest.approx(2 / 61)
    assert hits[0].vector_backend == "tfidf"
    scores = [hit.hybrid_score for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_respects_top_k_and_handles_no_match(sample_index):
    assert len(sample_index.search("plano Pro", top_k=1)) == 1
    assert sample_index.search("xyzzy") == []
    assert sample_index.search("???") == []
    assert HybridIndex().search("plano") == []


def test_section_titles_and_parent_headings_are_searchable(tmp_path):
    (tmp_path / "k8s.md").write_text("# Kubernetes\n## Instalação\n### Linux\nUse o apt.")
    index = HybridIndex()
    index.build(load_directory(tmp_path))
    for query in ("kubernetes", "instalação", "linux", "apt"):
        assert [hit.chunk.section for hit in index.search(query)] == ["Linux"], query


def test_own_title_and_text_outrank_a_heading_shared_with_siblings(tmp_path):
    (tmp_path / "d.md").write_text(
        "# Deploy e rollback\n## Deploy\nPublica a imagem.\n## Rollback\nVolta a imagem anterior."
    )
    index = HybridIndex()
    index.build(load_directory(tmp_path))
    for query in ("deploy", "rollback"):
        first, second = index.search(query)
        assert first.chunk.section.lower() == query
        assert first.bm25_score > second.bm25_score > 0
        assert (first.term_coverage, second.term_coverage) == (1.0, 0.5)


def test_gate_accepts_in_scope_and_rejects_unrelated(sample_index):
    in_scope = sample_index.search("Quanto custa o plano Pro e quantos projetos ele permite?")
    assert evaluate_relevance(in_scope).is_relevant is True
    unrelated = sample_index.search("Qual a previsão do tempo para amanhã em Curitiba?")
    assert unrelated, "shares the word 'tempo', so retrieval alone does return hits"
    assert evaluate_relevance(unrelated).is_relevant is False
    assert evaluate_relevance([]).is_relevant is False


@pytest.mark.parametrize(
    "backend, cosine, coverage, accepted",
    [
        ("tfidf", 0.9, 0.4, False),
        ("tfidf", 0.1, 0.5, True),
        ("ollama:bge-m3", 0.4, 0.4, False),
        ("ollama:bge-m3", 0.6, 0.0, True),
        ("ollama:bge-m3", 0.4, 0.5, True),
    ],
)
def test_gate_needs_enough_shared_terms_or_a_high_dense_cosine(backend, cosine, coverage, accepted):
    hit = RetrievalHit(CHUNKS[0], 9.0, cosine, 1.0, vector_backend=backend, term_coverage=coverage)
    assert evaluate_relevance([hit], 0.5, min_dense_score=0.5).is_relevant is accepted


def test_coverage_is_the_idf_share_of_the_question_found_in_the_document():
    index = LexicalIndex([Counter(["plano", "pro"]), Counter(["plano"]), {"plano": 0.5}])
    # N=3: idf(plano) = ln(1 + 1/3), idf(pro) = ln(1 + 2.5/1.5), idf(saude) = ln(1 + 3.5/0.5)
    plano, pro, saude = 0.287682, 0.980829, 2.079442
    total = plano + pro + saude
    assert index.coverage(["plano", "pro", "saude"]) == pytest.approx(
        [(plano + pro) / total, plano / total, 0.5 * plano / total], abs=1e-5
    )
    assert index.coverage(["pro"]) == [1.0, 0.0, 0.0]
    assert index.coverage([]) == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "question, section",
    [
        ("Quanto custa o plano Pro?", "Planos Disponíveis"),
        ("Quais planos existem?", "Planos Disponíveis"),
        ("Olá, bom dia! Você poderia me explicar como faço rollback?", "Rollback Rápido"),
        ("Como funciona o rollback?", "Rollback Rápido"),
        ("How does rollback work?", "Rollback Rápido"),
        ("Como executo um rollback?", "Rollback Rápido"),
        ("Como realizar um rollback?", "Rollback Rápido"),
        ("Me fala sobre rollback", "Rollback Rápido"),
        ("Quero entender o blue-green", "Deploy Contínuo via Git"),
        ("Como evitar 429?", "Erro 429 Too Many Requests"),
        ("Como tratar 429?", "Erro 429 Too Many Requests"),
        ("O que causa o 401?", "Erro 401 Unauthorized"),
    ],
)
def test_gate_answers_everyday_wording_from_the_right_section(sample_index, question, section):
    sources = evaluate_relevance(sample_index.search(question)).filtered_hits
    assert sources[0].chunk.section == section


@pytest.mark.parametrize(
    "question, sections",
    [
        ("Quanto tempo leva um deploy?", ["Deploy Contínuo via Git"]),
        ("Em quanto tempo o build termina?", ["Deploy Contínuo via Git"]),
        ("Quanto tempo dura o token?", []),  # the docs say "expiram" and "validade"
    ],
)
def test_gate_does_not_answer_a_duration_from_the_wrong_section(sample_index, question, sections):
    sources = evaluate_relevance(sample_index.search(question)).filtered_hits
    assert [hit.chunk.section for hit in sources] == sections


def test_repeating_a_word_does_not_buy_relevance(sample_index):
    hits = sample_index.search("plano plano plano plano receita de bolo")
    assert hits and evaluate_relevance(hits).is_relevant is False


def test_exact_terms_pass_the_gate_when_the_dense_cosine_is_low():
    class LowCosine:
        name = "fake"

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.3, 0.954] if text == "erro 429" else [1.0, 0.0] for text in texts]

    index = HybridIndex(embedder=LowCosine())
    index.build(load_directory(SAMPLE_DOCS))
    sources = evaluate_relevance(index.search("erro 429"), min_dense_score=0.5).filtered_hits
    assert [hit.chunk.section for hit in sources] == ["Erro 429 Too Many Requests"]
    assert sources[0].vector_backend == "fake" and sources[0].vector_score < 0.5


def test_dense_backend_finds_a_paraphrase_that_shares_no_term():
    lexical, dense = HybridIndex(), HybridIndex(embedder=FakeEmbedder())
    lexical.build(CHUNKS)
    dense.build(CHUNKS)

    assert lexical.search("felino") == []
    hits = dense.search("felino")
    assert [hit.chunk.source for hit in hits] == ["cat", "dog"]
    assert hits[0].vector_backend == dense.vector_backend == "fake"
    assert hits[0].bm25_score == 0.0
    assert hits[0].hybrid_score == pytest.approx(1 / 61), "only one ranking contributes"


def test_embedder_failure_while_indexing_falls_back_to_tfidf():
    embedder = FakeEmbedder()
    embedder.fail = True
    index = HybridIndex(embedder=embedder)
    index.build(CHUNKS)
    assert index.vector_backend == "tfidf"
    assert index.search("gato")[0].vector_backend == "tfidf"


def test_embedder_sees_the_headings_of_each_chunk(tmp_path):
    seen: list[str] = []

    class RecordingEmbedder:
        name = "recording"

        def embed(self, texts: list[str]) -> list[list[float]]:
            seen.extend(texts)
            return [[1.0] for _ in texts]

    (tmp_path / "p.md").write_text("# Produto X\n## Preço\nR$ 10")
    HybridIndex(embedder=RecordingEmbedder()).build(load_directory(tmp_path))
    assert seen == ["Produto X > Preço R$ 10"]


def test_concurrent_builds_run_one_at_a_time():
    entered, overlapped = threading.Event(), threading.Event()

    class SlowEmbedder:
        name = "slow"

        def embed(self, texts: list[str]) -> list[list[float]]:
            if entered.is_set():
                overlapped.set()
            entered.set()
            overlapped.wait(0.1)
            entered.clear()
            return [[1.0] for _ in texts]

    index = HybridIndex(embedder=SlowEmbedder())
    builds = [threading.Thread(target=index.build, args=(CHUNKS,)) for _ in range(2)]
    for build in builds:
        build.start()
    for build in builds:
        build.join(timeout=5)
    assert not overlapped.is_set()
    assert index.generation == 2


def test_embedder_failure_while_searching_falls_back_to_tfidf():
    embedder = FakeEmbedder()
    index = HybridIndex(embedder=embedder)
    index.build(CHUNKS)
    embedder.fail = True
    hit = index.search("gato")[0]
    assert (hit.chunk.source, hit.vector_backend) == ("cat", "tfidf")


def test_embedding_size_change_falls_back_to_tfidf():
    embedder = FakeEmbedder()
    index = HybridIndex(embedder=embedder)
    index.build(CHUNKS)
    embedder.vectors = {"gato": [1.0, 0.0, 0.0]}
    assert index.search("gato")[0].vector_backend == "tfidf"


def test_ollama_embedder_batches_requests_and_normalizes_vectors():
    batches = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://ollama:11434/api/embed"
        body = json.loads(request.content)
        assert body["model"] == "bge-m3"
        batches.append(body["input"])
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0] for _ in body["input"]]})

    embedder = OllamaEmbedder(
        "http://ollama:11434/", "bge-m3", batch_size=2, transport=httpx.MockTransport(handler)
    )
    vectors = embedder.embed(["a", "b", "c"])

    assert batches == [["a", "b"], ["c"]]
    assert vectors == [pytest.approx([0.6, 0.8])] * 3


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"error": "model not found"}),
        httpx.Response(200, json={"embeddings": []}),
        httpx.Response(200, json={"embeddings": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]]}),
    ],
)
def test_bad_ollama_responses_fall_back_to_tfidf(response):
    transport = httpx.MockTransport(lambda _: response)
    index = HybridIndex(embedder=OllamaEmbedder("http://ollama", "bge-m3", transport=transport))
    index.build(CHUNKS)
    assert index.vector_backend == "tfidf"
    assert index.search("gato")[0].chunk.source == "cat"


def test_build_embedder_is_offline_by_default(make_settings):
    assert build_embedder(make_settings()) is None
    embedder = build_embedder(make_settings(embedding_provider="ollama"))
    assert embedder is not None and embedder.name == "ollama:bge-m3"
