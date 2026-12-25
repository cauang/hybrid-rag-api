import logging
from dataclasses import dataclass, replace

from src.core.config import Settings
from src.ingestion.loader import (
    DocumentChunk,
    NoDocumentsError,
    load_directory,
    resolve_docs_dir,
)
from src.services.conversation.cache import TTLCache
from src.services.conversation.memory import ConversationMemory
from src.services.llm.client import BaseLLMClient, ExtractiveLLMClient, build_llm_client
from src.services.nlp.intent import UserIntent, classify_intent
from src.services.nlp.sanitizer import sanitize_user_input
from src.services.nlp.tokenizer import normalize_text
from src.services.retrieval.embeddings import Embedder, build_embedder
from src.services.retrieval.hybrid_index import HybridIndex, RetrievalHit
from src.services.retrieval.relevance import evaluate_relevance

logger = logging.getLogger(__name__)

_BLOCKED_REPLY = "Sua mensagem foi bloqueada pelas regras de segurança da API."
_EMPTY_REPLY = "Envie uma pergunta válida para pesquisar na base de conhecimento."
_NOT_FOUND_REPLY = (
    "Não encontrei trechos relevantes na base de conhecimento para responder "
    "a essa pergunta com segurança."
)
_SMALL_TALK_REPLIES = {
    UserIntent.GREETING: "Olá! Posso responder dúvidas sobre a documentação indexada na API.",
    UserIntent.THANKS: "De nada! Se tiver outra dúvida sobre a documentação, pode mandar.",
    UserIntent.HELP: (
        "Envie uma pergunta sobre a documentação. Eu busco nos documentos indexados e cito "
        "as fontes."
    ),
}


@dataclass(frozen=True)
class ChatResult:
    answer: str
    intent: str
    sources: list[RetrievalHit]
    cached: bool
    blocked: bool
    provider: str


class RAGPipeline:
    """Sanitize, retrieve, gate by relevance and answer, with response cache and session memory."""

    def __init__(
        self,
        settings: Settings,
        llm_client: BaseLLMClient | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings
        self.index = HybridIndex(embedder=embedder or build_embedder(settings))
        self.memory = ConversationMemory(
            max_turns=settings.memory_max_turns,
            max_sessions=settings.memory_max_sessions,
        )
        self.cache: TTLCache[ChatResult] = TTLCache(
            ttl_seconds=settings.cache_ttl_seconds,
            max_items=settings.cache_max_items,
        )
        self.llm_client = llm_client or build_llm_client(settings)
        self._fallback_llm = ExtractiveLLMClient()

    def ingest_directory(self, docs_dir: str | None = None) -> int:
        """Rebuild the index from DOCS_DIR, or from a directory inside it when one is given."""
        target = (
            resolve_docs_dir(docs_dir, allowed_root=self.settings.docs_dir)
            if docs_dir
            else self.settings.docs_dir
        )
        return self.ingest_chunks(
            load_directory(
                docs_dir=target,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
        )

    def ingest_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Replace the index. Without chunks it raises and the current index keeps answering."""
        if not chunks:
            raise NoDocumentsError("No .md or .txt content to index, the current index was kept")
        count = self.index.build(chunks)
        self.cache.clear()
        logger.info("Indexed %d chunks (vector backend: %s)", count, self.index.vector_backend)
        return count

    def search(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        return self.index.search(query=query, top_k=top_k or self.settings.top_k)

    def answer(self, message: str, session_id: str | None = None) -> ChatResult:
        sanitized = sanitize_user_input(message)
        if sanitized.is_blocked:
            is_injection = sanitized.reason == "prompt_injection_detected"
            return self._reply_without_sources(
                _BLOCKED_REPLY if is_injection else _EMPTY_REPLY, intent="blocked", blocked=True
            )

        question = sanitized.cleaned_text
        intent = classify_intent(question)
        if intent in _SMALL_TALK_REPLIES:
            return self._reply_without_sources(_SMALL_TALK_REPLIES[intent], intent=intent.value)

        # The generation keeps an answer computed during a reindex from outliving the old index.
        cache_key = f"{self.index.generation}:{normalize_text(question)}"
        if not session_id:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return replace(cached, cached=True)

        relevance = evaluate_relevance(
            self.search(question),
            min_coverage=self.settings.min_term_coverage,
            min_dense_score=self.settings.min_dense_relevance_score,
        )
        if not relevance.is_relevant:
            return self._reply_without_sources(_NOT_FOUND_REPLY, intent=intent.value)

        hits = relevance.filtered_hits
        history = self.memory.get_history(session_id) if session_id else None
        provider = self.llm_client.provider_name
        used_fallback = False
        try:
            reply = self.llm_client.generate(question=question, hits=hits, history=history)
        except Exception as exc:  # any provider failure degrades to quoting the sources
            logger.warning("LLM provider %s failed, using fallback: %s", provider, exc)
            reply = self._fallback_llm.generate(question=question, hits=hits, history=history)
            provider = f"{self._fallback_llm.provider_name}_fallback"
            used_fallback = True

        result = ChatResult(
            answer=reply,
            intent=intent.value,
            sources=hits,
            cached=False,
            blocked=False,
            provider=provider,
        )
        if session_id:
            self.memory.add_exchange(session_id, question, reply)
        # A transient outage, of the LLM or of the embedder, must not be served for a whole TTL.
        elif not used_fallback and hits[0].vector_backend == self.index.vector_backend:
            self.cache.set(cache_key, result)
        return result

    def _reply_without_sources(self, answer: str, intent: str, blocked: bool = False) -> ChatResult:
        return ChatResult(
            answer=answer,
            intent=intent,
            sources=[],
            cached=False,
            blocked=blocked,
            provider=self.llm_client.provider_name,
        )
