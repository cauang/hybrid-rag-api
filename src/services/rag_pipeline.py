from dataclasses import dataclass

from src.core.config import Settings
from src.ingestion.loader import DocumentChunk, load_directory
from src.services.conversation.cache import TTLCache
from src.services.conversation.memory import ConversationMemory
from src.services.llm.client import BaseLLMClient, ExtractiveLLMClient, build_llm_client
from src.services.nlp.intent import UserIntent, classify_intent
from src.services.nlp.sanitizer import sanitize_user_input
from src.services.nlp.tokenizer import normalize_text
from src.services.retrieval.hybrid_index import HybridIndex, RetrievalHit
from src.services.retrieval.relevance import evaluate_relevance


@dataclass(frozen=True)
class ChatResult:
    answer: str
    intent: str
    sources: list[RetrievalHit]
    cached: bool
    blocked: bool
    provider: str


class RAGPipeline:
    """End-to-end Hybrid RAG pipeline with security sanitization, caching, and memory."""

    def __init__(
        self,
        settings: Settings,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        self.settings = settings
        self.index = HybridIndex()
        self.memory = ConversationMemory(max_turns=settings.memory_max_turns)
        self.cache: TTLCache[ChatResult] = TTLCache(
            ttl_seconds=settings.cache_ttl_seconds,
            max_items=settings.cache_max_items,
        )
        self.llm_client = llm_client or build_llm_client(settings)
        self._fallback_llm = ExtractiveLLMClient()

    def ingest_directory(self, docs_dir: str | None = None) -> int:
        target_dir = docs_dir or self.settings.docs_dir
        chunks = load_directory(
            docs_dir=target_dir,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        return self.ingest_chunks(chunks)

    def ingest_chunks(self, chunks: list[DocumentChunk]) -> int:
        self.cache.clear()
        return self.index.build(chunks)

    def search(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        return self.index.search(query=query, top_k=top_k or self.settings.top_k)

    def answer(self, message: str, session_id: str | None = None) -> ChatResult:
        sanitized = sanitize_user_input(message)
        if sanitized.is_blocked:
            reason_msg = (
                "Sua mensagem foi bloqueada pelas regras de seguranca da API."
                if sanitized.reason == "prompt_injection_detected"
                else "Envie uma pergunta valida para pesquisar na base de conhecimento."
            )
            return ChatResult(
                answer=reason_msg,
                intent="blocked",
                sources=[],
                cached=False,
                blocked=True,
                provider=self.llm_client.provider_name,
            )

        cleaned = sanitized.cleaned_text
        intent = classify_intent(cleaned)
        if intent == UserIntent.GREETING:
            return ChatResult(
                answer="Ola! Posso responder duvidas sobre a documentacao indexada na API.",
                intent=intent.value,
                sources=[],
                cached=False,
                blocked=False,
                provider=self.llm_client.provider_name,
            )
        if intent == UserIntent.THANKS:
            return ChatResult(
                answer="De nada! Se tiver outra duvida sobre a documentacao, pode mandar.",
                intent=intent.value,
                sources=[],
                cached=False,
                blocked=False,
                provider=self.llm_client.provider_name,
            )
        if intent == UserIntent.HELP:
            return ChatResult(
                answer=(
                    "Envie uma pergunta sobre autenticacao, planos, deployments ou "
                    "resolucao de problemas. Eu busco nos documentos indexados e cito as fontes."
                ),
                intent=intent.value,
                sources=[],
                cached=False,
                blocked=False,
                provider=self.llm_client.provider_name,
            )

        cache_key = normalize_text(cleaned)
        if not session_id:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return ChatResult(
                    answer=cached.answer,
                    intent=cached.intent,
                    sources=cached.sources,
                    cached=True,
                    blocked=False,
                    provider=cached.provider,
                )

        hits = self.search(cleaned)
        relevance = evaluate_relevance(hits, min_score=self.settings.min_relevance_score)
        if not relevance.is_relevant:
            return ChatResult(
                answer=(
                    "Nao encontrei trechos relevantes na base de conhecimento para responder "
                    "a essa pergunta com seguranca."
                ),
                intent=intent.value,
                sources=[],
                cached=False,
                blocked=False,
                provider=self.llm_client.provider_name,
            )

        history = self.memory.get_history(session_id) if session_id else None
        provider_used = self.llm_client.provider_name
        try:
            reply = self.llm_client.generate(
                question=cleaned,
                hits=relevance.filtered_hits,
                history=history,
            )
        except Exception:
            reply = self._fallback_llm.generate(
                question=cleaned,
                hits=relevance.filtered_hits,
                history=history,
            )
            provider_used = f"{self._fallback_llm.provider_name}_fallback"

        result = ChatResult(
            answer=reply,
            intent=intent.value,
            sources=relevance.filtered_hits,
            cached=False,
            blocked=False,
            provider=provider_used,
        )

        if session_id:
            self.memory.add_exchange(session_id, cleaned, reply)
        else:
            self.cache.set(cache_key, result)

        return result
