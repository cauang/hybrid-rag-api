from abc import ABC, abstractmethod

import httpx

from src.core.config import Settings
from src.services.conversation.memory import ConversationTurn
from src.services.llm.prompts import SYSTEM_PROMPT, build_rag_prompt
from src.services.retrieval.hybrid_index import RetrievalHit


class BaseLLMClient(ABC):
    provider_name: str

    @abstractmethod
    def generate(
        self,
        question: str,
        hits: list[RetrievalHit],
        history: list[ConversationTurn] | None = None,
    ) -> str:
        raise NotImplementedError


class ExtractiveLLMClient(BaseLLMClient):
    """Offline responder that quotes the top excerpts verbatim. No text is generated."""

    provider_name = "extractive"

    def generate(
        self,
        question: str,
        hits: list[RetrievalHit],
        history: list[ConversationTurn] | None = None,
    ) -> str:
        if not hits:
            return "Não encontrei informações suficientes na base de conhecimento para responder."

        top_hits = hits[:2]
        snippets = [
            f"- {hit.chunk.heading_path} ({hit.chunk.source}): {hit.chunk.content}"
            for hit in top_hits
        ]
        return "Com base na documentação encontrada:\n" + "\n".join(snippets)


class OllamaLLMClient(BaseLLMClient):
    """Local LLM client calling Ollama /api/chat."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.transport = transport

    def generate(
        self,
        question: str,
        hits: list[RetrievalHit],
        history: list[ConversationTurn] | None = None,
    ) -> str:
        prompt = build_rag_prompt(question=question, hits=hits, history=history)
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            response = client.post(f"{self.base_url}/api/chat", json=payload)
        response.raise_for_status()
        return _require_text(response.json()["message"]["content"])


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Client for OpenAI or any OpenAI-compatible chat completions endpoint."""

    provider_name = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.transport = transport

    def generate(
        self,
        question: str,
        hits: list[RetrievalHit],
        history: list[ConversationTurn] | None = None,
    ) -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")

        prompt = build_rag_prompt(question=question, hits=hits, history=history)
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
        response.raise_for_status()
        return _require_text(response.json()["choices"][0]["message"]["content"])


def _require_text(content: str | None) -> str:
    """Treat an empty completion as a provider failure so the caller can fall back."""
    text = (content or "").strip()
    if not text:
        raise ValueError("LLM returned an empty answer")
    return text


def build_llm_client(settings: Settings) -> BaseLLMClient:
    if settings.llm_provider == "ollama":
        return OllamaLLMClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
        )
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLMClient(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
        )
    return ExtractiveLLMClient()
