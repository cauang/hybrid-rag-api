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
    """Deterministic zero-key responder that synthesizes grounded excerpts from top hits."""

    provider_name = "extractive"

    def generate(
        self,
        question: str,
        hits: list[RetrievalHit],
        history: list[ConversationTurn] | None = None,
    ) -> str:
        if not hits:
            return "Nao encontrei informacoes suficientes na base de conhecimento para responder."

        top_hits = hits[:2]
        snippets = [
            f"- {hit.chunk.section} ({hit.chunk.source}): {hit.chunk.content}"
            for hit in top_hits
        ]
        return "Com base na documentacao encontrada:\n" + "\n".join(snippets)


class OllamaLLMClient(BaseLLMClient):
    """Local LLM client calling Ollama /api/chat."""

    provider_name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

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
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip()


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Client for OpenAI or any OpenAI-compatible chat completions endpoint."""

    provider_name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(
        self,
        question: str,
        hits: list[RetrievalHit],
        history: list[ConversationTurn] | None = None,
    ) -> str:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")

        prompt = build_rag_prompt(question=question, hits=hits, history=history)
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()


def build_llm_client(settings: Settings) -> BaseLLMClient:
    provider = settings.llm_provider.strip().lower()
    if provider == "ollama":
        return OllamaLLMClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
        )
    if provider == "openai":
        return OpenAICompatibleLLMClient(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
        )
    return ExtractiveLLMClient()
