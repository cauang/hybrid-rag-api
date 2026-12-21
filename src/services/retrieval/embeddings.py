import math
from typing import Protocol

import httpx

from src.core.config import Settings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbedder:
    """Dense embeddings from Ollama's /api/embed, returned as unit vectors."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 30.0,
        batch_size: int = 32,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = f"ollama:{model}"
        self._url = f"{base_url.rstrip('/')}/api/embed"
        self._model = model
        self._timeout = timeout
        self._batch_size = batch_size
        self._transport = transport

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                response = client.post(self._url, json={"model": self._model, "input": batch})
                response.raise_for_status()
                embeddings = response.json()["embeddings"]
                if len(embeddings) != len(batch):
                    raise ValueError("Ollama returned an unexpected number of embeddings")
                vectors.extend(_unit(vector) for vector in embeddings)
        return vectors


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        raise ValueError("Ollama returned an empty embedding")
    return [value / norm for value in vector]


def build_embedder(settings: Settings) -> Embedder | None:
    """Return the configured dense embedder, or None to stay on offline TF-IDF."""
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(settings.ollama_base_url, settings.ollama_embedding_model)
    return None
