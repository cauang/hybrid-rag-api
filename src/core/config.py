from functools import lru_cache
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import BeforeValidator, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_choice(value: object) -> object:
    return value.strip().lower() if isinstance(value, str) else value


LLMProvider = Annotated[
    Literal["extractive", "ollama", "openai"], BeforeValidator(_normalize_choice)
]
EmbeddingProvider = Annotated[Literal["tfidf", "ollama"], BeforeValidator(_normalize_choice)]
LogLevel = Annotated[
    Literal["debug", "info", "warning", "error", "critical"], BeforeValidator(_normalize_choice)
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,  # startup errors go to the logs and the input has the API keys
    )

    app_name: str = "Hybrid RAG API"
    app_version: str = "1.1.0"
    log_level: LogLevel = "info"
    cors_allowed_origins: str = "http://localhost:4200,http://localhost:3000"

    docs_dir: str = "sample_docs"
    ingest_api_key: str = ""
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=80, ge=0)
    top_k: int = Field(default=4, ge=1)

    embedding_provider: EmbeddingProvider = "tfidf"
    ollama_embedding_model: str = "bge-m3"
    min_term_coverage: float = 0.45
    min_dense_relevance_score: float = 0.5

    memory_max_turns: int = Field(default=6, ge=0)
    memory_max_sessions: int = Field(default=1000, ge=1)
    cache_ttl_seconds: int = 300
    cache_max_items: int = 256

    llm_provider: LLMProvider = "extractive"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @model_validator(mode="after")
    def _check_openai_key(self) -> Self:
        """Compatible servers may run without a key, OpenAI's own API never does."""
        host = urlsplit(self.openai_base_url).hostname or ""
        is_openai = host == "openai.com" or host.endswith(".openai.com")
        if self.llm_provider == "openai" and is_openai and not self.openai_api_key.strip():
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
