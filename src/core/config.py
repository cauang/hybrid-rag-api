from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Hybrid RAG API"
    app_version: str = "1.0.0"
    app_env: str = "development"
    log_level: str = "INFO"
    cors_allowed_origins: str = "http://localhost:4200,http://localhost:3000"

    docs_dir: str = "sample_docs"
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4
    min_relevance_score: float = 0.12

    memory_max_turns: int = 6
    cache_ttl_seconds: int = 300
    cache_max_items: int = 256

    llm_provider: str = "extractive"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
