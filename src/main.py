from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.core.config import Settings, get_settings
from src.services.rag_pipeline import RAGPipeline


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    pipeline = RAGPipeline(settings=cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline
        pipeline.ingest_directory()
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "REST API de RAG hibrido (BM25 + busca vetorial TF-IDF com RRF), "
            "protecao contra prompt injection, memoria de sessao, cache TTL e LLM plugavel."
        ),
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
