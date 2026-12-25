import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.core.config import Settings, get_settings
from src.ingestion.loader import NoDocumentsError
from src.services.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    logging.basicConfig(level=cfg.log_level.upper())
    pipeline = RAGPipeline(settings=cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            pipeline.ingest_directory()
        except NoDocumentsError:
            logger.warning("Starting with an empty index: no documents in DOCS_DIR")
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "API de perguntas e respostas sobre documentação. Funde BM25 com similaridade de "
            "cosseno (TF-IDF por padrão, embeddings do Ollama opcionais) via Reciprocal Rank "
            "Fusion."
        ),
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
