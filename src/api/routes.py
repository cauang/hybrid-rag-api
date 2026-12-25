import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import APIKeyHeader

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchResponse,
    SourceItem,
)
from src.ingestion.loader import DocsDirNotAllowedError, DocsDirNotFoundError, NoDocumentsError
from src.services.rag_pipeline import RAGPipeline
from src.services.retrieval.hybrid_index import RetrievalHit

router = APIRouter()

_api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="Only required when INGEST_API_KEY is set",
)


def _get_pipeline(request: Request) -> RAGPipeline:
    pipeline: RAGPipeline = request.app.state.pipeline
    return pipeline


def require_ingest_key(
    request: Request, provided: Annotated[str | None, Depends(_api_key_header)]
) -> None:
    expected = _get_pipeline(request).settings.ingest_api_key
    # Header values arrive decoded as latin-1, so this recovers the bytes the client sent.
    received = (provided or "").encode("latin-1")
    if expected and not secrets.compare_digest(received, expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key")


def _serialize_hit(hit: RetrievalHit) -> SourceItem:
    excerpt = hit.chunk.content
    if len(excerpt) > 220:
        excerpt = excerpt[:217].rstrip() + "..."
    return SourceItem(
        chunk_id=hit.chunk.chunk_id,
        source=hit.chunk.source,
        section=hit.chunk.section,
        excerpt=excerpt,
        bm25_score=round(hit.bm25_score, 4),
        vector_score=round(hit.vector_score, 4),
        hybrid_score=round(hit.hybrid_score, 6),
        vector_backend=hit.vector_backend,
        term_coverage=round(hit.term_coverage, 4),
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health(request: Request) -> HealthResponse:
    # `async` keeps it out of the thread pool, which slow LLM calls can fill. It only reads memory.
    pipeline = _get_pipeline(request)
    return HealthResponse(
        status="ok",
        indexed_chunks=pipeline.index.size,
        llm_provider=pipeline.llm_client.provider_name,
        vector_backend=pipeline.index.vector_backend,
    )


@router.get("/api/v1/search", response_model=SearchResponse, tags=["Retrieval"])
def search_documents(
    request: Request,
    q: str = Query(..., min_length=1, max_length=500, description="Search query"),
    top_k: int | None = Query(
        default=None, ge=1, le=10, description="Number of results (defaults to TOP_K)"
    ),
) -> SearchResponse:
    pipeline = _get_pipeline(request)
    hits = pipeline.search(query=q, top_k=top_k)
    return SearchResponse(
        query=q,
        total_hits=len(hits),
        results=[_serialize_hit(hit) for hit in hits],
    )


@router.post("/api/v1/chat", response_model=ChatResponse, tags=["Chat"])
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    pipeline = _get_pipeline(request)
    result = pipeline.answer(message=payload.message, session_id=payload.session_id)
    return ChatResponse(
        answer=result.answer,
        intent=result.intent,
        provider=result.provider,
        cached=result.cached,
        blocked=result.blocked,
        sources=[_serialize_hit(hit) for hit in result.sources],
    )


@router.post(
    "/api/v1/ingest",
    response_model=IngestResponse,
    tags=["Ingestion"],
    dependencies=[Depends(require_ingest_key)],
    responses={
        400: {"description": "docs_dir is outside DOCS_DIR or is not a valid path"},
        401: {"description": "Invalid or missing X-API-Key (only when INGEST_API_KEY is set)"},
        404: {"description": "docs_dir does not exist"},
        409: {"description": "Nothing to index in the directory. The current index is kept"},
    },
)
def reindex(request: Request, payload: IngestRequest | None = None) -> IngestResponse:
    pipeline = _get_pipeline(request)
    requested = payload.docs_dir if payload else None
    try:
        count = pipeline.ingest_directory(docs_dir=requested)
    except DocsDirNotAllowedError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DocsDirNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except NoDocumentsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return IngestResponse(indexed_chunks=count, docs_dir=requested or pipeline.settings.docs_dir)
