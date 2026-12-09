from fastapi import APIRouter, Query, Request

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchResponse,
    SourceItem,
)
from src.services.rag_pipeline import RAGPipeline
from src.services.retrieval.hybrid_index import RetrievalHit

router = APIRouter()


def _get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


def _serialize_hit(hit: RetrievalHit) -> SourceItem:
    excerpt = hit.chunk.content
    if len(excerpt) > 220:
        excerpt = excerpt[:217].rstrip() + "..."
    return SourceItem(
        chunk_id=hit.chunk.chunk_id,
        source=hit.chunk.source,
        section=hit.chunk.section,
        excerpt=excerpt,
        bm25_score=hit.bm25_score,
        vector_score=hit.vector_score,
        hybrid_score=hit.hybrid_score,
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request) -> HealthResponse:
    pipeline = _get_pipeline(request)
    return HealthResponse(
        status="ok",
        indexed_chunks=pipeline.index.size,
        llm_provider=pipeline.llm_client.provider_name,
    )


@router.get("/api/v1/search", response_model=SearchResponse, tags=["Retrieval"])
def search_documents(
    request: Request,
    q: str = Query(..., min_length=1, max_length=500, description="Search query"),
    top_k: int = Query(default=4, ge=1, le=10),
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


@router.post("/api/v1/ingest", response_model=IngestResponse, tags=["Ingestion"])
def reindex(request: Request, payload: IngestRequest | None = None) -> IngestResponse:
    pipeline = _get_pipeline(request)
    target = payload.docs_dir if payload and payload.docs_dir else pipeline.settings.docs_dir
    count = pipeline.ingest_directory(docs_dir=target)
    return IngestResponse(indexed_chunks=count, docs_dir=target)
