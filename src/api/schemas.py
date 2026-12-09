from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    chunk_id: str
    source: str
    section: str
    excerpt: str
    bm25_score: float
    vector_score: float
    hybrid_score: float


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1200, description="User question")
    session_id: str | None = Field(
        default=None,
        max_length=100,
        description="Optional session ID to maintain short-term conversation memory",
    )


class ChatResponse(BaseModel):
    answer: str
    intent: str
    provider: str
    cached: bool
    blocked: bool
    sources: list[SourceItem]


class SearchResponse(BaseModel):
    query: str
    total_hits: int
    results: list[SourceItem]


class IngestRequest(BaseModel):
    docs_dir: str | None = Field(
        default=None,
        description="Optional path to re-index (defaults to DOCS_DIR)",
    )


class IngestResponse(BaseModel):
    indexed_chunks: int
    docs_dir: str


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    llm_provider: str
