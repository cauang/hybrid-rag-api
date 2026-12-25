from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    chunk_id: str
    source: str
    section: str
    excerpt: str
    bm25_score: float = Field(description="Raw BM25 score, unbounded")
    vector_score: float = Field(description="Cosine similarity computed by `vector_backend`")
    hybrid_score: float = Field(
        description="Reciprocal Rank Fusion score. Only orders results, not a relevance measure"
    )
    vector_backend: str = Field(description="`tfidf` (sparse) or `ollama:<model>` (dense)")
    term_coverage: float = Field(
        description="Share of the question's terms found in the chunk, from 0 to 1, weighted by IDF"
    )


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
        description=(
            "Directory to index instead of DOCS_DIR. Must be DOCS_DIR itself or a directory "
            "inside it; relative paths are resolved like DOCS_DIR, from the working directory"
        ),
    )


class IngestResponse(BaseModel):
    indexed_chunks: int
    docs_dir: str


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    llm_provider: str
    vector_backend: str
