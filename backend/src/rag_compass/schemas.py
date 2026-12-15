"""Typed API request and response models."""
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    document_ids: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class EvidenceItem(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str
    score: float
    lexical_rank: int | None = None
    dense_rank: int | None = None
    modality: str = "text"
    metadata: dict = Field(default_factory=dict)
    asset_url: str | None = None


class QueryResponse(BaseModel):
    answer: str
    generation_mode: str
    evidence: list[EvidenceItem]
    retrieval_trace: dict[str, int | str | float | bool]


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    status: str
    modality_counts: dict[str, int] = Field(default_factory=dict)
