from typing import Any
from pydantic import BaseModel, Field

class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    document_id: str | None = None
    verify_citations: bool = True

class CitationDetail(BaseModel):
    source_id: int
    document_id: str
    document_name: str
    page: int | None = None
    chunk_id: str | None = None
    quote: str = ""

class ClaimDetail(BaseModel):
    text: str
    citations: list[int]
    supported: bool
    confidence: float

class RetrievalMetadata(BaseModel):
    dense_candidates: int
    hybrid_candidates: int
    reranked_candidates: int
    final_contexts: int

class GroundingMetadata(BaseModel):
    claim_count: int
    supported_claims: int
    claim_grounding_rate: float
    evidence_gate: str

class LatencyMetadata(BaseModel):
    retrieval_ms: float
    reranking_ms: float
    generation_ms: float
    verification_ms: float = 0.0
    total_ms: float

class QueryResponse(BaseModel):
    request_id: str
    answer: str
    grounded: bool
    confidence: float
    citations: list[CitationDetail]
    claims: list[ClaimDetail] | None = None
    retrieval: RetrievalMetadata
    grounding: GroundingMetadata | None = None
    latency: LatencyMetadata | None = None

class QueryDebugResponse(QueryResponse):
    contexts: list[dict[str, Any]]
