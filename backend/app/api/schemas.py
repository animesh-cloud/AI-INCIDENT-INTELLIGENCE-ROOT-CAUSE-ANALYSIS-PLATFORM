"""Pydantic request/response models for the RAG API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.rag.answering import AnswerReport


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    rerank: bool = True
    document_name: str | None = None

    @field_validator("query")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v.strip()


class CitationOut(BaseModel):
    number: int
    label: str
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    section: str | None
    snippet: str


class SearchResultOut(BaseModel):
    text: str
    score: float
    citation: CitationOut


class SearchResponse(BaseModel):
    query: str
    mode: str
    reranked: bool
    results: list[SearchResultOut]


class DocumentOut(BaseModel):
    """A stored document. `document_id`, `document_name`, `pages`, `chunks` are the original
    fields; the rest were added when PostgreSQL became the document registry."""

    document_id: str
    document_name: str
    pages: int
    chunks: int
    status: str
    version: int
    content_hash: str
    file_size: int
    mime_type: str
    created_at: datetime
    updated_at: datetime
    # Only set by POST /documents: created | replaced | unchanged | duplicate_content
    outcome: str | None = None


# ------------------------------------------------------------------ /ask
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=6, ge=1, le=10, description="How many retrieved chunks to give the LLM.")
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    rerank: bool = True
    document_name: str | None = None

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


class CitationCheckOut(BaseModel):
    invalid_citations_removed: list[int] = Field(description="[n] markers the model used that matched no retrieved source; removed from the answer.")
    uncited_sources: list[int] = Field(description="Retrieved sources the answer never cited.")


class RetrievalOut(BaseModel):
    mode: str
    reranked: bool
    chunks_retrieved: int


class AskResponse(BaseModel):
    question: str
    status: Literal["answered", "insufficient_evidence"]
    model: str | None = Field(description="LLM used; null when no evidence was retrieved and the LLM was not called.")
    answer: AnswerReport
    citations: list[CitationOut]
    citation_check: CitationCheckOut
    warnings: list[str]
    retrieval: RetrievalOut
