"""Answer-generation endpoint: retrieval (existing pipeline) + Gemini."""

import logging
import math
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.api.rag import get_pipeline
from app.api.schemas import AskRequest, AskResponse, CitationCheckOut, CitationOut, RetrievalOut
from app.llm.client import (
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    get_llm_client,
)
from app.rag.answering import AnswerGenerator
from app.rag.embeddings import EmbeddingError
from app.rag.pipeline import RagPipeline
from app.rag.reranker import RerankerError
from app.vectorstore.knowledge_store import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["answers"])


@lru_cache
def _cached_llm() -> LLMClient:
    return get_llm_client()  # raises (and is therefore not cached) while unconfigured


def get_llm() -> LLMClient:
    try:
        return _cached_llm()
    except LLMError as exc:
        raise _llm_http_error(exc)


def _llm_http_error(exc: LLMError) -> HTTPException:
    if isinstance(exc, LLMConfigurationError):
        status = 503
    elif isinstance(exc, LLMRateLimitError):
        status = 429
    elif isinstance(exc, LLMTimeoutError):
        status = 504
    elif isinstance(exc, LLMProviderError):
        status = 502
    else:
        status = 502
    logger.error("LLM error (%s): %s", type(exc).__name__, exc)
    headers = None
    if exc.retry_after_seconds is not None and status in (429, 502, 504):
        headers = {"Retry-After": str(max(1, math.ceil(exc.retry_after_seconds)))}  # only when the provider said so
    return HTTPException(status_code=status, detail=str(exc), headers=headers)


@router.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest,
    pipeline: RagPipeline = Depends(get_pipeline),
    llm: LLMClient = Depends(get_llm),
):
    """Answer a question from the knowledge base, with numbered citations.

    Retrieval is the same hybrid + rerank search as `/search`. The LLM sees only
    the retrieved sources. If nothing relevant is retrieved the LLM is not called
    and the response says the evidence is insufficient.
    """
    try:
        result = AnswerGenerator(pipeline, llm).answer(
            req.question, limit=req.limit, mode=req.mode, rerank=req.rerank, document_name=req.document_name
        )
    except LLMError as exc:
        raise _llm_http_error(exc)
    except (EmbeddingError, RerankerError, VectorStoreError) as exc:
        logger.error("Retrieval error during /ask: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    except SQLAlchemyError as exc:
        logger.error("Database error during /ask: %s", exc)
        raise HTTPException(status_code=503, detail="Document database unavailable or not migrated (run `alembic upgrade head`).")

    return AskResponse(
        question=req.question,
        status=result.status,
        model=result.model,
        answer=result.report,
        citations=[
            CitationOut(
                number=c.number, label=c.label, chunk_id=c.chunk_id, document_id=c.document_id,
                document_name=c.document_name, page_number=c.page_number, section=c.section, snippet=c.snippet,
            )
            for c in result.citations
        ],
        citation_check=CitationCheckOut(
            invalid_citations_removed=result.invalid_citations_removed, uncited_sources=result.uncited_sources
        ),
        warnings=result.warnings,
        retrieval=RetrievalOut(mode=req.mode, reranked=req.rerank, chunks_retrieved=len(result.citations)),
    )
