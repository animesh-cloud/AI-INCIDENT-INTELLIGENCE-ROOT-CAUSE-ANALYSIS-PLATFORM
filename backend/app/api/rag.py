"""Document upload and search endpoints."""

import logging
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile
from sqlalchemy.exc import SQLAlchemyError

from app.api.schemas import CitationOut, DocumentOut, SearchRequest, SearchResponse, SearchResultOut
from app.rag.embeddings import EmbeddingError
from app.rag.extraction import SUPPORTED_EXTENSIONS, ExtractionError
from app.db.models import Document
from app.rag.pipeline import (
    DocumentCleanupError,
    DocumentConflictError,
    DocumentNotFoundError,
    RagPipeline,
)
from app.rag.reranker import RerankerError
from app.vectorstore.knowledge_store import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["knowledge base"])

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@lru_cache
def get_pipeline() -> RagPipeline:
    return RagPipeline()


def _service_error(exc: Exception) -> HTTPException:
    logger.error("RAG service error: %s", exc)
    return HTTPException(status_code=503, detail=str(exc))


def _db_error(exc: SQLAlchemyError) -> HTTPException:
    logger.error("Database error: %s", exc)
    return HTTPException(
        status_code=503,
        detail="Document database unavailable or not migrated (run `alembic upgrade head`).",
    )


def _doc_out(doc: Document, outcome: str | None = None) -> DocumentOut:
    return DocumentOut(
        document_id=doc.id,
        document_name=doc.filename,
        pages=doc.page_count,
        chunks=doc.chunk_count,
        status=doc.status,
        version=doc.version,
        content_hash=doc.content_hash,
        file_size=doc.file_size,
        mime_type=doc.mime_type,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        outcome=outcome,
    )


@router.post("/documents", response_model=DocumentOut, status_code=201)
def upload_document(file: UploadFile, response: Response, pipeline: RagPipeline = Depends(get_pipeline)):
    """Upload a PDF, TXT or MD document.

    - new filename: ingested (201, outcome `created`)
    - same filename, changed content: replaced by a new version (200, `replaced`);
      the old version stays searchable until the new one is fully stored
    - same filename, identical content: nothing changes (200, `unchanged`)
    - new filename, content already stored under another name: nothing changes (200, `duplicate_content`)
    """
    filename = file.filename or ""
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
    if not content:
        raise HTTPException(400, "File is empty.")
    try:
        result = pipeline.ingest_bytes(filename, content)
    except ExtractionError as exc:
        raise HTTPException(422, str(exc))
    except DocumentConflictError as exc:
        raise HTTPException(409, str(exc))
    except (EmbeddingError, VectorStoreError) as exc:
        raise _service_error(exc)
    except SQLAlchemyError as exc:
        raise _db_error(exc)
    if result.outcome != "created":
        response.status_code = 200
    return _doc_out(result.document, result.outcome)


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(pipeline: RagPipeline = Depends(get_pipeline)):
    """Documents registered in PostgreSQL."""
    try:
        return [_doc_out(d) for d in pipeline.list_documents()]
    except SQLAlchemyError as exc:
        raise _db_error(exc)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, pipeline: RagPipeline = Depends(get_pipeline)):
    """Delete the document's chunks, files and record. If a step fails the document stays
    marked `deleting` and the request can simply be repeated."""
    try:
        pipeline.delete_document(document_id)
    except DocumentNotFoundError:
        raise HTTPException(404, "Document not found.")
    except VectorStoreError as exc:
        raise HTTPException(503, f"Deletion incomplete (vector store): {exc}. Repeat the request to retry.")
    except DocumentCleanupError as exc:
        raise HTTPException(500, str(exc))
    except SQLAlchemyError as exc:
        raise _db_error(exc)


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, pipeline: RagPipeline = Depends(get_pipeline)):
    """Search the knowledge base. Every result carries a numbered citation."""
    try:
        result = pipeline.search(
            req.query, limit=req.limit, mode=req.mode, rerank=req.rerank, document_name=req.document_name
        )
    except (EmbeddingError, RerankerError, VectorStoreError) as exc:
        raise _service_error(exc)
    return SearchResponse(
        query=req.query,
        mode=req.mode,
        reranked=req.rerank,
        results=[
            SearchResultOut(
                text=h.text,
                score=h.score,
                citation=CitationOut(
                    number=c.number,
                    label=c.label,
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_name=c.document_name,
                    page_number=c.page_number,
                    section=c.section,
                    snippet=c.snippet,
                ),
            )
            for h, c in zip(result.hits, result.citations)
        ],
    )
