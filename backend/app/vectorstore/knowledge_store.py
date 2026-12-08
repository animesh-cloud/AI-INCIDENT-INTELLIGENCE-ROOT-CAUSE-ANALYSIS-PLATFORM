"""Qdrant-backed store for document chunks (dense vectors + citation payload).

Qdrant holds only the searchable layer: vectors, chunk text and citation
metadata. Every chunk carries `document_id` (the PostgreSQL document id) and
`revision_id` (one ingestion of that document). Point ids derive from
(document_id, revision_id, chunk_index), so a new revision never overwrites an
older revision's chunks: replacing a document is "add new revision, switch the
PostgreSQL pointer, delete old revisions" (see app/rag/pipeline.py).
"""

import logging
import threading
import time
import uuid
from collections.abc import Collection
from dataclasses import dataclass

from qdrant_client import models as qm

from app.core.config import settings
from app.rag.embeddings import Embedder, get_embedder
from app.rag.models import Chunk
from app.vectorstore.qdrant_client import get_qdrant_client

logger = logging.getLogger(__name__)

_ID_NAMESPACE = uuid.UUID("6f1c1d0e-4d51-4c7e-9a52-2b8f3b6a1e11")


class VectorStoreError(Exception):
    """Qdrant operation failed or the collection is misconfigured."""


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    text: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    section: str | None
    metadata: dict
    revision_id: str = ""  # which ingestion of the document this chunk belongs to


def _point_id(document_id: str, revision_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, f"{document_id}:{revision_id}:{chunk_index}"))


class KnowledgeStore:
    def __init__(self, collection: str | None = None, embedder: Embedder | None = None, client=None):
        self.collection = collection or settings.qdrant_collection
        self.embedder = embedder or get_embedder()
        self.client = client or get_qdrant_client()
        # Bumped on every write so in-process caches (BM25) know to rebuild.
        self.revision = 0
        self._ensure_lock = threading.Lock()

    def ensure_collection(self) -> None:
        """Create the collection (cosine, configured dimension) or verify an existing one.

        Safe under concurrent first uploads: serialised within this process, and a
        "already exists" error from another process is treated as success after
        re-verifying the collection.
        """
        with self._ensure_lock:
            try:
                if not self.client.collection_exists(self.collection):
                    try:
                        self.client.create_collection(
                            self.collection,
                            vectors_config=qm.VectorParams(size=self.embedder.dimension, distance=qm.Distance.COSINE),
                        )
                        logger.info(
                            "Created Qdrant collection '%s' (dim=%d, cosine)", self.collection, self.embedder.dimension
                        )
                    except Exception:
                        if not self.client.collection_exists(self.collection):  # a real failure, not a lost race
                            raise
                    for field in ("document_id", "document_name", "revision_id"):
                        self.client.create_payload_index(self.collection, field, qm.PayloadSchemaType.KEYWORD)
                params = self.client.get_collection(self.collection).config.params.vectors
                if params.size != self.embedder.dimension:
                    raise VectorStoreError(
                        f"Collection '{self.collection}' has vector size {params.size}, "
                        f"but the embedding model produces {self.embedder.dimension}. Re-create the "
                        f"collection and re-ingest documents after changing the embedding model."
                    )
            except VectorStoreError:
                raise
            except Exception as exc:
                raise VectorStoreError(f"Could not prepare collection '{self.collection}': {exc}") from exc

    def add_chunks(self, document_id: str, chunks: list[Chunk], revision_id: str) -> int:
        """Embed and store chunks as one revision of a document.

        Never deletes anything: older revisions stay searchable until the caller
        removes them. On failure part of the revision may already be stored; the
        caller must clean up with `delete_document(document_id, revision_id)`.
        """
        if not chunks:
            return 0
        self.ensure_collection()
        vectors = self.embedder.embed_passages([c.text for c in chunks])
        now = time.time()
        points = [
            qm.PointStruct(
                id=_point_id(document_id, revision_id, c.chunk_index),
                vector=vec,
                payload={
                    "text": c.text,
                    "document_id": document_id,
                    "revision_id": revision_id,
                    "ingested_at": now,
                    "document_name": c.document_name,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "section": c.section,
                    "metadata": c.metadata,
                },
            )
            for c, vec in zip(chunks, vectors)
        ]
        try:
            self.client.upsert(self.collection, points=points, wait=True)
        except Exception as exc:
            raise VectorStoreError(f"Failed to store chunks: {exc}") from exc
        self.revision += 1
        logger.info("Stored %d chunks for document %s revision %s", len(points), document_id, revision_id)
        return len(points)

    def delete_document(self, document_id: str, revision_id: str | None = None) -> None:
        """Delete all chunks of a document, or only one revision of it."""
        self._delete(_filter(document_id=document_id, revision_id=revision_id))

    def delete_other_revisions(self, document_id: str, keep_revision_id: str) -> None:
        """Delete every chunk of a document except those of `keep_revision_id`."""
        flt = qm.Filter(
            must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))],
            must_not=[qm.FieldCondition(key="revision_id", match=qm.MatchValue(value=keep_revision_id))],
        )
        self._delete(flt)

    def _delete(self, flt: qm.Filter) -> None:
        try:
            if not self.client.collection_exists(self.collection):
                return
            self.client.delete(self.collection, points_selector=qm.FilterSelector(filter=flt), wait=True)
            self.revision += 1
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete chunks: {exc}") from exc

    def count(self) -> int:
        """Number of stored chunks (0 if the collection doesn't exist yet)."""
        try:
            if not self.client.collection_exists(self.collection):
                return 0
            return self.client.count(self.collection).count
        except Exception as exc:
            raise VectorStoreError(f"Could not count chunks: {exc}") from exc

    def chunk_revisions(self) -> dict[tuple[str, str], float]:
        """{(document_id, revision_id): newest ingested_at} for everything stored."""
        found: dict[tuple[str, str], float] = {}
        try:
            if not self.client.collection_exists(self.collection):
                return found
            offset = None
            while True:
                points, offset = self.client.scroll(
                    self.collection, limit=512, offset=offset,
                    with_payload=["document_id", "revision_id", "ingested_at"],
                )
                for p in points:
                    key = (p.payload["document_id"], p.payload.get("revision_id", ""))
                    found[key] = max(found.get(key, 0.0), p.payload.get("ingested_at", 0.0))
                if offset is None:
                    return found
        except Exception as exc:
            raise VectorStoreError(f"Could not list stored revisions: {exc}") from exc

    def search(
        self,
        query: str,
        limit: int = 5,
        document_name: str | None = None,
        document_id: str | None = None,
        revision_ids: Collection[str] | None = None,
    ) -> list[SearchHit]:
        """Dense semantic search, optionally filtered by document.

        `revision_ids`, when given, restricts results to chunks of those revisions
        (the callers' "active revisions"); an empty collection matches nothing.
        """
        if revision_ids is not None and not revision_ids:
            return []
        vector = self.embedder.embed_query(query)
        query_filter = _filter(document_id=document_id, document_name=document_name)
        if revision_ids is not None:
            revision_match = qm.FieldCondition(key="revision_id", match=qm.MatchAny(any=sorted(revision_ids)))
            query_filter = qm.Filter(must=[*(query_filter.must if query_filter else []), revision_match])
        try:
            if not self.client.collection_exists(self.collection):
                return []
            result = self.client.query_points(
                self.collection,
                query=vector,
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Search failed: {exc}") from exc
        return [_hit(p) for p in result.points]

    def all_chunks(self) -> list[SearchHit]:
        """Every stored chunk (score 0). Used to build the BM25 index."""
        try:
            if not self.client.collection_exists(self.collection):
                return []
            hits, offset = [], None
            while True:
                points, offset = self.client.scroll(
                    self.collection, limit=256, offset=offset, with_payload=True
                )
                hits.extend(_hit(p) for p in points)
                if offset is None:
                    return hits
        except Exception as exc:
            raise VectorStoreError(f"Could not read chunks: {exc}") from exc


def _filter(**fields) -> qm.Filter | None:
    must = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v)) for k, v in fields.items() if v]
    return qm.Filter(must=must) if must else None


def _hit(point) -> SearchHit:
    p = point.payload
    return SearchHit(
        id=str(point.id),
        score=getattr(point, "score", 0.0) or 0.0,
        text=p["text"],
        document_id=p["document_id"],
        document_name=p["document_name"],
        page_number=p["page_number"],
        chunk_index=p["chunk_index"],
        section=p.get("section"),
        metadata=p.get("metadata") or {},
        revision_id=p.get("revision_id", ""),
    )
