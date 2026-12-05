"""Qdrant-backed store for document chunks (dense vectors + citation payload).

Point ids are deterministic (uuid5 of document_id + chunk_index) so re-ingesting
a document overwrites its old chunks instead of duplicating them.
"""

import logging
import uuid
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


def _point_id(document_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, f"{document_id}:{chunk_index}"))


class KnowledgeStore:
    def __init__(self, collection: str | None = None, embedder: Embedder | None = None, client=None):
        self.collection = collection or settings.qdrant_collection
        self.embedder = embedder or get_embedder()
        self.client = client or get_qdrant_client()

    def ensure_collection(self) -> None:
        """Create the collection (cosine, configured dimension) or verify an existing one."""
        dim = self.embedder.dimension
        try:
            if self.client.collection_exists(self.collection):
                params = self.client.get_collection(self.collection).config.params.vectors
                if params.size != dim:
                    raise VectorStoreError(
                        f"Collection '{self.collection}' has vector size {params.size}, "
                        f"but the embedding model produces {dim}. Re-create the collection "
                        f"and re-ingest documents after changing the embedding model."
                    )
                return
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )
            for field in ("document_id", "document_name"):
                self.client.create_payload_index(
                    self.collection, field, qm.PayloadSchemaType.KEYWORD
                )
            logger.info("Created Qdrant collection '%s' (dim=%d, cosine)", self.collection, dim)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Could not prepare collection '{self.collection}': {exc}") from exc

    def add_chunks(self, document_id: str, chunks: list[Chunk]) -> int:
        """Embed and store chunks. Replaces any previous chunks of the same document."""
        if not chunks:
            return 0
        self.ensure_collection()
        vectors = self.embedder.embed_passages([c.text for c in chunks])
        points = [
            qm.PointStruct(
                id=_point_id(document_id, c.chunk_index),
                vector=vec,
                payload={
                    "text": c.text,
                    "document_id": document_id,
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
            self.delete_document(document_id)  # drop stale chunks if the doc shrank
            self.client.upsert(self.collection, points=points, wait=True)
        except Exception as exc:
            raise VectorStoreError(f"Failed to store chunks: {exc}") from exc
        logger.info("Stored %d chunks for document %s", len(points), document_id)
        return len(points)

    def delete_document(self, document_id: str) -> None:
        try:
            if not self.client.collection_exists(self.collection):
                return
            self.client.delete(
                self.collection,
                points_selector=qm.FilterSelector(filter=_filter(document_id=document_id)),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete document {document_id}: {exc}") from exc

    def search(
        self,
        query: str,
        limit: int = 5,
        document_name: str | None = None,
        document_id: str | None = None,
    ) -> list[SearchHit]:
        """Dense semantic search, optionally filtered by document."""
        vector = self.embedder.embed_query(query)
        try:
            if not self.client.collection_exists(self.collection):
                return []
            result = self.client.query_points(
                self.collection,
                query=vector,
                limit=limit,
                query_filter=_filter(document_id=document_id, document_name=document_name),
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
    )
