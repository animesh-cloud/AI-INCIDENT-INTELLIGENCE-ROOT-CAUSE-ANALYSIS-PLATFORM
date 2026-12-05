"""Integration tests: real embeddings + live Qdrant (docker compose up -d)."""

import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from app.core.config import settings
from app.rag.chunking import chunk_pages
from app.rag.embeddings import get_embedder
from app.rag.models import Chunk, Page
from app.vectorstore.knowledge_store import KnowledgeStore, VectorStoreError
from app.vectorstore.qdrant_client import get_qdrant_client, qdrant_is_available

pytestmark = pytest.mark.skipif(not qdrant_is_available(), reason="Qdrant not running")

DB_DOC = (
    "# Connection Pooling\n"
    "When the database connection pool is exhausted, new requests wait and then fail "
    "with connection timeout errors. Increase max_connections or fix connection leaks."
)
HR_DOC = "# Holidays\nEmployees receive twenty-five days of paid vacation each year."


@pytest.fixture()
def store():
    name = f"test_{uuid.uuid4().hex[:8]}"
    s = KnowledgeStore(collection=name, embedder=get_embedder())
    yield s
    get_qdrant_client().delete_collection(name)


def test_collection_created_with_384_cosine(store):
    store.ensure_collection()
    params = store.client.get_collection(store.collection).config.params.vectors
    assert params.size == 384 == settings.embedding_dimension
    assert params.distance.name == "COSINE"


def test_dimension_mismatch_on_existing_collection(store):
    store.client.create_collection(
        store.collection,
        vectors_config=qm.VectorParams(size=768, distance=qm.Distance.COSINE),
    )
    with pytest.raises(VectorStoreError, match="vector size 768"):
        store.ensure_collection()


def test_store_and_semantic_search_with_citation_metadata(store):
    store.add_chunks("db", chunk_pages([Page(4, DB_DOC)], "db_guide.md"))
    store.add_chunks("hr", chunk_pages([Page(1, HR_DOC)], "hr.md"))
    hits = store.search("why do requests time out when the db pool is full?", limit=2)
    assert hits[0].document_name == "db_guide.md"
    assert hits[0].page_number == 4
    assert hits[0].section == "Connection Pooling"
    assert hits[0].score > hits[1].score


def test_metadata_filter(store):
    store.add_chunks("db", chunk_pages([Page(1, DB_DOC)], "db_guide.md"))
    store.add_chunks("hr", chunk_pages([Page(1, HR_DOC)], "hr.md"))
    hits = store.search("connection timeout", limit=5, document_name="hr.md")
    assert {h.document_name for h in hits} == {"hr.md"}


def test_reingest_replaces_not_duplicates(store):
    chunks = chunk_pages([Page(1, DB_DOC)], "db_guide.md")
    store.add_chunks("db", chunks)
    store.add_chunks("db", chunks)
    assert len(store.all_chunks()) == len(chunks)


def test_delete_document(store):
    store.add_chunks("hr", chunk_pages([Page(1, HR_DOC)], "hr.md"))
    store.delete_document("hr")
    assert store.all_chunks() == []


def test_search_missing_collection_returns_empty(store):
    assert store.search("anything") == []


def test_empty_chunks_noop(store):
    assert store.add_chunks("x", []) == 0


def test_unreachable_qdrant_raises_clear_error():
    bad = KnowledgeStore(
        collection="x", embedder=get_embedder(),
        client=QdrantClient(host="localhost", port=1, timeout=1, check_compatibility=False),
    )
    with pytest.raises(VectorStoreError):
        bad.add_chunks("d", [Chunk("some text", "d.txt", 1, 0)])
