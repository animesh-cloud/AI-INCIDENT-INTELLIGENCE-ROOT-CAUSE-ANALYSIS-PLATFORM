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
    store.add_chunks("db", chunk_pages([Page(4, DB_DOC)], "db_guide.md"), "r1")
    store.add_chunks("hr", chunk_pages([Page(1, HR_DOC)], "hr.md"), "r1")
    hits = store.search("why do requests time out when the db pool is full?", limit=2)
    assert hits[0].document_name == "db_guide.md"
    assert hits[0].page_number == 4
    assert hits[0].section == "Connection Pooling"
    assert hits[0].score > hits[1].score


def test_metadata_filter(store):
    store.add_chunks("db", chunk_pages([Page(1, DB_DOC)], "db_guide.md"), "r1")
    store.add_chunks("hr", chunk_pages([Page(1, HR_DOC)], "hr.md"), "r1")
    hits = store.search("connection timeout", limit=5, document_name="hr.md")
    assert {h.document_name for h in hits} == {"hr.md"}


def test_same_revision_is_idempotent(store):
    chunks = chunk_pages([Page(1, DB_DOC)], "db_guide.md")
    store.add_chunks("db", chunks, "r1")
    store.add_chunks("db", chunks, "r1")
    assert len(store.all_chunks()) == len(chunks)


def test_new_revision_does_not_overwrite_old_until_deleted(store):
    chunks = chunk_pages([Page(1, DB_DOC)], "db_guide.md")
    store.add_chunks("db", chunks, "r1")
    store.add_chunks("db", chunks, "r2")
    assert store.count() == 2 * len(chunks)
    assert set(store.chunk_revisions()) == {("db", "r1"), ("db", "r2")}
    store.delete_other_revisions("db", "r2")
    assert set(store.chunk_revisions()) == {("db", "r2")}


def test_delete_single_revision_only(store):
    chunks = chunk_pages([Page(1, DB_DOC)], "db_guide.md")
    store.add_chunks("db", chunks, "r1")
    store.add_chunks("db", chunks, "r2")
    store.delete_document("db", "r1")
    assert set(store.chunk_revisions()) == {("db", "r2")}


def test_count_and_revisions_on_missing_collection(store):
    assert store.count() == 0 and store.chunk_revisions() == {}


def test_delete_document(store):
    store.add_chunks("hr", chunk_pages([Page(1, HR_DOC)], "hr.md"), "r1")
    store.delete_document("hr")
    assert store.all_chunks() == []


def test_search_missing_collection_returns_empty(store):
    assert store.search("anything") == []


def test_empty_chunks_noop(store):
    assert store.add_chunks("x", [], "r1") == 0


def test_unreachable_qdrant_raises_clear_error():
    bad = KnowledgeStore(
        collection="x", embedder=get_embedder(),
        client=QdrantClient(host="localhost", port=1, timeout=1, check_compatibility=False),
    )
    with pytest.raises(VectorStoreError):
        bad.add_chunks("d", [Chunk("some text", "d.txt", 1, 0)], "r1")


def test_dense_search_revision_filter(store):
    from app.rag.models import Chunk

    store.add_chunks("d", [Chunk("alpha pool timeout", "d.md", 1, 0)], "old")
    store.add_chunks("d", [Chunk("beta pool timeout", "d.md", 1, 0)], "new")
    both = {h.revision_id for h in store.search("pool timeout", limit=5)}
    assert both == {"old", "new"}  # no restriction -> both visible
    assert {h.revision_id for h in store.search("pool timeout", revision_ids={"new"})} == {"new"}
    assert {h.revision_id for h in store.search("pool timeout", revision_ids=["old", "x"], document_id="d")} == {"old"}
    assert store.search("pool timeout", revision_ids=set()) == []  # empty allow-list matches nothing
    assert store.search("pool timeout", revision_ids={"new"}, document_name="other.md") == []  # filters combine (AND)
