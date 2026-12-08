"""API integration tests: real models, live Qdrant, temp PostgreSQL database, temp upload dir."""

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.rag import get_pipeline
from app.main import app
from app.rag.embeddings import get_embedder
from app.rag.pipeline import RagPipeline
from app.rag.reranker import get_reranker
from app.vectorstore.knowledge_store import KnowledgeStore, VectorStoreError
from tests.conftest import uploaded_files

POOL = b"# Connection Pooling\nWhen the connection pool is exhausted, requests wait and time out. Raise max_connections."
POOL_V2 = b"# Retry Policy\nThe gateway retries failed calls three times with exponential backoff."
HR = b"# Holidays\nEmployees receive twenty-five days of paid vacation each year."


@pytest.fixture()
def client(pipeline):
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


def upload(client, name, content):
    return client.post("/documents", files={"file": (name, content, "text/plain")})


def test_upload_list_search_delete_flow(client, pipeline):
    r = upload(client, "pool.md", POOL)
    assert r.status_code == 201
    pool = r.json()
    assert pool["document_name"] == "pool.md" and pool["outcome"] == "created"
    assert pool["status"] == "ready" and pool["version"] == 1 and pool["chunks"] >= 1
    assert pool["mime_type"] == "text/markdown" and pool["file_size"] == len(POOL) and len(pool["content_hash"]) == 64
    upload(client, "hr.md", HR)

    docs = client.get("/documents").json()
    assert [d["document_name"] for d in docs] == ["hr.md", "pool.md"]
    assert all(d["outcome"] is None for d in docs)

    res = client.post("/search", json={"query": "why do requests time out under load?"}).json()
    cite = res["results"][0]["citation"]
    assert (cite["document_name"], cite["number"], cite["section"], cite["page_number"]) == (
        "pool.md", 1, "Connection Pooling", 1)
    assert cite["document_id"] == pool["document_id"]  # links to the PostgreSQL record
    assert res["reranked"] is True

    assert client.delete(f"/documents/{pool['document_id']}").status_code == 204
    assert [d["document_name"] for d in client.get("/documents").json()] == ["hr.md"]
    assert len(uploaded_files(pipeline)) == 1


def test_status_codes_by_outcome(client):
    assert upload(client, "pool.md", POOL).status_code == 201
    same = upload(client, "pool.md", POOL)
    assert same.status_code == 200 and same.json()["outcome"] == "unchanged"
    copy = upload(client, "copy.md", POOL)
    assert copy.status_code == 200 and copy.json()["outcome"] == "duplicate_content"
    changed = upload(client, "pool.md", POOL_V2)
    assert changed.status_code == 200 and changed.json()["outcome"] == "replaced" and changed.json()["version"] == 2
    assert len(client.get("/documents").json()) == 1


def test_replacement_is_searchable_and_old_content_is_gone(client):
    first = upload(client, "guide.md", POOL).json()
    second = upload(client, "guide.md", POOL_V2).json()
    assert second["document_id"] == first["document_id"]
    res = client.post("/search", json={"query": "retry backoff", "mode": "bm25", "rerank": False}).json()
    assert res["results"][0]["citation"]["section"] == "Retry Policy"
    gone = client.post("/search", json={"query": "max_connections", "mode": "bm25", "rerank": False}).json()
    assert gone["results"] == []


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_search_modes(client, mode):
    upload(client, "pool.md", POOL)
    upload(client, "hr.md", HR)
    r = client.post("/search", json={"query": "max_connections", "mode": mode, "rerank": False})
    assert r.status_code == 200
    assert r.json()["results"][0]["citation"]["document_name"] == "pool.md"


def test_search_document_filter_and_limit(client):
    upload(client, "pool.md", POOL)
    upload(client, "hr.md", HR)
    r = client.post("/search", json={"query": "days", "document_name": "hr.md", "limit": 1}).json()
    assert len(r["results"]) == 1 and r["results"][0]["citation"]["document_name"] == "hr.md"


def test_search_empty_knowledge_base(client):
    assert client.post("/search", json={"query": "anything"}).json()["results"] == []


@pytest.mark.parametrize("body", [{"query": ""}, {"query": "   "}, {"query": "x", "limit": 0}, {"query": "x", "mode": "magic"}])
def test_search_validation(client, body):
    assert client.post("/search", json=body).status_code == 422


def test_upload_rejections(client, pipeline):
    assert upload(client, "evil.exe", b"x").status_code == 415
    assert upload(client, "empty.txt", b"").status_code == 400
    assert upload(client, "blank.txt", b"   \n  ").status_code == 422
    assert client.get("/documents").json() == [] and uploaded_files(pipeline) == set()


def test_path_traversal_filename_is_neutralised(client, pipeline):
    r = upload(client, "../../evil.txt", b"harmless text about databases")
    assert r.status_code == 201 and r.json()["document_name"] == "evil.txt"
    root = pipeline.upload_root.resolve()
    assert all(root in p.resolve().parents for p in root.rglob("*") if p.is_file())


def test_delete_unknown_document_is_404(client):
    assert client.delete("/documents/does-not-exist").status_code == 404


def test_delete_with_qdrant_failure_is_503_then_retry_succeeds(client, pipeline, patch):
    doc = upload(client, "pool.md", POOL).json()
    patch.setattr(pipeline.store, "delete_document", lambda *a: (_ for _ in ()).throw(VectorStoreError("qdrant down")))
    r = client.delete(f"/documents/{doc['document_id']}")
    assert r.status_code == 503 and "Repeat the request" in r.json()["detail"]
    assert client.get("/documents").json()[0]["status"] == "deleting"  # not silently reported as deleted
    patch.undo()
    assert client.delete(f"/documents/{doc['document_id']}").status_code == 204
    assert client.get("/documents").json() == []


def test_database_failure_maps_to_503(client, pipeline, patch):
    from sqlalchemy.exc import OperationalError

    def broken():
        raise OperationalError("SELECT", {}, Exception("db down"))

    patch.setattr(pipeline, "session_factory", broken)
    for call in (lambda: client.get("/documents"), lambda: upload(client, "x.md", POOL)):
        r = call()
        assert r.status_code == 503 and "alembic upgrade head" in r.json()["detail"]


@pytest.fixture()
def dead_qdrant_client(pipeline):
    # Register a document first: with none, search short-circuits to "no results" and never calls Qdrant.
    pipeline.ingest_bytes("pool.md", POOL)
    dead = KnowledgeStore(
        collection="x", embedder=get_embedder(),
        client=QdrantClient(host="localhost", port=1, timeout=1, check_compatibility=False),
    )
    broken = RagPipeline(dead, get_reranker(), pipeline.session_factory)
    app.dependency_overrides[get_pipeline] = lambda: broken
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


@pytest.mark.parametrize("mode", ["bm25", "hybrid", "dense"])
def test_search_returns_503_when_qdrant_is_down(dead_qdrant_client, mode):
    """Regression: bm25 used to leak a raw connection error as HTTP 500."""
    r = dead_qdrant_client.post("/search", json={"query": "pool", "mode": mode, "rerank": False})
    assert r.status_code == 503, r.text


def test_upload_returns_503_when_qdrant_is_down(dead_qdrant_client, pipeline):
    r = upload(dead_qdrant_client, "x.md", HR)
    assert r.status_code == 503
    assert [d.filename for d in pipeline.list_documents()] == ["pool.md"]  # only the pre-registered document
    assert len(uploaded_files(pipeline)) == 1  # the failed upload left nothing behind
