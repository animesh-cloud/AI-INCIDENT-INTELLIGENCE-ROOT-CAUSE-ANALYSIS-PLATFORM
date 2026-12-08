import uuid

import pytest

from app.rag.bm25 import BM25Index, tokenize
from app.rag.chunking import chunk_pages
from app.rag.embeddings import get_embedder
from app.rag.hybrid import HybridRetriever, reciprocal_rank_fusion
from app.rag.models import Page
from app.vectorstore.knowledge_store import KnowledgeStore, SearchHit
from app.vectorstore.qdrant_client import get_qdrant_client, qdrant_is_available


def hit(id_, text="t"):
    return SearchHit(id_, 0.0, text, "d", "d.txt", 1, 0, None, {})


def test_tokenize_splits_identifiers_and_keeps_whole():
    assert tokenize("Set max_connections=100") == ["set", "max_connections", "max", "connections", "100"]


def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion([[hit("a"), hit("b"), hit("c")], [hit("c"), hit("b"), hit("d")]])
    ids = [h.id for h in fused]
    assert set(ids[:2]) == {"b", "c"}  # in both lists beats single-list winners
    assert set(ids) == {"a", "b", "c", "d"}
    assert all(h.score > 0 for h in fused)


def test_rrf_empty():
    assert reciprocal_rank_fusion([[], []]) == []


DOCS = {
    "pool": ("pool.md", "# Pooling\nWhen the pool is exhausted requests wait and fail. Raise max_connections."),
    "net": ("net.md", "# Errors\nError code ECONNREFUSED means the target port is closed or the service is down."),
    "hr": ("hr.md", "# Holidays\nEmployees receive twenty-five days of paid vacation."),
}


@pytest.fixture()
def retriever():
    if not qdrant_is_available():
        pytest.skip("Qdrant not running")
    name = f"test_{uuid.uuid4().hex[:8]}"
    store = KnowledgeStore(collection=name, embedder=get_embedder())
    for doc_id, (fname, text) in DOCS.items():
        store.add_chunks(doc_id, chunk_pages([Page(1, text)], fname), "r1")
    yield HybridRetriever(store)
    get_qdrant_client().delete_collection(name)


def test_bm25_finds_exact_error_code(retriever):
    hits = retriever.bm25.search("ECONNREFUSED", limit=3)
    assert [h.document_name for h in hits] == ["net.md"]


def test_bm25_no_match_returns_empty(retriever):
    assert retriever.bm25.search("zzzunknownterm") == []


def test_bm25_respects_filter(retriever):
    assert retriever.bm25.search("pool exhausted", document_name="hr.md") == []


def test_bm25_index_rebuilds_after_new_document(retriever):
    assert retriever.bm25.search("kubernetes") == []
    retriever.store.add_chunks("k8s", chunk_pages([Page(1, "Kubernetes pods restart on OOMKilled.")], "k8s.md"), "r1")
    assert retriever.bm25.search("kubernetes")[0].document_name == "k8s.md"


def test_hybrid_combines_both_signals(retriever):
    # Semantic paraphrase (no shared keywords) and exact keyword query both work.
    assert retriever.search("database pool full, requests hang", limit=1)[0].document_name == "pool.md"
    assert retriever.search("ECONNREFUSED", limit=1)[0].document_name == "net.md"


def test_hybrid_filter_and_limit(retriever):
    hits = retriever.search("requests", limit=2, document_name="pool.md")
    assert {h.document_name for h in hits} == {"pool.md"}
    assert len(retriever.search("requests", limit=1)) == 1


def test_bm25_matches_term_present_in_half_the_chunks():
    """Regression: BM25 IDF is 0 for a term in exactly half the corpus."""
    if not qdrant_is_available():
        pytest.skip("Qdrant not running")
    name = f"test_{uuid.uuid4().hex[:8]}"
    store = KnowledgeStore(collection=name, embedder=get_embedder())
    try:
        store.add_chunks("a", chunk_pages([Page(1, "Raise max_connections to fix it.")], "a.md"), "r1")
        store.add_chunks("b", chunk_pages([Page(1, "Vacation policy for employees.")], "b.md"), "r1")
        assert [h.document_name for h in BM25Index(store).search("max_connections")] == ["a.md"]
    finally:
        get_qdrant_client().delete_collection(name)
