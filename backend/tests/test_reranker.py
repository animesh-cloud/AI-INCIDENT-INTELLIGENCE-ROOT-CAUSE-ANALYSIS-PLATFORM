"""Uses the real cross-encoder (downloaded on first run, ~90 MB)."""

import pytest

from app.rag.reranker import Reranker, RerankerError, get_reranker
from app.vectorstore.knowledge_store import SearchHit


def make(id_, text, doc="d.md", page=1, section=None):
    return SearchHit(id_, 0.0, text, "doc-" + id_, doc, page, 0, section, {"k": id_})


@pytest.fixture(scope="module")
def reranker():
    return get_reranker()


CANDIDATES = [
    make("hr", "Employees receive twenty-five days of paid vacation each year.", "hr.md", 2, "Holidays"),
    make("pool", "When the connection pool is exhausted, requests time out. Increase max_connections.", "db.md", 7, "Pooling"),
    make("css", "Use flexbox to center a div horizontally and vertically.", "css.md", 1, "Layout"),
]


def test_relevant_chunk_ranked_first_and_descending(reranker):
    out = reranker.rerank("why do database requests time out?", CANDIDATES, top_k=3)
    assert out[0].id == "pool"
    assert [h.score for h in out] == sorted((h.score for h in out), reverse=True)


def test_metadata_preserved(reranker):
    top = reranker.rerank("database connection pool timeout", CANDIDATES, top_k=1)[0]
    assert (top.document_name, top.page_number, top.section) == ("db.md", 7, "Pooling")
    assert top.document_id == "doc-pool" and top.metadata == {"k": "pool"}


def test_top_k_truncates(reranker):
    assert len(reranker.rerank("vacation days", CANDIDATES, top_k=2)) == 2
    assert len(reranker.rerank("vacation days", CANDIDATES, top_k=10)) == 3


def test_does_not_mutate_input(reranker):
    reranker.rerank("vacation", CANDIDATES)
    assert all(c.score == 0.0 for c in CANDIDATES)


def test_empty_candidates_returns_empty():
    assert Reranker().rerank("anything", []) == []  # no model load needed


@pytest.mark.parametrize("q", ["", "   "])
def test_empty_query_rejected(q):
    with pytest.raises(RerankerError, match="empty query"):
        Reranker().rerank(q, CANDIDATES)


def test_invalid_top_k():
    with pytest.raises(ValueError):
        Reranker().rerank("q", CANDIDATES, top_k=0)


def test_unknown_model_gives_clear_error():
    with pytest.raises(RerankerError, match="Could not load"):
        Reranker(model_name="no-such-org/no-such-model-xyz").rerank("q", CANDIDATES)
