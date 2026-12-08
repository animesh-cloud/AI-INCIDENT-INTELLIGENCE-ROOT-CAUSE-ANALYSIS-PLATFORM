"""Hybrid retrieval: dense (Qdrant) + BM25, merged with Reciprocal Rank Fusion.

RRF uses only ranks, so the incomparable cosine and BM25 score scales don't
need normalising: score(d) = sum over lists of 1 / (k + rank(d)).
"""

from collections.abc import Collection

from app.rag.bm25 import BM25Index
from app.vectorstore.knowledge_store import KnowledgeStore, SearchHit

RRF_K = 60  # standard constant from the original RRF paper


def reciprocal_rank_fusion(rankings: list[list[SearchHit]], k: int = RRF_K) -> list[SearchHit]:
    """Merge ranked lists; the fused score replaces each hit's original score."""
    fused: dict[str, float] = {}
    first_seen: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.id] = fused.get(hit.id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(hit.id, hit)
    order = sorted(fused, key=fused.get, reverse=True)
    return [SearchHit(**{**first_seen[i].__dict__, "score": fused[i]}) for i in order]


class HybridRetriever:
    def __init__(self, store: KnowledgeStore, bm25: BM25Index | None = None):
        self.store = store
        self.bm25 = bm25 or BM25Index(store)

    def search(
        self,
        query: str,
        limit: int = 5,
        candidates: int = 20,
        document_name: str | None = None,
        document_id: str | None = None,
        revision_ids: Collection[str] | None = None,
    ) -> list[SearchHit]:
        filters = {"document_name": document_name, "document_id": document_id, "revision_ids": revision_ids}
        dense = self.store.search(query, limit=candidates, **filters)
        keyword = self.bm25.search(query, limit=candidates, **filters)
        return reciprocal_rank_fusion([dense, keyword])[:limit]
