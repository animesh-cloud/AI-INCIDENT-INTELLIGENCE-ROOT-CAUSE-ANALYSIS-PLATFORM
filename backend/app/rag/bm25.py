"""BM25 keyword retrieval over the chunks stored in Qdrant.

Keyword search matters for logs and troubleshooting docs: exact error codes,
class names and config keys (e.g. `max_connections`, `ECONNREFUSED`) are often
poorly captured by dense embeddings.
"""

import logging
import re
from collections.abc import Collection

from rank_bm25 import BM25Okapi

from app.vectorstore.knowledge_store import KnowledgeStore, SearchHit

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; identifiers like `max_connections` also yield their parts."""
    tokens: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        tokens.append(tok)
        if "_" in tok:
            tokens.extend(part for part in tok.split("_") if part)
    return tokens


class BM25Index:
    """In-memory BM25 index, rebuilt automatically when the store changes."""

    def __init__(self, store: KnowledgeStore):
        self.store = store
        self._revision: int | None = None
        self._count: int | None = None
        self._hits: list[SearchHit] = []
        self._bm25: BM25Okapi | None = None
        self._token_sets: list[set[str]] = []

    def _ensure_fresh(self) -> None:
        count = self.store.count()  # raises VectorStoreError if Qdrant is unreachable
        if self._bm25 is not None and self._revision == self.store.revision and self._count == count:
            return
        self._hits = self.store.all_chunks()
        corpus = [tokenize(h.text) for h in self._hits]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._token_sets = [set(c) for c in corpus]
        self._revision, self._count = self.store.revision, len(self._hits)
        logger.info("Built BM25 index over %d chunks", len(self._hits))

    def search(
        self,
        query: str,
        limit: int = 5,
        document_name: str | None = None,
        document_id: str | None = None,
        revision_ids: Collection[str] | None = None,
    ) -> list[SearchHit]:
        """Keyword search. `revision_ids` restricts results to those revisions (empty = nothing)."""
        if revision_ids is not None and not revision_ids:
            return []
        self._ensure_fresh()
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        query_terms = set(tokens)
        # A chunk matches if it shares a term with the query. We can't use
        # `score > 0`: BM25 IDF is 0 for a term present in exactly half the
        # chunks (and negative above that), which wrongly hides real matches
        # in small corpora. BM25 is used for ordering only.
        ranked = sorted(
            (
                (score, hit)
                for score, hit, toks in zip(scores, self._hits, self._token_sets)
                if query_terms & toks
            ),
            key=lambda x: x[0],
            reverse=True,
        )
        out = []
        for score, hit in ranked:
            if document_name and hit.document_name != document_name:
                continue
            if document_id and hit.document_id != document_id:
                continue
            if revision_ids is not None and hit.revision_id not in revision_ids:
                continue
            out.append(SearchHit(**{**hit.__dict__, "score": float(score)}))
            if len(out) == limit:
                break
        return out
