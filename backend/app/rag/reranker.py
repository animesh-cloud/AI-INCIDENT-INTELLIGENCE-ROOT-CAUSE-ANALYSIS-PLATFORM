"""Cross-encoder reranking of retrieval candidates.

A cross-encoder reads the query and a chunk together, so it judges relevance
more accurately than the embedding comparison used for first-stage retrieval,
but it is too slow to run over the whole corpus. It is therefore applied only to
the ~20 candidates returned by hybrid search.
"""

import logging
import threading

from app.core.config import settings
from app.vectorstore.knowledge_store import SearchHit

logger = logging.getLogger(__name__)


class RerankerError(Exception):
    """Reranker model could not be loaded or scoring failed."""


class Reranker:
    def __init__(self, model_name: str | None = None, batch_size: int = 16):
        self.model_name = model_name or settings.reranker_model
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import CrossEncoder

                        logger.info("Loading reranker model %s", self.model_name)
                        self._model = CrossEncoder(self.model_name)
                    except Exception as exc:
                        raise RerankerError(
                            f"Could not load reranker model '{self.model_name}': {exc}"
                        ) from exc
        return self._model

    def rerank(self, query: str, candidates: list[SearchHit], top_k: int = 5) -> list[SearchHit]:
        """Return the `top_k` most relevant candidates, best first.

        Each returned hit keeps all its metadata; `score` becomes the
        cross-encoder relevance score (higher is better; unbounded logits).
        """
        if not query or not query.strip():
            raise RerankerError("Cannot rerank with an empty query.")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []
        model = self._load()
        try:
            scores = model.predict(
                [(query, c.text) for c in candidates],
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RerankerError(f"Reranking failed: {exc}") from exc
        ranked = sorted(zip(scores, candidates), key=lambda x: float(x[0]), reverse=True)
        return [SearchHit(**{**hit.__dict__, "score": float(s)}) for s, hit in ranked[:top_k]]


_reranker: Reranker | None = None


def get_reranker() -> Reranker:
    """Shared reranker configured from settings."""
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker
