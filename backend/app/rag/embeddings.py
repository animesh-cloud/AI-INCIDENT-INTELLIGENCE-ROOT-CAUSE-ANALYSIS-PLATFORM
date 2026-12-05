"""Local embedding generation with Sentence Transformers.

The model is loaded lazily on first use (loading takes seconds and downloads the
weights the first time). Vectors are L2-normalised so cosine similarity in
Qdrant equals the dot product.
"""

import logging
import threading

from app.core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Embedding model could not be loaded or produced invalid output."""


class Embedder:
    def __init__(
        self,
        model_name: str | None = None,
        dimension: int | None = None,
        query_prefix: str | None = None,
        batch_size: int | None = None,
    ):
        self.model_name = model_name or settings.embedding_model
        self.dimension = dimension or settings.embedding_dimension
        self.query_prefix = settings.embedding_query_prefix if query_prefix is None else query_prefix
        self.batch_size = batch_size or settings.embedding_batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        logger.info("Loading embedding model %s", self.model_name)
                        model = SentenceTransformer(self.model_name)
                    except Exception as exc:
                        raise EmbeddingError(
                            f"Could not load embedding model '{self.model_name}': {exc}"
                        ) from exc
                    getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
                    actual = getter()
                    if actual != self.dimension:
                        raise EmbeddingError(
                            f"Model '{self.model_name}' outputs {actual}-dim vectors but "
                            f"EMBEDDING_DIMENSION is {self.dimension}."
                        )
                    self._model = model
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise EmbeddingError("Cannot embed empty or non-string text.")
        model = self._load()
        try:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
        return [v.tolist() for v in vectors]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks (no query prefix)."""
        return self._encode(texts)

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query (with the model's query prefix)."""
        return self._encode([self.query_prefix + query])[0]


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """Shared embedder configured from settings."""
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
