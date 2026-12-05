"""Uses the real embedding model (downloaded on first run, ~130 MB)."""

import math

import pytest

from app.core.config import settings
from app.rag.embeddings import Embedder, EmbeddingError, get_embedder


@pytest.fixture(scope="module")
def embedder():
    return get_embedder()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_dimension_is_384_and_configured(embedder):
    assert settings.embedding_dimension == 384
    vec = embedder.embed_query("database connection timeout")
    assert len(vec) == 384


def test_vectors_are_normalised(embedder):
    (vec,) = embedder.embed_passages(["Connection pool exhausted"])
    assert math.isclose(math.sqrt(dot(vec, vec)), 1.0, rel_tol=1e-3)


def test_batch_matches_input_count(embedder):
    texts = [f"error number {i}" for i in range(70)]  # > batch size
    assert len(embedder.embed_passages(texts)) == 70


def test_semantic_similarity_ranks_relevant_passage_first(embedder):
    q = embedder.embed_query("why are database connections timing out?")
    relevant, unrelated = embedder.embed_passages(
        [
            "The connection pool is exhausted, so new requests wait and time out.",
            "The cafeteria menu changes every Tuesday.",
        ]
    )
    assert dot(q, relevant) > dot(q, unrelated)


def test_empty_input():
    assert Embedder().embed_passages([]) == []


@pytest.mark.parametrize("bad", [[""], ["   "]])
def test_blank_text_rejected(bad):
    with pytest.raises(EmbeddingError):
        Embedder().embed_passages(bad)


def test_dimension_mismatch_detected():
    with pytest.raises(EmbeddingError, match="384-dim"):
        Embedder(dimension=768).embed_query("x")


def test_unknown_model_gives_clear_error():
    with pytest.raises(EmbeddingError, match="Could not load"):
        Embedder(model_name="no-such-org/no-such-model-xyz").embed_query("x")
