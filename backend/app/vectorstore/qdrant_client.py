"""Qdrant connection. The client is created lazily and shared.

Collections (with the right vector size for the embedding model) are created in
Phase 2, once the embedding model is chosen and loaded.
"""

import logging
from functools import lru_cache

from qdrant_client import QdrantClient

from app.core.config import settings

logger = logging.getLogger(__name__)


@lru_cache
def get_qdrant_client() -> QdrantClient:
    """Return the shared Qdrant client (no network call until first use)."""
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        timeout=5,
        check_compatibility=False,  # don't warn/fail on client/server version drift
    )


def qdrant_is_available() -> bool:
    """True if Qdrant answers a simple request. Never raises."""
    try:
        get_qdrant_client().get_collections()
        return True
    except Exception as exc:
        logger.warning("Qdrant check failed: %s", exc)
        return False
