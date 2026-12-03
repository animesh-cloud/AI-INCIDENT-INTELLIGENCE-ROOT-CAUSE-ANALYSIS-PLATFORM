"""Integration checks against the real Postgres and Qdrant containers.

Skipped automatically when the containers aren't running.
Start them with:  docker compose --env-file backend/.env up -d
"""

import pytest

from app.db.session import postgres_is_available
from app.vectorstore.qdrant_client import get_qdrant_client, qdrant_is_available

postgres_up = pytest.mark.skipif(
    not postgres_is_available(), reason="PostgreSQL is not reachable"
)
qdrant_up = pytest.mark.skipif(
    not qdrant_is_available(), reason="Qdrant is not reachable"
)


@postgres_up
def test_postgres_select_one():
    from sqlalchemy import text

    from app.db.session import SessionLocal

    with SessionLocal() as db:
        assert db.execute(text("SELECT 1")).scalar() == 1


@qdrant_up
def test_qdrant_lists_collections():
    result = get_qdrant_client().get_collections()
    assert result.collections is not None
