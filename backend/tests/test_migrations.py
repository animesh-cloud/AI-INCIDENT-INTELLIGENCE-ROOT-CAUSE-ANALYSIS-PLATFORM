"""The Alembic migration, run against throwaway PostgreSQL databases."""

import pytest
from alembic import command
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from app.db.session import postgres_is_available
from tests.conftest import alembic_config, temporary_database

pytestmark = pytest.mark.skipif(not postgres_is_available(), reason="PostgreSQL not running")

ROW = dict(
    id="d1", filename="a.md", original_filename="a.md", content_hash="h", storage_path="d1/r1/a.md",
    file_size=1, mime_type="text/markdown", revision_id="r1", page_count=1, chunk_count=1,
)
INSERT = text(
    "INSERT INTO documents (id, filename, original_filename, content_hash, storage_path, file_size, "
    "mime_type, revision_id, page_count, chunk_count) VALUES (:id, :filename, :original_filename, "
    ":content_hash, :storage_path, :file_size, :mime_type, :revision_id, :page_count, :chunk_count)"
)


def test_upgrade_creates_schema_with_constraints_and_downgrade_removes_it():
    with temporary_database() as url:
        cfg = alembic_config(url)
        command.upgrade(cfg, "head")
        engine = create_engine(url)
        insp = inspect(engine)
        cols = {c["name"] for c in insp.get_columns("documents")}
        assert {"id", "filename", "content_hash", "storage_path", "file_size", "mime_type", "status",
                "version", "revision_id", "created_at", "updated_at"} <= cols
        assert any(ix["name"] == "ix_documents_content_hash" for ix in insp.get_indexes("documents"))

        with engine.begin() as conn:
            conn.execute(INSERT, ROW)
            row = conn.execute(text("SELECT status, version, created_at FROM documents")).one()
            assert row.status == "ready" and row.version == 1 and row.created_at is not None
        with pytest.raises(IntegrityError):  # filename is unique
            with engine.begin() as conn:
                conn.execute(INSERT, {**ROW, "id": "d2"})
        with pytest.raises(IntegrityError):  # status is constrained
            with engine.begin() as conn:
                conn.execute(text("UPDATE documents SET status = 'bogus'"))
        with pytest.raises(IntegrityError):  # version must be positive
            with engine.begin() as conn:
                conn.execute(text("UPDATE documents SET version = 0"))

        command.downgrade(cfg, "base")
        assert "documents" not in inspect(engine).get_table_names()
        command.upgrade(cfg, "head")  # repeatable
        assert "documents" in inspect(engine).get_table_names()
        engine.dispose()


def test_models_match_migration():
    """ORM metadata and the migration must not drift apart."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from app.db.session import Base

    with temporary_database() as url:
        command.upgrade(alembic_config(url), "head")
        engine = create_engine(url)
        with engine.connect() as conn:
            diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
        engine.dispose()
    assert diff == []
