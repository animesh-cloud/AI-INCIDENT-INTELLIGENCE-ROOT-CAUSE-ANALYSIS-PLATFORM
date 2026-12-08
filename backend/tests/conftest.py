"""Shared fixtures: a throwaway PostgreSQL database built by the real Alembic
migrations, plus a per-test Qdrant collection and upload directory.

The developer database (POSTGRES_DB) is never touched: tests create
`<POSTGRES_DB>_test_<random>` on the same server and drop it afterwards.
"""

import contextlib
import uuid

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.core.config import BACKEND_DIR, settings
from app.db.session import postgres_is_available
from app.rag.embeddings import get_embedder
from app.rag.pipeline import RagPipeline
from app.rag.reranker import get_reranker
from app.vectorstore.knowledge_store import KnowledgeStore
from app.vectorstore.qdrant_client import get_qdrant_client, qdrant_is_available


def alembic_config(url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    cfg.attributes["url"] = url
    return cfg


@contextlib.contextmanager
def temporary_database():
    """Create an empty database on the dev server; yield its SQLAlchemy URL; drop it."""
    name = f"{settings.postgres_db}_test_{uuid.uuid4().hex[:8]}"
    admin = dict(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
        dbname="postgres",
        autocommit=True,
        connect_timeout=5,
    )
    with psycopg.connect(**admin) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    try:
        yield make_url(settings.database_url).set(database=name).render_as_string(hide_password=False)
    finally:
        with psycopg.connect(**admin) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture(scope="session")
def pg_url():
    if not postgres_is_available():
        pytest.skip("PostgreSQL not running")
    with temporary_database() as url:
        command.upgrade(alembic_config(url), "head")  # also exercises the migration
        yield url


@pytest.fixture()
def session_factory(pg_url):
    engine = create_engine(pg_url, pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE documents"))
    yield sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    engine.dispose()


@pytest.fixture()
def pipeline(session_factory, tmp_path, monkeypatch):
    """Real models, real PostgreSQL (temp DB), real Qdrant (temp collection), temp upload dir."""
    if not qdrant_is_available():
        pytest.skip("Qdrant not running")
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    name = f"test_{uuid.uuid4().hex[:8]}"
    store = KnowledgeStore(collection=name, embedder=get_embedder())
    yield RagPipeline(store, get_reranker(), session_factory)
    get_qdrant_client().delete_collection(name)


def uploaded_files(pipeline: RagPipeline) -> set[str]:
    """Relative paths of every file in the upload dir."""
    root = pipeline.upload_root
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} if root.exists() else set()


@pytest.fixture()
def patch():
    """A private MonkeyPatch, so `patch.undo()` reverts only the test's own patches
    (the built-in `monkeypatch` fixture is shared with the `pipeline` fixture)."""
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()
