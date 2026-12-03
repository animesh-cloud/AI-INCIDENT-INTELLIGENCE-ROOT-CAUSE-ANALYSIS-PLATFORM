"""PostgreSQL connection: engine, session factory, declarative Base, FastAPI dependency.

The engine connects lazily, so importing this module does not require a running
database.
"""

import logging
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

logger = logging.getLogger(__name__)

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,  # test a pooled connection before using it (survives DB restarts)
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """All ORM table models inherit from this."""


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a session and always closes it.

    Usage:  def endpoint(db: Session = Depends(get_db)): ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
