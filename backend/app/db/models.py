"""ORM models. PostgreSQL is the source of truth for relational records.

Vectors and chunk text live in Qdrant; original files live on disk. A document
row only *references* them (`revision_id` -> Qdrant chunks, `storage_path` -> file).
"""

from datetime import datetime

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base

DOC_READY = "ready"
DOC_DELETING = "deleting"


class Document(Base):
    """One knowledge-base document (the *current* version only).

    - `id` is the permanent identity and the `document_id` stored on Qdrant chunks.
    - `filename` (sanitised) is unique: re-uploading the same name replaces the
      document. When users exist, make it unique per owner instead.
    - `revision_id` identifies the current ingestion. Qdrant chunks and the file
      path both carry it, so a new version never overwrites the old one's
      resources before the switch-over commits.
    - `status`: 'ready', or 'deleting' while a deletion is incomplete (retryable).
    """

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("status IN ('ready', 'deleting')", name="ck_documents_status"),
        CheckConstraint("version >= 1", name="ck_documents_version_positive"),
        Index("ix_documents_content_hash", "content_hash"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), unique=True)
    original_filename: Mapped[str] = mapped_column(String(512))
    content_hash: Mapped[str] = mapped_column(String(64))  # sha256 hex
    storage_path: Mapped[str] = mapped_column(String(1024))  # relative to the upload dir, '/' separated
    file_size: Mapped[int] = mapped_column(BigInteger)
    mime_type: Mapped[str] = mapped_column(String(127))
    status: Mapped[str] = mapped_column(String(16), default=DOC_READY, server_default=DOC_READY)
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    revision_id: Mapped[str] = mapped_column(String(36))
    page_count: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
