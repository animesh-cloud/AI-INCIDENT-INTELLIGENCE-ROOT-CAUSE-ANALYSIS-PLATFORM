"""RAG pipeline facade: document lifecycle (ingest / replace / delete / reconcile) and search.

Responsibilities are split across three stores that cannot share a transaction:

    PostgreSQL  documents table: identity, filename, hash, version, status, paths
                (the source of truth for *which documents exist*)
    Qdrant      searchable chunks, tagged with document_id + revision_id
    Filesystem  original uploads at  <upload_dir>/<document_id>/<revision_id>/<filename>

Because there is no cross-store atomicity, the design is "write new things under
fresh unique names, flip ONE pointer in PostgreSQL (the commit point), then
delete the old things". Any failure before the flip deletes only what this
request created and leaves the previous version untouched. A failure after the
flip can only leave unreferenced leftovers, which `reconcile()` removes. Searches
running during a replacement may briefly see both versions' chunks.
"""

import hashlib
import logging
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import DOC_DELETING, DOC_READY, Document
from app.db.session import SessionLocal
from app.rag.chunking import chunk_pages
from app.rag.citations import Citation, build_citations
from app.rag.extraction import MIME_TYPES, extract_pages
from app.rag.hybrid import HybridRetriever
from app.rag.reranker import Reranker, get_reranker
from app.vectorstore.knowledge_store import KnowledgeStore, SearchHit

logger = logging.getLogger(__name__)

SearchMode = Literal["hybrid", "dense", "bm25"]
IngestOutcome = Literal["created", "replaced", "unchanged", "duplicate_content"]


class DocumentNotFoundError(Exception):
    """No document with that id."""


class DocumentConflictError(Exception):
    """A concurrent change to the same document won; this request was rolled back. Safe to retry."""


class DocumentCleanupError(Exception):
    """Deletion could not finish. The document is marked 'deleting'; repeat the request to retry."""


@dataclass(frozen=True)
class IngestResult:
    document: Document
    outcome: IngestOutcome


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    citations: list[Citation]


def safe_filename(name: str) -> str:
    """Basename only, restricted charset (prevents path traversal)."""
    base = re.split(r"[\\/]", name)[-1]
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    return base[:255] or "document"


class RagPipeline:
    def __init__(
        self,
        store: KnowledgeStore | None = None,
        reranker: Reranker | None = None,
        session_factory: Callable[[], Session] = SessionLocal,
    ):
        self.store = store or KnowledgeStore()
        self.hybrid = HybridRetriever(self.store)
        self.reranker = reranker or get_reranker()
        self.session_factory = session_factory

    # ------------------------------------------------------------------ paths
    @property
    def upload_root(self) -> Path:
        return settings.upload_path

    def _abs(self, rel: str) -> Path:
        return self.upload_root / rel

    # ----------------------------------------------------------------- ingest
    def ingest_bytes(self, filename: str, content: bytes) -> IngestResult:
        """Add a document, or replace the same-named one, without ever damaging the old version.

        - same name + same content      -> 'unchanged' (nothing is written)
        - same name + different content -> 'replaced' (new version; old removed after commit)
        - new name + content already stored under another name -> 'duplicate_content'
        - otherwise                     -> 'created'
        """
        name = safe_filename(filename)
        digest = hashlib.sha256(content).hexdigest()

        with self.session_factory() as db:
            existing = db.execute(select(Document).where(Document.filename == name)).scalar_one_or_none()
            if existing is not None:
                if existing.status != DOC_READY:
                    raise DocumentConflictError(f"'{name}' is being deleted; retry the delete, then upload again.")
                if existing.content_hash == digest:
                    return IngestResult(existing, "unchanged")
                base = (existing.id, existing.version)
            else:
                dup = db.execute(
                    select(Document).where(Document.content_hash == digest, Document.status == DOC_READY)
                ).scalars().first()
                if dup is not None:
                    return IngestResult(dup, "duplicate_content")
                base = None

        doc_id = base[0] if base else str(uuid.uuid4())
        revision_id = str(uuid.uuid4())
        rel_path = f"{doc_id}/{revision_id}/{name}"  # unique per attempt: cannot collide with any stored file
        path = self._abs(rel_path)

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            pages = extract_pages(path)
            chunks = chunk_pages(pages, name)
            self.store.add_chunks(doc_id, chunks, revision_id)
            old = self._commit_version(
                base, doc_id, name, filename, digest, rel_path, len(content), revision_id, len(pages), len(chunks)
            )
        except BaseException:
            self._discard_new(doc_id, revision_id, path)
            raise

        if old is not None:  # replaced: remove the previous version's resources (best effort)
            old_revision, old_rel = old
            self._cleanup_old_version(doc_id, revision_id, old_rel)
        with self.session_factory() as db:
            doc = db.get(Document, doc_id)
        logger.info("%s '%s' (doc=%s, %d pages, %d chunks)", "Replaced" if old else "Created", name, doc_id, len(pages), len(chunks))
        return IngestResult(doc, "replaced" if old else "created")

    def _commit_version(
        self, base, doc_id, name, original, digest, rel_path, size, revision_id, n_pages, n_chunks
    ) -> tuple[str, str] | None:
        """The commit point. Returns (old_revision_id, old_storage_path) when replacing, else None."""
        mime = MIME_TYPES.get(Path(name).suffix.lower(), "application/octet-stream")
        with self.session_factory() as db:
            if base is None:
                db.add(
                    Document(
                        id=doc_id, filename=name, original_filename=original[:512], content_hash=digest,
                        storage_path=rel_path, file_size=size, mime_type=mime, status=DOC_READY, version=1,
                        revision_id=revision_id, page_count=n_pages, chunk_count=n_chunks,
                    )
                )
                try:
                    db.commit()
                except IntegrityError as exc:  # another upload created this filename first
                    db.rollback()
                    raise DocumentConflictError(f"'{name}' was uploaded concurrently; retry.") from exc
                return None

            # Replacement: lock the row, verify nobody changed it since we looked.
            row = db.execute(select(Document).where(Document.id == doc_id).with_for_update()).scalar_one_or_none()
            if row is None or row.status != DOC_READY or row.version != base[1]:
                db.rollback()
                raise DocumentConflictError(f"'{name}' was changed or deleted concurrently; retry.")
            old = (row.revision_id, row.storage_path)
            row.content_hash, row.original_filename = digest, original[:512]
            row.storage_path, row.file_size, row.mime_type = rel_path, size, mime
            row.revision_id, row.version = revision_id, row.version + 1
            row.page_count, row.chunk_count = n_pages, n_chunks
            db.commit()
            return old

    def _discard_new(self, doc_id: str, revision_id: str, path: Path) -> None:
        """Roll back what THIS attempt created (never anything a stored document references)."""
        try:
            self.store.delete_document(doc_id, revision_id)
        except Exception as exc:  # Qdrant down: leftovers are removed later by reconcile()
            logger.warning("Could not remove new chunks for %s/%s: %s", doc_id, revision_id, exc)
        try:
            rel = path.relative_to(self.upload_root).as_posix()
            with self.session_factory() as db:
                referenced = db.execute(select(Document.id).where(Document.storage_path == rel)).first()
            if referenced is None:
                path.unlink(missing_ok=True)
                _prune_empty(path.parent, self.upload_root)
        except Exception as exc:
            logger.warning("Could not remove new file %s: %s", path, exc)

    def _cleanup_old_version(self, doc_id: str, new_revision: str, old_rel: str) -> None:
        try:
            self.store.delete_other_revisions(doc_id, new_revision)
        except Exception as exc:
            logger.warning("Old chunks of %s not removed (reconcile will): %s", doc_id, exc)
        try:
            old_path = self._abs(old_rel)
            old_path.unlink(missing_ok=True)
            _prune_empty(old_path.parent, self.upload_root)
        except Exception as exc:
            logger.warning("Old file %s not removed (reconcile will): %s", old_rel, exc)

    # ----------------------------------------------------------------- delete
    def delete_document(self, document_id: str) -> None:
        """Delete a document everywhere. Retryable: a failure leaves it marked 'deleting'.

        Order: mark 'deleting' (PostgreSQL) -> delete chunks (Qdrant) -> delete files -> delete row.
        The row is removed last, so any partial failure is still visible and repeating
        the call finishes the job.
        """
        with self.session_factory() as db:
            row = db.get(Document, document_id)
            if row is None:
                raise DocumentNotFoundError(document_id)
            if row.status != DOC_DELETING:
                row.status = DOC_DELETING
                db.commit()
        self._finish_delete(document_id)

    def _finish_delete(self, document_id: str) -> None:
        self.store.delete_document(document_id)  # VectorStoreError propagates; row stays 'deleting'
        doc_dir = self._abs(document_id)
        try:
            if doc_dir.exists():
                shutil.rmtree(doc_dir)
        except OSError as exc:
            raise DocumentCleanupError(
                f"Chunks were removed but files could not be deleted ({exc}). Repeat the delete request."
            ) from exc
        with self.session_factory() as db:
            row = db.get(Document, document_id)
            if row is not None:
                db.delete(row)
                db.commit()
        logger.info("Deleted document %s", document_id)

    # -------------------------------------------------------------- reconcile
    def reconcile(self, grace_seconds: float = 600) -> dict:
        """Repair leftovers from partial failures. Safe to run at any time.

        - finishes deletions stuck in 'deleting'
        - deletes Qdrant chunks that no PostgreSQL document references (stale revisions, orphans)
        - deletes files no PostgreSQL document references
        - reports documents whose chunks are missing from Qdrant (needs a re-upload)

        Anything younger than `grace_seconds` is left alone, because it may belong to an
        upload still in progress that has not reached its commit yet.
        """
        report = {"deletions_completed": 0, "orphan_chunk_revisions": 0, "orphan_files": 0, "documents_missing_chunks": []}
        with self.session_factory() as db:
            stuck = [d.id for d in db.execute(select(Document).where(Document.status == DOC_DELETING)).scalars()]
        for doc_id in stuck:
            self._finish_delete(doc_id)
            report["deletions_completed"] += 1

        with self.session_factory() as db:
            ready = {d.id: (d.revision_id, d.storage_path, d.filename) for d in db.execute(select(Document)).scalars()}
        keep = {(doc_id, rev) for doc_id, (rev, _, _) in ready.items()}
        now = time.time()

        stored = self.store.chunk_revisions()
        for (doc_id, rev), ingested_at in stored.items():
            if (doc_id, rev) not in keep and now - ingested_at >= grace_seconds:
                self.store.delete_document(doc_id, rev)
                report["orphan_chunk_revisions"] += 1
        report["documents_missing_chunks"] = sorted(
            ready[d][2] for d, r in keep if (d, r) not in stored
        )

        referenced = {rel for _, rel, _ in ready.values()}
        root = self.upload_root
        if root.exists():
            for f in [p for p in root.rglob("*") if p.is_file()]:
                rel = f.relative_to(root).as_posix()
                if rel not in referenced and now - f.stat().st_mtime >= grace_seconds:
                    f.unlink(missing_ok=True)
                    _prune_empty(f.parent, root)
                    report["orphan_files"] += 1
        logger.info("Reconcile finished: %s", report)
        return report

    # ----------------------------------------------------------------- queries
    def list_documents(self) -> list[Document]:
        with self.session_factory() as db:
            return list(db.execute(select(Document).order_by(Document.filename)).scalars())

    def active_revision_ids(self) -> set[str]:
        """Revision ids that are currently live: one per 'ready' document, from PostgreSQL."""
        with self.session_factory() as db:
            return set(db.execute(select(Document.revision_id).where(Document.status == DOC_READY)).scalars())

    def search(
        self,
        query: str,
        limit: int = 5,
        mode: SearchMode = "hybrid",
        rerank: bool = True,
        document_name: str | None = None,
    ) -> SearchResult:
        candidates = max(limit * 4, 20) if rerank else limit
        # PostgreSQL decides which revision of each document is live. Chunks of any other
        # revision (an old version awaiting cleanup, a new one not yet committed, orphans,
        # documents being deleted) are never returned.
        active = self.active_revision_ids()
        if mode == "dense":
            hits = self.store.search(query, limit=candidates, document_name=document_name, revision_ids=active)
        elif mode == "bm25":
            hits = self.hybrid.bm25.search(query, limit=candidates, document_name=document_name, revision_ids=active)
        else:
            hits = self.hybrid.search(
                query, limit=candidates, candidates=candidates, document_name=document_name, revision_ids=active
            )
        if rerank:
            hits = self.reranker.rerank(query, hits, top_k=limit)
        else:
            hits = hits[:limit]
        return SearchResult(hits, build_citations(hits))


def _prune_empty(directory: Path, root: Path) -> None:
    """Remove `directory` and empty parents, stopping at (and never removing) `root`."""
    root = root.resolve()
    d = directory.resolve()
    while d != root and root in d.parents:
        try:
            d.rmdir()  # fails if not empty
        except OSError:
            return
        d = d.parent
