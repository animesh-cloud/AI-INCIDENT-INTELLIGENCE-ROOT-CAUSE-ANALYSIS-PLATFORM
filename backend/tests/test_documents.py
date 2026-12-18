"""Document lifecycle against live PostgreSQL + Qdrant + filesystem with real models.

Covers create / unchanged / duplicate / replace, failure injection at every stage,
deletion with partial failures, concurrency, and reconcile().
"""

import threading
import time

import pytest
from sqlalchemy import select

from app.db.models import DOC_DELETING, Document
from app.rag.embeddings import EmbeddingError
from app.rag.extraction import ExtractionError
from app.rag.pipeline import (
    DocumentCleanupError,
    DocumentConflictError,
    DocumentNotFoundError,
)
from app.vectorstore.knowledge_store import VectorStoreError
from tests.conftest import uploaded_files

V1 = b"# Connection Pooling\nWhen the pool is exhausted requests wait and time out. Raise max_connections."
V2 = b"# Retry Policy\nThe gateway retries failed calls three times with exponential backoff and jitter."
OTHER = b"# Holidays\nEmployees receive twenty-five days of paid vacation each year."


def rows(pipeline):
    with pipeline.session_factory() as db:
        return list(db.execute(select(Document)).scalars())


def revisions(pipeline):
    return set(pipeline.store.chunk_revisions())


def assert_consistent(pipeline):
    """PostgreSQL, Qdrant and the filesystem agree exactly."""
    docs = rows(pipeline)
    assert revisions(pipeline) == {(d.id, d.revision_id) for d in docs}
    assert uploaded_files(pipeline) == {d.storage_path for d in docs}


# 1 ------------------------------------------------------------------ create
def test_create_writes_postgres_row_qdrant_chunks_and_file(pipeline):
    res = pipeline.ingest_bytes("pool.md", V1)
    assert res.outcome == "created"
    d = rows(pipeline)[0]
    assert (d.filename, d.version, d.status, d.mime_type, d.file_size) == ("pool.md", 1, "ready", "text/markdown", len(V1))
    assert len(d.content_hash) == 64 and d.chunk_count >= 1 and d.page_count == 1
    assert d.storage_path == f"{d.id}/{d.revision_id}/pool.md"
    assert (pipeline.upload_root / d.storage_path).read_bytes() == V1
    assert pipeline.store.count() == d.chunk_count
    assert {h.document_id for h in pipeline.store.all_chunks()} == {d.id}  # chunks link to the PG id
    assert_consistent(pipeline)


# 2 ----------------------------------------------------------------- dedupe
def test_identical_reupload_is_a_noop(pipeline):
    first = pipeline.ingest_bytes("pool.md", V1).document
    files = uploaded_files(pipeline)
    again = pipeline.ingest_bytes("pool.md", V1)
    assert again.outcome == "unchanged" and again.document.id == first.id and again.document.version == 1
    assert uploaded_files(pipeline) == files and pipeline.store.count() == first.chunk_count
    assert_consistent(pipeline)


def test_same_content_under_another_name_reuses_existing_document(pipeline):
    first = pipeline.ingest_bytes("pool.md", V1).document
    dup = pipeline.ingest_bytes("copy-of-pool.md", V1)
    assert dup.outcome == "duplicate_content" and dup.document.id == first.id
    assert len(rows(pipeline)) == 1 and pipeline.store.count() == first.chunk_count
    assert_consistent(pipeline)


# 3 ------------------------------------------------------------------ replace
def test_same_name_changed_content_replaces_previous_version(pipeline):
    first = pipeline.ingest_bytes("guide.md", V1).document
    res = pipeline.ingest_bytes("guide.md", V2)
    assert res.outcome == "replaced"
    d = rows(pipeline)[0]
    assert len(rows(pipeline)) == 1 and d.id == first.id and d.version == 2 and d.revision_id != first.revision_id
    assert (pipeline.upload_root / d.storage_path).read_bytes() == V2
    assert_consistent(pipeline)  # old chunks and old file are gone
    texts = " ".join(h.text for h in pipeline.store.all_chunks())
    assert "exponential backoff" in texts and "max_connections" not in texts
    assert not (pipeline.upload_root / first.storage_path).exists()


# 4 ------------------------------------- failed replacement keeps the old version
def _old_version_intact(pipeline, first):
    d = rows(pipeline)[0]
    assert (d.id, d.version, d.revision_id, d.content_hash) == (first.id, 1, first.revision_id, first.content_hash)
    assert (pipeline.upload_root / first.storage_path).read_bytes() == V1
    assert "max_connections" in " ".join(h.text for h in pipeline.store.all_chunks())
    assert_consistent(pipeline)  # no stale chunks, no extra files


def test_embedding_failure_during_replacement_keeps_old_version(pipeline, patch):
    first = pipeline.ingest_bytes("guide.md", V1).document
    patch.setattr(pipeline.store.embedder, "embed_passages", lambda t: (_ for _ in ()).throw(EmbeddingError("boom")))
    with pytest.raises(EmbeddingError):
        pipeline.ingest_bytes("guide.md", V2)
    _old_version_intact(pipeline, first)


def test_partial_qdrant_write_is_rolled_back(pipeline, patch):
    first = pipeline.ingest_bytes("guide.md", V1).document
    real_upsert = pipeline.store.client.upsert

    def upsert_then_fail(*a, **k):
        real_upsert(*a, **k)  # the new chunks really are written...
        raise RuntimeError("connection lost")  # ...then the call "fails"

    patch.setattr(pipeline.store.client, "upsert", upsert_then_fail)
    with pytest.raises(VectorStoreError):
        pipeline.ingest_bytes("guide.md", V2)
    patch.undo()
    _old_version_intact(pipeline, first)


def test_postgres_failure_at_commit_keeps_old_version(pipeline, patch):
    first = pipeline.ingest_bytes("guide.md", V1).document

    def broken(*a, **k):
        raise RuntimeError("db went away")

    patch.setattr(pipeline, "_commit_version", broken)
    with pytest.raises(RuntimeError):
        pipeline.ingest_bytes("guide.md", V2)
    patch.undo()
    _old_version_intact(pipeline, first)


def test_unreadable_replacement_file_keeps_old_version(pipeline):
    first = pipeline.ingest_bytes("guide.md", V1).document
    with pytest.raises(ExtractionError):
        pipeline.ingest_bytes("guide.md", b"   \n \n")
    _old_version_intact(pipeline, first)


def test_failed_new_document_leaves_nothing_behind(pipeline):
    with pytest.raises(ExtractionError):
        pipeline.ingest_bytes("blank.md", b"   ")
    assert rows(pipeline) == [] and uploaded_files(pipeline) == set() and pipeline.store.count() == 0


def test_old_cleanup_failure_after_commit_is_repaired_by_reconcile(pipeline, patch):
    first = pipeline.ingest_bytes("guide.md", V1).document
    patch.setattr(pipeline.store, "delete_other_revisions", lambda *a: (_ for _ in ()).throw(VectorStoreError("down")))
    res = pipeline.ingest_bytes("guide.md", V2)  # commit succeeded, so this still succeeds
    patch.undo()
    assert res.outcome == "replaced" and rows(pipeline)[0].version == 2
    assert (first.id, first.revision_id) in revisions(pipeline)  # stale chunks linger
    report = pipeline.reconcile(grace_seconds=0)
    assert report["orphan_chunk_revisions"] == 1
    assert_consistent(pipeline)


# 5 -------------------------------------- failures never delete an existing file
def test_failed_identical_reupload_does_not_touch_existing_file(pipeline, patch):
    """The original bug: a failing re-upload of identical content deleted the stored file."""
    first = pipeline.ingest_bytes("guide.md", V1).document
    patch.setattr(pipeline.store, "add_chunks", lambda *a: (_ for _ in ()).throw(VectorStoreError("down")))
    assert pipeline.ingest_bytes("guide.md", V1).outcome == "unchanged"  # no ingestion even attempted
    with pytest.raises(VectorStoreError):
        pipeline.ingest_bytes("guide.md", V2)
    patch.undo()
    assert (pipeline.upload_root / first.storage_path).read_bytes() == V1
    assert_consistent(pipeline)


def test_discard_never_removes_a_file_a_document_references(pipeline):
    first = pipeline.ingest_bytes("guide.md", V1).document
    path = pipeline.upload_root / first.storage_path
    pipeline._discard_new("some-other-doc", "some-rev", path)  # misuse: points at a referenced file
    assert path.exists()


# 6 ------------------------------------------------------------------ delete
def test_delete_removes_row_chunks_and_files(pipeline):
    doc = pipeline.ingest_bytes("guide.md", V1).document
    pipeline.ingest_bytes("other.md", OTHER)
    pipeline.delete_document(doc.id)
    assert [d.filename for d in rows(pipeline)] == ["other.md"]
    assert not (pipeline.upload_root / doc.id).exists()  # whole document directory
    assert_consistent(pipeline)
    assert pipeline.store.search("max_connections pool", limit=5, document_id=doc.id) == []


def test_delete_unknown_document(pipeline):
    with pytest.raises(DocumentNotFoundError):
        pipeline.delete_document("nope")


# 7 -------------------------------------------------- delete with partial failure
def test_qdrant_failure_during_delete_is_reported_and_retryable(pipeline, patch):
    doc = pipeline.ingest_bytes("guide.md", V1).document
    patch.setattr(pipeline.store, "delete_document", lambda *a: (_ for _ in ()).throw(VectorStoreError("qdrant down")))
    with pytest.raises(VectorStoreError):
        pipeline.delete_document(doc.id)
    patch.undo()
    d = rows(pipeline)[0]
    assert d.status == DOC_DELETING  # visible, not silently "deleted"
    assert (pipeline.upload_root / doc.storage_path).exists() and pipeline.store.count() > 0
    pipeline.delete_document(doc.id)  # retry completes the job
    assert rows(pipeline) == [] and uploaded_files(pipeline) == set() and pipeline.store.count() == 0


def test_file_failure_during_delete_is_reported_and_retryable(pipeline, patch):
    doc = pipeline.ingest_bytes("guide.md", V1).document
    patch.setattr("app.rag.pipeline.shutil.rmtree", lambda *a, **k: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(DocumentCleanupError, match="Repeat"):
        pipeline.delete_document(doc.id)
    patch.undo()
    assert rows(pipeline)[0].status == DOC_DELETING and pipeline.store.count() == 0
    pipeline.delete_document(doc.id)
    assert rows(pipeline) == [] and uploaded_files(pipeline) == set()


def test_cannot_replace_a_document_that_is_being_deleted(pipeline, patch):
    doc = pipeline.ingest_bytes("guide.md", V1).document
    patch.setattr(pipeline.store, "delete_document", lambda *a: (_ for _ in ()).throw(VectorStoreError("down")))
    with pytest.raises(VectorStoreError):
        pipeline.delete_document(doc.id)
    patch.undo()
    with pytest.raises(DocumentConflictError, match="being deleted"):
        pipeline.ingest_bytes("guide.md", V2)


# 9 -------------------------------------------------------------- concurrency
def test_interleaved_replacements_conflict_cleanly(pipeline):
    """A starts replacing, B fully replaces in the middle: A must roll back, B must survive intact."""
    pipeline.ingest_bytes("a.md", V1)
    real = pipeline.store.add_chunks
    B = b"# Caching\nResponses are cached for sixty seconds in the edge layer."

    def interleave(doc_id, chunks, rev):
        pipeline.store.add_chunks = real  # B (nested call) uses the real method
        pipeline.ingest_bytes("a.md", B)
        return real(doc_id, chunks, rev)

    pipeline.store.add_chunks = interleave
    with pytest.raises(DocumentConflictError):
        pipeline.ingest_bytes("a.md", V2)  # this is "A"
    d = rows(pipeline)[0]
    assert d.version == 2  # only B's replacement happened
    assert (pipeline.upload_root / d.storage_path).read_bytes() == B
    assert_consistent(pipeline)
    texts = " ".join(h.text for h in pipeline.store.all_chunks())
    assert "sixty seconds" in texts and "exponential backoff" not in texts


def _run_threads(fn, args_list):
    results, lock = [], threading.Lock()

    def worker(args):
        try:
            out = ("ok", fn(*args))
        except DocumentConflictError as exc:
            out = ("conflict", exc)
        with lock:
            results.append(out)

    threads = [threading.Thread(target=worker, args=(a,)) for a in args_list]
    [t.start() for t in threads]
    [t.join(timeout=120) for t in threads]
    return results


def test_concurrent_replacements_keep_state_consistent(pipeline):
    pipeline.ingest_bytes("race.md", V1)
    contents = [f"# Variant {i}\nVariant {i} describes unique setting number {i} for the service.".encode() for i in range(5)]
    results = _run_threads(pipeline.ingest_bytes, [("race.md", c) for c in contents])
    assert len(results) == 5
    replaced = sum(1 for kind, r in results if kind == "ok" and r.outcome == "replaced")
    assert replaced >= 1
    (d,) = rows(pipeline)
    assert d.version == 1 + replaced  # every committed replacement bumped the version exactly once
    assert_consistent(pipeline)


def test_concurrent_creation_of_same_filename_creates_one_document(pipeline):
    contents = [f"# Doc {i}\nContent number {i} about topic {i} and nothing else.".encode() for i in range(4)]
    results = _run_threads(pipeline.ingest_bytes, [("new.md", c) for c in contents])
    assert sum(1 for kind, r in results if kind == "ok" and r.outcome == "created") == 1
    assert len(rows(pipeline)) == 1
    assert_consistent(pipeline)


# 10 ----------------------------------------------------- citations after replace
def test_citation_metadata_survives_replacement_and_retrieval(pipeline):
    pipeline.ingest_bytes("guide.md", V1)
    doc = pipeline.ingest_bytes("guide.md", V2).document
    res = pipeline.search("how many times does the gateway retry failed calls?", limit=3)
    top, cite = res.hits[0], res.citations[0]
    assert (top.document_id, top.document_name, top.page_number, top.section) == (doc.id, "guide.md", 1, "Retry Policy")
    assert cite.label == "[1] guide.md (p.1, Retry Policy)" and "backoff" in cite.snippet
    assert all("max_connections" not in h.text for h in res.hits)  # old version no longer retrievable


# reconcile -------------------------------------------------------------------
def test_reconcile_removes_orphans_but_respects_grace_period(pipeline):
    keep = pipeline.ingest_bytes("keep.md", V1).document
    # orphan chunks (document never committed) and an orphan file
    from app.rag.chunking import chunk_pages
    from app.rag.models import Page

    pipeline.store.add_chunks("ghost", chunk_pages([Page(1, "ghost text")], "ghost.md"), "r9")
    orphan = pipeline.upload_root / "ghost" / "r9" / "ghost.md"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"ghost")

    fresh = pipeline.reconcile(grace_seconds=600)  # in-flight uploads look exactly like this
    assert fresh["orphan_chunk_revisions"] == 0 and fresh["orphan_files"] == 0 and orphan.exists()

    time.sleep(0.05)
    report = pipeline.reconcile(grace_seconds=0)
    assert report["orphan_chunk_revisions"] == 1 and report["orphan_files"] == 1
    assert not orphan.exists() and not (pipeline.upload_root / "ghost").exists()
    assert (pipeline.upload_root / keep.storage_path).exists()
    assert_consistent(pipeline)


def test_reconcile_completes_stuck_deletions_and_reports_missing_chunks(pipeline, patch):
    doc = pipeline.ingest_bytes("gone.md", V1).document
    patch.setattr(pipeline.store, "delete_document", lambda *a: (_ for _ in ()).throw(VectorStoreError("down")))
    with pytest.raises(VectorStoreError):
        pipeline.delete_document(doc.id)
    patch.undo()
    other = pipeline.ingest_bytes("other.md", OTHER).document
    pipeline.store.delete_document(other.id)  # chunks lost behind PostgreSQL's back
    report = pipeline.reconcile(grace_seconds=0)
    assert report["deletions_completed"] == 1 and report["documents_missing_chunks"] == ["other.md"]
    assert [d.filename for d in rows(pipeline)] == ["other.md"]


# active-revision filtering ----------------------------------------------------
MODES = ["dense", "bm25", "hybrid"]
OLD_Q = "max_connections pool exhausted requests time out"
NEW_Q = "gateway retries failed calls exponential backoff"


def _texts(pipeline, query, mode, rerank=False, document_name=None):
    res = pipeline.search(query, limit=10, mode=mode, rerank=rerank, document_name=document_name)
    return " ".join(h.text for h in res.hits), res


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("rerank", [False, True])
def test_search_never_returns_both_revisions_during_and_after_replacement(pipeline, patch, mode, rerank):
    old = pipeline.ingest_bytes("guide.md", V1).document
    seen = {}
    real_commit = pipeline._commit_version

    def commit_after_probing(*a, **k):
        # New chunks are already in Qdrant, the PostgreSQL pointer has NOT switched yet.
        assert len({rev for _, rev in revisions(pipeline)}) == 2  # both revisions coexist
        seen["before"] = _texts(pipeline, NEW_Q + " " + OLD_Q, mode, rerank)[0]
        return real_commit(*a, **k)

    patch.setattr(pipeline, "_commit_version", commit_after_probing)
    # Leave the old chunks in Qdrant after the switch (as if cleanup failed).
    patch.setattr(pipeline, "_cleanup_old_version", lambda *a: None)
    new = pipeline.ingest_bytes("guide.md", V2).document
    patch.undo()

    assert (old.id, old.revision_id) in revisions(pipeline) and (new.id, new.revision_id) in revisions(pipeline)
    # Before the switch only the OLD revision is searchable; after it only the NEW one.
    assert "max_connections" in seen["before"] and "exponential backoff" not in seen["before"]
    after, res = _texts(pipeline, NEW_Q + " " + OLD_Q, mode, rerank)
    assert "exponential backoff" in after and "max_connections" not in after
    assert {h.revision_id for h in res.hits} == {new.revision_id}


@pytest.mark.parametrize("mode", MODES)
def test_old_revision_unreachable_after_switch_even_by_exact_query_and_name_filter(pipeline, patch, mode):
    pipeline.ingest_bytes("guide.md", V1)
    patch.setattr(pipeline, "_cleanup_old_version", lambda *a: None)
    pipeline.ingest_bytes("guide.md", V2)
    patch.undo()
    text, res = _texts(pipeline, "max_connections", mode, document_name="guide.md")
    assert "max_connections" not in text
    assert all(h.revision_id == rows(pipeline)[0].revision_id for h in res.hits)


@pytest.mark.parametrize("mode", MODES)
def test_citation_metadata_intact_with_stale_revision_present(pipeline, patch, mode):
    pipeline.ingest_bytes("guide.md", V1)
    patch.setattr(pipeline, "_cleanup_old_version", lambda *a: None)
    doc = pipeline.ingest_bytes("guide.md", V2).document
    patch.undo()
    res = pipeline.search(NEW_Q, limit=3, mode=mode, rerank=True)
    top, cite = res.hits[0], res.citations[0]
    assert (top.document_id, top.document_name, top.page_number, top.section) == (doc.id, "guide.md", 1, "Retry Policy")
    assert cite.label == "[1] guide.md (p.1, Retry Policy)" and cite.document_id == doc.id and top.revision_id == doc.revision_id


@pytest.mark.parametrize("mode", MODES)
def test_orphaned_and_deleting_documents_are_not_searchable(pipeline, patch, mode):
    from app.rag.chunking import chunk_pages
    from app.rag.models import Page

    doc = pipeline.ingest_bytes("guide.md", V1).document
    pipeline.store.add_chunks("ghost", chunk_pages([Page(1, "ghost max_connections pool text")], "ghost.md"), "rg")
    assert any(h.document_id == "ghost" for h in pipeline.store.all_chunks())  # the orphan really is in Qdrant
    text, _ = _texts(pipeline, OLD_Q, mode)
    assert "ghost" not in text and "max_connections" in text  # orphan hidden, real doc visible

    patch.setattr(pipeline.store, "delete_document", lambda *a: (_ for _ in ()).throw(VectorStoreError("down")))
    with pytest.raises(VectorStoreError):
        pipeline.delete_document(doc.id)  # leaves status 'deleting' with chunks still in Qdrant
    patch.undo()
    assert pipeline.search(OLD_Q, mode=mode, rerank=False).hits == []


@pytest.mark.parametrize("mode", MODES)
def test_search_with_no_documents_returns_nothing_even_if_qdrant_has_chunks(pipeline, mode):
    from app.rag.chunking import chunk_pages
    from app.rag.models import Page

    pipeline.store.add_chunks("ghost", chunk_pages([Page(1, "lonely chunk about pools")], "g.md"), "rg")
    assert pipeline.search("pools", mode=mode, rerank=False).hits == []


@pytest.mark.parametrize("name, mime", [("a.log", "text/plain"), ("a.txt", "text/plain"), ("a.md", "text/markdown")])
def test_mime_type_is_deterministic_per_extension(pipeline, name, mime):
    """Regression: guess_type() has no mapping for .log on Windows (stored application/octet-stream)."""
    assert pipeline.ingest_bytes(name, b"some searchable text about connection pools").document.mime_type == mime
