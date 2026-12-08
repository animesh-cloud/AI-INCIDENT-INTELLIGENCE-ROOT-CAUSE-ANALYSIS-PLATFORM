# Development Log

Tracks implemented features, pending work, known issues and next steps.
Spec: [`PROJECT_PROMPT.md`](PROJECT_PROMPT.md).

## Phase 1: Foundation

| Item | Status | Notes |
|---|---|---|
| Project structure | Done | `backend/`, `frontend/`, root `docker-compose.yml` |
| Environment configuration | Done | `backend/.env.example`, typed settings in `app/core/config.py` |
| FastAPI setup | Done | `/health`, Swagger at `/docs`, central logging |
| PostgreSQL setup | Done | Docker service; SQLAlchemy engine/session in `app/db/session.py` (first table added in Phase 2) |
| Qdrant integration | Done | Docker service; lazy client in `app/vectorstore/qdrant_client.py`; no collections yet |
| React setup | Done | Vite + React 19 + Tailwind CSS v4 (placeholder page only) |

### Verified
- Backend tests: 9 passed against live PostgreSQL and Qdrant containers.
- `/health` reports `postgres: up`, `qdrant: up`.
- Frontend: `npm run lint` clean, `npm run build` succeeds.
- Frontend and backend start independently; through the Vite `/api` proxy they work together.

## Phase 2: Core RAG

### Storage architecture

| Store | Owns | Notes |
|---|---|---|
| PostgreSQL | `documents` table: id (UUID, permanent), sanitised `filename` (UNIQUE), original filename, `content_hash`, relative `storage_path`, size, MIME type, `status` (`ready`/`deleting`), `version`, `revision_id`, page/chunk counts, timestamps | Source of truth for document existence and lifecycle. No vectors, no file contents. Schema managed by Alembic (`backend/migrations`) |
| Qdrant | Vectors + chunk payload (text, page, section, metadata) tagged `document_id` + `revision_id` | Search layer only; not a registry |
| Filesystem | Originals at `uploads/<document_id>/<revision_id>/<filename>` | Referenced by `storage_path` |

Decisions: filename is the uniqueness key (a single global namespace for now; becomes `(owner_id, filename)` when users exist). The content hash is an indexed column, not the identity, so same-name replacement works. Same content under a *different* name returns the existing document instead of ingesting a second copy. Only the current version is kept (no history table).

### Components

| Item | Status | Notes |
|---|---|---|
| Text extraction | Done | `app/rag/extraction.py`: PDF (pypdf), TXT, MD; cleaning; clear errors for empty/scanned/encrypted files |
| Chunking | Done | `app/rag/chunking.py`: recursive splitter (800 chars, 120 overlap), never crosses pages, carries page number and section heading |
| Embeddings | Done | `app/rag/embeddings.py`: sentence-transformers, lazy load, normalised vectors, BGE query prefix. Model/dimension/batch size via `EMBEDDING_*` settings; dimension checked against the loaded model |
| Qdrant store | Done | `app/vectorstore/knowledge_store.py`: cosine collection sized from config (384), refuses a mismatched collection, race-safe creation, revision-scoped add/delete, dense search with filters |
| BM25 keyword search | Done | `app/rag/bm25.py`: identifier-aware tokenizer; rebuilds when the store changes; Qdrant failures surface as `VectorStoreError` |
| Hybrid search | Done | `app/rag/hybrid.py`: dense + BM25 merged with Reciprocal Rank Fusion (k=60) |
| Reranking | Done | `app/rag/reranker.py`: `cross-encoder/ms-marco-MiniLM-L-6-v2` via `RERANKER_MODEL` |
| Citations | Done | `app/rag/citations.py`: numbered `[n]` citations, LLM context block, `check_citations` flags never-retrieved markers |
| Document registry | Done | `app/db/models.py` + Alembic migration `0001` |
| Pipeline | Done | `app/rag/pipeline.py`: safe create / replace / delete, `reconcile()`, search |
| API | Done | `app/api/rag.py`: `POST/GET/DELETE /documents`, `POST /search` |
| Maintenance | Done | `python -m app.maintenance reconcile` |
| LLM answer generation | Pending | Needs an API key; `check_citations` is ready to validate answers |

### Lifecycle (no cross-store atomicity is claimed)

- **Create/replace:** write file under a fresh `revision_id` path -> extract/chunk/embed -> store chunks -> lock row + version check + switch pointer (**commit point**) -> delete old chunks and file. Failure before the commit deletes only this request's resources (and never a file a PostgreSQL row references); the old version stays live. Failure after the commit leaves unreferenced leftovers that `reconcile` removes. Concurrent change -> `409`, rolled back.
- **Delete:** mark `deleting` -> delete chunks -> delete `uploads/<id>/` -> delete row. Any failure keeps the row visible as `deleting`; repeating the request (or `reconcile`) finishes it.
- **Search:** `pipeline.search` fetches the `revision_id` of every `ready` document and passes it as an allow-list to dense/BM25/hybrid retrieval, so a new revision is invisible until the PostgreSQL commit and the old one is invisible right after it. Citation metadata is unchanged (`SearchHit` gains a `revision_id` field).
- **reconcile:** finishes stuck deletions, deletes unreferenced chunks and files older than a grace period, reports documents whose chunks are missing from Qdrant.

### API changes (this iteration)

- `document_id` is now a UUID (was a content hash). Existing fields are unchanged; `GET/POST /documents` additionally return `status`, `version`, `content_hash`, `file_size`, `mime_type`, `created_at`, `updated_at`, and `POST` returns `outcome`.
- `POST /documents` returns `200` (not `201`) for `replaced`/`unchanged`/`duplicate_content`, `409` on a concurrent conflict, `503` if PostgreSQL is unreachable or not migrated.
- `DELETE` now returns `404` for unknown ids and `503`/`500` (not silent success) if cleanup fails.
- `BM25` search returns `503` (was `500`) when Qdrant is down.

### Review issues resolved

1. Delete left the uploaded file behind -> files are removed with the document.
2. A failed re-upload could delete a stored file -> unique per-attempt paths + cleanup only of what the attempt created + guard against deleting referenced files.
3. Same-name edited document duplicated -> replaced by a new version.
4. BM25 returned 500 when Qdrant was down -> 503.
5. Unused imports removed (`pyflakes` clean).

Also found by the new tests: concurrent first uploads raced when creating the Qdrant collection (fixed).

### Tests (127 passed against live PostgreSQL and Qdrant, real models)

`test_documents.py` (41: lifecycle, failure injection, concurrency, reconcile, active-revision filtering), `test_rag_api.py` (21), `test_migrations.py` (2), `test_knowledge_store.py` (13), `test_hybrid.py` (10), `test_embeddings.py` (9), `test_reranker.py` (9), `test_rag_ingestion.py` (8), `test_config.py` (6), `test_citations.py` (5), `test_services.py` (2), `test_health.py` (1). PostgreSQL tests run on a throwaway database built by the migrations (the dev database is untouched); Qdrant tests use temporary collections and upload directories. They skip if the services are down.

## Pending

- **Phase 2 (remaining):** LLM answer generation over cited context; pipeline integration test on realistic troubleshooting documents.
- **Phase 3:** log parsing, incident classification, LangGraph workflow, root cause analysis, recommendations.
- **Phase 4:** dashboard pages, upload center, incident history, analytics, investigation reports.
- **Phase 5:** RAGAS evaluation, 5+ controlled incident scenarios, backend/frontend Dockerfiles, deployment.
- Optional: Neo4j knowledge graph (after the core RAG pipeline works).

## Known issues / caveats

- Uploads are processed synchronously inside the request (seconds for small docs); move to a background task/queue for large files. The `status` column only has `ready`/`deleting` for now; a `processing` state arrives with async ingestion.
- Replacement is not atomic across stores, but search is isolated from it: every search resolves the active `revision_id`s from PostgreSQL (`RagPipeline.active_revision_ids`) and filters dense (Qdrant `MatchAny` on `revision_id`), BM25 and hybrid results to them. Failures after the commit can leave unreferenced chunks/files (never returned by search) until `python -m app.maintenance reconcile` runs (nothing schedules it yet).
- The active-revision allow-list is sent to Qdrant as one `MatchAny` list per search; fine for thousands of documents, revisit (e.g. an `active` payload flag) at much larger scale. BM25 document-frequency statistics still include stale chunks, which can very slightly affect keyword ordering.
- Concurrent uploads of the same filename both do the embedding work; the loser is rolled back with `409`.
- Only the current version of a document is kept (no version history).
- Filenames are one global namespace (no owners yet). Names that differ only after sanitisation (e.g. `a b.md` vs `a_b.md`) are distinct, but `../x.md` and `x.md` are the same document.
- BM25 matches by term overlap and uses BM25 scores only for ordering (rank-bm25 gives IDF 0 to terms in exactly half the chunks; found and fixed by a test).
- Reranker scores are raw logits (unbounded), comparable only within one query.
- No auth on the API yet.
- BM25 index is in-process: it rebuilds on writes made by this process and on chunk-count changes, but a same-size content change made by another process is not detected. It also loads all chunks into memory (fine for thousands, not millions).
- `qdrant/qdrant:latest` is unpinned in `docker-compose.yml`; pin a version before deployment.
- `requirements.txt` uses lower bounds, not exact pins; add a lockfile before deployment.
- pytest shows a Starlette deprecation warning about `httpx` in `TestClient`; harmless for now.
- uvicorn's own log lines use a different format from the app's logs (`INFO:` vs. timestamped).
- The default LLM model name in `.env.example` (`gemini-2.0-flash`) is a placeholder; confirm when adding a key.
- Backend and frontend are not containerised yet; Docker Compose runs only PostgreSQL and Qdrant.
- Backend health checks can take up to ~5 s each when a dependency is down (connection timeouts).

## Next steps

1. Finish Phase 2: LLM answer generation over the cited context (needs an API key; `check_citations` already validates answers).
2. Integration test of the RAG pipeline on a realistic troubleshooting document set.
3. Phase 3: log parsing, then the LangGraph workflow.
