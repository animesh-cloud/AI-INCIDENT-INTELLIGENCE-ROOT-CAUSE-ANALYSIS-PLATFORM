# Development Log

Tracks implemented features, pending work, known issues and next steps.
Spec: [`PROJECT_PROMPT.md`](PROJECT_PROMPT.md).

## Phase 1: Foundation

| Item | Status | Notes |
|---|---|---|
| Project structure | Done | `backend/`, `frontend/`, root `docker-compose.yml` |
| Environment configuration | Done | `backend/.env.example`, typed settings in `app/core/config.py` |
| FastAPI setup | Done | `/health`, Swagger at `/docs`, central logging |
| PostgreSQL setup | Done | Docker service; SQLAlchemy engine/session in `app/db/session.py`; no tables yet |
| Qdrant integration | Done | Docker service; lazy client in `app/vectorstore/qdrant_client.py`; no collections yet |
| React setup | Done | Vite + React 19 + Tailwind CSS v4 (placeholder page only) |

### Verified
- Backend tests: 9 passed against live PostgreSQL and Qdrant containers.
- `/health` reports `postgres: up`, `qdrant: up`.
- Frontend: `npm run lint` clean, `npm run build` succeeds.
- Frontend and backend start independently; through the Vite `/api` proxy they work together.

## Phase 2: Core RAG (in progress)

| Item | Status | Notes |
|---|---|---|
| Text extraction | Done | `app/rag/extraction.py`: PDF (pypdf), TXT, MD; cleaning; clear errors for empty/scanned/encrypted files |
| Chunking | Done | `app/rag/chunking.py`: recursive splitter (800 chars, 120 overlap), never crosses pages, carries page number and section heading |
| Embeddings | Pending | sentence-transformers + `BAAI/bge-small-en-v1.5` (384-dim) |
| Qdrant collection + storage | Pending | |
| Semantic retrieval, BM25, hybrid, reranking, citations | Pending | |
| Upload/search API endpoints | Pending | |

Tests: `tests/test_rag_ingestion.py` (8 passed). Scanned PDFs need OCR, which is not supported.

## Pending

- **Phase 2 (remaining):** embeddings, Qdrant collection, BM25 + hybrid search, reranking, citations, API endpoints.
- **Phase 3:** log parsing, incident classification, LangGraph workflow, root cause analysis, recommendations.
- **Phase 4:** dashboard pages, upload center, incident history, analytics, investigation reports.
- **Phase 5:** RAGAS evaluation, 5+ controlled incident scenarios, backend/frontend Dockerfiles, deployment.
- Database tables and migrations (decide on Alembic once the schema exists).
- Optional: Neo4j knowledge graph (after the core RAG pipeline works).

## Known issues / caveats

- `qdrant/qdrant:latest` is unpinned in `docker-compose.yml`; pin a version before deployment.
- `requirements.txt` uses lower bounds, not exact pins; add a lockfile before deployment.
- pytest shows a Starlette deprecation warning about `httpx` in `TestClient`; harmless for now.
- uvicorn's own log lines use a different format from the app's logs (`INFO:` vs. timestamped).
- The default LLM model name in `.env.example` (`gemini-2.0-flash`) is a placeholder; confirm when adding a key.
- Backend and frontend are not containerised yet; Docker Compose runs only PostgreSQL and Qdrant.
- Backend health checks can take up to ~5 s each when a dependency is down (connection timeouts).

## Next steps

1. Install sentence-transformers (pulls in PyTorch, ~2 GB) and add the embedding service.
2. Create the Qdrant collection (384-dim, cosine) and store chunks with metadata payloads.
