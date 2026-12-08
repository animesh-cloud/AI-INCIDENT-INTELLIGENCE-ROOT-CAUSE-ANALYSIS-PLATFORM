# AI Incident Intelligence & Root Cause Analysis Platform

A GenAI platform that helps engineering teams investigate application failures by
analysing logs and technical documents with Retrieval-Augmented Generation (RAG)
and a LangGraph investigation workflow. The full specification is in
[`PROJECT_PROMPT.md`](PROJECT_PROMPT.md); progress is tracked in
[`DEVELOPMENT.md`](DEVELOPMENT.md).

> **Status:** Phases 1-2 (foundation and the retrieval half of RAG: ingestion,
> hybrid search, reranking, citations). There is no LLM answer generation, log
> parsing or investigation workflow yet. The frontend is a placeholder page.

## Architecture (current)

```
frontend/ (React + Vite + Tailwind)  --/api proxy-->  backend/ (FastAPI)
                                                        |-- PostgreSQL  (Docker)  document registry
                                                        |-- Qdrant      (Docker)  searchable chunks
                                                        |-- uploads/    (disk)    original files
```

Each store has one job:

| Store | Responsible for | Never holds |
|---|---|---|
| **PostgreSQL** | Source of truth for *which documents exist*: id, filename, content hash, size, MIME type, storage path, version, status, timestamps (and, later, incidents, users, investigations) | vectors, chunk text, file contents |
| **Qdrant** | The search layer: embedding vectors, chunk text, page, section, and `document_id`/`revision_id` linking each chunk back to PostgreSQL | the document registry |
| **Filesystem** (`backend/uploads/`) | The original uploaded files, at `uploads/<document_id>/<revision_id>/<filename>` | - |

## Prerequisites

- Python 3.13
- Node.js 20+ and npm
- Docker Desktop (for PostgreSQL and Qdrant)

## Setup

### 1. Configuration

```bash
cp backend/.env.example backend/.env
```

Edit `backend/.env` and set your own `POSTGRES_PASSWORD`. LLM API keys
(`GEMINI_API_KEY` / `OPENAI_API_KEY`) can stay empty for now; they are not used
until Phase 3. `.env` files are git-ignored. Never commit real credentials.

> Postgres reads its password only on the first start of its container. If you
> change it later, reset the volume: `docker compose down -v` (this deletes data).

### 2. Start PostgreSQL and Qdrant

```bash
docker compose --env-file backend/.env up -d
docker compose ps          # postgres should show "healthy"
```

Qdrant dashboard: http://localhost:6333/dashboard

### 3. Backend

```bash
cd backend
python -m venv .venv
.venv/Scripts/activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
alembic upgrade head              # create/upgrade the PostgreSQL schema (needed once, and after pulling migrations)
uvicorn app.main:app --reload
```

- Health check: http://localhost:8000/health
- Swagger docs: http://localhost:8000/docs

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. In development, requests to `/api/*` are proxied to
the backend at `http://localhost:8000` (see `frontend/vite.config.js`).
The frontend and backend run independently; the page shows "Backend unreachable"
if the API is down.

## Knowledge base API (Phase 2)

Swagger: http://localhost:8000/docs

| Endpoint | Purpose |
|---|---|
| `POST /documents` | Upload PDF/TXT/MD (max 20 MB). See the lifecycle below |
| `GET /documents` | List documents from PostgreSQL (id, name, version, status, pages, chunks, size, MIME type, hash, timestamps) |
| `DELETE /documents/{id}` | Delete chunks, files and record. `404` unknown, `503`/`500` if a step failed (the document stays `deleting`; repeat the request) |
| `POST /search` | `{"query", "limit", "mode": hybrid\|dense\|bm25, "rerank", "document_name"}`; each result carries a numbered citation (document, page, section, snippet, `document_id`) |

Pipeline: extraction -> chunking -> BGE embeddings (384-dim) -> Qdrant; search = dense + BM25 fused with RRF, then cross-encoder reranking. The first run downloads the embedding (~130 MB) and reranker (~90 MB) models.

### Document lifecycle

| Upload | Result |
|---|---|
| New filename | `201`, outcome `created` |
| Same filename, identical content | `200`, `unchanged` (nothing written) |
| Same filename, changed content | `200`, `replaced`: version +1, same `document_id` |
| New filename, content already stored under another name | `200`, `duplicate_content`: returns the existing document |

**Replacement is safe by construction.** Every ingestion gets a fresh `revision_id`, and both its file path and its Qdrant chunk ids contain it, so a new version can never overwrite the old one. Order: write new file -> extract/chunk/embed -> store new chunks -> **lock the PostgreSQL row, check the version, switch it to the new revision (the commit point)** -> delete old chunks and old file. A failure before the commit removes only what that request created and the previous version stays live. A failure after it can only leave unreferenced leftovers.

**PostgreSQL, Qdrant and the filesystem cannot share one transaction, so this is not atomic.** Instead each failure mode is recoverable:

- Concurrent changes to the same document: the loser gets `409` and is rolled back (retry is safe).
- Deletion marks the row `deleting` first and removes it last, so a half-finished delete is visible and can be retried.
- Searches only return chunks of each document's **active revision** (resolved from PostgreSQL on every search), so old and new versions never appear together: before the commit point only the old one is searchable, after it only the new one, even if old chunks are still waiting for cleanup. Orphaned chunks and documents being deleted are never returned.
- Leftovers (e.g. old chunks if Qdrant was down right after a commit) are removed by:

```bash
cd backend && python -m app.maintenance reconcile      # finishes stuck deletions, removes orphaned chunks/files
```

It ignores anything younger than 10 minutes (`--grace-seconds`) so it never touches an upload still in progress, and reports documents whose chunks are missing from Qdrant (re-upload them).

### Database migrations

```bash
cd backend
alembic upgrade head                          # apply
alembic downgrade -1                          # roll back one step
alembic revision --autogenerate -m "message"  # after changing app/db/models.py (review the result!)
```

The database URL comes from `backend/.env` (never from `alembic.ini`). Tests build a throwaway database with these migrations and drop it afterwards; your development database is not touched by `pytest`.

## Tests and checks

```bash
# Backend (from backend/). Integration tests skip themselves if Docker services are down.
python -m pytest -v

# Frontend (from frontend/)
npm run lint
npm run build
```

## Project structure

```
backend/
  app/
    core/          config.py (settings), logging.py
    db/            session.py (engine, sessions), models.py (Document)
    rag/           extraction, chunking, embeddings, bm25, hybrid, reranker, citations, pipeline
    api/           rag.py (endpoints), schemas.py
    vectorstore/   qdrant_client.py, knowledge_store.py
    maintenance.py `python -m app.maintenance reconcile`
    main.py        FastAPI app, /health
  migrations/      Alembic (alembic.ini points here)
  tests/
  requirements.txt
  .env.example
frontend/
  src/
    components/ pages/ services/ hooks/ lib/   (empty until Phase 4, except lib/api.js)
  vite.config.js
docker-compose.yml
```

## Configuration reference

See `backend/.env.example` for every backend variable and `frontend/.env.example`
for frontend overrides.
