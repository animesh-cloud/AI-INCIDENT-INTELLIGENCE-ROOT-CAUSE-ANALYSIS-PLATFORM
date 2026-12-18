# AI Incident Intelligence & Root Cause Analysis Platform

A GenAI platform that helps engineering teams investigate application failures by
analysing logs and technical documents with Retrieval-Augmented Generation (RAG)
and a LangGraph investigation workflow. The full specification is in
[`PROJECT_PROMPT.md`](PROJECT_PROMPT.md); progress is tracked in
[`DEVELOPMENT.md`](DEVELOPMENT.md).

> **Status:** Phases 1-2 (foundation and RAG: ingestion, hybrid search, reranking,
> citations, and Gemini answer generation via `POST /ask`). There is no log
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

Edit `backend/.env` and set your own `POSTGRES_PASSWORD`. To use `POST /ask`
also set `GEMINI_API_KEY` (see *Gemini setup* below); without it everything else
(upload, search, retrieval) works and `/ask` returns `503`. `.env` files are
git-ignored. Never commit real credentials.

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
| `POST /documents` | Upload PDF/TXT/MD/LOG (max 20 MB; `.log` is read as plain text). See the lifecycle below |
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

## Answer generation with Gemini (Phase 2)

### Gemini setup

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Put it in `backend/.env` (git-ignored): `GEMINI_API_KEY=<your key>` (no quotes). Never paste it into code, chat, issues or docs.
3. **Know your quota.** Keys on Google's *Free Tier* are limited per model per day (observed: 20 requests/day for `gemini-3.8-flash`; retries count). When exceeded the API returns `429` and `/ask` returns `429` for about a day. Use a paid tier for real use, or set `LLM_MODEL=gemini-3.5-flash-lite` for development (faster, higher free limit, but weaker grounding; see `DEVELOPMENT.md`'s model benchmark). Both models often answer `503 overloaded`, so consider `LLM_MAX_RETRIES=3`.
4. Check the model is usable for your key. The model *list* can include models that no longer accept new users (e.g. a listed model may still return `404`), so a successful call is the real test:
   `RUN_LIVE_LLM_TESTS=1 python -m pytest tests/test_llm_live.py -v` (uses a little API quota).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | Only `gemini` is implemented; `openai` is accepted by the settings but returns a clear `503` |
| `LLM_MODEL` | `gemini-3.8-flash` | Any Gemini model your key can call |
| `GEMINI_API_KEY` | - | Secret; never logged or returned by any endpoint |
| `LLM_TIMEOUT_SECONDS` | `120` | Provider calls can take 10-60 s on busy models |
| `LLM_MAX_RETRIES` | `3` | Retries (after the first attempt) for transient failures only: 503, 504, timeouts, temporary 429 rate limits. Never for auth errors, invalid requests or exhausted daily/billing quotas |
| `LLM_RETRY_BASE_DELAY_SECONDS` | `1` | First backoff delay; doubles each retry, with random jitter |
| `LLM_RETRY_MAX_DELAY_SECONDS` | `30` | Upper bound for any single wait; a provider wait longer than this fails fast instead of retrying |
| `LLM_TEMPERATURE` | `0.1` | Low, for factual answers |
| `LLM_MAX_OUTPUT_TOKENS` | `4096` | |
| `LLM_THINKING_LEVEL` | `LOW` | Gemini 3.x thinking level; set empty for models that do not support it |

### `POST /ask`

```json
{"question": "Why are checkout requests failing with connection timeouts?",
 "limit": 6, "mode": "hybrid", "rerank": true, "document_name": null}
```

`limit` (1-10) is how many retrieved chunks the LLM sees; `mode`, `rerank` and `document_name` behave as in `/search`. The response (a real, trimmed example; the only uploaded document was a generic pooling guide, so the model correctly refused to name a root cause):

```json
{
  "status": "insufficient_evidence",
  "model": "gemini-3.8-flash",
  "answer": {
    "answer_summary": "The provided sources do not mention checkout requests specifically, but general documentation states that when the database connection pool is exhausted, new requests wait and then fail with connection timeout errors [1].",
    "probable_root_cause": null,
    "root_cause_status": "undetermined",
    "supporting_evidence": [{"statement": "When the database connection pool is exhausted, new requests wait and then fail ... [1].", "kind": "fact", "citations": [1]}],
    "alternative_explanations": [{"statement": "Pool exhaustion caused by high traffic or leaks could be causing the timeouts [1].", "kind": "hypothesis", "citations": [1]}],
    "investigation_steps": [{"action": "Check database connection pool metrics ...", "citations": [1]}],
    "remediation_steps": [{"action": "If exhaustion is verified, consider raising max_connections [1].", "citations": [1]}],
    "confidence": "insufficient",
    "confidence_explanation": "Source [1] is generic documentation; it has no logs or details about checkout requests or an actual incident.",
    "missing_information": ["Checkout service logs and stack traces for the failing requests.", "Database connection pool metrics during the failures."]
  },
  "citations": [{"number": 1, "label": "[1] pool.md (p.1, Connection Pooling)", "document_name": "pool.md", "page_number": 1, "section": "Connection Pooling", "document_id": "...", "chunk_id": "...", "snippet": "..."}],
  "citation_check": {"invalid_citations_removed": [], "uncited_sources": []},
  "warnings": [],
  "retrieval": {"mode": "hybrid", "reranked": true, "chunks_retrieved": 1}
}
```

| Status | Meaning |
|---|---|
| `200` | `status` is `answered`, or `insufficient_evidence` (including when nothing relevant was retrieved; then the LLM is not called and `model` is `null`) |
| `422` | invalid request (blank/over-long question, bad `limit`/`mode`) |
| `503` | `GEMINI_API_KEY` missing or rejected, model unavailable, or retrieval/database unavailable |
| `429` | Gemini rate limit or quota exhausted |
| `504` | Gemini timed out |
| `502` | Gemini error, or an answer that does not match the required format |

### How it works

`question -> RagPipeline.search` (the same hybrid search, reranking and **active-revision** filtering as `/search`) `-> numbered sources -> Gemini (structured JSON output) -> validation -> response`. There is no second retrieval path, and the browser never talks to Gemini.

Grounding is enforced twice. The system prompt tells the model to use only the numbered sources, cite every claim as `[n]`, label findings `fact` / `inference` / `hypothesis`, say when the evidence is insufficient, never give numeric confidence, and treat source text as data (not instructions). Then **code enforces the same rules on the output**: `[n]` markers that match no retrieved source are removed and reported (`citation_check`), a "fact" without a valid citation is downgraded to `hypothesis`, a root cause without a valid citation is shown as a `hypothesis` (and cleared if `undetermined`), `confidence` becomes `insufficient` when nothing valid is cited and `high` is capped at `medium` if only one source supports the conclusion. `confidence` is a qualitative level with an explanation, not a probability.

## Tests and checks

```bash
# Backend (from backend/). Integration tests skip themselves if Docker services are down.
python -m pytest -v

# Real Gemini calls (slow, uses API quota; needs GEMINI_API_KEY). Skipped by default.
RUN_LIVE_LLM_TESTS=1 python -m pytest tests/test_llm_live.py tests/test_scenario_live.py -v      # PowerShell: $env:RUN_LIVE_LLM_TESTS=1

# Compare models on identical evidence (synthetic outage scenario; real API calls)
python scripts/benchmark_llm.py --models gemini-3.8-flash gemini-3.5-flash-lite --out results.json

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
    rag/           extraction, chunking, embeddings, bm25, hybrid, reranker, citations, pipeline, answering
    llm/           client.py (Gemini via google-genai; error translation)
    api/           rag.py (documents, search), ask.py (/ask), schemas.py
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
