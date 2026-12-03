# AI Incident Intelligence & Root Cause Analysis Platform

A GenAI platform that helps engineering teams investigate application failures by
analysing logs and technical documents with Retrieval-Augmented Generation (RAG)
and a LangGraph investigation workflow. The full specification is in
[`PROJECT_PROMPT.md`](PROJECT_PROMPT.md); progress is tracked in
[`DEVELOPMENT.md`](DEVELOPMENT.md).

> **Status:** Phase 1 (foundation) only. There is no RAG, log parsing or
> investigation functionality yet. The frontend is a placeholder page.

## Architecture (current)

```
frontend/ (React + Vite + Tailwind)  --/api proxy-->  backend/ (FastAPI)
                                                        |-- PostgreSQL  (Docker)
                                                        |-- Qdrant      (Docker)
```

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
    db/            session.py (PostgreSQL engine, sessions)
    vectorstore/   qdrant_client.py
    main.py        FastAPI app, /health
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
