"""FastAPI application entry point.

Run from the backend/ folder:
    uvicorn app.main:app --reload
Swagger docs: http://localhost:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.ask import router as ask_router
from app.api.rag import router as rag_router
from app.core.config import settings
from app.core.logging import setup_logging
from app.db.session import postgres_is_available
from app.vectorstore.qdrant_client import qdrant_is_available

logger = logging.getLogger(__name__)

APP_VERSION = "0.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    setup_logging()
    logger.info("Starting AI Incident Intelligence API (env=%s)", settings.app_env)
    if not settings.llm_configured:
        logger.warning(
            "No API key for LLM provider '%s'; LLM features are disabled.",
            settings.llm_provider.value,
        )
    yield
    # Shutdown
    logger.info("Shutting down")


app = FastAPI(
    title="AI Incident Intelligence & Root Cause Analysis Platform",
    description="Upload logs and docs, retrieve evidence, and investigate incidents.",
    version=APP_VERSION,
    lifespan=lifespan,
)

app.include_router(rag_router)
app.include_router(ask_router)


@app.get("/health", tags=["system"])
def health() -> dict:
    """Reports app status plus whether PostgreSQL and Qdrant are reachable.

    Always returns 200 so the app is visibly "up"; `status` is "degraded" if a
    dependency is down.
    """
    postgres_ok = postgres_is_available()
    qdrant_ok = qdrant_is_available()
    return {
        "status": "ok" if postgres_ok and qdrant_ok else "degraded",
        "version": APP_VERSION,
        "environment": settings.app_env,
        "llm_configured": settings.llm_configured,
        "dependencies": {
            "postgres": "up" if postgres_ok else "down",
            "qdrant": "up" if qdrant_ok else "down",
        },
    }
