"""REAL Gemini calls (slow: 10-60 s each, and they use API quota).

Opt-in:   RUN_LIVE_LLM_TESTS=1 python -m pytest tests/test_llm_live.py -v
Needs GEMINI_API_KEY in backend/.env. The key is never printed or asserted on.
"""

import os

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.api.ask import get_llm
from app.api.rag import get_pipeline
from app.api.schemas import AskResponse
from app.core.config import settings
from app.llm.client import GeminiClient, LLMConfigurationError
from app.main import app

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_LLM_TESTS") != "1" or not settings.llm_configured,
    reason="live LLM tests are opt-in: set RUN_LIVE_LLM_TESTS=1 and GEMINI_API_KEY",
)

POOL = (b"# Connection Pooling\nWhen the database connection pool is exhausted, new requests wait and then "
        b"fail with connection timeout errors. Raise max_connections or fix connection leaks.")
VACATION = b"# Holidays\nEmployees receive twenty-five days of paid vacation each year."


class Echo(BaseModel):
    answer: str
    cited: list[int]


@pytest.fixture()
def client(pipeline):
    pipeline.ingest_bytes("pool.md", POOL)
    pipeline.ingest_bytes("holidays.md", VACATION)
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    app.dependency_overrides[get_llm] = lambda: GeminiClient()  # real client, real key from settings
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


def test_real_structured_roundtrip():
    out = GeminiClient().generate_structured(
        "Answer using only the sources, citing like [1].", "<sources>[1] Requests time out because the connection pool is exhausted.</sources>\nWhy did requests time out?", Echo)
    assert out.answer and out.cited == [1]


def test_real_invalid_key_is_reported_as_configuration_error():
    with pytest.raises(LLMConfigurationError, match="rejected the API key") as info:
        GeminiClient(api_key="this-is-not-a-real-key", max_retries=0).generate_structured("s", "p", Echo)
    assert "this-is-not-a-real-key" not in str(info.value)


def test_real_end_to_end_answer_is_grounded_in_the_uploaded_document(client):
    r = client.post("/ask", json={"question": "Why are requests failing with connection timeouts?"})
    assert r.status_code == 200, r.text
    body = AskResponse.model_validate(r.json())
    assert body.status == "answered" and body.model == settings.llm_model
    assert body.answer.probable_root_cause and "pool" in body.answer.probable_root_cause.lower()
    assert body.answer.confidence in ("medium", "high", "low")
    numbers = {c.number: c for c in body.citations}
    assert numbers and body.answer.supporting_evidence
    cited = {n for f in body.answer.supporting_evidence for n in f.citations}
    assert cited and cited <= set(numbers)  # every citation points at a retrieved source
    assert any(numbers[n].document_name == "pool.md" for n in cited)
    assert body.citation_check.invalid_citations_removed == []


def test_real_unanswerable_question_is_not_answered_with_a_confirmed_cause(client):
    r = client.post("/ask", json={"question": "What caused the Kafka consumer lag spike at 03:00 on the billing cluster?"})
    assert r.status_code == 200, r.text
    body = AskResponse.model_validate(r.json())
    assert body.answer.root_cause_status != "supported_by_evidence"
    assert body.answer.confidence in ("insufficient", "low")
    assert body.answer.missing_information or body.answer.investigation_steps
