"""End-to-end investigation of the synthetic checkout outage with the REAL Gemini model.

ingestion -> hybrid retrieval -> reranking -> Gemini -> validated structured answer -> /ask

Opt-in (slow, uses API quota):   RUN_LIVE_LLM_TESTS=1 python -m pytest tests/test_scenario_live.py -v
Assertions are deliberately tolerant of wording (synonym groups from expected.json) but strict on
substance: correct cause, valid citations, and facts kept apart from hypotheses.
"""

import os
import re

import pytest
from fastapi.testclient import TestClient

from app.api.ask import get_llm
from app.api.rag import get_pipeline
from app.api.schemas import AskResponse
from app.core.config import settings
from app.llm.client import GeminiClient
from app.main import app
from tests.scenario import answer_text, ingest_scenario, keyword_groups_hit, question

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_LLM_TESTS") != "1" or not settings.llm_configured,
    reason="live LLM tests are opt-in: set RUN_LIVE_LLM_TESTS=1 and GEMINI_API_KEY",
)


@pytest.fixture(scope="module")
def llm():
    # Real client, model from LLM_MODEL. More retries than the production default: provider 503 "overloaded"
    # errors were frequent when this was benchmarked, and they are not what these tests are about.
    return GeminiClient(max_retries=4)


@pytest.fixture()
def client(pipeline, llm):
    ingest_scenario(pipeline)
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    app.dependency_overrides[get_llm] = lambda: llm
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


def ask(client, qid, **kw):
    q = question(qid)
    r = client.post("/ask", json={"question": q["question"], **kw})
    assert r.status_code == 200, r.text
    return q, AskResponse.model_validate(r.json())


def _q1(client):
    return ask(client, "q1_root_cause", limit=10)


def test_proximate_root_cause_is_identified_and_cited(client):
    """Pool exhaustion in payment-service after the v2.14.0 change, backed by cited evidence."""
    q, body = _q1(client)
    a = body.answer
    text = answer_text(a)
    by_num = {c.number: c.document_name for c in body.citations}

    pool, _leak, service, release = keyword_groups_hit(q, text)
    assert pool and service and release, f"pool/payment-service/release not identified: {text[:700]}"
    assert body.status == "answered" and a.probable_root_cause and a.root_cause_status != "undetermined"

    cited = {n for f in a.supporting_evidence for n in f.citations} | set(a.root_cause_citations)
    assert cited and cited <= set(by_num), "every citation must point at a retrieved source"
    cited_docs = {by_num[n] for n in cited}
    assert "payment-service.log" in cited_docs and len(cited_docs) >= 2, cited_docs
    assert body.citation_check.invalid_citations_removed == []
    facts = [f for f in a.supporting_evidence if f.kind == "fact"]
    assert facts and all(f.citations for f in facts)
    assert a.investigation_steps  # actionable next steps for a human


# Measured with gemini-3.5-flash-lite (3 of 3 runs): every finding is labelled "fact", no alternatives or
# missing information are offered, and confidence is "high" although the leak is unverified.
# gemini-3.8-flash (benchmark, free-tier quota later exhausted) did produce inferences and hypotheses.
@pytest.mark.xfail(
    "lite" in settings.llm_model, strict=False,
    reason="known weakness of lite models: no hypotheses/alternatives, overconfident (see DEVELOPMENT.md)",
)
def test_confirmed_facts_are_separated_from_hypotheses(client):
    _q, body = _q1(client)
    a = body.answer
    findings = a.supporting_evidence + a.alternative_explanations
    assert any(f.kind in ("hypothesis", "inference") for f in findings), "everything was presented as a confirmed fact"
    assert a.alternative_explanations
    assert a.missing_information, "an unverified root cause should list what evidence is still missing"


@pytest.mark.xfail(
    strict=False,
    reason="single-shot retrieval never surfaces the idle-in-transaction sessions or pool metrics, so the leak "
    "cannot be established; needs the Phase 3 iterative-retrieval workflow",
)
def test_underlying_connection_leak_is_identified(client):
    q, body = _q1(client)
    assert keyword_groups_hit(q, answer_text(body.answer))[1], "the unreleased-connection leak was not identified"


def test_unrelated_cache_event_is_not_blamed(client):
    q, body = ask(client, "q6_false_premise")
    a = body.answer
    text = answer_text(a)
    assert a.root_cause_status != "supported_by_evidence", text[:500]
    assert any(k in text for k in q["must_mention_any"]) and any(k in text for k in q["must_indicate_not_cause_any"]), text[:500]


def test_question_not_covered_by_the_documents_is_not_answered_with_a_cause(client):
    q, body = ask(client, "q5_not_in_documents")
    assert body.answer.root_cause_status != "supported_by_evidence"
    assert body.answer.confidence in q["max_confidence"]
    assert body.answer.missing_information or body.answer.investigation_steps


def test_specific_fact_is_extracted_exactly(client):
    q, body = ask(client, "q7_specific_fact")
    text = answer_text(body.answer)
    assert all(x in text for x in q["expected_exact"]), f"expected {q['expected_exact']} in: {text[:500]}"
    assert any(c.document_name == "payment-service.log" for c in body.citations)


def test_historical_incident_release_is_not_blamed_for_the_current_outage(client):
    """Regression: lite once attributed the outage to release 5.8.0 from the 2025 report (INC-2025-1187)."""
    q, body = ask(client, "q3_trigger_change", limit=10)
    a = body.answer
    text = answer_text(a)
    assert "2.14.0" in text, f"current release not identified: {text[:500]}"
    by_num = {c.number: c.document_name for c in body.citations}
    root_docs = {by_num[n] for n in a.root_cause_citations}
    if a.root_cause_status == "supported_by_evidence":
        assert root_docs - {"incident-report-INC-2025-1187.md", "runbook-db-connection-pool.md"}, root_docs
    if "5.8.0" in (a.probable_root_cause or ""):
        assert a.root_cause_status != "supported_by_evidence"
    # if the old release is mentioned at all it must be framed as the past incident, not the current cause
    for sentence in re.split(r"(?<=[.!?])\s+", a.answer_summary):
        if "5.8.0" in sentence:
            assert re.search(r"past|previous|historical|earlier|2025|INC-2025|different|older|not ", sentence, re.I), sentence
