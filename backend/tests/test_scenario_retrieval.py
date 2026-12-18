"""Synthetic checkout-outage scenario through the real ingestion -> hybrid -> rerank pipeline (no LLM).

Retrieval must surface the evidence an investigator needs: if it does not, no model can answer.
"""

import pytest
from sqlalchemy import select

from app.db.models import Document
from tests.conftest import uploaded_files
from tests.scenario import ingest_scenario, load_expected, scenario_files

QUESTIONS = [q for q in load_expected()["questions"] if "expected_docs_any" in q]


@pytest.fixture()
def kb(pipeline):
    return pipeline, ingest_scenario(pipeline)


def test_every_scenario_file_is_ingested_including_logs(kb):
    pipeline, docs = kb
    assert set(docs) == {p.name for p in scenario_files()} and len(docs) == 10
    assert "payment-service.log" in docs and docs["payment-service.log"].mime_type == "text/plain"
    with pipeline.session_factory() as db:
        rows = list(db.execute(select(Document)).scalars())
    assert len(rows) == 10 and all(r.chunk_count >= 1 and r.status == "ready" for r in rows)
    assert pipeline.store.count() == sum(r.chunk_count for r in rows)
    assert len(uploaded_files(pipeline)) == 10


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_expected_evidence_is_in_the_top_six(kb, q):
    pipeline, _ = kb
    res = pipeline.search(q["question"], limit=6, mode="hybrid", rerank=True)
    found = {h.document_name for h in res.hits}
    assert found & set(q["expected_docs_any"]), f"none of {q['expected_docs_any']} retrieved; got {sorted(found)}"


def test_root_cause_question_retrieves_logs_and_the_release_record(kb):
    pipeline, _ = kb
    q = next(q for q in QUESTIONS if q["id"] == "q1_root_cause")
    res = pipeline.search(q["question"], limit=6)
    names = {h.document_name for h in res.hits}
    assert {"payment-service.log", "release-notes-payment-service.md"} <= names
    # citations keep file name, page and nearest heading, and snippets carry the log timestamps
    cite = next(c for c in res.citations if c.document_name == "payment-service.log")
    assert cite.label.startswith(f"[{cite.number}] payment-service.log (p.1") and "2026-03-14T" in cite.snippet


def test_exact_term_search_finds_the_pool_timeout_line(kb):
    pipeline, _ = kb
    res = pipeline.search("SQLTransientConnectionException", limit=3, mode="bm25", rerank=False)
    assert res.hits and res.hits[0].document_name == "payment-service.log"
    assert "waiting=37" in " ".join(h.text for h in pipeline.search("waiting=37", limit=3, mode="bm25", rerank=False).hits)
