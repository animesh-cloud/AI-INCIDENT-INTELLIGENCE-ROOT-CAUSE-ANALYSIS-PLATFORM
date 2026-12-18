"""Historical-incident confusion: a past incident report must not be blamed for the current outage.

Uses the synthetic checkout outage (current: payment-service v2.14.0 on 2026-03-14; historical:
INC-2025-1187, release 5.8.0 of order-service, 2025-09-19). Real ingestion + retrieval, fake LLM that
records its prompt and returns a scripted answer (the live-model check is in test_scenario_live.py).
"""

import re

import pytest

from app.rag.answering import (
    SYSTEM_PROMPT,
    AnswerGenerator,
    AnswerReport,
    Finding,
    build_prompt,
    classify_source,
    validate_answer,
)
from app.rag.citations import Citation, build_citations, check_citations
from tests.scenario import ingest_scenario, question

HISTORICAL = "incident-report-INC-2025-1187.md"
Q3 = question("q3_trigger_change")["question"]


class ScriptedLLM:
    model = "fake-model"

    def __init__(self, make_report):
        self.make_report, self.prompts = make_report, []

    def generate_structured(self, system, prompt, schema):
        self.prompts.append(prompt)
        return self.make_report(prompt)


@pytest.fixture()
def kb(pipeline):
    ingest_scenario(pipeline)
    return pipeline


def number_of(prompt, name):
    """Citation number of the first source from `name`, read from the prompt (as the model sees it)."""
    return int(re.search(rf"\[(\d+)\] {re.escape(name)}", prompt).group(1))


# ------------------------------------------------------------ classification
@pytest.mark.parametrize("name, role", [
    (HISTORICAL, "historical"),
    ("postmortem-2024-redis.md", "historical"),
    ("runbook-db-connection-pool.md", "reference"),
    ("architecture.md", "reference"),
    ("payment-service.log", "current"),
    ("checkout-service.log", "current"),
    ("metrics-payment-pool.txt", "current"),
    ("release-notes-payment-service.md", "current"),
    ("platform-events.log", "current"),
])
def test_scenario_documents_are_classified(name, role):
    assert classify_source(name) == role


def test_explicit_past_incident_wording_marks_an_oddly_named_file_historical():
    assert classify_source("notes.md", "Date: 2025-09-19. This is a past incident, not the current one.") == "historical"
    assert classify_source("notes.md", "api-gateway returned 504 at 14:21") == "current"


# ------------------------------------------------------------------- prompt
def test_prompt_labels_historical_and_current_sources_and_keeps_the_citation_format(kb):
    hits = kb.search(Q3, limit=10).hits
    prompt = build_prompt(Q3, hits)
    names = {h.document_name for h in hits}
    assert HISTORICAL in names and "release-notes-payment-service.md" in names  # both competing sources retrieved

    for c, h in zip(build_citations(hits), hits):
        block = prompt[prompt.index(c.label):]
        assert block.startswith(f"[{c.number}] {h.document_name} (p.")  # existing citation header unchanged
        assert block.split("\n", 2)[1].startswith("type: ")
    hist = prompt[prompt.index(f"] {HISTORICAL}"):].split("\n", 2)[1]
    cur = prompt[prompt.index("] release-notes-payment-service.md"):].split("\n", 2)[1]
    assert "HISTORICAL INCIDENT" in hist and "not proof of the current cause" in hist
    assert "CURRENT-INCIDENT EVIDENCE" in cur
    assert "5.8.0" in prompt and "2.14.0" in prompt  # the conflicting versions are both in front of the model
    assert prompt.rstrip().endswith(f"<question>\n{Q3}\n</question>")


def test_system_prompt_states_the_historical_evidence_rules():
    for phrase in ("HISTORICAL INCIDENT", "never proof of the current cause", "independently shows",
                   "must cite CURRENT-INCIDENT EVIDENCE", "conflicts with current evidence", "explain the conflict"):
        assert phrase in SYSTEM_PROMPT


# ------------------------------------------------------- validation (end to end)
def blame_historical_release(prompt):
    h = number_of(prompt, HISTORICAL)
    return AnswerReport(
        answer_summary=f"The incident was caused by release 5.8.0 [{h}].",
        probable_root_cause=f"A connection leak introduced in release 5.8.0 [{h}]",
        root_cause_status="supported_by_evidence",
        root_cause_citations=[h],
        supporting_evidence=[Finding(statement=f"Release 5.8.0 leaked connections [{h}]", kind="fact", citations=[h])],
        confidence="high",
        confidence_explanation="The incident report names the cause.",
    )


def test_a_root_cause_resting_only_on_a_historical_report_is_downgraded(kb):
    """Older incident mentions release 5.8.0; current incident involves v2.14.0 -> must not be 'supported'."""
    llm = ScriptedLLM(blame_historical_release)
    res = AnswerGenerator(kb, llm).answer(Q3, limit=10)
    h = number_of(llm.prompts[0], HISTORICAL)
    assert res.report.root_cause_status == "hypothesis"
    assert any("historical" in w for w in res.warnings)
    assert res.report.root_cause_citations == [h]  # the citation is preserved, only its standing changes
    assert res.report.confidence == "low"  # Task 2: historical evidence alone is capped at low (was medium via the one-source cap)


def test_conflicting_history_is_explained_and_the_current_release_stays_supported(kb):
    """Current evidence (v2.14.0 notes + log) wins; the conflict with 5.8.0 is stated and cited."""
    def make(prompt):
        h, rel, log = (number_of(prompt, n) for n in (HISTORICAL, "release-notes-payment-service.md", "payment-service.log"))
        return AnswerReport(
            answer_summary=(f"payment-service v2.14.0 was deployed at 13:42 UTC [{rel}]. The 2025 report names release "
                            f"5.8.0 [{h}] but that was a different incident (order-service), so it is not the trigger here."),
            probable_root_cause=f"Per-attempt connection acquisition and retries added in v2.14.0 [{rel}][{log}]",
            root_cause_status="supported_by_evidence",
            root_cause_citations=[rel, log],
            supporting_evidence=[Finding(statement=f"v2.14.0 added retries [{rel}]", kind="fact", citations=[rel])],
            alternative_explanations=[Finding(statement=f"Release 5.8.0 from INC-2025-1187 [{h}] is a past incident; "
                                                        "it conflicts with the current release and is not evidence here",
                                              kind="hypothesis", citations=[h])],
            confidence="medium",
            confidence_explanation=f"Current release and logs agree; the past report's release 5.8.0 [{h}] conflicts and is ignored.",
        )

    llm = ScriptedLLM(make)
    res = AnswerGenerator(kb, llm).answer(Q3, limit=10)
    r = res.report
    assert r.root_cause_status == "supported_by_evidence" and res.warnings == []
    assert "different incident" in r.answer_summary and "5.8.0" in r.confidence_explanation
    hist_n = number_of(llm.prompts[0], HISTORICAL)
    assert hist_n in r.alternative_explanations[0].citations and hist_n not in r.root_cause_citations


def test_a_genuinely_relevant_historical_incident_can_support_but_not_prove(kb):
    """Current evidence carries the root cause; the similar past incident is cited as a labelled hypothesis."""
    def make(prompt):
        h, log = number_of(prompt, HISTORICAL), number_of(prompt, "payment-service.log")
        return AnswerReport(
            answer_summary=f"The pool is exhausted [{log}]. INC-2025-1187 showed the same symptoms [{h}] and may be related.",
            probable_root_cause=f"payment-service pool exhaustion [{log}]",
            root_cause_status="supported_by_evidence",
            root_cause_citations=[log, h],  # mixed: current + historical
            supporting_evidence=[Finding(statement=f"Pool timeouts in payment-service [{log}]", kind="fact", citations=[log])],
            alternative_explanations=[Finding(statement=f"A leak, as in past incident INC-2025-1187 [{h}]", kind="hypothesis", citations=[h])],
            confidence="medium",
            confidence_explanation="Leak is unverified.",
        )

    res = AnswerGenerator(kb, ScriptedLLM(make)).answer("Why is the payment-service pool exhausted?", limit=10)
    r = res.report
    assert res.status == "answered" and r.root_cause_status == "supported_by_evidence" and res.warnings == []
    assert r.alternative_explanations[0].kind == "hypothesis"
    names = {c.number: c.document_name for c in res.citations}
    assert {names[n] for n in r.root_cause_citations} == {"payment-service.log", HISTORICAL}


# ------------------------------------------------- citation preservation (pure)
def cite(n, name):
    return Citation(n, f"c{n}", "d", name, 1, None, "snippet", 0.5)


def test_citations_are_preserved_and_invalid_ones_still_removed_with_roles():
    cits = [cite(1, "payment-service.log"), cite(2, HISTORICAL)]
    roles = {1: "current", 2: "historical"}
    r = AnswerReport(
        answer_summary="Pool exhausted [1]; the past incident [2] is similar; nothing at [9].",
        probable_root_cause="Pool exhaustion [1]", root_cause_status="supported_by_evidence", root_cause_citations=[1, 9],
        supporting_evidence=[Finding(statement="Leak in the past incident [2]", kind="fact", citations=[2])],
        confidence="medium", confidence_explanation="x",
    )
    out, info = validate_answer(r, cits, roles)
    assert out.root_cause_status == "supported_by_evidence" and out.root_cause_citations == [1]
    assert out.supporting_evidence[0].citations == [2] and out.supporting_evidence[0].kind == "fact"  # fact about the past incident is allowed
    assert info.removed == [9] and "[9]" not in out.answer_summary
    assert check_citations(out.answer_summary, cits).ok


def test_without_roles_validation_behaves_exactly_as_before():
    cits = [cite(1, HISTORICAL)]
    r = AnswerReport(answer_summary="x [1]", probable_root_cause="c [1]", root_cause_status="supported_by_evidence",
                     root_cause_citations=[1], confidence="medium", confidence_explanation="x")
    assert validate_answer(r, cits)[0].root_cause_status == "supported_by_evidence"
    assert validate_answer(r, cits, {1: "historical"})[0].root_cause_status == "hypothesis"
