"""Server-side confidence and evidence validation (deterministic: scripted reports, no Gemini calls).

Citation-number checks prove a source EXISTS, not that it supports the claim. These rules bound what a model
may claim given which sources it cites and what kind they are.
"""

import pytest

from app.rag.answering import AnswerGenerator, AnswerReport, Finding, validate_answer
from app.rag.citations import Citation, check_citations

LOG, CHK, REL, OLD, RUN = "payment-service.log", "checkout-service.log", "release-notes.md", "incident-report-INC-2025-1187.md", "runbook.md"
NAMES = {1: LOG, 2: CHK, 3: REL, 4: OLD, 5: RUN, 6: LOG}  # 1 and 6 are two chunks of the same document
ROLES = {1: "current", 2: "current", 3: "current", 4: "historical", 5: "reference", 6: "current"}
CITES = [Citation(n, f"c{n}", "d", name, 1, None, "snippet", 0.5) for n, name in NAMES.items()]


def rpt(root_cites=(1, 2), evidence=((1,), (2,)), status="supported_by_evidence", confidence="high", **kw):
    base = dict(
        answer_summary="Pool exhausted [1].",
        probable_root_cause="Connection pool exhaustion [1]",
        root_cause_status=status,
        root_cause_citations=list(root_cites),
        supporting_evidence=[Finding(statement=f"evidence {c}", kind="fact", citations=list(c)) for c in evidence],
        confidence=confidence,
        confidence_explanation="Logs agree.",
    )
    base.update(kw)
    return AnswerReport(**base)


def check(report, roles=ROLES):
    return validate_answer(report, CITES, roles)


# ---- 1. one source supporting a root cause
def test_single_source_cannot_establish_high_confidence():
    out, info = check(rpt(root_cites=(1,), evidence=((1,),)))
    assert out.confidence == "medium" and out.root_cause_status == "supported_by_evidence"
    assert any("capped" in w for w in info.warnings) and "Automatic validation" in out.confidence_explanation


def test_two_chunks_of_the_same_document_are_not_independent_sources():
    out, _ = check(rpt(root_cites=(1, 6), evidence=((1,), (6,))))
    assert out.confidence == "medium"


# ---- 2. multiple independent sources
def test_independent_current_documents_keep_high_confidence():
    out, info = check(rpt(root_cites=(1, 2, 3), evidence=((1,), (2,), (3,))))
    assert out.confidence == "high" and out.root_cause_status == "supported_by_evidence"
    assert info.warnings == [] and "Automatic validation" not in out.confidence_explanation


def test_validation_only_lowers_confidence_never_raises_it():
    assert check(rpt(confidence="low"))[0].confidence == "low"
    assert check(rpt(confidence="medium"))[0].confidence == "medium"


# ---- 3. unsupported root cause
def test_root_cause_without_valid_citation_becomes_a_hypothesis_with_capped_confidence():
    out, info = check(rpt(root_cites=(), evidence=((1,), (2,))))
    assert out.root_cause_status == "hypothesis" and out.confidence == "medium"
    assert any("supported_by_evidence" in w for w in info.warnings)


def test_hypothesis_root_cause_cannot_be_high_even_with_two_sources():
    assert check(rpt(status="hypothesis"))[0].confidence == "medium"


def test_fabricated_citations_only_means_insufficient():
    out, info = check(rpt(root_cites=(40,), evidence=((41,), (42,))))
    assert out.confidence == "insufficient" and out.root_cause_status == "hypothesis" and not info.has_cited_evidence


# ---- 4. high confidence with insufficient evidence
def test_high_confidence_with_no_evidence_is_insufficient():
    out, info = check(rpt(root_cites=(), evidence=(), status="hypothesis"))
    assert out.confidence == "insufficient" and not info.has_cited_evidence


def test_missing_evidence_lowers_high_to_medium():
    out, info = check(rpt(missing_information=["DB session dump"]))
    assert out.confidence == "medium" and any("missing" in w for w in info.warnings)


# ---- 5. conflicting current evidence
@pytest.mark.parametrize("start, expected", [("high", "medium"), ("medium", "low"), ("low", "low")])
def test_conflicting_evidence_lowers_confidence_one_level(start, expected):
    out, info = check(rpt(confidence=start, conflicting_evidence=["Gateway shows 200s while checkout shows 504 [2]"]))
    assert out.confidence == expected
    if start != "low":
        assert any("conflict" in w for w in info.warnings)


# ---- 6. historical evidence without current confirmation
def test_historical_only_support_is_a_low_confidence_hypothesis():
    out, info = check(rpt(root_cites=(4,), evidence=((4,),)))
    assert out.root_cause_status == "hypothesis" and out.confidence == "low"
    assert out.root_cause_citations == [4]  # citation preserved
    assert any("historical" in w for w in info.warnings)


def test_historical_plus_current_is_not_enough_for_high_when_current_is_a_single_document():
    out, _ = check(rpt(root_cites=(1, 4), evidence=((1,), (4,))))
    assert out.confidence == "medium"


def test_reference_documentation_alone_cannot_support_a_current_root_cause():
    out, _ = check(rpt(root_cites=(5,), evidence=((5,),)))
    assert out.root_cause_status == "hypothesis" and out.confidence == "low"


# ---- 7. uncited factual findings
def test_uncited_facts_and_inferences_are_downgraded_to_hypotheses():
    out, info = check(rpt(supporting_evidence=[
        Finding(statement="Nobody cited this", kind="fact", citations=[]),
        Finding(statement="Nor this", kind="inference", citations=[]),
        Finding(statement="Bogus source", kind="fact", citations=[77]),
        Finding(statement="Cited", kind="fact", citations=[1]),
    ]))
    assert [f.kind for f in out.supporting_evidence] == ["hypothesis", "hypothesis", "hypothesis", "fact"]
    assert sum("downgraded" in w for w in info.warnings) == 3


def test_a_fact_resting_only_on_reference_documentation_becomes_an_inference():
    out, _ = check(rpt(supporting_evidence=[Finding(statement="Leaks are common", kind="fact", citations=[5])]))
    assert out.supporting_evidence[0].kind == "inference" and out.supporting_evidence[0].citations == [5]


def test_a_cited_fact_about_the_past_incident_stays_a_fact():  # Task 1 behaviour preserved
    out, _ = check(rpt(supporting_evidence=[Finding(statement="INC-2025 leaked", kind="fact", citations=[4])]))
    assert out.supporting_evidence[0].kind == "fact"


# ---- 8. correctly cited hypotheses
def test_cited_hypotheses_are_kept_with_citations_but_do_not_count_as_support():
    r = rpt(root_cites=(1,), evidence=(), alternative_explanations=[Finding(statement="A leak, like INC-2025 [4]", kind="hypothesis", citations=[4])])
    r = r.model_copy(update={"supporting_evidence": [Finding(statement="maybe", kind="hypothesis", citations=[2])]})
    out, info = check(r)
    assert out.alternative_explanations[0].kind == "hypothesis" and out.alternative_explanations[0].citations == [4]
    assert out.supporting_evidence[0].kind == "hypothesis" and out.supporting_evidence[0].citations == [2]
    assert out.confidence == "medium"  # support = [1] only: one current document
    assert info.uncited_sources == [3, 5, 6]


# ---- 9. empty evidence
def test_empty_evidence_everything_is_insufficient():
    out, info = validate_answer(rpt(), [], {})
    assert out.confidence == "insufficient" and out.root_cause_status == "hypothesis" and not info.has_cited_evidence
    assert all(f.kind == "hypothesis" for f in out.supporting_evidence)


def test_generator_skips_the_llm_when_the_knowledge_base_is_empty(pipeline):
    class Boom:
        model = "m"

        def generate_structured(self, *a):
            raise AssertionError("the LLM must not be called without evidence")

    res = AnswerGenerator(pipeline, Boom()).answer("Why is checkout failing?")
    assert res.status == "insufficient_evidence" and res.report.confidence == "insufficient" and res.model is None


# ---- 10. existing citation behaviour preserved
def test_valid_citations_are_preserved_invalid_removed_never_invented():
    r = rpt(answer_summary="Pool [1][2] and ghost [9].", root_cites=(2, 1, 1, 9),
            conflicting_evidence=["Conflict [3] and ghost [8]"],
            supporting_evidence=[Finding(statement="x [1][7]", kind="fact", citations=[1, 7, 1])])
    out, info = check(r)
    assert out.root_cause_citations == [2, 1] and out.supporting_evidence[0].citations == [1]  # order kept, deduped
    assert info.removed == [7, 8, 9]
    assert out.conflicting_evidence == ["Conflict [3] and ghost"]
    assert check_citations(out.answer_summary, CITES).ok
    assert set(out.root_cause_citations) <= {c.number for c in CITES}


def test_without_roles_the_legacy_rules_apply_unchanged():
    out, _ = validate_answer(rpt(root_cites=(1,), evidence=((1,), (6,)), missing_information=["x"]), CITES)
    assert out.confidence == "high"  # per-citation counting, no source-role/missing-evidence rules
