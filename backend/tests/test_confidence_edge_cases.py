"""Task 2.1: safeguards that do not depend on the model's own missing_information / conflicting_evidence,
and source-independence checks. None of this proves semantic completeness; it refuses 'high' when the
visible structure of the answer is thin. Deterministic, no Gemini calls."""

import pytest

from app.rag.answering import Finding, source_keys, validate_answer
from app.vectorstore.knowledge_store import SearchHit
from tests.scenario import ingest_scenario, load_expected
from tests.test_confidence_validation import CITES, ROLES, rpt


def check(report, keys=None):
    return validate_answer(report, CITES, ROLES, keys)


def hit(name, text, n=0):
    return SearchHit(f"id{n}", 0.5, text, f"doc-{name}", name, 1, n, None, {})


# ------------------------------------------------ Issue 1: model reports nothing missing / no conflicts
def test_baseline_two_current_documents_with_direct_facts_stays_high():
    out, info = check(rpt())
    assert out.confidence == "high" and out.missing_information == [] and out.conflicting_evidence == [] and info.warnings == []


def test_high_is_refused_when_only_inferences_support_the_cause_even_if_nothing_is_reported_missing():
    r = rpt(root_cites=(1, 2))
    r = r.model_copy(update={"supporting_evidence": [Finding(statement="deduced", kind="inference", citations=[1]),
                                                     Finding(statement="deduced too", kind="inference", citations=[2])]})
    out, info = check(r)
    assert out.confidence == "medium" and any("states the cause directly" in w for w in info.warnings)


def test_a_fact_from_a_historical_or_reference_document_is_not_a_direct_current_fact():
    r = rpt(root_cites=(1, 2))
    r = r.model_copy(update={"supporting_evidence": [Finding(statement="past", kind="fact", citations=[4]),
                                                     Finding(statement="generic", kind="fact", citations=[5])]})
    assert check(r)[0].confidence == "medium"


def test_mostly_uncited_supporting_claims_cap_confidence():
    r = rpt(root_cites=(1, 2))
    r = r.model_copy(update={"supporting_evidence": [
        Finding(statement="a", kind="fact", citations=[1]),
        Finding(statement="b", kind="fact", citations=[]),
        Finding(statement="c", kind="inference", citations=[99]),
    ]})
    out, info = check(r)
    assert out.confidence == "medium" and any("at least half" in w for w in info.warnings)


def test_a_minority_of_uncited_claims_does_not_cap():
    r = rpt(root_cites=(1, 2))
    r = r.model_copy(update={"supporting_evidence": [
        Finding(statement="a", kind="fact", citations=[1]), Finding(statement="b", kind="fact", citations=[2]),
        Finding(statement="c", kind="fact", citations=[3]), Finding(statement="d", kind="fact", citations=[])]})
    assert check(r)[0].confidence == "high"


@pytest.mark.parametrize("summary", ["The pool is exhausted.", "The pool is exhausted [42]."])
def test_summary_without_a_valid_citation_cannot_be_high(summary):
    out, info = check(rpt(answer_summary=summary))
    assert out.confidence == "medium" and any("summary itself cites no source" in w for w in info.warnings)


def test_empty_model_reported_lists_do_not_unlock_confidence_for_a_thin_answer():
    out, _ = check(rpt(root_cites=(1,), evidence=((1,),), missing_information=[], conflicting_evidence=[]))
    assert out.confidence == "medium"  # one current document, whatever the model says is missing


def test_an_explicitly_unverified_cause_is_never_high():
    assert check(rpt(status="hypothesis", missing_information=[], conflicting_evidence=[]))[0].confidence == "medium"


# ------------------------------------------------ Issue 2: independence
def test_near_duplicate_text_under_different_names_is_one_source():
    log = "2026-03-14T14:21:07Z ERROR HikariPool-1 Connection is not available request timed out after 30000ms active=20 idle=0 waiting=37"
    copy = "# exported copy\n" + log + "\n"
    other = "payment-service v2.14.0 added retries and per-attempt connection acquisition on gateway timeouts"
    keys = source_keys([hit("a.log", log, 0), hit("b-copy.log", copy, 1), hit("c.md", other, 2)])
    assert keys[1] == keys[2] == "a.log" and keys[3] == "c.md"


def test_duplicate_documents_do_not_count_as_two_independent_sources():
    keys = {1: "a.log", 2: "a.log", 3: "rel.md", 4: "old.md", 5: "run.md", 6: "a.log"}  # 1 and 2 merged
    two_copies = rpt(root_cites=(1, 2), evidence=((1,), (2,)))
    assert check(two_copies, keys)[0].confidence == "medium"
    assert check(two_copies)[0].confidence == "high"  # without the merge the two names looked independent
    assert check(rpt(root_cites=(1, 3), evidence=((1,), (3,))), keys)[0].confidence == "high"


def test_distinct_scenario_files_keep_distinct_keys(pipeline):
    ingest_scenario(pipeline)
    hits = []
    for q in load_expected()["questions"]:
        hits += pipeline.search(q["question"], limit=10).hits
    keys = source_keys(hits)
    assert len(hits) > 20 and set(keys.values()) == {h.document_name for h in hits}  # each file is its own key


def test_same_service_documents_remain_independent_a_documented_limitation():
    """A log and release notes of the same service are different kinds of evidence; metadata has no
    service field, so they count as two sources. Retained deliberately (see DEVELOPMENT.md)."""
    keys = source_keys([hit("payment-service.log", "ERROR pool exhausted active=20 idle=0 waiting=37 timeout", 0),
                        hit("release-notes-payment-service.md", "payment-service v2.14.0 retries card authorization three times", 1)])
    assert keys[1] != keys[2]


# ------------------------------------------------ Task 2.2 (e): hypotheses cannot dilute the uncited ratio
def F(kind, cites):
    return Finding(statement="claim", kind=kind, citations=list(cites))


def conf_for(items):
    r = rpt(root_cites=(1, 2))
    return check(r.model_copy(update={"supporting_evidence": items}))[0].confidence


@pytest.mark.parametrize("extra_hypotheses", [0, 1, 2, 6, 20])
def test_hypotheses_cannot_dilute_a_majority_uncited_answer(extra_hypotheses):
    base = [F("fact", [1]), F("fact", [2]), F("fact", []), F("fact", [])]  # 2 of 4 asserted claims uncited
    padding = [F("hypothesis", []) for _ in range(extra_hypotheses)]
    assert conf_for(base + padding) == "medium"


@pytest.mark.parametrize("extra_hypotheses", [0, 3, 20])
def test_hypotheses_do_not_cause_a_cap_either(extra_hypotheses):
    """1 of 4 asserted claims uncited is below 50%: still high, however many hypotheses are listed."""
    items = [F("fact", [1]), F("fact", [2]), F("inference", [3]), F("fact", [])] + [F("hypothesis", [4]) for _ in range(extra_hypotheses)]
    assert conf_for(items) == "high"


def test_exactly_half_of_the_asserted_claims_uncited_triggers_the_cap():
    assert conf_for([F("fact", [1]), F("fact", [2]), F("inference", []), F("fact", [])] + [F("hypothesis", [])] * 5) == "medium"


def test_uncited_inferences_count_as_asserted_claims():
    assert conf_for([F("fact", [1]), F("fact", [2]), F("inference", []), F("inference", []), F("hypothesis", [])]) == "medium"


def test_claims_whose_only_citations_are_invalid_count_as_uncited():
    assert conf_for([F("fact", [1]), F("fact", [2]), F("fact", [90]), F("fact", [91])] + [F("hypothesis", [])] * 4) == "medium"


def test_cited_and_labelled_hypotheses_are_never_counted_as_uncited_claims():
    out, info = check(rpt().model_copy(update={"supporting_evidence": [F("fact", [1]), F("fact", [2]), F("hypothesis", []), F("hypothesis", [])]}))
    assert out.confidence == "high" and not any("downgraded" in w for w in info.warnings)


# ------------------------------------------------ Task 2.2 (f): grouped citation markers in the summary
@pytest.mark.parametrize("summary", ["Pool [1, 2].", "Pool [1,2].", "Pool [1 ,  2].", "Pool [1][2].", "Pool [2]."])
def test_valid_summary_citations_in_any_supported_format_are_accepted(summary):
    out, info = check(rpt(answer_summary=summary))
    assert out.confidence == "high" and info.warnings == [] and info.removed == []


def test_grouped_markers_are_normalised_to_the_standard_format():
    from app.rag.citations import check_citations

    out, _ = check(rpt(answer_summary="Pool exhausted [1, 2] and retries [3,1]."))
    assert out.answer_summary == "Pool exhausted [1][2] and retries [3][1]."
    assert check_citations(out.answer_summary, CITES).ok  # the existing checker understands the cleaned text


@pytest.mark.parametrize("summary", ["Pool [8, 9].", "Pool [40,41,42].", "Pool [9]."])
def test_invalid_grouped_citations_do_not_make_a_summary_look_cited(summary):
    out, info = check(rpt(answer_summary=summary))
    assert out.confidence == "medium" and any("summary itself cites no source" in w for w in info.warnings)
    assert "[" not in out.answer_summary and info.removed  # the fabricated numbers are removed from the text


def test_mixed_valid_and_invalid_group_keeps_only_the_valid_numbers():
    out, info = check(rpt(answer_summary="Pool exhausted [9, 1, 77, 2]."))
    assert out.answer_summary == "Pool exhausted [1][2]."
    assert info.removed == [9, 77] and out.confidence == "high"  # still cited: 1 and 2 are real sources


def test_a_group_with_a_single_valid_number_still_counts_and_a_fully_invalid_group_vanishes():
    out, info = check(rpt(answer_summary="Root cause [1, 9]; also [8, 9]."))
    assert out.answer_summary == "Root cause [1]; also ." and info.removed == [8, 9] and out.confidence == "high"


def test_grouped_markers_are_validated_in_findings_steps_and_conflicts_too():
    r = rpt(conflicting_evidence=["Gateway disagrees [2, 99]"], investigation_steps=[{"action": "Check pool [1, 98]", "citations": [1]}])
    out, info = check(r)
    assert out.conflicting_evidence == ["Gateway disagrees [2]"] and out.investigation_steps[0].action == "Check pool [1]"
    assert info.removed == [98, 99]
