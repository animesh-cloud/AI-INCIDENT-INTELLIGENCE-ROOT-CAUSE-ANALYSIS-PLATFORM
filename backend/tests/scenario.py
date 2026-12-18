"""Helpers for the synthetic checkout-outage scenario (tests/data/checkout_outage)."""

import json
from pathlib import Path

SCENARIO_DIR = Path(__file__).parent / "data" / "checkout_outage"


def load_expected() -> dict:
    return json.loads((SCENARIO_DIR / "expected.json").read_text(encoding="utf-8"))


def scenario_files() -> list[Path]:
    skip = set(load_expected()["ingest_exclude"])
    return sorted(p for p in SCENARIO_DIR.iterdir() if p.is_file() and p.name not in skip)


def ingest_scenario(pipeline) -> dict[str, object]:
    """Ingest every scenario file through the real pipeline; returns {filename: Document}."""
    return {p.name: pipeline.ingest_bytes(p.name, p.read_bytes()).document for p in scenario_files()}


def question(qid: str) -> dict:
    return next(q for q in load_expected()["questions"] if q["id"] == qid)


def answer_text(answer) -> str:
    """All human-readable text of an AnswerReport (dict or model), lower-cased."""
    a = answer if isinstance(answer, dict) else answer.model_dump()
    parts = [a["answer_summary"], a.get("probable_root_cause") or "", a["confidence_explanation"], *a["missing_information"]]
    parts += [f["statement"] for f in a["supporting_evidence"] + a["alternative_explanations"]]
    parts += [s["action"] for s in a["investigation_steps"] + a["remediation_steps"]]
    return " ".join(parts).lower()


def keyword_groups_hit(q: dict, text: str) -> list[bool]:
    """For each keyword group in the question's rubric: does the text contain any of its synonyms?"""
    return [any(k in text for k in group) for group in q["keyword_groups"]]
