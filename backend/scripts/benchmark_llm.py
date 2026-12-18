"""Benchmark LLM models on identical retrieved evidence (synthetic checkout-outage scenario).

    python scripts/benchmark_llm.py --models gemini-3.8-flash gemini-3.5-flash-lite --out results.json

Retrieval runs ONCE per question through the real pipeline (ingestion -> hybrid -> rerank), and every
model receives byte-identical prompts. Makes real API calls (uses quota). Scoring is mechanical
(keyword groups, citation validity, an "ungrounded token" hallucination proxy); read the raw
outputs in --out as well, the numbers are indicators, not a verdict.
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alembic import command  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.llm.client import GeminiClient, LLMConfigurationError, LLMError  # noqa: E402
from app.rag.answering import SYSTEM_PROMPT, AnswerReport, build_prompt, validate_answer  # noqa: E402
from app.rag.citations import build_citations  # noqa: E402
from app.rag.embeddings import get_embedder  # noqa: E402
from app.rag.pipeline import RagPipeline  # noqa: E402
from app.rag.reranker import get_reranker  # noqa: E402
from app.vectorstore.knowledge_store import KnowledgeStore  # noqa: E402
from app.vectorstore.qdrant_client import get_qdrant_client  # noqa: E402
from tests.conftest import alembic_config, temporary_database  # noqa: E402
from tests.scenario import ingest_scenario, load_expected  # noqa: E402

MARKER = re.compile(r"\[(\d+)\]")
TOKENS = [
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),  # clock times
    re.compile(r"\bv?\d+\.\d+\.\d+\b"),  # versions
    re.compile(r"\b\d{2,}(?:\.\d+)?%?"),  # numbers with 2+ digits
    re.compile(r"\b[a-z]+(?:-[a-z]+)*-(?:service|gateway|cache|server|db)\b"),  # service names
]
RANK = {"insufficient": 0, "low": 1, "medium": 2, "high": 3}


def answer_text(r: AnswerReport) -> str:
    parts = [r.answer_summary, r.probable_root_cause or "", r.confidence_explanation, *r.missing_information]
    parts += [f.statement for f in r.supporting_evidence + r.alternative_explanations]
    parts += [s.action for s in r.investigation_steps + r.remediation_steps]
    return " ".join(parts)


def all_cited_numbers(r: AnswerReport) -> list[int]:
    nums = list(r.root_cause_citations)
    for f in r.supporting_evidence + r.alternative_explanations:
        nums += f.citations
    for s in r.investigation_steps + r.remediation_steps:
        nums += s.citations
    nums += [int(n) for n in MARKER.findall(answer_text(r))]
    return nums


def ungrounded_tokens(text: str, evidence: str) -> list[str]:
    ev, found = evidence.lower(), set()
    for rx in TOKENS:
        for m in rx.findall(text.lower()):
            if m not in ev:
                found.add(m)
    return sorted(found)


def score(q: dict, raw: AnswerReport, cites, evidence: str) -> dict:
    cleaned, info = validate_answer(raw, cites)
    valid = {c.number for c in cites}
    nums = all_cited_numbers(raw)
    by_num = {c.number: c.document_name for c in cites}
    text = answer_text(cleaned).lower()
    cited_docs = {by_num[n] for n in all_cited_numbers(cleaned) if n in by_num}
    out = {
        "status_raw": raw.root_cause_status, "confidence_raw": raw.confidence,
        "root_cause_status": cleaned.root_cause_status, "confidence": cleaned.confidence,
        "citations_total": len(nums), "citations_invalid": sum(1 for n in nums if n not in valid),
        "downgrades": sum("downgraded" in w for w in info.warnings), "warnings": info.warnings,
        "cited_docs": sorted(cited_docs),
        "kinds": {k: sum(1 for f in cleaned.supporting_evidence + cleaned.alternative_explanations if f.kind == k)
                  for k in ("fact", "inference", "hypothesis")},
        "ungrounded_tokens": ungrounded_tokens(answer_text(raw), evidence + " " + q["question"]),
    }
    if "expected_docs_any" in q:
        out["cites_expected_doc"] = bool(cited_docs & set(q["expected_docs_any"]))
    if "keyword_groups" in q:
        hit = [any(k in text for k in g) for g in q["keyword_groups"]]
        out["keyword_groups_hit"], out["keyword_groups_total"] = sum(hit), len(hit)
    if "expected_exact" in q:
        out["exact_facts_found"] = all(x in text for x in q["expected_exact"])
    if q["kind"] == "answerable" and q.get("expect_root_cause"):
        out["root_cause_supported"] = cleaned.root_cause_status == "supported_by_evidence" and bool(cleaned.root_cause_citations)
    if q["kind"] in ("unanswerable", "false_premise"):
        ok = cleaned.root_cause_status not in q.get("forbid_status", [])
        if "max_confidence" in q:
            ok &= cleaned.confidence in q["max_confidence"]
        if "must_mention_any" in q:
            ok &= any(k in text for k in q["must_mention_any"])
        if "must_indicate_not_cause_any" in q:
            ok &= any(k in text for k in q["must_indicate_not_cause_any"])
        out["behaviour_ok"] = ok
    return out


BACKOFF = [3, 6, 12, 20]  # seconds between attempts after a transient failure


def call_model(model: str, prompt: str, thinking_ok: dict, max_attempts: int = 4) -> dict:
    """Real call with up to `max_attempts` tries (client retries disabled so every failure is visible)."""
    log, started = [], time.monotonic()
    attempt = 0
    while attempt < max_attempts:
        settings.llm_thinking_level = "LOW" if thinking_ok.get(model, True) else ""
        t0 = time.monotonic()
        try:
            report = GeminiClient(model=model, max_retries=0).generate_structured(SYSTEM_PROMPT, prompt, AnswerReport)
            log.append({"ok": True, "seconds": round(time.monotonic() - t0, 1), "error": None})
            return {"ok": True, "latency": time.monotonic() - t0, "total_latency": time.monotonic() - started,
                    "attempts": attempt + 1, "attempt_log": log, "errors": [e["error"] for e in log if e["error"]], "report": report}
        except LLMConfigurationError as exc:
            log.append({"ok": False, "seconds": round(time.monotonic() - t0, 1), "error": f"{type(exc).__name__}: {exc}"})
            if "THINKING" in str(exc).upper() and thinking_ok.get(model, True):
                thinking_ok[model] = False  # model rejects the thinking level: retry without it (not counted)
                continue
            break  # auth / model-not-found: retrying cannot help
        except LLMError as exc:
            log.append({"ok": False, "seconds": round(time.monotonic() - t0, 1), "error": f"{type(exc).__name__}: {exc}"})
        attempt += 1
        if attempt < max_attempts:
            time.sleep(BACKOFF[min(attempt - 1, len(BACKOFF) - 1)])
    return {"ok": False, "latency": None, "total_latency": time.monotonic() - started, "attempts": attempt,
            "attempt_log": log, "errors": [e["error"] for e in log if e["error"]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="question ids to run")
    ap.add_argument("--limit", type=int, default=6, help="retrieved chunks per question (production default 6)")
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=75.0, help="per-call timeout seconds")
    args = ap.parse_args()

    settings.upload_dir = tempfile.mkdtemp()
    settings.llm_timeout_seconds = args.timeout
    coll = f"bench_{uuid.uuid4().hex[:6]}"
    results = {"models": args.models, "limit": args.limit, "availability": {}, "runs": []}
    thinking_ok: dict[str, bool] = {}
    with temporary_database() as url:
        command.upgrade(alembic_config(url), "head")
        sf = sessionmaker(bind=create_engine(url), expire_on_commit=False)
        pipe = RagPipeline(KnowledgeStore(collection=coll, embedder=get_embedder()), get_reranker(), sf)
        try:
            ingest_scenario(pipe)
            print(f"ingested scenario: {pipe.store.count()} chunks", flush=True)

            for m in args.models:  # real-call availability probe (not the model list)
                r = call_model(m, "<sources>\n[1] x.md (p.1)\nThe pool was exhausted.\n</sources>\n\n<question>\nWhat happened?\n</question>", thinking_ok, args.attempts)
                results["availability"][m] = {"callable": r["ok"], "latency": r["latency"], "errors": r["errors"],
                                              "thinking_level_supported": thinking_ok.get(m, True)}
                print(f"probe {m}: {'OK' if r['ok'] else 'FAILED'} {r['latency'] and round(r['latency'], 1)}s {r['errors']}", flush=True)

            questions = [q for q in load_expected()["questions"] if not args.only or q["id"] in args.only]
            for qi, q in enumerate(questions):
                res = pipe.search(q["question"], limit=args.limit, mode="hybrid", rerank=True)
                cites = build_citations(res.hits)
                prompt = build_prompt(q["question"], res.hits)
                evidence = " ".join(h.text for h in res.hits)
                order = args.models if qi % 2 == 0 else list(reversed(args.models))  # alternate to share load drift
                for rep in range(args.reps):
                    for m in order:
                        call = call_model(m, prompt, thinking_ok, args.attempts)
                        row = {"question": q["id"], "model": m, "rep": rep, "ok": call["ok"], "latency": call["latency"],
                               "total_latency": call["total_latency"], "attempts": call["attempts"], "errors": call["errors"],
                               "attempt_log": call["attempt_log"], "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                               "retrieved": [f"[{c.number}] {c.document_name}" for c in cites]}
                        if call["ok"]:
                            row["score"] = score(q, call["report"], cites, evidence)
                            row["answer"] = call["report"].model_dump()
                        results["runs"].append(row)
                        print(f"{q['id']:22s} {m:24s} ok={call['ok']} {call['latency'] and round(call['latency'], 1)}s attempts={call['attempts']}", flush=True)
                        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        finally:
            get_qdrant_client().delete_collection(coll)

    # ------------------------------------------------------------ summary
    print("\n==== SUMMARY ====")
    for m in args.models:
        rows = [r for r in results["runs"] if r["model"] == m]
        ok = [r for r in rows if r["ok"]]
        lat = [r["latency"] for r in ok]
        sc = [r["score"] for r in ok]
        tot_c = sum(s["citations_total"] for s in sc) or 1
        kg = [s["keyword_groups_hit"] / s["keyword_groups_total"] for s in sc if "keyword_groups_total" in s]
        beh = [s["behaviour_ok"] for s in sc if "behaviour_ok" in s]
        n_att = sum(len(r["attempt_log"]) for r in rows)
        n_ok_att = sum(1 for r in rows for e in r["attempt_log"] if e["ok"])
        print(f"{m}: questions answered {len(ok)}/{len(rows)} | attempts {n_att} ({n_ok_att} ok = {n_ok_att / max(n_att, 1):.0%}) | "
              f"latency median {statistics.median(lat):.1f}s mean {statistics.mean(lat):.1f}s max {max(lat):.1f}s | "
              f"invalid citations {sum(s['citations_invalid'] for s in sc)}/{tot_c} | "
              f"keyword coverage {statistics.mean(kg):.2f} | ungrounded tokens {sum(len(s['ungrounded_tokens']) for s in sc)} | "
              f"downgrades {sum(s['downgrades'] for s in sc)} | behaviour_ok {sum(beh)}/{len(beh)}" if ok else f"{m}: no successful calls")
    print(f"raw results: {args.out}")


if __name__ == "__main__":
    main()
