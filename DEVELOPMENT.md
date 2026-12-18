# Development Log

Tracks implemented features, pending work, known issues and next steps.
Spec: [`PROJECT_PROMPT.md`](PROJECT_PROMPT.md).

## Phase 1: Foundation

| Item | Status | Notes |
|---|---|---|
| Project structure | Done | `backend/`, `frontend/`, root `docker-compose.yml` |
| Environment configuration | Done | `backend/.env.example`, typed settings in `app/core/config.py` |
| FastAPI setup | Done | `/health`, Swagger at `/docs`, central logging |
| PostgreSQL setup | Done | Docker service; SQLAlchemy engine/session in `app/db/session.py` (first table added in Phase 2) |
| Qdrant integration | Done | Docker service; lazy client in `app/vectorstore/qdrant_client.py`; no collections yet |
| React setup | Done | Vite + React 19 + Tailwind CSS v4 (placeholder page only) |

### Verified
- Backend tests: 9 passed against live PostgreSQL and Qdrant containers.
- `/health` reports `postgres: up`, `qdrant: up`.
- Frontend: `npm run lint` clean, `npm run build` succeeds.
- Frontend and backend start independently; through the Vite `/api` proxy they work together.

## Phase 2: Core RAG

### Storage architecture

| Store | Owns | Notes |
|---|---|---|
| PostgreSQL | `documents` table: id (UUID, permanent), sanitised `filename` (UNIQUE), original filename, `content_hash`, relative `storage_path`, size, MIME type, `status` (`ready`/`deleting`), `version`, `revision_id`, page/chunk counts, timestamps | Source of truth for document existence and lifecycle. No vectors, no file contents. Schema managed by Alembic (`backend/migrations`) |
| Qdrant | Vectors + chunk payload (text, page, section, metadata) tagged `document_id` + `revision_id` | Search layer only; not a registry |
| Filesystem | Originals at `uploads/<document_id>/<revision_id>/<filename>` | Referenced by `storage_path` |

Decisions: filename is the uniqueness key (a single global namespace for now; becomes `(owner_id, filename)` when users exist). The content hash is an indexed column, not the identity, so same-name replacement works. Same content under a *different* name returns the existing document instead of ingesting a second copy. Only the current version is kept (no history table).

### Components

| Item | Status | Notes |
|---|---|---|
| Text extraction | Done | `app/rag/extraction.py`: PDF (pypdf), TXT, MD; cleaning; clear errors for empty/scanned/encrypted files |
| Chunking | Done | `app/rag/chunking.py`: recursive splitter (800 chars, 120 overlap), never crosses pages, carries page number and section heading |
| Embeddings | Done | `app/rag/embeddings.py`: sentence-transformers, lazy load, normalised vectors, BGE query prefix. Model/dimension/batch size via `EMBEDDING_*` settings; dimension checked against the loaded model |
| Qdrant store | Done | `app/vectorstore/knowledge_store.py`: cosine collection sized from config (384), refuses a mismatched collection, race-safe creation, revision-scoped add/delete, dense search with filters |
| BM25 keyword search | Done | `app/rag/bm25.py`: identifier-aware tokenizer; rebuilds when the store changes; Qdrant failures surface as `VectorStoreError` |
| Hybrid search | Done | `app/rag/hybrid.py`: dense + BM25 merged with Reciprocal Rank Fusion (k=60) |
| Reranking | Done | `app/rag/reranker.py`: `cross-encoder/ms-marco-MiniLM-L-6-v2` via `RERANKER_MODEL` |
| Citations | Done | `app/rag/citations.py`: numbered `[n]` citations, LLM context block, `check_citations` flags never-retrieved markers |
| Document registry | Done | `app/db/models.py` + Alembic migration `0001` |
| Pipeline | Done | `app/rag/pipeline.py`: safe create / replace / delete, `reconcile()`, search |
| API | Done | `app/api/rag.py`: `POST/GET/DELETE /documents`, `POST /search` |
| Maintenance | Done | `python -m app.maintenance reconcile` |
| LLM client | Done | `app/llm/client.py`: `GeminiClient` over `google-genai` (structured JSON output, timeout, bounded retries with backoff + jitter for transient failures only); errors become `LLMConfigurationError`/`RateLimit`/`Timeout`/`Provider`; key scrubbed from messages and logs. Provider/model via `LLM_PROVIDER`/`LLM_MODEL` |
| Answer generation | Done | `app/rag/answering.py`: reuses `RagPipeline.search`; grounded system prompt; `AnswerReport` schema (summary, root cause + status, evidence, alternatives, investigation, remediation, confidence + explanation, missing information); server-side validation of citations/labels/confidence; no LLM call when nothing is retrieved |
| `/ask` endpoint | Done | `app/api/ask.py`; errors map to 503/429/504/502 |

### Lifecycle (no cross-store atomicity is claimed)

- **Create/replace:** write file under a fresh `revision_id` path -> extract/chunk/embed -> store chunks -> lock row + version check + switch pointer (**commit point**) -> delete old chunks and file. Failure before the commit deletes only this request's resources (and never a file a PostgreSQL row references); the old version stays live. Failure after the commit leaves unreferenced leftovers that `reconcile` removes. Concurrent change -> `409`, rolled back.
- **Delete:** mark `deleting` -> delete chunks -> delete `uploads/<id>/` -> delete row. Any failure keeps the row visible as `deleting`; repeating the request (or `reconcile`) finishes it.
- **Search:** `pipeline.search` fetches the `revision_id` of every `ready` document and passes it as an allow-list to dense/BM25/hybrid retrieval, so a new revision is invisible until the PostgreSQL commit and the old one is invisible right after it. Citation metadata is unchanged (`SearchHit` gains a `revision_id` field).
- **reconcile:** finishes stuck deletions, deletes unreferenced chunks and files older than a grace period, reports documents whose chunks are missing from Qdrant.

### Gemini integration

- **Flow:** `/ask` -> `AnswerGenerator` -> `RagPipeline.search` (hybrid + rerank + active revisions) -> numbered sources in `<sources>` tags -> `GeminiClient.generate_structured` -> `validate_answer` -> `AskResponse`. See README ("Answer generation with Gemini") for setup, variables and a real response example.
- **Model:** `gemini-3.8-flash` (verified callable with the configured key). Observations while integrating: the model list includes models that are not callable (`gemini-2.5-flash` returned 404 "no longer available to new users"); `gemini-3.8-flash` showed variable latency (10-60 s for small prompts, and one genuine 503 "high demand"), while single samples of `gemini-3.5-flash` took ~5 s and the `-flash-lite` models ~2 s. Switching is a one-line `LLM_MODEL` change; I kept 3.8 as requested.
- **Grounding is enforced in code, not only in the prompt:** invalid `[n]` removed and reported, uncited "facts" downgraded to hypotheses, uncited root cause shown as hypothesis, confidence forced to `insufficient` without valid cited evidence and capped at `medium` for a single source.
- **Env vars added:** `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` (default now 3), `LLM_RETRY_BASE_DELAY_SECONDS`, `LLM_RETRY_MAX_DELAY_SECONDS`, `LLM_TEMPERATURE`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_THINKING_LEVEL` (all optional); `LLM_MODEL` default changed to `gemini-3.8-flash`.
- **Live tests:** `tests/test_llm_live.py` (4) make real Gemini calls and are opt-in (`RUN_LIVE_LLM_TESTS=1`) because each takes 10-60 s and uses quota: structured round-trip, bogus key -> configuration error, end-to-end grounded answer, unanswerable question not given a confirmed cause.

### Model benchmark: `gemini-3.8-flash` vs `gemini-3.5-flash-lite` (2026-12-09)

Method: `backend/scripts/benchmark_llm.py`. The synthetic checkout-outage scenario (`tests/data/checkout_outage`, 10 documents, 33 chunks) is ingested through the real pipeline; retrieval (hybrid + rerank, top 6) runs once per question, and both models receive **byte-identical prompts** (verified by prompt hash). Seven questions (root cause, affected services, trigger, remediation, not-in-documents, false premise, exact fact). Scoring is mechanical (keyword groups, citation validity, an ungrounded-token hallucination proxy) **plus manual reading of the answers**. One answer per question and model, so these are indications, not statistics.

| | `gemini-3.8-flash` | `gemini-3.5-flash-lite` |
|---|---|---|
| Callable with our key (real call, not the model list) | Yes, but see quota | Yes |
| Questions answered | 6/7 (q3 never completed) | 7/7 |
| Successful attempts / all attempts | 6/34 (18%): 14x HTTP 429 quota, 10x 503 overloaded, 4x timeout | 11/31 (35%): 20x 503 overloaded |
| Latency of successful calls | median ~24 s, 6.5-53 s | median 3.2 s, 2.1-4.0 s |
| Structured JSON valid | 6/6 answered | 7/7 answered |
| Invalid / non-existent citations | 0 of 183 | 0 of 137 |
| Invented content (tokens absent from every document) | none | none |
| q5 (not in documents) and q6 (false premise) handled correctly | 2/2 | 2/2 |
| q7 exact fact (37 waiting) | correct | correct (1 of 5 later live runs missed it) |
| q1 root cause (pool exhaustion after v2.14.0 retry change) | Yes, 4/4 keyword groups; named the **leak as a hypothesis**, listed code review / DB metrics as missing | Yes at the proximate level, 3/4 (never mentions a leak); no alternatives, no missing information |
| Confidence on q1 | `high` (arguably overconfident) | `high` (overconfident) |
| **Grounding failure** | none observed | **q3: confidently attributed the incident to release 5.8.0 from the 2025 *historical* report** (`supported_by_evidence`, `high`), ignoring the v2.14.0 release notes that were retrieved |

**Quota (the decisive operational finding):** the configured key is on the Gemini **Free Tier**, where `gemini-3.8-flash` allows **20 requests per day per model** (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`). Our own development and testing used it up (retry attempts appear to count), after which every call returned 429 with "retry in ~22 h". `gemini-3.5-flash-lite` served 31 attempts plus several live tests without reaching a limit, so its cap on this tier is higher (the exact limit is not exposed by the API). Both models frequently returned HTTP 503 "overloaded / high demand" (65% of all lite attempts; half of the 3.8 attempts that were not already rejected for quota, plus 4 timeouts), so one retry is not enough in practice.

**Recommendation:** do **not** change the default yet: lite does not meet "performs adequately" for investigation work (a confident wrong attribution, no hypotheses or alternatives, over-confidence), and `gemini-3.8-flash` could not be re-tested today (q3 unanswered, quota exhausted). Practical plan: (1) keep `gemini-3.8-flash` as the default but enable billing (paid tier) before relying on it; the free tier cannot support interactive use; (2) on the free tier use `LLM_MODEL=gemini-3.5-flash-lite` in `.env` for development and treat its answers as lower-trust; (3) re-run `scripts/benchmark_llm.py` for both models after the quota resets, with several repetitions per question; (4) raise `LLM_MAX_RETRIES` (default 1) to about 3-4 and use exponential backoff; (5) before trusting any model, add a prompt rule that past-incident documents are historical context, not the current incident, and calibrate confidence (neither model should say `high` while the cause is unverified).

### Historical-incident confusion (fix)

**Cause:** every retrieved chunk reached the model with the same `[n] name (page)` header, and the system prompt did not say sources can describe *different* incidents. In the benchmark the 2025 post-mortem (release 5.8.0, `Status: resolved`) outranked the current release notes (v2.14.0) for the "what was deployed?" question, and the model blamed 5.8.0 with `high` confidence.

**Fix (prompt + one validation rule; retrieval and the `[n]` citation format are unchanged):**
- `classify_source()` tags each source `current` (logs, metrics, events, release notes), `historical` (names like `incident-report`/`postmortem`/`INC-123`, or text saying "past incident") or `reference` (runbook, architecture, README). The prompt adds a `type:` line under each `[n]` header.
- New system-prompt rules: historical incidents are context and hypothesis sources, never proof of the current cause; do not attribute their release/version/cause to the current incident without independent current evidence; prefer current timestamps, versions, logs and metrics; explain conflicts explicitly; say a statement is about the past incident.
- `validate_answer(..., roles)`: a root cause marked `supported_by_evidence` whose citations are all historical/reference is shown as `hypothesis` with a warning. Citations are kept, only the standing changes.
- Measured: the same q3 question on `gemini-3.5-flash-lite` now names v2.14.0 as the trigger, marks the cause `hypothesis` and presents 5.8.0 as the past incident (live regression test passed 3/3).
- Limits: classification is heuristic (file name, or "past incident" wording in the chunk text; a later chunk of an oddly named historical file may be tagged `current`); the prompt rules are not enforced for conflicts (only the all-historical root-cause case is checked in code); a model can still call a historical fact "fact", which is allowed when the statement is about the past incident.

### Gemini retry handling (Task 3)

**Verified against the installed SDK (`google-genai` 3.8.0) and a real error:** `APIError` exposes `code`, `status`, `message`, `details` (the parsed JSON body) and `response` (an `httpx.Response`). A real free-tier 429 carries `error.details[]` with `google.rpc.QuotaFailure` (`violations[].quotaId`, e.g. `GenerateRequestsPerDayPerProjectPerModel-FreeTier`), `google.rpc.RetryInfo` (`retryDelay: "33563s"`) and `Help`; it had **no `Retry-After` HTTP header**. Its message always says "check your plan and billing details", so that phrase is not evidence of a billing problem. An invalid key is a 400 `INVALID_ARGUMENT` ("API key not valid") with `ErrorInfo`.

| Failure | Behaviour |
|---|---|
| 503, 504, timeouts | retry |
| 429 identified as a temporary limit (quotaId contains `PerMinute`/`PerSecond`, or a `RetryInfo`/`Retry-After` hint within the maximum delay) | retry, bounded |
| 429 daily quota (quotaId contains `PerDay`, or "per day"/"daily" in the message) | no retry, even if the hint looks short |
| 429 billing/credits (`ErrorInfo.reason` such as `BILLING_DISABLED`, or specific wording like "billing is not enabled", "prepayment", "credits depleted") | no retry |
| 429 that cannot be classified (no details) | no retry (fail safe) |
| Any provider wait (header or `RetryInfo`) longer than `LLM_RETRY_MAX_DELAY_SECONDS` | no retry; the wait is reported (`Retry-After` header on the API response) instead of retrying early |
| 401/403, 400 (invalid key or request), 404, other 4xx/5xx, unexpected exceptions, unparsable output | no retry |

**Algorithm:** at most `LLM_MAX_RETRIES` retries (default 3, so 4 attempts); never unbounded. Delay before retry *n* (0-based): `cap = min(max_delay, base * 2^n)`, `delay = cap/2 + random()*cap/2` ("equal jitter": spreads clients without collapsing to zero). A provider hint is a minimum: `delay = max(delay, hint + small jitter)`. The result is always clamped to `LLM_RETRY_MAX_DELAY_SECONDS` (default 30 s, base 1 s). `Retry-After` accepts delta-seconds or an HTTP-date (past date = 0); invalid, negative or non-finite values are ignored and the exponential backoff is used, then `RetryInfo.retryDelay` is tried.

**Reporting:** each retry logs model, error class, classification, attempt *k of n* and the delay; never the key, prompt or provider message. The final error keeps `status_code`, `attempts`, `classification` and `retry_after_seconds`, the message says "Gave up after N attempts", and `/ask` maps it to 429/502/504 with a clean `detail` (no stack trace) plus a `Retry-After` header when the provider gave a wait.

**Limitations:** quota classification relies on provider fields (`quotaId`, `ErrorInfo.reason`) whose exact values were only observed for the free-tier daily quota; billing/credit detection is best effort (wording and reasons not observed from a real billing error), and anything unrecognised fails safe (not retried). Retries happen in the request thread (`time.sleep`), so a worst case of 3 retries with a 120 s timeout each can hold a request for several minutes. There is no shared rate limiter or circuit breaker across requests. Parse failures of the model's JSON are not retried.

### Confidence and evidence validation (Task 2)

**Weaknesses before:** `high` was only capped when fewer than 2 *citation numbers* were cited (two chunks of one file counted as two sources); historical-only or reference-only support kept its confidence; a `hypothesis` root cause or listed missing evidence or conflicts did not lower it; uncited `inference` findings stayed inferences; a generic runbook line could be labelled a `fact` about this incident. Citation validation only proves a `[n]` exists in the retrieved set, **not** that the source supports the sentence.

**Now (`validate_answer`, applied after the model answers; the model's confidence is only ever lowered):**
| Condition | Result |
|---|---|
| No valid citation anywhere | `insufficient` |
| Fewer than 2 cited sources | at most `medium` |
| Root cause supported only by historical/reference sources (no current-incident source) | status `hypothesis`, at most `low` |
| Root cause supported by only one current *document* (several chunks of one file count once) | at most `medium` |
| Root cause status is `hypothesis` | at most `medium` |
| `missing_information` listed | at most `medium` |
| `conflicting_evidence` listed (new additive field; the model fills it) | one level lower, not below `low` |
| `high` | only with 2+ independent current documents, nothing missing, no conflicts |
Findings: `fact`/`inference` without a valid citation becomes `hypothesis`; a supporting-evidence `fact` that cites only reference documentation becomes `inference`; hypotheses count as no support. Every adjustment adds a warning and a note to `confidence_explanation`.

Source-role rules (document independence, current-evidence requirement, missing evidence) apply when roles are supplied, i.e. always through `/ask`; calling `validate_answer` without roles keeps the earlier per-citation behaviour. Task 1's historical-only test was tightened from `medium` to `low`.

**Task 2.1 - safeguards that do not trust the model's lists** (still structural, not semantic):
- `high` for a supported root cause also needs at least one **fact** that cites a current-incident document (inferences alone are capped at `medium`).
- If at least half of the *asserted* supporting claims (labelled fact or inference; hypotheses are excluded from the count, so listing more hypotheses cannot dilute it) have no valid citation, `medium` at most.
- If the answer summary itself carries no valid citation, `medium` at most. Markers may be `[1]`, `[1][2]`, `[1, 2]` or `[1,2]`; each number is validated against the retrieved sources, invalid numbers are removed, and grouped markers are rewritten as `[1][2]` in the returned text.
- Source independence: chunks of *different* documents with near-identical text (5-word shingles, Jaccard >= 0.8) count as one source (`source_keys`). Verified not to merge any of the ten distinct scenario files.

**What cannot be checked deterministically, and why:**
- *Completeness* ("is evidence missing?"): it needs knowledge of what a correct diagnosis requires. Document counts, statuses, citation coverage and source types only show that an answer looks thin, never that it is complete. Retrieval scores were not used: they are rank-fusion or cross-encoder values with no calibrated meaning across search modes. Text-matching phrases like "unverified" in the explanation was rejected as fragile; the structured `root_cause_status` is used instead. So a model that reports nothing missing can still reach `high` when two current documents with direct facts, a cited summary and a supported status are present.
- *Same-system independence*: chunk metadata has only file name, page, section and file info; there is no service/system/source-kind field and no ingestion-time source group. Guessing from file names would merge a service's log, metrics and release notes, which are different kinds of evidence, so two documents about one service count as two sources. Byte-identical duplicates are already rejected at upload. A real fix needs a source/service field at ingestion (a schema change), which was out of scope.

**Limits:** conflict detection depends on the model reporting `conflicting_evidence`; "independent" means different, non-near-duplicate documents; a model can cite a real, irrelevant source and pass every check; `missing_information` is model-written, so a model that lists nothing is not penalised beyond the structural checks above.

### End-to-end scenario: synthetic checkout outage

`tests/data/checkout_outage/` (all synthetic, ground truth in `expected.json`): service logs (payment, checkout, api-gateway), a Postgres activity snapshot, pool metrics, platform events (with red herrings: a Redis blip, a disk warning, a slow external card gateway), a release record, an architecture overview, a troubleshooting runbook and a past, similar incident. No file states this incident's root cause. Ground truth: a connection leak on the retry path introduced in payment-service v2.14.0 exhausted the pool.

- **Retrieval (default suite, no LLM):** all 10 files ingest (including `.log`); the expected evidence is in the top 6 for every answerable question. But for the root-cause question the decisive evidence (17 `idle in transaction` sessions, pool-growth metrics) is **not retrieved even with limit 10**, because the question does not resemble those documents.
- **Live run with `gemini-3.5-flash-lite`** (3.8 quota exhausted; environment override, `.env` untouched): proximate root cause identified and cited (pass); unrelated Redis event not blamed (pass); out-of-corpus Kafka question answered "insufficient" (pass); exact fact (pass, one flaky miss in 5 runs). **Not achieved:** the underlying leak (retrieval gap, marked xfail) and separating facts from hypotheses (lite labels everything `fact`; marked xfail for lite models).
- **Conclusion:** the pipeline ingests, retrieves, reranks, cites and refuses to over-claim on unanswerable questions, but a single retrieval pass cannot reach the true root cause here. That is exactly what the Phase 3 LangGraph workflow is for (retrieve, notice pool exhaustion, retrieve the runbook diagnosis and the DB snapshot, correlate).

### API changes (this iteration)

- `document_id` is now a UUID (was a content hash). Existing fields are unchanged; `GET/POST /documents` additionally return `status`, `version`, `content_hash`, `file_size`, `mime_type`, `created_at`, `updated_at`, and `POST` returns `outcome`.
- `POST /documents` returns `200` (not `201`) for `replaced`/`unchanged`/`duplicate_content`, `409` on a concurrent conflict, `503` if PostgreSQL is unreachable or not migrated.
- `DELETE` now returns `404` for unknown ids and `503`/`500` (not silent success) if cleanup fails.
- `BM25` search returns `503` (was `500`) when Qdrant is down.

### Review issues resolved

1. Delete left the uploaded file behind -> files are removed with the document.
2. A failed re-upload could delete a stored file -> unique per-attempt paths + cleanup only of what the attempt created + guard against deleting referenced files.
3. Same-name edited document duplicated -> replaced by a new version.
4. BM25 returned 500 when Qdrant was down -> 503.
5. Unused imports removed (`pyflakes` clean).

Also found by the new tests: concurrent first uploads raced when creating the Qdrant collection (fixed).

### Tests (see counts below; earlier: 204 passed + 10 opt-in live Gemini tests, against live PostgreSQL and Qdrant, real models)

`test_scenario_retrieval.py` (9: synthetic outage through real ingestion + hybrid + rerank), `test_scenario_live.py` (6 opt-in: end-to-end with real Gemini; 2 expected-failure markers documented above), `test_answering.py` (38: validation rules, prompt/evidence propagation, API schema and error mapping), `test_llm_client.py` (26: mocked SDK, error translation, retries, key never leaked), `test_llm_live.py` (4, opt-in), `test_documents.py` (41: lifecycle, failure injection, concurrency, reconcile, active-revision filtering), `test_rag_api.py` (21), `test_migrations.py` (2), `test_knowledge_store.py` (13), `test_hybrid.py` (10), `test_embeddings.py` (9), `test_reranker.py` (9), `test_rag_ingestion.py` (8), `test_config.py` (6), `test_citations.py` (5), `test_services.py` (2), `test_health.py` (1). PostgreSQL tests run on a throwaway database built by the migrations (the dev database is untouched); Qdrant tests use temporary collections and upload directories. They skip if the services are down.

## Pending

- **Phase 2:** complete apart from decisions about the default model and retry settings (see the benchmark above).
- **Phase 3:** log parsing, incident classification, LangGraph workflow, root cause analysis, recommendations.
- **Phase 4:** dashboard pages, upload center, incident history, analytics, investigation reports.
- **Phase 5:** RAGAS evaluation, 5+ controlled incident scenarios, backend/frontend Dockerfiles, deployment.
- Optional: Neo4j knowledge graph (after the core RAG pipeline works).

## Known issues / caveats

- Uploads are processed synchronously inside the request (seconds for small docs); move to a background task/queue for large files. The `status` column only has `ready`/`deleting` for now; a `processing` state arrives with async ingestion.
- Replacement is not atomic across stores, but search is isolated from it: every search resolves the active `revision_id`s from PostgreSQL (`RagPipeline.active_revision_ids`) and filters dense (Qdrant `MatchAny` on `revision_id`), BM25 and hybrid results to them. Failures after the commit can leave unreferenced chunks/files (never returned by search) until `python -m app.maintenance reconcile` runs (nothing schedules it yet).
- The active-revision allow-list is sent to Qdrant as one `MatchAny` list per search; fine for thousands of documents, revisit (e.g. an `active` payload flag) at much larger scale. BM25 document-frequency statistics still include stale chunks, which can very slightly affect keyword ordering.
- Concurrent uploads of the same filename both do the embedding work; the loser is rolled back with `409`.
- Only the current version of a document is kept (no version history).
- Filenames are one global namespace (no owners yet). Names that differ only after sanitisation (e.g. `a b.md` vs `a_b.md`) are distinct, but `../x.md` and `x.md` are the same document.
- BM25 matches by term overlap and uses BM25 scores only for ordering (rank-bm25 gives IDF 0 to terms in exactly half the chunks; found and fixed by a test).
- Reranker scores are raw logits (unbounded), comparable only within one query.
- No auth on the API yet.
- BM25 index is in-process: it rebuilds on writes made by this process and on chunk-count changes, but a same-size content change made by another process is not detected. It also loads all chunks into memory (fine for thousands, not millions).
- `qdrant/qdrant:latest` is unpinned in `docker-compose.yml`; pin a version before deployment.
- `requirements.txt` uses lower bounds, not exact pins; add a lockfile before deployment.
- pytest shows a Starlette deprecation warning about `httpx` in `TestClient`; harmless for now.
- uvicorn's own log lines use a different format from the app's logs (`INFO:` vs. timestamped).
- `/ask` is slow and variable (often 10-60 s with `gemini-3.8-flash`); each request is synchronous and blocks a worker thread. No streaming, caching or rate limiting yet, and no conversation memory (each question is independent; follow-ups arrive with the AI Assistant page).
- Answer quality depends on retrieval: the LLM only sees the top `limit` chunks, so an answer can miss evidence that was not retrieved. The reranker returns the top chunks even when none is relevant; the model is relied on (and validated) to say so.
- Server-side checks verify that citation *numbers* exist and are used consistently, not that a cited passage truly supports the claim (semantic faithfulness is Phase 5 evaluation work with RAGAS).
- Gemini **Free Tier** quotas make `gemini-3.8-flash` unusable beyond about 20 requests per day, and 503 "overloaded" responses are frequent on both models tested (see the benchmark).
- Single-pass retrieval can miss decisive diagnostic evidence (Phase 3 iterative retrieval); models can conflate a retrieved *historical* incident with the current one and state `high` confidence for unverified causes.
- `.log` files are read as plain text (no structured parsing until Phase 3). Stored MIME types come from an explicit per-extension map, not the OS database.
- Only the Gemini provider is implemented (`LLM_PROVIDER=openai` returns a clear 503). Gemini calls send the question and the retrieved document text to Google; do not upload data you are not allowed to send to that API.
- Document and log text is untrusted: the prompt tells the model to ignore instructions inside sources, which reduces but cannot eliminate prompt-injection risk. No actions are ever taken from model output.
- Backend and frontend are not containerised yet; Docker Compose runs only PostgreSQL and Qdrant.
- Backend health checks can take up to ~5 s each when a dependency is down (connection timeouts).

## Next steps

1. Decide the LLM model/billing question and retry defaults (see the benchmark).
2. Phase 3: log parsing, then the LangGraph workflow, including iterative retrieval so root-cause questions can reach diagnostic evidence.
