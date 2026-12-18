# Synthetic incident: checkout outage (2026-03-14)

**Everything in this folder is synthetic**, written for testing. No real company, system or
incident is described. It is a controlled scenario with a known ground truth (`expected.json`)
used to test the ingestion -> hybrid retrieval -> reranking -> LLM flow.

The files are the kind of material an investigator would upload: service logs, a monitoring
export, a database snapshot, platform events, a release record, an architecture overview, a
troubleshooting runbook and a report on an older, similar incident. No file states the root
cause of this incident; it has to be inferred by combining them.

Logs are *excerpts*: routine lines are omitted, so counts in a log excerpt do not add up to the
pool statistics in `metrics-payment-pool.txt`. This README is not ingested.

## Ground truth (see expected.json)
Release v2.14.0 of payment-service (13:42 UTC) added authorization retries and changed how
database connections are obtained per attempt. From 14:09, upstream card-gateway timeouts
triggered retries; each retry attempt acquired a connection that was never released (normal
first attempts log both "acquired" and "released"). Active connections climbed from about 6
to the maximum of 20, the pool was exhausted at about 14:20, payment-service requests timed
out waiting for a connection (14:21:07), checkout-service calls to it timed out and its
circuit breaker opened, and /api/checkout returned 5xx. PostgreSQL itself was healthy
(17 of payment_user's sessions idle in transaction, CPU 9 percent), the Redis blip and disk
warning are unrelated, and inventory-service and /api/catalog were unaffected. The card-gateway
slowness was the trigger that exercised the retry path, not the root cause.
