# Runbook: Database Connection Pool Problems

## Symptoms
A service logs "Connection is not available, request timed out" and its request latency
rises. Callers of that service then see timeouts or 504 responses.

## Diagnosis
1. Compare active and total connections in the pool statistics. Active equal to the maximum
   with waiting requests means the pool is exhausted.
2. Check the database for sessions in the state "idle in transaction" belonging to the
   service. Many long-lived idle in transaction sessions suggest that application code is
   not releasing connections.
3. Check the database itself. High CPU, slow queries or a total connection count near
   max_connections point to database overload instead of a pool problem.
4. Check what was deployed shortly before the problem started. Changes to data access code
   are a common source of connection leaks.

## Remediation
- To restore service quickly, restart the affected service instances to reset the pool.
  This is temporary if the cause is a leak.
- If a recent release changed data access code, roll back to the previous release.
- Fix connection leaks by always releasing connections in a finally block or by using
  try-with-resources, including in retry and error paths.
- Do not simply raise the maximum pool size: a leak will exhaust a larger pool as well.

## Prevention
Alert on pool utilisation above 80 percent and on idle in transaction sessions older than
five minutes.
