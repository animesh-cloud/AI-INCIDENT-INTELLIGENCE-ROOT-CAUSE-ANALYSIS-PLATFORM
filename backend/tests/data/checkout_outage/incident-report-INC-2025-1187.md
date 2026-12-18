# Incident report INC-2025-1187: order-service connection pool exhaustion

Date: 2025-09-19. Severity: high. Status: resolved. This is a past incident, not the
current one.

## Summary
order-service stopped accepting requests for 38 minutes. Its HikariCP pool reached the
maximum and requests timed out waiting for a connection.

## Investigation findings
- The database cluster was healthy: CPU 11 percent, no slow queries.
- PostgreSQL showed many order_user sessions in the state idle in transaction.
- The problem began about 20 minutes after release 5.8.0, which refactored data access.

## Root cause
A connection was not released on an error-handling path introduced in release 5.8.0.
Each failed request leaked one connection until the pool was exhausted.

## Resolution
Service instances were restarted to restore service, then release 5.8.0 was rolled back.
The code was fixed to release connections in a finally block and re-released as 5.8.1.
Raising the pool size was considered and rejected because the leak would exhaust it too.
