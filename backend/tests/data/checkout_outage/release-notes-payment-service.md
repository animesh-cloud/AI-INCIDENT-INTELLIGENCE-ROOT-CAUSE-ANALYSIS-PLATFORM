# payment-service release notes

## v2.14.0 - deployed 2026-03-14 13:42 UTC
Added
- Card authorization is now retried up to 3 attempts with exponential backoff when the
  card-gateway call times out.
Changed
- AuthorizationRepository now obtains a database connection explicitly for each
  authorization attempt instead of relying on declarative transaction management.
Fixed
- Corrected rounding of multi-currency totals.

## v2.13.2 - deployed 2026-03-02 10:15 UTC
Fixed
- Increased card-gateway client read timeout from 3000 ms to 5000 ms.
Notes
- v2.13.2 is the last release before v2.14.0 and has no known issues.
