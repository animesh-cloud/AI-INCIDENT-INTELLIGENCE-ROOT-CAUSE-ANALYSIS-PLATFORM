# Platform Architecture Overview

## Request flow
Customers reach the shop through api-gateway. The route /api/checkout is served by
checkout-service. To take payment, checkout-service calls payment-service
(POST /authorize) with a client timeout of 10000 ms. checkout-service also calls
inventory-service to reserve stock. inventory-service uses its own database and does not
depend on payment-service.

## payment-service
payment-service authorizes card payments through the external card-gateway and records every
authorization in the shared PostgreSQL cluster (database payments, user payment_user).
It uses a HikariCP connection pool: maximum pool size 20, connection timeout 30000 ms.

## PostgreSQL
PostgreSQL has max_connections = 100. Services connect through their own database users.
Normal total usage is between 25 and 40 connections.

## Resilience
checkout-service wraps calls to payment-service in a circuit breaker. The breaker opens when
more than 50 percent of calls fail within 60 seconds and stays open for 30 seconds before
allowing probe requests.
