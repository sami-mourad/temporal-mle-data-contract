# Redis, PostgreSQL, and Feast Responsibilities

## PostgreSQL

Durable system of record for historical events, label events, feature snapshots,
predictions, manifests, and watermarks. It supports reproducible training,
backfills, investigations, and compliance/audit queries.

## Redis raw/replay namespace

Bounded state required before feature materialization:

- recent event sequences by entity/channel;
- append-only transaction and label streams;
- event-time watermarks;
- entity zones;
- pending/observed supervision status;
- monotonic event/feature/prediction watermarks;
- latest feature and prediction state with stale-write rejection.

Use TTLs and pseudonymous identifiers. Do not place direct customer PII in keys.

## Feast online namespace

Latest approved, versioned feature values. Feast should not read the raw replay
sorted sets as an undocumented transformation layer. The same feature rows used
for offline validation should be pushed/materialized online.

## Recommended separation

- Redis database/prefix A: `temporal_mle:*` raw replay and operational state.
- Redis database/prefix B: Feast-managed online features.
- PostgreSQL: durable historical data layer.
- Parquet/DVC: immutable quarterly/raw/curated releases and reproducibility.
