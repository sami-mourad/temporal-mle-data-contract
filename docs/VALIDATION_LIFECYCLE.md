# Validation Lifecycle

## 1. Source arrival

Use Pydantic for individual API/replay records and Polars for whole source
assets. Validate required columns, dtypes, null keys, finite amounts, timestamp
ranges, duplicate identifiers, channel vocabulary, and impossible temporal
orders.

## 2. Segment crystallization

Validate one metadata row per entity, positive transaction/channel support,
`segment_start_timestamp <= event_anchor_timestamp`, terminal-event agreement
with the raw table, and non-negative source alert-generation lag where the source
contract expects alerts after events.

## 3. Durable historical write

SQL constraints protect primitive invariants. The nightly coordinator writes
records, manifest, and watermarks in one transaction. Failed Polars/GX critical
checks block watermark progression.

## 4. Feature materialization

Validate feature schema version, unique `(entity_id, evaluation_timestamp)`,
point-in-time source bounds, null policy, finite-value policy, and deterministic
column vocabulary. Run the property auditor for source-to-bin mass conservation,
endpoint cardinality, direct rolling-state reconstruction, weighted historical
moments, and degenerate-reference behavior. Feature computation should emit an
explicit manifest.

## 5. Great Expectations

Run GX on persisted PostgreSQL tables, Parquet partitions, or bounded review
frames. Use expectation suites for durable operational evidence:

- required columns and types;
- non-null entity/timestamp fields;
- allowed channel/label vocabularies;
- row-count ranges and unexpected drops;
- uniqueness of primary business keys;
- event/availability temporal ordering;
- feature-value ranges and missingness budgets.

GX Data Docs are review artifacts; they do not replace SQL constraints or
in-code point-in-time logic.

## 6. Feast boundary

Before `feast apply`, validate that entity keys, event timestamp, and feature
fields exactly match the materialized table. After apply, run:

1. point-in-time historical retrieval smoke test;
2. incremental materialization;
3. online retrieval for known entities;
4. offline/online feature equality test at a controlled timestamp.

## 7. Serving boundary

Pydantic validates request IDs, entity identifiers, timestamps, model/feature
schema versions, and response probability ranges. Missing or stale online
features must have explicit fallback/failure behavior.
