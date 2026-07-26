# Operations Runbook

## Cold-start initialization

1. Scan source CSV/Parquet lazily.
2. Validate source transaction and alert schemas.
3. Construct `Channel`.
4. Derive segment metadata and event anchors.
5. Validate crystallized segments.
6. Persist raw normalized events and segments.
7. Generate versioned simulated label events for SynthAML.
8. Compute static and trajectory features.
9. Persist feature snapshots and manifests.
10. Build matured temporal training splits.

## Replay/online cycle

1. Receive or replay a transaction chunk.
2. Pydantic-validate each boundary record.
3. Append to Redis stream and recent-event sorted set.
4. Update online features/prediction state.
5. Emit immutable prediction event.
6. Independently receive label events.
7. Compact streams to PostgreSQL.
8. Assemble matured examples on schedule.
9. Retrain/evaluate under a gated workflow.

## Failure rules

- Validation fail: do not advance watermark.
- PostgreSQL write fail: retain Redis stream entries for retry.
- Feature schema mismatch: reject serving request or use an explicit fallback.
- Label unavailable: keep pending; do not impute a target.
- Redis loss: rebuild online features from durable historical/feature artifacts.
