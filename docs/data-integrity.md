# Compaction, replay and the training cut

## Run the local checks

From a checkout with the development dependencies installed, run

```bash
python -m pytest tests/test_data_integrity.py tests/test_kernel_parity.py
```

The tests use temporary SQLite databases and FakeRedis. They inject a concurrent writer, an abrupt process exit between writing the manifest and committing, repeated messages, a delayed Redis write and an altered payload under a reused stream ID. The optional [live service drill](live-compaction.md) runs the failure and replay checks on local PostgreSQL and Redis.

## Compaction protocol

The source is four append-only streams in one zone. An offset measures consumption of a stream. A late transaction may still follow it, and an outcome may arrive much later.

1. Read the transaction, label, feature and prediction offsets together. Each offset is a canonical unsigned Redis ID. Compare its two integer fields numerically.
2. Read and validate each stream after its own cursor. The v2 checksum covers the source, zone, schema, policy, all four starting offsets, and ordered stream IDs with decoded JSON payloads. JSON object key order and the time of validation do not affect the digest. An empty poll returns a warning without writing a manifest.
3. In one SQL transaction, create a missing watermark row at zero, then conditionally update it only if all four offsets still match. The writer holds the row until the event records and manifest commit. A failed transaction leaves the previous cut intact.
4. A competing writer that loses the comparison can only return an identical existing manifest. A different range or payload raises a stale watermark error. A retry can pass the original `expected_watermark` to `compact_zone`. Exact replay needs the same retained input range. If new messages expand the range or old ones were trimmed, inspect the committed manifest and re-plan from the durable offsets. Never force the cursor backward.

The high-level call remains `coordinator.compact_zone(zone=zone)`. Low-level `set_watermark` now requires a transaction connection, `expected` and all four next offsets. Callers must handle its Boolean result. Starting offsets are recorded in the manifest JSON payload, so the existing tables need no new columns. Freeze older unconditional writers before enabling this protocol.

Historical event, label, feature and prediction keys are immutable. Exact duplicates preserve the first row. Reusing a key with different content aborts the transaction. Give genuine corrections their own versioned identifiers. A transaction without a stable ID falls back to a content digest, so identical physical events require distinct source IDs to remain distinguishable. The reference label validator expects one outcome per segment in a batch. The stream protocol does not implement source retention or revision selection on its own.

## Online reads and clocks

Redis writes watch the entity state and relevant cached value before queuing the append and update. A concurrent change causes a bounded retry. Feature and prediction maxima survive expiry of their cached values in the entity hash. A delayed update with `allow_stale_write=True` enters history only. Equal-time conflicting payloads are refused. The service treats a missing value as a cache miss. Rebuild lost Redis state from committed history before resuming writes. This assumes a single Redis instance with intact state keys.

Record clocks accept datetime values or ISO timestamps up to microsecond precision. Offsets normalize to naive UTC for the existing SQL columns. Legacy naive datetimes mean UTC. Numeric epochs, strings in numeric fields and Boolean probabilities are invalid. Boolean indicators and explicit missing values remain valid entries in feature maps. The serialized feature cache is checked again on read.

## Label eligibility and window boundaries

A supported replay segment contributes the regular grid after warmup and its terminal anchor exactly once. Shorter segments contribute no evaluation. The replay annotation exposes only the available outcome in `visible_label_value` and hides simulated delays and pending label times.

`TemporalDatasetSplitter.split` keeps event-time partitions half-open. Training requires both the label and its availability timestamp by the training cut. An explicit assembly cut also filters all partitions for backwards compatibility. Use the original unfiltered cases for fixed-cohort evaluation. Preserve the count of unresolved outcomes separately. A later assembly cut must never admit a late label into the earlier fit.

## Compare calendar kernels

`historical_features(kernel_mode="expanded")` remains the default. The optional `"precomputed"` path multiplies the six calendar-axis kernels by the profile counts, sums and second moments once per coordinate before joining detection endpoints. Both modes share the final support, standard deviation, null-mask and z-score logic. The focused test compares all output columns with absolute and relative tolerances of 1e-9 and a diagnostic threshold decision on a sparse five-minute fixture. It also checks raw historical support and partially populated windows.

An empty bin and an unknown interval can look alike in an incomplete source. Verify source coverage before interpreting occupancy. A changed cadence needs a separate held-out quality, coverage, runtime and memory study. No default cadence or deployment policy changes with this test.
