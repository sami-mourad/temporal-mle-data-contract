# Repository Walkthrough — Review Order and File Authority

This is the end-to-end reading path for version 3. Do not read alphabetically.
At every stage ask: **what is the table grain, clock, invariant, and evidence?**

## Stage 0 — repository contract

1. `README.md` — system proposition, commands, and boundaries.
2. `docs/SYSTEM_ENCYCLOPEDIA.md` — relationships among clocks, grains, features,
   supervision, storage, and validation.
3. `docs/AUTHORITY_MAP.md` — which component is authoritative for each datum.
4. `TERMINOLOGY_INDEX.txt` — compact vocabulary.
5. `docs/PROPERTY_AND_INTEGRITY_CONTRACTS.md` — laws the code must preserve.
6. `docs/RELEASE_RUNBOOK.md` — executable release gates and evidence ownership.
7. `docs/RELEASE_CHECKLIST.md` — concise release-preparation sequence.
8. `docs/REVIEW_PATH.md` — 12–15 minute evidence-led presentation order.
9. `docs/RELEASE_READINESS_REVIEW.md` — bounded claim, corrected findings, and remaining work.

## Stage 1 — boundary records and policies

### `src/temporal_mle/contracts.py`

Review Pydantic contracts in this order:

- source events and outcomes;
- segment metadata;
- trajectory and periodicity policies;
- label availability and label events;
- evaluation, feature, and prediction records;
- real-time state;
- historical batch manifest;
- validation report.

Check that event, alert, prediction, and label clocks are never interchanged.

## Stage 2 — source normalization and population

### `temporal_dataset_preparer.py`

Trace:

```text
SynthAML alerts + transactions
→ normalized Channel
→ event anchor = max transaction time
→ segment profile
→ label-balanced/IQR/recent selection
→ complete selected histories
```

The 100-row evidence table is never the calculation population.

### `polars_transaction_segment_static_feature_engine.py`

Independently reconcile one entity’s count, signed/absolute amount masses,
quantiles, IATs, active intervals, and terminal gap.

## Stage 3 — principal mathematical feature engine

### `polars_detection_trajectory_feature_engine.py`

Read by numbered sections:

1. durations, ratios, calendar coordinate vocabulary;
2. point-in-time events and anchor-relative bins;
3. detection/historical endpoint lattices and marker rows;
4. literal and decayed rolling states;
5. historical marginal profiles and wrapped kernel maps;
6. diagnostic contribution trace and historical reduction;
7. cross-window momentum and pooling.

Do not attempt to memorize the whole class. Use the notebook and auditor after
each conceptual block.

### `trajectory_feature_integrity.py`

This is the independent acceptance surface for mass conservation, endpoint laws,
direct window reconstruction, and historical moment reconstruction.

### `scientific_sequence_feature_engine.py`

Review only after the Polars-native path passes. It is intentionally eager after
bounded sequence compression.

## Stage 4 — delayed supervision

### `temporal_label_availability.py`

SynthAML label latency is simulated and versioned because the dataset does not
provide real resolution timestamps.

### `historical_stream_replay.py`

Historical transactions become deterministic event-time chunks. Features are
emitted pending; labels mature independently.

### `temporal_dataset_splitter.py`

Half-open feature-time periods are additionally filtered by a label-maturity
cutoff.

## Stage 5 — validation

### `validation.py`

Review one asset family at a time. Every report names required columns, observed
statistics, expected relationship, and operational disposition.

Great Expectations is used at persisted-asset boundaries, not as a substitute
for feature mathematics.

## Stage 6 — durable and operational storage

### `historical_store.py` + `sql/postgresql_schema.sql`

Check table identity, idempotent conflict keys, payload lineage, independent
stream watermarks, and manifest schema agreement.

### `realtime_state_store.py`

Check:

- deterministic zoning;
- bounded recent events;
- monotonic event watermark;
- non-regressing supervision;
- stale feature/prediction rejection;
- separate raw/replay and Feast namespaces.

### `nightly_batch_coordinator.py`

Trace all four streams from watermark to validation to one historical commit to
new watermarks. A failed validation cannot advance the durable cursor.

### `data_layer_orchestrator.py`

This remains thin. It composes source preparation, validation, persistence, and
matured-training assembly without hiding intermediate artifacts.

## Stage 7 — Feast

### `feast_feature_definitions.py`

Review inferred dtype constraints and explicit feature vocabulary.

### `feast_point_in_time_materializer.py`

Review historical retrieval, materialization, push, and online read separately.

### `feature_repo/`

The registry definition consumes an already approved Parquet table. It does not
execute the feature engine.

## Stage 8 — tests

1. `test_detection_trajectory_review_contract.py` — bounded, known-answer trace.
2. `test_feature_integrity_properties.py` — mass/cardinality/range laws.
3. `test_historical_periodicity_weighting.py` — decomposed kernel mathematics.
4. `test_data_layer_contract.py` — delayed labels, Redis, SQL, validation, split.

A failed property gate blocks larger SynthAML runs.

## Stage 9 — examples and notebooks

1. `periodicity_weighting_calculation_trace.py` — smallest synthetic proof.
2. `synthaml_four_anchor_feature_flow_audit.py` — 4 complete histories and 100
   human-visible rows.
3. `synthaml_feature_flow_audit.py` — detailed realistic evidence matrices.
4. `synthaml_end_to_end_feature_pipeline.py` — static, trajectory, scientific,
   pooled, and final feature materialization.
5. `synthaml_data_layer_initialization.py` — cold-start historical population.
6. `synthaml_delayed_replay.py` — Redis/SQLite replay and compaction.

The notebooks are viewing surfaces over the same long-form calculations.
