# Temporal release runbook · 4.0.0

The runbook is ordered by authority. Do not begin training or serving while a
source, temporal, mass, or point-in-time feature property is failing.

## Release claim and boundary

This runbook establishes a **bounded local reference release** of the temporal
feature and data-contract subsystem. It proves reproducible calculation,
point-in-time retrieval, offline/online parity, and local SDK handoff. It does
not claim distributed availability, production throughput, cloud deployment, or
remote-service reliability; those concerns belong to the host MLE platform.

Some executable identifiers retain the word `demo` for backward compatibility,
including `data/demo`, `--full-demo`, `verify_demo_environment.py`, and
`local_complete_platform_demo.py`. They name local execution surfaces and do not
define the release maturity claim.

## Evidence production map

| Producer | What it writes or proves | Evidence role |
|---|---|---|
| `examples/synthaml_end_to_end_feature_pipeline.py` | numbered stages `00`–`14`, including the final snapshot and integrity table | authoritative feature-pipeline artifacts |
| trace and audit examples | Parquet calculation tables plus bounded CSV/JSON views | human-reconstructible mathematical evidence |
| `examples/feast_offline_online_parity.py` | approved Feast snapshot, historical retrieval, online retrieval, and parity report | training-serving retrieval evidence |
| `examples/local_complete_platform_demo.py` | local handoff manifest, Feast evidence, model release manifest, predictions, and monitoring outputs | cross-SDK integration evidence |
| pytest suites | executable invariant and integration assertions | pass/fail evidence; persist only when the command output is intentionally captured |
| `tools/run_review_gates.py` | orchestrates clean-checkout, static, feature, SDK, and optional full-pipeline tests | gate runner, not an artifact generator by itself |
| `tools/configure_feast_release.py` | `feature_repo/release_config.json` with source path, hash, schema, and Feast object names | checkout-specific Feast source contract |
| `tools/verify_feast_release.py` | validates the configured source path and SHA-256 | source-integrity verification, not parity verification |
| `tools/repository_static_audit.py` | static audit result and the current `REPOSITORY_MANIFEST.txt` / `SHA256SUMS.txt` | generated release-assembly metadata; regenerate only at release freeze |

Parquet is the authoritative machine-readable evidence for calculation tables.
CSV and JSON files should be narrow review summaries or manifests, not copies of
every intermediate dataset. Generated output under `data/` remains local unless
a small release-evidence subset is deliberately curated.

## Gate 0 — environment and static audit

Use the committed lock with Poetry 2.x and Python 3.13. The checkout checks read tracked source files in a Git checkout and conventional source paths in an extracted source archive. Local cache files, data and previous audit outputs stay out of the inventory. Review the manifest before sharing it.

```bash
poetry env use python3.13
poetry sync --all-extras
poetry run python tools/verify_demo_environment.py --profile all
poetry run python tools/verify_clean_checkout.py
poetry run python tools/repository_static_audit.py
```

Expected result: no Python syntax, notebook, forbidden-debug, or unexpected core
`collect()` findings.

## Gate 1 — focused mathematical tests

```bash
poetry run pytest tests/test_detection_trajectory_review_contract.py -vv
poetry run pytest tests/test_feature_integrity_properties.py -vv
poetry run pytest tests/test_historical_periodicity_weighting.py -vv
```

Stop on any conservation, anchor-inclusion, endpoint-cardinality, direct-window,
or historical-reconstruction failure.

## Gate 2 — source selection and bounded views

```bash
poetry run pytest tests/test_temporal_history_sampler.py -vv

poetry run python examples/synthaml_population_selection_recipes.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/review/population_selection \
  --reported 2 \
  --dismissed 2 \
  --minimum-transaction-count 2000
```

Inspect:

1. selected entities and label mass;
2. complete selected history;
3. first/last timestamps and signed/absolute amount masses;
4. coverage-preserving, recent-tail, and deterministic-hash views; and
5. 40/60 phase-balanced inspection mass.

Feature calculations still use complete selected history.

## Gate 3 — synthetic periodicity calculation trace

```bash
poetry run python examples/periodicity_weighting_calculation_trace.py \
  --output-directory data/review/periodicity_weighting_calculation_trace
```

Inspect bins, detection states, diagnostics, manual moment reconstruction, and
pooled output in order.


## Gate 3A — scientific known-period trace

```bash
poetry run pytest tests/test_scientific_sequence_feature_engine.py -vv -rs
poetry run python examples/scientific_sequence_calculation_trace.py \
  --output-directory data/review/scientific_sequence_trace
```

The two-hour synthetic signal should be recovered within the configured
tolerance before scientific features are interpreted on real SynthAML histories.

## Gate 4 — four real segments

```bash
poetry run python examples/synthaml_four_anchor_feature_flow_audit.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/review/four_anchor_audit
```

The source population is materialized once and rechunked before the inspection
and feature branches. The visible 100 rows are never the feature population.

## Gate 5 — realistic feature-flow audit

```bash
poetry run python examples/synthaml_feature_flow_audit.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/review/feature_flow \
  --minimum-transaction-count 2000
```

Inspect direct terminal reconstruction and weighted-moment reconstruction first.

## Gate 6 — end-to-end feature materialization

```bash
poetry run python examples/synthaml_end_to_end_feature_pipeline.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/demo/end_to_end
```

This writes source selection, complete history, static features, bins, property
audits, trajectory states, contextual features, pooling, scientific features,
and a final anchor table.

Required stop/go checks:

- every selected entity appears once in the final table;
- `evaluation_timestamp = event_anchor_timestamp` for cold start;
- both label classes exist;
- no private label column is inferred as a Feast feature;
- feature schema version is `temporal_feature_schema_v3_1`;
- all selected numeric model features are finite and non-null.

## Gate 7 — data-layer lifecycle

```bash
poetry run pytest tests/test_data_layer_contract.py -vv
poetry run python examples/synthaml_data_layer_initialization.py --help
poetry run python examples/synthaml_delayed_replay.py
```

Verify pending labels, monotonic Redis state, four-stream compaction, and
watermark-after-commit behavior.

## Gate 8 — Feast point-in-time and online parity

Generate the immutable repository release contract after Gate 6:

```bash
poetry run python tools/configure_feast_release.py \
  --feature-snapshot data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
  --release-id temporal-v4-0-0-local
```


```bash
poetry run pytest tests/test_feast_offline_online_parity.py -vv

poetry run python examples/feast_offline_online_parity.py \
  --feature-snapshot data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
  --output-directory data/demo/feast_parity
```

Do not call Feast complete until every row in
`04_feast_offline_online_parity.parquet` has `passes_parity=true`.

## Gate 9 — MLflow registry and Bento model handoff

```bash
poetry run pytest tests/test_mlflow_registry_integration.py -vv
poetry run pytest tests/test_bentoml_release_integration.py -vv
```

The required evidence is:

- training dataset manifest;
- MLflow run and registered model version;
- registered version resolution with no alias writes from training,
- immutable model release manifest;
- Bento model tag; and
- matching MLflow/Bento predictions.

## Gate 10 — delayed-label monitoring

```bash
poetry run pytest tests/test_evidently_delayed_monitoring.py -vv
```

Pending labels remain in prediction counts and drift analysis. Only matured
labels enter performance metrics.

## Gate 11 — complete local platform handoff

```bash
poetry run bash tools/run_candidate_demo.sh data/demo/candidate-01
```

Inspect the following files under `data/demo/candidate-01/platform/`. See [Candidate policy](policy.md) for the real availability requirements and the synthetic delay assumptions.

```text
00_complete_platform_demo_manifest.json
01_feast/04_feast_offline_online_parity.parquet
02_registry_and_release/release/model_release_manifest.json
03_prediction_events.parquet
04_monitoring/data_and_feature_drift_report.html
04_monitoring/matured_label_performance_report.html
04_monitoring/monitoring_summary.json
```

## Gate 12 — release freeze

```bash
poetry run python tools/verify_clean_checkout.py
poetry run python tools/repository_static_audit.py
poetry run pytest -q
poetry build
```

Then generate a fresh repository manifest, checksums, and ZIP. Do not alter
feature definitions after the release manifest is published without advancing
the schema version.
