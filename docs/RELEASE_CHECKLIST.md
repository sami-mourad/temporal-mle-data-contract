# Repository 1 Release Preparation Checklist

## Phase 1 — freeze environment

```bash
poetry env use python3.13
poetry check
poetry lock
poetry sync --all-extras
poetry run python tools/verify_demo_environment.py --profile all
poetry run python tools/verify_clean_checkout.py
poetry run python tools/repository_static_audit.py
```

A skipped SDK test is not a pass. Diagnose it with `-rs` and the environment
doctor before reading application code.

## Phase 2 — bounded tests

```bash
poetry run python tools/run_review_gates.py --profile fast
poetry run python tools/run_review_gates.py --profile feature
poetry run python tools/run_review_gates.py --profile sdk
```

Run SDK files independently; do not keep Feast, MLflow, BentoML, Evidently, and
the slow historical graph in one pytest process.

## Phase 3 — visual calculation traces

```bash
make trace-scientific
poetry run python examples/periodicity_weighting_calculation_trace.py \
  --output-directory data/review/periodicity_trace
poetry run python examples/synthaml_four_anchor_feature_flow_audit.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/review/four_anchor
```

Inspect only:

1. selected segments and complete-history bounds;
2. inspection quotas versus available phase mass;
3. raw-to-bin count and amount conservation;
4. one direct rolling-state reconstruction;
5. one periodicity contribution reconstruction; and
6. the scientific known-period guardrail.

## Phase 4 — full feature snapshot

```bash
poetry run python examples/synthaml_end_to_end_feature_pipeline.py \
  --alerts data/raw/synthetic_alerts.csv \
  --transactions data/raw/synthetic_transactions.csv \
  --output-directory data/demo/end_to_end
```

Accept only when `14_final_feature_snapshot_integrity.parquet` is true.

## Phase 5 — feature store and model lifecycle

```bash
poetry run python tools/configure_feast_release.py \
  --feature-snapshot data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
  --release-id temporal-v3-1-1-local
poetry run python tools/verify_feast_release.py
poetry run pytest tests/test_feast_offline_online_parity.py -vv -rs
poetry run pytest tests/test_mlflow_registry_integration.py -vv -rs
poetry run pytest tests/test_bentoml_release_integration.py -vv -rs
poetry run pytest tests/test_evidently_delayed_monitoring.py -vv -rs
```

Then run the complete local handoff on a snapshot with at least eight rows:

```bash
poetry run python examples/local_complete_platform_demo.py \
  --feature-snapshot data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
  --output-directory data/demo/platform_release
```

## Phase 6 — clean-checkout proof and presentation

1. repeat the install and gates from a clean clone;
2. preserve logs, feature integrity rows, Feast parity, release manifest,
   prediction trace, and monitoring summary;
3. follow `docs/REVIEW_PATH.md` for the 12–15 minute walkthrough;
4. build only after the source tree and README claims match executed evidence;
5. tag only with a clean `git status`.

## Release blockers

- count or amount mass mismatch;
- event-anchor or endpoint-cardinality failure;
- final feature-snapshot grain failure;
- Feast offline/online inequality;
- missing immutable release identity;
- missing/null feature zero-fill;
- pending labels entering performance metrics; or
- scientific sequence coordinates not anchored to the event timestamp.
