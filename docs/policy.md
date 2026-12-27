# Time-ordered MLflow candidates

## Run the local SDK handoff

Use an activated environment with the platform extras, or the locked Poetry environment from the [README](../README.md). From the checkout root, choose a fresh destination.

```bash
poetry run bash tools/run_candidate_demo.sh data/demo/candidate-01
```

With a prepared environment, `bash tools/run_candidate_demo.sh data/demo/candidate-01` runs the same script. The destination must be new. Reuse would overwrite prior evidence.

The script generates staggered synthetic alert histories, builds the feature snapshot, checks local Feast parity, registers an MLflow candidate, imports that exact version into BentoML and computes Evidently reports. It simulates a one-hour label delay for fitting. The separate monitoring stress test delays a tail of cases past the review cutoff. Inspect the following files under `data/demo/candidate-01/platform/`.

| File | Check |
| --- | --- |
| `01_feast/05_model_feature_contract.json` | Selected, published and trained features agree in order. |
| `02_registry_and_release/release/model_release_manifest.json` | Immutable version URI, fit cutoff, review timestamp, delayed training count and `aliases_published=false`. |
| `03_prediction_events.parquet` | One historical score per case with the registered version and decision threshold. |
| `04_monitoring/monitoring_summary.json` | Pending outcomes count toward monitoring volume but stay outside supervised metrics. |

This exercise checks SDK interoperability. The fixture uses outcome-controlled sampling and the monitoring replay includes fit rows. Its metrics cannot establish generalization or justify a release. The script performs no activation. Lifelong owns release policy.

## Bring an approved table

`examples/local_mlflow_registry_demo.py` and `examples/local_complete_platform_demo.py` require `--maturity-cutoff` with an explicit offset, for example `2025-02-01T00:00:00Z`. Provide an independent `label_available_timestamp` per observed label. The complete demo accepts `--simulate-label-delay-hours` only when no observed clock is present. Use that option exclusively for synthetic demonstrations. The v3.1 fixture's typed naive Parquet evaluation timestamps represent UTC.

* Each entity and normalized evaluation instant must identify one case. All rows tied at the validation boundary enter the holdout together. A single-instant fixture cannot support chronological evaluation.
* The last training instant is the fit cutoff. Only labels available by then can enter fitting or influence automatic feature selection. The later review cutoff determines validation maturity. Missing validation outcomes or inadequate class support stop the run. Keep those cases in the cohort.
* The trainer accepts finite numeric features and numeric binary targets. A supported validation gate needs both target classes. Data-dependent preprocessing upstream of this adapter needs its own as-of guarantees.

## API migration

Remove `candidate_alias` and `promote_to_champion` from calls to `train_register_release`. Pass a timezone-aware `label_maturity_cutoff` and a fresh output directory per attempt. Read the registered version via `result.release_manifest.mlflow_model_uri`. The legacy v1 manifest field `candidate_alias` describes a conventional name only. The trainer sets no aliases. Existing consumers should load by explicit version, and register or move production aliases only through a separate authorized release path.

Run `python -m pytest tests/test_mlflow_split_policy.py tests/test_mlflow_registry_integration.py` for the boundary and registry checks. The latter test requires MLflow and scikit-learn.
