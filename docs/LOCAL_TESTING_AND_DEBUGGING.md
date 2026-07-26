# Local Testing and Optional SDK Debugging

> Compatibility note: executable names such as `verify_demo_environment.py` and
> the `--full-demo` flag are retained by the codebase. In this documentation they
> support bounded release validation rather than a weaker maturity claim.

## Why an integration test is skipped

The Feast, MLflow, BentoML, and Evidently tests deliberately begin with
`pytest.importorskip`. A skipped file means the corresponding optional package
is absent from the **active Poetry environment**. It is not a pass and is not a
feature-engine failure.

Show the reason with:

```bash
poetry run pytest tests/test_feast_offline_online_parity.py -vv -rs
```

The final `-rs` prints the skip reason.

## One clean installation sequence

Finalize `pyproject.toml` first. Then run:

```bash
poetry env use python3.13
poetry check
poetry lock
poetry sync --all-extras
poetry run python tools/verify_demo_environment.py --profile all
```

`poetry install` without `--all-extras` installs the core package and ordinary
dev dependencies, but it does not activate optional Feast, MLflow, BentoML,
Evidently, Redis, PostgreSQL, or notebook dependencies. `poetry sync` is useful
for a release environment because it also removes packages that are not part of
the selected lock/extras.

If an existing environment remains inconsistent:

```bash
poetry env remove --all
poetry env use python3.13
poetry sync --all-extras
```

## Prove the imports before running pytest

```bash
poetry run python tools/verify_demo_environment.py --profile sdk
poetry run python -c "import feast, mlflow, bentoml, evidently, sklearn; print('SDK imports OK')"
```

## Bounded test order

Fast tests:

```bash
poetry run python tools/run_review_gates.py --profile fast
```

Feature mathematics, including the slower historical-periodicity suite:

```bash
poetry run python tools/run_review_gates.py --profile feature
```

Optional SDK tests, each in its own process:

```bash
poetry run python tools/run_review_gates.py --profile sdk
```

Complete gate:

```bash
poetry run python tools/run_review_gates.py --profile all --full-demo
```

## Run the slow historical suite directly

```bash
poetry run pytest \
  tests/test_historical_periodicity_weighting.py \
  -vv -rs --durations=0
```

Run it alone. This avoids retaining MLflow, BentoML, Feast, and Evidently SDK
state in the same pytest process.

## Release-specific Feast repository

Generate the release contract after the final feature snapshot exists:

```bash
poetry run python tools/configure_feast_release.py \
  --feature-snapshot data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
  --release-id temporal-v3-1-1-local

poetry run python tools/verify_feast_release.py

cd feature_repo
poetry run feast apply
```

`feature_repo/feature_definitions.py` reads the generated JSON schema and source
hash. It no longer scans a working-directory-relative Parquet file at import.
