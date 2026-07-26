# Feast Publication Boundary

Feast begins only after the temporal feature snapshot has passed source,
point-in-time, property, and persisted-asset validation. Polars owns feature
calculation. Feast owns registry metadata, historical point-in-time retrieval,
and online materialization.

## Release-specific construction

The Feast repository does not scan a default relative Parquet path during
module import. Generate an immutable release contract first:

```bash
poetry run python tools/configure_feast_release.py \
  --feature-snapshot data/demo/end_to_end/13_final_feature_snapshot_table.parquet \
  --release-id demo-v1
```

This writes `feature_repo/release_config.json` containing:

- source path resolved relative to the JSON contract;
- source SHA-256;
- feature schema version;
- explicit Feast-compatible feature schema;
- feature-view and feature-service names.

Then apply from the repository root or feature-repository directory:

```bash
poetry run python tools/verify_feast_release.py

cd feature_repo
poetry run feast apply
```

Set `TEMPORAL_FEAST_RELEASE_CONFIG` to select another immutable release file.

## Required table grain

One offline row represents one `AlertID × evaluation_timestamp` feature
snapshot. Channel/window long tables must be pooled and widened before
publication. Labels, private audit columns, raw support rows, and struct/list
research columns are excluded from the feature schema.

## Publication gate

1. Feature schema version is immutable.
2. `evaluation_timestamp <= event_anchor_timestamp`.
3. Entity/timestamp pairs are unique.
4. Numerical features are finite or explicitly nullable.
5. Point-in-time retrieval is checked against known snapshots.
6. Online values are compared with the latest eligible offline row.
7. The source hash equals the hash in `release_config.json`.
