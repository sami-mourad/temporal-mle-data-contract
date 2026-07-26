"""Generate the immutable JSON contract consumed by the Feast repository."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import polars as pl

from temporal_mle import FeastFeatureDefinitions, FeastRepositoryReleaseConfig

DEFAULT_EXCLUDED_COLUMNS = (
    "AlertID",
    "final_outcome",
    "label_value",
    "label_available_timestamp",
    "event_anchor_timestamp",
    "evaluation_timestamp",
    "alert_raised_timestamp",
    "created_timestamp",
    "segment_start_timestamp",
    "segment_end_timestamp",
    "previous_transaction_timestamp_at_event_anchor",
    "sample_id",
    "feature_schema_version",
    "target",
    "target_reported",
)


def build_release_config(
    *,
    feature_snapshot: Path,
    output: Path,
    release_id: str,
    maximum_feature_count: int | None,
    feature_view_name: str,
    feature_service_name: str,
) -> FeastRepositoryReleaseConfig:
    source = feature_snapshot.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    lazy = pl.scan_parquet(source)
    names = lazy.collect_schema().names()
    required = {"AlertID", "evaluation_timestamp", "feature_schema_version"}
    missing = required - set(names)
    if missing:
        raise ValueError(f"feature snapshot is missing columns: {sorted(missing)}")

    versions = (
        lazy.select(pl.col("feature_schema_version").drop_nulls().unique())
        .collect()
        .to_series()
        .to_list()
    )
    if len(versions) != 1:
        raise ValueError(
            "feature snapshot must contain exactly one feature_schema_version; "
            f"observed {versions}"
        )
    inferred = FeastFeatureDefinitions.infer_schema(
        lazy.collect_schema(),
        exclude=DEFAULT_EXCLUDED_COLUMNS,
    )
    selected_names = sorted(inferred)
    if maximum_feature_count is not None:
        if maximum_feature_count < 1:
            raise ValueError("maximum_feature_count must be positive")
        selected_names = selected_names[:maximum_feature_count]
    schema = {name: inferred[name] for name in selected_names}
    if not schema:
        raise ValueError("no Feast-compatible feature columns were selected")

    output.parent.mkdir(parents=True, exist_ok=True)
    portable_path = os.path.relpath(source, output.parent.resolve())
    config = FeastRepositoryReleaseConfig(
        release_id=release_id,
        parquet_path=portable_path,
        parquet_sha256=FeastRepositoryReleaseConfig.sha256(source),
        feature_schema_version=str(versions[0]),
        feature_schema=schema,
        feature_view_name=feature_view_name,
        feature_service_name=feature_service_name,
    )
    config.write_json(output)
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-snapshot", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("feature_repo/release_config.json"),
    )
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--maximum-feature-count", type=int)
    parser.add_argument(
        "--feature-view-name",
        default="aml_temporal_detection_features_v3_1",
    )
    parser.add_argument(
        "--feature-service-name",
        default="aml_temporal_detection_service_v3_1",
    )
    args = parser.parse_args()
    config = build_release_config(
        feature_snapshot=args.feature_snapshot,
        output=args.output,
        release_id=args.release_id,
        maximum_feature_count=args.maximum_feature_count,
        feature_view_name=args.feature_view_name,
        feature_service_name=args.feature_service_name,
    )
    print(json.dumps(config.summary(args.output), indent=2))


if __name__ == "__main__":
    main()
