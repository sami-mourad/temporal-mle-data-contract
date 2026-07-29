"""Demonstrate Feast point-in-time retrieval, materialisation, and parity.

The example expects an approved feature snapshot table with one row per
``AlertID × evaluation_timestamp``. It creates an isolated local Feast registry
and SQLite online store, retrieves historical features for training, materialises
latest values, and writes an entity-feature parity table.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import polars as pl

from temporal_mle import FeastFeatureDefinitions, FeastPointInTimeMaterializer

FEATURE_VIEW_NAME = "aml_temporal_detection_features_v3_1"
FEATURE_SERVICE_NAME = "aml_temporal_detection_service_v3_1"


EXCLUDED_COLUMNS = (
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
)


def run_parity_demo(
    *,
    feature_snapshot_path: Path,
    output_directory: Path,
    maximum_feature_count: int = 12,
    requested_features: Sequence[str] = (),
) -> dict[str, Path]:
    source = feature_snapshot_path.resolve()
    output = output_directory.resolve()
    if output == source.parent or output in source.parents:
        raise ValueError("output_directory cannot contain the feature snapshot source")
    if output_directory.exists():
        shutil.rmtree(output_directory)
    output_directory.mkdir(parents=True)

    repository = output_directory / "feature_repo"
    repository.mkdir()
    (repository / "data").mkdir()
    (repository / "feature_store.yaml").write_text(
        "project: temporal_aml_data_contract_reference_release\nregistry: data/registry.db\nprovider: local\noffline_store:\n  type: file\nonline_store:\n  type: sqlite\n  path: data/online_store.db\nentity_key_serialization_version: 3"
    )

    snapshot = pl.read_parquet(feature_snapshot_path)
    if snapshot.is_empty():
        raise ValueError("feature snapshot cannot be empty")
    required = {"AlertID", "evaluation_timestamp"}
    missing = required - set(snapshot.columns)
    if missing:
        raise ValueError(f"feature snapshot is missing columns: {sorted(missing)}")
    unique_grain = snapshot.select(
        pl.struct("AlertID", "evaluation_timestamp").n_unique()
    ).item()
    if unique_grain != snapshot.height:
        raise ValueError(
            "feature snapshot grain must be unique by AlertID/evaluation_timestamp"
        )

    if maximum_feature_count < 1:
        raise ValueError("maximum_feature_count must be positive")

    schema = snapshot.schema
    inferred = FeastFeatureDefinitions.infer_schema(schema, exclude=EXCLUDED_COLUMNS)
    # Bound the public smoke to a readable, deterministic numeric/bool surface.
    if requested_features:
        selected_names = list(requested_features)
        if len(set(selected_names)) != len(selected_names):
            raise ValueError("requested Feast features must be unique")
        missing_features = [name for name in selected_names if name not in inferred]
        if missing_features:
            raise ValueError(
                "requested Feast features are unavailable or incompatible: "
                f"{sorted(missing_features)}"
            )
    else:
        selected_names = sorted(inferred)[: int(maximum_feature_count)]
    if not selected_names:
        raise ValueError("no Feast-compatible feature columns were found")
    selected_schema = {name: inferred[name] for name in selected_names}
    bounded_snapshot = snapshot.select(
        "AlertID",
        "evaluation_timestamp",
        *selected_names,
    )
    bounded_path = output_directory / "01_approved_feast_feature_snapshot.parquet"
    bounded_snapshot.write_parquet(bounded_path)

    objects = FeastFeatureDefinitions.build(
        parquet_path=str(bounded_path.resolve()),
        feature_schema=selected_schema,
        feature_view_name=FEATURE_VIEW_NAME,
        feature_service_name=FEATURE_SERVICE_NAME,
    )
    lifecycle = FeastPointInTimeMaterializer(str(repository))
    lifecycle.apply(
        [
            objects["entity"],
            objects["source"],
            objects["feature_view"],
            objects["feature_service"],
        ]
    )

    latest_rows = (
        bounded_snapshot.sort("evaluation_timestamp")
        .group_by("AlertID")
        .tail(1)
        .sort("AlertID")
    )
    entity_frame = latest_rows.select(
        "AlertID",
        pl.col("evaluation_timestamp").alias("event_timestamp"),
    ).to_pandas()
    historical = lifecycle.build_training_set(
        entity_dataframe=entity_frame,
        feature_service_name=FEATURE_SERVICE_NAME,
        full_feature_names=False,
    )
    historical_path = output_directory / "02_historical_point_in_time_retrieval.parquet"
    pl.from_arrow(historical).write_parquet(historical_path)

    minimum_time = bounded_snapshot["evaluation_timestamp"].min()
    maximum_time = bounded_snapshot["evaluation_timestamp"].max()
    lifecycle.materialize(
        start=minimum_time - timedelta(seconds=1),
        end=maximum_time + timedelta(seconds=1),
    )
    entity_rows = [{"AlertID": value} for value in latest_rows["AlertID"].to_list()]
    online = lifecycle.online_features(
        feature_service_name=FEATURE_SERVICE_NAME,
        entity_rows=entity_rows,
        full_feature_names=False,
    )
    online_path = output_directory / "03_online_feature_retrieval.parquet"
    pl.DataFrame(dict(online)).write_parquet(online_path)

    parity = lifecycle.parity_report(
        historical_table=historical,
        online_features=online,
        entity_column="AlertID",
        feature_columns=selected_names,
        feature_view_name=FEATURE_VIEW_NAME,
    )

    failures = parity.filter(~pl.col("passes_parity"))

    if not failures.is_empty():
        failed_path = output_directory / "04_feast_offline_online_parity.failed.parquet"
        parity.write_parquet(failed_path)
        parity.write_csv(output_directory / "04_feast_offline_online_parity.failed.csv")
        raise AssertionError(
            f"Feast offline/online parity failed for "
            f"{failures.height}/{parity.height} comparisons; "
            f"diagnostic={failed_path}"
        )

    parity_path = output_directory / "04_feast_offline_online_parity.parquet"
    parity.write_parquet(parity_path)
    parity.write_csv(output_directory / "04_feast_offline_online_parity.csv")

    numeric_differences = parity["absolute_difference"].drop_nulls()
    maximum_difference = (
        float(numeric_differences.max()) if numeric_differences.len() else 0.0
    )
    manifest_path = output_directory / "00_feast_parity_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_feature_snapshot": str(feature_snapshot_path.resolve()),
                "feature_view_name": FEATURE_VIEW_NAME,
                "feature_service_name": FEATURE_SERVICE_NAME,
                "entity_column": "AlertID",
                "event_timestamp_column": "evaluation_timestamp",
                "entity_count": int(latest_rows.height),
                "feature_count": len(selected_names),
                "comparison_count": int(parity.height),
                "failed_comparison_count": 0,
                "maximum_absolute_difference": maximum_difference,
                "selected_features": selected_names,
                "historical_full_feature_names": False,
                "online_full_feature_names": False,
                "passes_parity": True,
            },
            indent=2,
        )
    )

    return {
        "manifest": manifest_path,
        "feature_snapshot": bounded_path,
        "historical_retrieval": historical_path,
        "online_retrieval": online_path,
        "parity_report": parity_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-snapshot", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--maximum-feature-count", type=int, default=12)
    parser.add_argument(
        "--feature",
        action="append",
        default=[],
        help="Exact feature to publish and compare; repeat to preserve model order.",
    )
    args = parser.parse_args()
    outputs = run_parity_demo(
        feature_snapshot_path=args.feature_snapshot,
        output_directory=args.output_directory,
        maximum_feature_count=args.maximum_feature_count,
        requested_features=tuple(args.feature),
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
