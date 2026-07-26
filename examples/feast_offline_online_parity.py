"""Demonstrate Feast point-in-time retrieval, materialisation, and parity.

The example expects an approved feature snapshot table with one row per
``AlertID × evaluation_timestamp``. It creates an isolated local Feast registry
and SQLite online store, retrieves historical features for training, materialises
latest values, and writes an entity-feature parity table.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import timedelta
from pathlib import Path

import polars as pl

from temporal_mle import FeastFeatureDefinitions, FeastPointInTimeMaterializer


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
    # "target",
    # "target_reported",
)


def run_parity_demo(
    *,
    feature_snapshot_path: Path,
    output_directory: Path,
    maximum_feature_count: int = 12,
) -> dict[str, Path]:

    repository = output_directory / "feature_repo"
    if repository.exists():
        shutil.rmtree(repository)
    repository.mkdir(parents=True)
    
    # output_directory.mkdir(parents=True, exist_ok=True)
    # repository = output_directory / "feature_repo"
    # repository.mkdir(exist_ok=True)
    (repository / "data").mkdir(exist_ok=True)
    (repository / "feature_store.yaml").write_text(
        "\n".join(
            [
                "project: temporal_aml_data_contract_demo",
                "registry: data/registry.db",
                "provider: local",
                "offline_store:",
                "  type: file",
                "online_store:",
                "  type: sqlite",
                "  path: data/online_store.db",
                "entity_key_serialization_version: 3",
            ]
        )
    )

    snapshot = pl.read_parquet(feature_snapshot_path)
    if snapshot.is_empty():
        raise ValueError("feature snapshot cannot be empty")
    required = {"AlertID", "evaluation_timestamp"}
    missing = required - set(snapshot.columns)
    if missing:
        raise ValueError(f"feature snapshot is missing columns: {sorted(missing)}")
    if snapshot.select(pl.struct("AlertID", "evaluation_timestamp").n_unique()).item() != snapshot.height:
        raise ValueError("feature snapshot grain must be unique by AlertID/evaluation_timestamp")

    schema = snapshot.schema
    inferred = FeastFeatureDefinitions.infer_schema(schema, exclude=EXCLUDED_COLUMNS)
    # Bound the public smoke to a readable, deterministic numeric/bool surface.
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
        feature_view_name="aml_temporal_detection_features_v3_1",
        feature_service_name="aml_temporal_detection_service_v3_1",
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
        feature_service_name="aml_temporal_detection_service_v3_1",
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
        feature_service_name="aml_temporal_detection_service_v3_1",
        entity_rows=entity_rows,
        full_feature_names=False,
    )
    online_path = output_directory / "03_online_feature_retrieval.parquet"
    pl.DataFrame(dict(online)).write_parquet(online_path)

    # parity = lifecycle.parity_report(
    #     historical_table=historical,
    #     online_features=online,
    #     entity_column="AlertID",
    #     feature_columns=selected_names,
    # )
    parity = lifecycle.parity_report(
        historical_table=historical,
        online_features=online,
        entity_column="AlertID",
        feature_columns=selected_names,
        feature_view_name="aml_temporal_detection_features_v3_1",
    )

    failures = parity.filter(~pl.col("passes_parity"))

    if not failures.is_empty():
        failed_path = (
            output_directory
            / "04_feast_offline_online_parity.failed.parquet"
        )
        parity.write_parquet(failed_path)
        parity.write_csv(
            output_directory
            / "04_feast_offline_online_parity.failed.csv"
        )
        raise AssertionError(
            f"Feast offline/online parity failed for "
            f"{failures.height}/{parity.height} comparisons; "
            f"diagnostic={failed_path}"
        )

    parity_path = output_directory / "04_feast_offline_online_parity.parquet"
    parity.write_parquet(parity_path)
    parity.write_csv(output_directory / "04_feast_offline_online_parity.csv")

    if not parity["passes_parity"].all():
        raise AssertionError("Feast offline/online parity failed")

    return {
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
    args = parser.parse_args()
    outputs = run_parity_demo(
        feature_snapshot_path=args.feature_snapshot,
        output_directory=args.output_directory,
        maximum_feature_count=args.maximum_feature_count,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
