"""Executable local Feast historical-retrieval and online-parity contract."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import pytest

pytest.importorskip("feast")

from temporal_mle import FeastFeatureDefinitions, FeastPointInTimeMaterializer

FEATURE_VIEW_NAME = "aml_temporal_detection_features_v3_1"
FEATURE_SERVICE_NAME = "aml_temporal_detection_service_v3_1"
FEATURE_COLUMNS = (
    "transaction_count",
    "transaction_amount_mean",
    "reference_available",
)


def _write_repo(tmp_path: Path) -> tuple[Path, Path]:
    feature_repo = tmp_path / "feature_repo"
    data_directory = tmp_path / "data"
    feature_repo.mkdir()
    (feature_repo / "data").mkdir()
    data_directory.mkdir()
    feature_path = data_directory / "features.parquet"
    pl.DataFrame(
        {
            "AlertID": [1, 1, 2, 2],
            "evaluation_timestamp": [
                datetime(2025, 1, 1, tzinfo=timezone.utc),
                datetime(2025, 1, 2, tzinfo=timezone.utc),
                datetime(2025, 1, 1, tzinfo=timezone.utc),
                datetime(2025, 1, 2, tzinfo=timezone.utc),
            ],
            "event_anchor_timestamp": [
                datetime(2025, 1, 2, tzinfo=timezone.utc),
            ]
            * 4,
            "feature_schema_version": ["temporal_feature_schema_v3_1"] * 4,
            "transaction_count": [2.0, 3.0, 5.0, 7.0],
            "transaction_amount_mean": [10.0, 12.0, 20.0, 22.0],
            "reference_available": [True, True, True, True],
        }
    ).write_parquet(feature_path)
    (feature_repo / "feature_store.yaml").write_text(
        "project: temporal_aml_data_contract_test\nregistry: data/registry.db\nprovider: local\noffline_store:\n  type: file\nonline_store:\n  type: sqlite\n  path: data/online_store.db\nentity_key_serialization_version: 3"
    )
    return feature_repo, feature_path


def _build_lifecycle(tmp_path: Path) -> FeastPointInTimeMaterializer:
    feature_repo, feature_path = _write_repo(tmp_path)
    objects = FeastFeatureDefinitions.build(
        parquet_path=str(feature_path),
        feature_schema={
            "transaction_count": "FLOAT64",
            "transaction_amount_mean": "FLOAT64",
            "reference_available": "BOOL",
        },
        feature_view_name=FEATURE_VIEW_NAME,
        feature_service_name=FEATURE_SERVICE_NAME,
    )
    lifecycle = FeastPointInTimeMaterializer(str(feature_repo))
    lifecycle.apply(
        [
            objects["entity"],
            objects["source"],
            objects["feature_view"],
            objects["feature_service"],
        ]
    )
    return lifecycle


def _latest_historical_and_online(
    lifecycle: FeastPointInTimeMaterializer,
) -> tuple[Any, dict[str, list[Any]]]:
    lifecycle.materialize(
        start=datetime(2024, 12, 31, tzinfo=timezone.utc),
        end=datetime(2025, 1, 3, tzinfo=timezone.utc),
    )
    online_result = lifecycle.online_features(
        feature_service_name=FEATURE_SERVICE_NAME,
        entity_rows=[{"AlertID": 1}, {"AlertID": 2}],
    )
    online = {name: list(values) for name, values in online_result.items()}

    latest_entity_rows = pl.DataFrame(
        {
            "AlertID": [1, 2],
            "event_timestamp": [
                datetime(2025, 1, 2, tzinfo=timezone.utc),
                datetime(2025, 1, 2, tzinfo=timezone.utc),
            ],
        }
    ).to_pandas()
    latest_historical = lifecycle.build_training_set(
        entity_dataframe=latest_entity_rows,
        feature_service_name=FEATURE_SERVICE_NAME,
    )
    return latest_historical, online


def test_parity_report_distinguishes_global_and_nested_feature_names() -> None:
    historical = pl.DataFrame(
        {
            "AlertID": [11],
            f"{FEATURE_VIEW_NAME}__absolute_transaction_amount_floor_sum": [4152.0],
            (
                f"{FEATURE_VIEW_NAME}__channel__credit__card__"
                "absolute_transaction_amount_floor_sum"
            ): [1880.0],
        }
    )

    # Put the nested feature first to reproduce the original ordering defect.
    online = {
        "AlertID": [11],
        (
            f"{FEATURE_VIEW_NAME}:channel__credit__card__"
            "absolute_transaction_amount_floor_sum"
        ): [1880.0],
        f"{FEATURE_VIEW_NAME}:absolute_transaction_amount_floor_sum": [4152.0],
    }

    parity = FeastPointInTimeMaterializer.parity_report(
        historical_table=historical,
        online_features=online,
        entity_column="AlertID",
        feature_columns=(
            "absolute_transaction_amount_floor_sum",
            "channel__credit__card__absolute_transaction_amount_floor_sum",
        ),
        feature_view_name=FEATURE_VIEW_NAME,
    )

    assert parity.height == 2
    assert parity["passes_parity"].all()
    assert parity["absolute_difference"].max() == 0.0


def test_feast_point_in_time_retrieval_and_online_parity(tmp_path: Path) -> None:
    lifecycle = _build_lifecycle(tmp_path)

    # The first request is between Jan 1 and Jan 2 and must retrieve Jan 1.
    historical_entity_rows = pl.DataFrame(
        {
            "AlertID": [1, 2],
            "event_timestamp": [
                datetime(2025, 1, 1, 12, tzinfo=timezone.utc),
                datetime(2025, 1, 1, 12, tzinfo=timezone.utc),
            ],
        }
    ).to_pandas()
    historical = lifecycle.build_training_set(
        entity_dataframe=historical_entity_rows,
        feature_service_name=FEATURE_SERVICE_NAME,
    )
    historical_frame = pl.from_arrow(historical)
    count_name = next(
        name
        for name in historical_frame.columns
        if name.endswith("__transaction_count")
    )
    mean_name = next(
        name
        for name in historical_frame.columns
        if name.endswith("__transaction_amount_mean")
    )
    assert historical_frame.sort("AlertID")[count_name].to_list() == [2.0, 5.0]
    assert historical_frame.sort("AlertID")[mean_name].to_list() == [10.0, 20.0]

    latest_historical, online = _latest_historical_and_online(lifecycle)
    parity = lifecycle.parity_report(
        historical_table=latest_historical,
        online_features=online,
        entity_column="AlertID",
        feature_columns=FEATURE_COLUMNS,
        feature_view_name=FEATURE_VIEW_NAME,
    )

    assert parity.height == 6
    assert parity["passes_parity"].all()
    assert parity["absolute_difference"].drop_nulls().max() == pytest.approx(0.0)


def test_parity_report_detects_one_changed_online_value(
    tmp_path: Path,
) -> None:
    """Prove that the parity gate detects one deliberately corrupted value."""
    lifecycle = _build_lifecycle(tmp_path)
    latest_historical, online = _latest_historical_and_online(lifecycle)

    corrupted_online = {name: list(values) for name, values in online.items()}

    transaction_count_matches = [
        name
        for name in corrupted_online
        if name == "transaction_count"
        or name.endswith(":transaction_count")
        or name.endswith("__transaction_count")
    ]

    assert len(transaction_count_matches) == 1, (
        "expected exactly one online transaction_count column; "
        f"matches={transaction_count_matches}, "
        f"all_keys={sorted(corrupted_online)}"
    )

    transaction_count_key = transaction_count_matches[0]
    corrupted_online[transaction_count_key][0] += 1.0

    parity = lifecycle.parity_report(
        historical_table=latest_historical,
        online_features=corrupted_online,
        entity_column="AlertID",
        feature_columns=(
            "transaction_count",
            "transaction_amount_mean",
            "reference_available",
        ),
        feature_view_name="aml_temporal_detection_features_v3_1",
    )

    failures = parity.filter(~pl.col("passes_parity"))

    assert parity.height == 6
    assert failures.height == 1
    assert failures["AlertID"].item() == 1
    assert failures["feature_name"].item() == "transaction_count"
    assert failures["absolute_difference"].item() == pytest.approx(1.0)

    successful_rows = parity.filter(pl.col("passes_parity"))
    assert successful_rows.height == 5
