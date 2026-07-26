"""Executable local Feast historical-retrieval and online-parity contract."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("feast")

from temporal_mle import FeastFeatureDefinitions, FeastPointInTimeMaterializer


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
        "\n".join(
            [
                "project: temporal_aml_data_contract_test",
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
    return feature_repo, feature_path


def test_parity_report_distinguishes_global_and_nested_feature_names() -> None:
    view_name = "aml_temporal_detection_features_v3_1"

    historical = pl.DataFrame(
        {
            "AlertID": [11],
            f"{view_name}__absolute_transaction_amount_floor_sum": [4152.0],
            (
                f"{view_name}__channel__credit__card__"
                "absolute_transaction_amount_floor_sum"
            ): [1880.0],
        }
    )

    # Put the nested feature first to reproduce the original ordering defect.
    online = {
        "AlertID": [11],
        (
            f"{view_name}:channel__credit__card__"
            "absolute_transaction_amount_floor_sum"
        ): [1880.0],
        f"{view_name}:absolute_transaction_amount_floor_sum": [4152.0],
    }

    parity = FeastPointInTimeMaterializer.parity_report(
        historical_table=historical,
        online_features=online,
        entity_column="AlertID",
        feature_columns=(
            "absolute_transaction_amount_floor_sum",
            "channel__credit__card__absolute_transaction_amount_floor_sum",
        ),
        feature_view_name=view_name,
    )

    assert parity.height == 2
    assert parity["passes_parity"].all()
    assert parity["absolute_difference"].max() == 0.0


def test_feast_point_in_time_retrieval_and_online_parity(tmp_path: Path) -> None:
    feature_repo, feature_path = _write_repo(tmp_path)
    objects = FeastFeatureDefinitions.build(
        parquet_path=str(feature_path),
        feature_schema={
            "transaction_count": "FLOAT64",
            "transaction_amount_mean": "FLOAT64",
            "reference_available": "BOOL",
        },
        feature_view_name="aml_temporal_detection_features_v3_1",
        feature_service_name="aml_temporal_detection_service_v3_1",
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
        feature_service_name="aml_temporal_detection_service_v3_1",
    )
    historical_frame = pl.from_arrow(historical)
    count_name = next(
        name for name in historical_frame.columns if name.endswith("__transaction_count")
    )
    mean_name = next(
        name
        for name in historical_frame.columns
        if name.endswith("__transaction_amount_mean")
    )
    assert historical_frame.sort("AlertID")[count_name].to_list() == [2.0, 5.0]
    assert historical_frame.sort("AlertID")[mean_name].to_list() == [10.0, 20.0]

    lifecycle.materialize(
        start=datetime(2024, 12, 31, tzinfo=timezone.utc),
        end=datetime(2025, 1, 3, tzinfo=timezone.utc),
    )
    online = lifecycle.online_features(
        feature_service_name="aml_temporal_detection_service_v3_1",
        entity_rows=[{"AlertID": 1}, {"AlertID": 2}],
    )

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
        feature_service_name="aml_temporal_detection_service_v3_1",
    )
    parity = lifecycle.parity_report(
        historical_table=latest_historical,
        online_features=online,
        entity_column="AlertID",
        feature_columns=(
            "transaction_count",
            "transaction_amount_mean",
            "reference_available",
        ),
    )
    assert parity.height == 6
    assert parity["passes_parity"].all()
    assert parity["absolute_difference"].drop_nulls().max() == pytest.approx(0.0)
