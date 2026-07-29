from __future__ import annotations

import pandas as pd
import pytest

from temporal_mle.platform_integration.mlflow_registry import MLflowLocalRegistryTrainer


def test_time_split_moves_boundary_not_individual_rows() -> None:
    table = pd.DataFrame(
        {
            "evaluation_timestamp": pd.date_range(
                "2025-01-01", periods=10, freq="h", tz="UTC"
            ),
            "target": [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        }
    )
    train, validation = MLflowLocalRegistryTrainer._time_ordered_split(
        table,
        target_column="target",
        timestamp_column="evaluation_timestamp",
        validation_fraction=0.25,
    )
    assert set(train["target"]) == {0, 1}
    assert not validation.empty
    assert (
        train["evaluation_timestamp"].max() < validation["evaluation_timestamp"].min()
    )


def test_time_split_fails_when_last_row_is_first_positive() -> None:
    table = pd.DataFrame(
        {
            "evaluation_timestamp": pd.date_range(
                "2025-01-01", periods=5, freq="h", tz="UTC"
            ),
            "target": [0, 0, 0, 0, 1],
        }
    )
    with pytest.raises(ValueError, match="strict time-ordered holdout"):
        MLflowLocalRegistryTrainer._time_ordered_split(
            table,
            target_column="target",
            timestamp_column="evaluation_timestamp",
            validation_fraction=0.25,
        )
