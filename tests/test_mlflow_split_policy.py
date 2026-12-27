from __future__ import annotations

import pandas as pd
import pytest

from temporal_mle.platform_integration.mlflow_registry import MLflowLocalRegistryTrainer


def test_time_split_does_not_move_boundary_to_find_more_classes() -> None:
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
    assert len(train) == 7
    assert set(train["target"]) == {0}
    assert validation["target"].tolist() == [0, 1, 0]


def _partitions(table):
    return MLflowLocalRegistryTrainer._mature_partitions(
        table,
        target_column="target",
        timestamp_column="evaluation_timestamp",
        entity_column="AlertID",
        label_available_timestamp_column="label_available_timestamp",
        label_maturity_cutoff=pd.Timestamp("2025-01-03T00:00:00Z"),
        validation_fraction=0.25,
    )


def _table():
    times = pd.date_range("2025-01-01", periods=8, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "AlertID": range(8),
            "evaluation_timestamp": times,
            "label_available_timestamp": times + pd.Timedelta(hours=1),
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )


@pytest.mark.parametrize("start,end,phase", [(0, 5, "training"), (6, 7, "validation")])
def test_one_class_partition_holds(start, end, phase):
    table = _table()
    table.loc[start:end, "target"] = 0
    with pytest.raises(ValueError, match=f"hold: {phase}"):
        _partitions(table)


def test_late_training_labels_hidden_and_missing_validation_labels_hold():
    table = _table()
    table.loc[1, "label_available_timestamp"] = pd.NaT
    train, validation, cutoff, pending = _partitions(table)
    assert train.AlertID.tolist() == [0, 2, 3, 4]
    assert pending == 2
    assert (
        train.label_available_timestamp.max()
        <= cutoff
        < validation.evaluation_timestamp.min()
    )
    table.loc[6, "label_available_timestamp"] = pd.Timestamp("2025-01-04T00:00:00Z")
    with pytest.raises(ValueError, match="pending"):
        _partitions(table)


def test_case_grain_and_clock_order_are_required():
    table = _table()
    with pytest.raises(ValueError, match="unique case"):
        _partitions(pd.concat([table, table.iloc[:1]]))
    table.loc[0, "label_available_timestamp"] = pd.Timestamp("2024-01-01T00:00:00Z")
    with pytest.raises(ValueError, match="precedes"):
        _partitions(table)


def test_holdout_keeps_timestamp_ties_together():
    table = pd.DataFrame(
        {
            "evaluation_timestamp": pd.to_datetime(
                [f"2025-01-0{day}" for day in (1, 2, 3, 4, 5, 6, 6, 7)], utc=True
            ),
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    train, validation = MLflowLocalRegistryTrainer._time_ordered_split(
        table,
        target_column="target",
        timestamp_column="evaluation_timestamp",
        validation_fraction=0.25,
    )
    assert train.evaluation_timestamp.max() < validation.evaluation_timestamp.min()
    assert len(train) == 5
    assert len(validation) == 3


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "1"])
def test_invalid_feature_is_rejected_at_intake(bad):
    table = pd.DataFrame(
        {
            "evaluation_timestamp": pd.date_range("2025-01-01", periods=4, tz="UTC"),
            "feature": bad,
            "target": [0, 1, 0, 1],
        }
    )
    with pytest.raises(ValueError):
        MLflowLocalRegistryTrainer._validate_training_frame(
            table,
            feature_columns=["feature"],
            target_column="target",
            timestamp_column="evaluation_timestamp",
        )


def test_training_cannot_set_any_alias():
    import inspect

    parameters = inspect.signature(
        MLflowLocalRegistryTrainer.train_register_release
    ).parameters
    assert {"candidate_alias", "promote_to_champion"}.isdisjoint(parameters)


@pytest.mark.parametrize(
    "invalid", [None, True, 1735689600, "2025-01-01", "2025-01-01T00:00:00+01:60"]
)
def test_malformed_or_ambiguous_cutoff_is_refused(invalid):
    from temporal_mle.platform_integration.evidence import utc_instant

    with pytest.raises(ValueError):
        utc_instant(invalid)
