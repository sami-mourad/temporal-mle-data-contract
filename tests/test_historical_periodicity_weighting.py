"""Circuit tests for decomposed calendar-periodicity historical weighting.

These tests intentionally inspect intermediate tables.  The goal is not merely
that a final z-score exists; every calendar coordinate, wrapped distance,
component authority, kernel probability, effective observation weight, and
weighted historical moment must be independently auditable.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from temporal_mle.polars_detection_trajectory_feature_engine import (
    PolarsDetectionTrajectoryFeatureEngine,
)


def _engine(*, base_interval: str = "1h") -> PolarsDetectionTrajectoryFeatureEngine:
    anchor = datetime(2025, 1, 15, 12, 0)
    rows: list[dict[str, object]] = []
    # Twenty-eight complete days provide four occurrences of every weekday.
    # One transaction per hour makes the trailing 1h metric exact and easy to
    # reason about.  Amount depends independently on hour and weekday so tests
    # can isolate the authority of either calendar component.
    for offset in range(28 * 24):
        timestamp = anchor - timedelta(hours=28 * 24 - offset)
        weekday_zero_based = timestamp.isoweekday() - 1
        amount = float(10 * timestamp.hour + 100 * weekday_zero_based)
        rows.append(
            {
                "AlertID": 1,
                "Timestamp": timestamp,
                "Size": amount,
                "Channel": "credit__card",
            }
        )
    transactions = pl.DataFrame(rows).lazy()
    anchors = pl.DataFrame(
        {
            "AlertID": [1],
            "event_anchor_timestamp": [anchor],
            "final_outcome": ["Reported"],
        }
    ).lazy()
    return PolarsDetectionTrajectoryFeatureEngine(
        transactions,
        anchors,
        optional_label_column="final_outcome",
        base_interval=base_interval,
    )


def test_datetime_decomposition_is_named_zero_based_and_billing_aware() -> None:
    engine = _engine(base_interval="5m")
    timestamp = datetime(2025, 1, 31, 23, 55)
    frame = (
        pl.DataFrame({"ts": [timestamp]})
        .lazy()
        .with_columns(*engine._calendar_periodicity_component_expressions("ts"))
    )
    row = frame.collect().row(0, named=True)

    assert row["subhour_slot"] == 11
    assert row["hour_of_day"] == 23
    assert row["weekday"] == 4  # Friday, Monday=0.
    assert row["ordinal_week_of_month"] == 4  # Days 29-31.
    assert row["week_of_year"] == 4  # ISO week 5, represented zero-based.
    assert row["month_of_year"] == 0


def test_component_importance_and_kernel_probabilities_are_normalised() -> None:
    engine = _engine()
    kernel = engine._periodicity_kernel_map(
        component_weights=None,
        component_bandwidths=None,
    ).collect()

    # For every detection coordinate, each component kernel is a probability
    # distribution over wrapped historical coordinates.
    probabilities = kernel.group_by(
        "periodicity_component", "detection_component_value"
    ).agg(
        pl.col("periodicity_kernel_probability").sum().alias("probability_sum"),
        pl.col("periodicity_contribution_weight")
        .sum()
        .alias("component_contribution_sum"),
        pl.col("periodicity_component_importance").first().alias("importance"),
    )
    assert (
        probabilities.select((pl.col("probability_sum") - 1.0).abs().max()).item()
        < 1e-12
    )
    assert (
        probabilities.select(
            (pl.col("component_contribution_sum") - pl.col("importance")).abs().max()
        ).item()
        < 1e-12
    )

    # Component authorities themselves sum to one.
    authorities = (
        kernel.group_by("periodicity_component")
        .agg(pl.col("periodicity_component_importance").first())
        .select(pl.col("periodicity_component_importance").sum())
        .item()
    )
    assert authorities == pytest.approx(1.0)


def test_circular_distance_wraps_hour_month_and_week_boundaries() -> None:
    engine = _engine()
    kernel = engine._periodicity_kernel_map(
        component_weights=None,
        component_bandwidths=None,
    ).collect()

    def distance(component: str, detection: int, historical: int) -> int:
        return (
            kernel.filter(
                (pl.col("periodicity_component") == component)
                & (pl.col("detection_component_value") == detection)
                & (pl.col("historical_component_value") == historical)
            )
            .select("periodicity_circular_distance")
            .item()
        )

    assert distance("hour_of_day", 0, 23) == 1
    assert distance("month_of_year", 0, 11) == 1
    assert distance("week_of_year", 0, 52) == 1
    assert distance("weekday", 0, 6) == 1


def test_diagnostic_contributions_reconstruct_final_weighted_mean() -> None:
    engine = _engine()
    states = engine.detection_states(
        metric_windows=("1h",),
        detection_horizon="1d",
    )
    diagnostics = engine.periodicity_weighting_diagnostics(
        states,
        metric="transaction_amount_mean",
        metric_window="1h",
        history_name="14d",
        detection_horizon="1d",
        history_windows={"14d": "14d"},
        historical_evaluation_interval="1h",
        detection_endpoint_index=24,
    ).collect()

    expected_mean = diagnostics.select(
        pl.col("weighted_metric_contribution").sum()
        / pl.col("effective_observation_weight").sum()
    ).item()

    features = engine.historical_features(
        states,
        metric_windows=("1h",),
        detection_horizon="1d",
        history_windows={"14d": "14d"},
        historical_evaluation_interval="1h",
        include_momentum_features=False,
    ).filter(pl.col("detection_endpoint_index") == 24)
    actual_mean = (
        features.select(
            "historical_reference__14d__weighted_mean__transaction_amount_mean"
        )
        .collect()
        .item()
    )

    assert actual_mean == pytest.approx(expected_mean, rel=1e-12, abs=1e-12)


def test_calendar_components_contribute_independently() -> None:
    engine = _engine()
    states = engine.detection_states(
        metric_windows=("1h",),
        detection_horizon="1d",
    )
    common = {
        "detection_states": states,
        "metric_windows": ("1h",),
        "detection_horizon": "1d",
        "history_windows": {"14d": "14d"},
        "historical_evaluation_interval": "1h",
        "include_momentum_features": False,
    }

    hour_only = engine.historical_features(
        **common,
        periodicity_component_weights={
            "subhour_slot": 0.0,
            "hour_of_day": 1.0,
            "weekday": 0.0,
            "ordinal_week_of_month": 0.0,
            "week_of_year": 0.0,
            "month_of_year": 0.0,
        },
    ).filter(pl.col("detection_endpoint_index") == 24)
    weekday_only = engine.historical_features(
        **common,
        periodicity_component_weights={
            "subhour_slot": 0.0,
            "hour_of_day": 0.0,
            "weekday": 1.0,
            "ordinal_week_of_month": 0.0,
            "week_of_year": 0.0,
            "month_of_year": 0.0,
        },
    ).filter(pl.col("detection_endpoint_index") == 24)

    column = "historical_reference__14d__weighted_mean__transaction_amount_mean"
    hour_mean = hour_only.select(column).collect().item()
    weekday_mean = weekday_only.select(column).collect().item()

    # Hour matching averages the same hour over many weekdays; weekday matching
    # averages every hour inside the same weekday.  The deliberately separable
    # amount formula makes the direction of the difference a mathematical
    # property; no arbitrary minimum margin is part of the contract.
    assert hour_mean > weekday_mean
    assert hour_mean != pytest.approx(weekday_mean, rel=1e-9, abs=1e-9)


def test_diagnostics_expose_every_requested_calendar_component() -> None:
    engine = _engine()
    diagnostics = engine.periodicity_weighting_diagnostics(
        metric="transaction_count",
        metric_window="1h",
        history_name="7d",
        detection_horizon="1d",
        history_windows={"7d": "7d"},
        historical_evaluation_interval="1h",
        detection_endpoint_index=24,
    ).collect()

    assert set(diagnostics["periodicity_component"].unique()) == {
        "hour_of_day",
        "weekday",
        "ordinal_week_of_month",
        "week_of_year",
        "month_of_year",
    }
    # base_interval=1h disables the meaningless subhour coordinate.
    required_columns = {
        "periodicity_circular_distance",
        "periodicity_component_importance",
        "periodicity_kernel_probability",
        "historical_state_count",
        "historical_slot_metric_mean",
        "effective_observation_weight",
        "weighted_metric_contribution",
        "historical_slot_metric_second_moment",
        "weighted_metric_squared_contribution",
    }
    assert required_columns <= set(diagnostics.columns)


def test_advancing_detection_coordinate_rotates_wrapped_kernel_vector() -> None:
    engine = _engine()
    kernel = engine._periodicity_kernel_map(
        component_weights={
            "subhour_slot": 0.0,
            "hour_of_day": 1.0,
            "weekday": 0.0,
            "ordinal_week_of_month": 0.0,
            "week_of_year": 0.0,
            "month_of_year": 0.0,
        },
        component_bandwidths={"hour_of_day": 1.5},
    ).collect()

    hour = kernel.filter(pl.col("periodicity_component") == "hour_of_day")
    row_0 = (
        hour.filter(pl.col("detection_component_value") == 0)
        .sort("historical_component_value")
        .get_column("periodicity_kernel_probability")
        .to_list()
    )
    row_1 = (
        hour.filter(pl.col("detection_component_value") == 1)
        .sort("historical_component_value")
        .get_column("periodicity_kernel_probability")
        .to_list()
    )

    # Moving the detection endpoint from hour 0 to hour 1 does not rebuild a
    # new arbitrary kernel.  It selects the next row of the circulant hour
    # matrix: the previous weight vector is shifted one historical slot.
    assert row_1 == pytest.approx([row_0[-1], *row_0[:-1]])
