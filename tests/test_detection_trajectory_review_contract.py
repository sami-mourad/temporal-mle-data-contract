"""Focused review tests for the temporal trajectory feature engine.

This file deliberately separates temporal-boundary, shape, kernel, and
historical-reconstruction contracts.  It is intended to complement—not replace—
the original periodicity tests.

Run from the repository root:

    pytest tests/test_detection_trajectory_review_contract.py -vv

The anchor-alignment test is now a required passing contract. Version 3 uses
anchor-relative integer bins, so a transaction at an unsnapped anchor belongs
to the terminal interval ending exactly at that anchor.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from temporal_mle.polars_detection_trajectory_feature_engine import (
    PolarsDetectionTrajectoryFeatureEngine,
)


def _hourly_engine() -> PolarsDetectionTrajectoryFeatureEngine:
    anchor = datetime(2025, 1, 15, 12, 0)
    rows = []
    for offset in range(28 * 24):
        # The final event is anchor - 1 hour.  There is no event at the anchor
        # in this fixture; keep that contract explicit.
        timestamp = anchor - timedelta(hours=28 * 24 - offset)
        weekday = timestamp.isoweekday() - 1
        rows.append(
            {
                "AlertID": 1,
                "Timestamp": timestamp,
                "Size": float(timestamp.hour + 25 * weekday),
                "Channel": "credit__card",
            }
        )
    return PolarsDetectionTrajectoryFeatureEngine(
        pl.DataFrame(rows).lazy(),
        pl.DataFrame(
            {
                "AlertID": [1],
                "event_anchor_timestamp": [anchor],
                "final_outcome": ["Reported"],
            }
        ).lazy(),
        optional_label_column="final_outcome",
        base_interval="1h",
    )


def _anchor_event_engine() -> PolarsDetectionTrajectoryFeatureEngine:
    anchor = datetime(2025, 1, 15, 12, 3)
    transactions = pl.DataFrame(
        {
            "AlertID": [1, 1],
            "Timestamp": [
                anchor - timedelta(minutes=4),
                anchor,
            ],
            "Size": [10.0, 99.0],
            "Channel": ["credit__card", "credit__card"],
        }
    ).lazy()
    anchors = pl.DataFrame(
        {
            "AlertID": [1],
            "event_anchor_timestamp": [anchor],
        }
    ).lazy()
    return PolarsDetectionTrajectoryFeatureEngine(
        transactions,
        anchors,
        base_interval="5m",
    )


def test_fixture_timeline_is_explicit() -> None:
    engine = _hourly_engine()
    bounds = (
        engine.transactions.select(
            pl.col("Timestamp").min().alias("minimum"),
            pl.col("Timestamp").max().alias("maximum"),
        )
        .collect()
        .row(0, named=True)
    )
    anchor = engine.anchors.select("event_anchor_timestamp").collect().item()

    assert bounds["minimum"] == anchor - timedelta(days=28)
    assert bounds["maximum"] == anchor - timedelta(hours=1)


def test_detection_endpoint_count_and_terminal_timestamp() -> None:
    engine = _hourly_engine()
    states = engine.detection_states(
        metric_windows=("1h",),
        detection_horizon="1d",
    ).collect()

    assert states.height == 24
    assert states["detection_endpoint_index"].min() == 1
    assert states["detection_endpoint_index"].max() == 24
    assert states["state_timestamp"].max() == datetime(2025, 1, 15, 12, 0)


def test_kernel_cardinality_matches_sum_of_squared_periods() -> None:
    engine = _hourly_engine()
    kernel = engine._periodicity_kernel_map(
        component_weights=None,
        component_bandwidths=None,
    ).collect()

    expected = 24**2 + 7**2 + 5**2 + 53**2 + 12**2
    assert kernel.height == expected


@pytest.mark.parametrize(
    ("component", "period"),
    [
        ("hour_of_day", 24),
        ("weekday", 7),
        ("ordinal_week_of_month", 5),
        ("week_of_year", 53),
        ("month_of_year", 12),
    ],
)
def test_kernel_distance_domain(component: str, period: int) -> None:
    engine = _hourly_engine()
    kernel = (
        engine._periodicity_kernel_map(
            component_weights=None,
            component_bandwidths=None,
        )
        .collect()
        .filter(pl.col("periodicity_component") == component)
    )

    assert kernel["detection_component_value"].min() == 0
    assert kernel["detection_component_value"].max() == period - 1
    assert kernel["historical_component_value"].min() == 0
    assert kernel["historical_component_value"].max() == period - 1
    assert kernel["periodicity_circular_distance"].max() == period // 2


def test_terminal_state_includes_transaction_exactly_at_anchor() -> None:
    engine = _anchor_event_engine()
    terminal = (
        engine.detection_states(
            metric_windows=("5m",),
            detection_horizon="5m",
        )
        .filter(pl.col("detection_endpoint_index") == 1)
        .select(
            "transaction_count",
            "transaction_amount_flow",
        )
        .collect()
        .row(0, named=True)
    )

    assert terminal["transaction_count"] == 2.0
    assert terminal["transaction_amount_flow"] == pytest.approx(109.0)


def test_diagnostic_reconstructs_weighted_mean_and_standard_deviation() -> None:
    engine = _hourly_engine()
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

    weight_sum = diagnostics["effective_observation_weight"].sum()
    weighted_sum = diagnostics["weighted_metric_contribution"].sum()
    weighted_square_sum = (diagnostics["weighted_metric_squared_contribution"]).sum()

    manual_mean = weighted_sum / weight_sum
    manual_variance = max(0.0, weighted_square_sum / weight_sum - manual_mean**2)
    manual_standard_deviation = manual_variance**0.5

    features = (
        engine.historical_features(
            states,
            metric_windows=("1h",),
            detection_horizon="1d",
            history_windows={"14d": "14d"},
            historical_evaluation_interval="1h",
            include_momentum_features=False,
        )
        .filter(pl.col("detection_endpoint_index") == 24)
        .collect()
    )

    assert features[
        "historical_reference__14d__weighted_mean__transaction_amount_mean"
    ].item() == pytest.approx(manual_mean, rel=1e-12, abs=1e-12)

    # This assertion assumes the diagnostic rows expose the same second-moment
    # units as the production reduction.  If it fails, extend diagnostics with
    # an explicit weighted second-moment contribution rather than weakening
    # the test.
    assert features[
        "historical_reference__14d__weighted_standard_deviation__"
        "transaction_amount_mean"
    ].item() == pytest.approx(
        manual_standard_deviation,
        rel=1e-12,
        abs=1e-12,
    )


def test_component_specific_references_are_not_identical() -> None:
    engine = _hourly_engine()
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

    def reference(component: str) -> float:
        weights = {
            "subhour_slot": 0.0,
            "hour_of_day": 0.0,
            "weekday": 0.0,
            "ordinal_week_of_month": 0.0,
            "week_of_year": 0.0,
            "month_of_year": 0.0,
        }
        weights[component] = 1.0
        return (
            engine.historical_features(
                **common,
                periodicity_component_weights=weights,
            )
            .filter(pl.col("detection_endpoint_index") == 24)
            .select("historical_reference__14d__weighted_mean__transaction_amount_mean")
            .collect()
            .item()
        )

    hour_reference = reference("hour_of_day")
    weekday_reference = reference("weekday")

    assert hour_reference != pytest.approx(weekday_reference)
    assert abs(hour_reference - weekday_reference) > 20.0
