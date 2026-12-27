"""Compare both internal kernel plans under the same six-axis time policy."""

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from temporal_mle import PolarsDetectionTrajectoryFeatureEngine


def fixture():
    anchor = datetime(2025, 1, 3, 12, 3, tzinfo=UTC).replace(tzinfo=None)
    steps = [i for i in range(204) if i % 7 not in (2, 4, 6)]
    events = pl.LazyFrame(
        {
            "AlertID": [1] * len(steps),
            "Timestamp": [anchor - timedelta(minutes=5 * i) for i in steps],
            "Size": [float((i * 13) % 71 - 19) for i in steps],
            "Channel": ["card"] * len(steps),
        }
    )
    anchors = pl.LazyFrame({"AlertID": [1], "event_anchor_timestamp": [anchor]})
    return PolarsDetectionTrajectoryFeatureEngine(events, anchors, base_interval="5m")


def test_precomputed_six_axis_moments_match_expansion():
    engine = fixture()

    def evaluate(mode):
        return (
            engine.historical_features(
                metric_windows=("15m",),
                detection_horizon="1h",
                history_windows={"half_day": "12h"},
                historical_evaluation_interval="5m",
                kernel_mode=mode,
                include_momentum_features=False,
            )
            .sort("state_timestamp")
            .collect()
        )

    expanded = evaluate("expanded")
    precomputed = evaluate("precomputed")
    assert expanded.height == 12
    assert (
        expanded["observed_base_interval_count"].min()
        < expanded["possible_base_interval_count"].max()
    )
    assert expanded["historical_reference__half_day__raw_state_count"].min() == 144
    assert_frame_equal(
        expanded, precomputed, check_exact=False, abs_tol=1e-9, rel_tol=1e-9
    )
    score = "standardized_deviation__half_day__transaction_count"
    assert (expanded[score] > 0.5).to_list() == (precomputed[score] > 0.5).to_list()


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), -float("inf")])
def test_invalid_periodicity_overrides(value):
    with pytest.raises(ValueError, match="finite"):
        fixture()._periodicity_kernel_map(
            component_weights={"weekday": value}, component_bandwidths=None
        )
