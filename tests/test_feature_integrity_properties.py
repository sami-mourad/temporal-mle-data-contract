"""Property and integrity tests for the complete temporal feature slice."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from temporal_mle import (
    DetectionTrajectoryPolicyContract,
    HistoricalPeriodicityPolicyContract,
    PolarsDetectionTrajectoryFeatureEngine,
    PolarsTrajectoryFeatureIntegrityAuditor,
)


def _engine(base_interval: str = "5m"):
    anchor = datetime(2025, 1, 1, 0, 3)
    tx = pl.DataFrame(
        {
            "AlertID": [1] * 6,
            "Timestamp": [anchor - timedelta(minutes=m) for m in [61, 59, 11, 6, 4, 0]],
            "Size": [-5.0, 7.0, 2.0, -3.0, 10.0, 20.0],
            "Channel": ["c"] * 6,
        }
    ).lazy()
    anchors = pl.DataFrame({"AlertID": [1], "event_anchor_timestamp": [anchor]}).lazy()
    return tx, PolarsDetectionTrajectoryFeatureEngine(
        tx, anchors, base_interval=base_interval
    )


def test_policy_contracts_reject_incoherent_grids() -> None:
    DetectionTrajectoryPolicyContract(base_interval="5m", detection_horizon="7d")
    HistoricalPeriodicityPolicyContract()
    with pytest.raises(ValueError):
        DetectionTrajectoryPolicyContract(base_interval="7m")


def test_anchor_relative_bins_conserve_mass_and_end_at_anchor() -> None:
    tx, engine = _engine()
    bins = engine.bin_table()
    audit = PolarsTrajectoryFeatureIntegrityAuditor.bin_mass_reconciliation(tx, bins)
    assert audit["passes_mass_conservation"].all()
    collected = bins.collect()
    assert collected["state_timestamp"].max() == datetime(2025, 1, 1, 0, 3)
    terminal = collected.filter(pl.col("state_timestamp") == datetime(2025, 1, 1, 0, 3))
    assert terminal["base_interval_transaction_count"].item() == 2
    assert terminal["base_interval_transaction_amount_flow"].item() == pytest.approx(
        30.0
    )


def test_detection_states_obey_cardinality_and_domain_laws() -> None:
    _, engine = _engine()
    states = engine.detection_states(
        metric_windows=("5m", "1h"), detection_horizon="1h"
    )
    audit = PolarsTrajectoryFeatureIntegrityAuditor.detection_state_integrity(
        states, expected_endpoint_count=12
    )
    assert audit["passes_detection_state_integrity"].all()
    assert set(audit["metric_window"].to_list()) == {"5m", "1h"}


def test_terminal_state_reconstructs_from_raw_events() -> None:
    tx, engine = _engine()
    states = engine.detection_states(metric_windows=("5m",), detection_horizon="5m")
    result = PolarsTrajectoryFeatureIntegrityAuditor.direct_window_reconstruction(
        tx,
        states,
        entity_value=1,
        channel_value="c",
        evaluation_timestamp=datetime(2025, 1, 1, 0, 3),
        metric_window_seconds=300,
        metric_window_name="5m",
    )
    for column in [c for c in result.columns if c.endswith("_difference")]:
        value = result[column].item()
        assert value is None or value == pytest.approx(0.0)


def test_degenerate_historical_reference_produces_null_zscore() -> None:
    anchor = datetime(2025, 1, 20)
    tx = pl.DataFrame(
        {
            "AlertID": [1] * 500,
            "Timestamp": [anchor - timedelta(hours=500 - i) for i in range(500)],
            "Size": [1.0] * 500,
            "Channel": ["c"] * 500,
        }
    ).lazy()
    anchors = pl.DataFrame({"AlertID": [1], "event_anchor_timestamp": [anchor]}).lazy()
    engine = PolarsDetectionTrajectoryFeatureEngine(tx, anchors, base_interval="1h")
    states = engine.detection_states(metric_windows=("1h",), detection_horizon="1d")
    features = engine.historical_features(
        states,
        metric_windows=("1h",),
        detection_horizon="1d",
        history_windows={"14d": "14d"},
        historical_evaluation_interval="1h",
        include_momentum_features=False,
    ).collect()
    assert features["historical_reference__14d__is_degenerate__transaction_count"].all()
    assert (
        features["standardized_deviation__14d__transaction_count"].null_count()
        == features.height
    )
