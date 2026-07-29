"""Fast known-answer tests for the bounded scientific sequence layer."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from temporal_mle import ScientificSequenceFeatureEngine


def test_regular_sequence_is_right_closed_and_additive() -> None:
    sequence = ScientificSequenceFeatureEngine._regular_sequence(
        np.asarray([5.0, 10.0, 10.0, 15.0]),
        np.asarray([1.0, 2.0, 3.0, 4.0]),
        block_start_seconds=0.0,
        block_end_seconds=15.0,
        interval_seconds=5.0,
    )
    assert sequence.tolist() == [1.0, 5.0, 4.0]


def test_sample_entropy_constant_and_short_sequence_semantics() -> None:
    assert ScientificSequenceFeatureEngine._sample_entropy(
        np.ones(20),
        embedding_dimension=2,
        tolerance_ratio=0.2,
    ) == pytest.approx(0.0)
    assert np.isnan(
        ScientificSequenceFeatureEngine._sample_entropy(
            np.asarray([1.0, 2.0, 3.0]),
            embedding_dimension=2,
            tolerance_ratio=0.2,
        )
    )


def test_lomb_scargle_recovers_known_period() -> None:
    interval_seconds = 60.0
    expected_period_seconds = 600.0
    time = np.arange(240, dtype=float) * interval_seconds
    signal = np.sin(2.0 * np.pi * time / expected_period_seconds)
    result = ScientificSequenceFeatureEngine._lomb_scargle_summary(
        signal,
        sampling_interval_seconds=interval_seconds,
        minimum_period_seconds=300.0,
        maximum_period_seconds=1_200.0,
        frequency_count=2_048,
    )
    assert result["peak_period_seconds"] == pytest.approx(
        expected_period_seconds,
        rel=0.03,
    )
    assert 0.0 <= result["peak_power"] <= 1.0
    assert result["peak_to_mean_power_ratio"] > 1.0


def _periodic_bin_table() -> pl.LazyFrame:
    anchor = datetime(2025, 1, 2, 0, 0)
    interval = timedelta(minutes=30)
    total_points = 36  # two 6h historical blocks plus one 6h detection block.
    timestamps = [
        anchor - interval * (total_points - index - 1) for index in range(total_points)
    ]
    phase = np.arange(total_points, dtype=float)
    counts = 5.0 + 4.0 * np.sin(2.0 * np.pi * phase / 4.0)  # known 2h period.
    return pl.DataFrame(
        {
            "AlertID": [1] * total_points,
            "Channel": ["card"] * total_points,
            "event_anchor_timestamp": [anchor] * total_points,
            "final_outcome": ["Reported"] * total_points,
            "state_timestamp": timestamps,
            "base_interval_transaction_count": counts,
            "base_interval_transaction_amount_flow": counts * 10.0,
            "base_interval_absolute_transaction_amount_flow": counts * 10.0,
        }
    ).lazy()


def test_build_exposes_detection_and_historical_sequence_contract() -> None:
    features = ScientificSequenceFeatureEngine(
        _periodic_bin_table(),
        optional_label_column="final_outcome",
    ).build(
        detection_horizon="6h",
        historical_block_count=2,
        sequence_interval="30m",
        signals=("transaction_count",),
        spectral_method="both",
        spectral_minimum_period="1h",
        spectral_maximum_period="4h",
        lomb_frequency_count=1_024,
    )
    assert features.shape[0] == 1
    row = features.row(0, named=True)
    assert row["advanced_sequence_interval"] == "30m"
    assert row["advanced_detection_horizon"] == "6h"
    assert row["advanced_historical_block_count"] == 2
    assert row[
        "advanced__transaction_count__lomb_scargle_peak_period_seconds__detection_value"
    ] == pytest.approx(7_200.0, rel=0.08)
    assert row[
        "advanced__transaction_count__lomb_scargle_peak_period_seconds__historical_mean"
    ] == pytest.approx(7_200.0, rel=0.08)


def test_scientific_coarsening_stays_relative_to_unsnapped_anchor() -> None:
    anchor = datetime(2025, 1, 1, 12, 3)
    timestamps = [anchor - timedelta(minutes=5 * index) for index in range(5)]
    bins = pl.DataFrame(
        {
            "AlertID": [1] * 5,
            "Channel": ["card"] * 5,
            "event_anchor_timestamp": [anchor] * 5,
            "final_outcome": ["Reported"] * 5,
            "state_timestamp": timestamps,
            "base_interval_transaction_count": [1.0] * 5,
            "base_interval_transaction_amount_flow": [1.0] * 5,
            "base_interval_absolute_transaction_amount_flow": [1.0] * 5,
        }
    ).lazy()
    coarsened = (
        ScientificSequenceFeatureEngine(
            bins,
            optional_label_column="final_outcome",
        )
        ._coarsened_bins("10m")
        .collect()
        .sort("state_timestamp")
    )

    assert coarsened["state_timestamp"].to_list() == [
        anchor - timedelta(minutes=20),
        anchor - timedelta(minutes=10),
        anchor,
    ]
    assert coarsened["transaction_count"].to_list() == [1.0, 2.0, 2.0]
