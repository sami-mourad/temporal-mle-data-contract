"""Known-answer scientific sequence trace with a two-hour periodic signal.

This example isolates the scientific layer from SynthAML preparation so the
sequence grid, expected period, detected period, and historical comparison are
visible in a few rows.  It complements the full end-to-end feature pipeline.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from temporal_mle import ScientificSequenceFeatureEngine


def build_fixture() -> tuple[pl.DataFrame, float]:
    anchor = datetime(2025, 1, 2, 0, 0)
    interval = timedelta(minutes=30)
    total_points = 48  # three historical blocks plus one detection block.
    expected_period_seconds = 2.0 * 60.0 * 60.0
    timestamps = [
        anchor - interval * (total_points - index - 1) for index in range(total_points)
    ]
    phase = np.arange(total_points, dtype=float)
    counts = 5.0 + 4.0 * np.sin(2.0 * np.pi * phase / 4.0)
    table = pl.DataFrame(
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
    ).with_columns(
        pl.when(pl.col("state_timestamp") > pl.lit(anchor - timedelta(hours=6)))
        .then(pl.lit("detection"))
        .otherwise(pl.lit("historical"))
        .alias("block_role")
    )
    return table, expected_period_seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("data/review/scientific_sequence_trace"),
    )
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)

    bins, expected_period = build_fixture()
    bins.write_parquet(args.output_directory / "00_known_period_bins.parquet")
    bins.write_csv(args.output_directory / "00_known_period_bins.csv")

    features = ScientificSequenceFeatureEngine(
        bins.drop("block_role").lazy(),
        optional_label_column="final_outcome",
    ).build(
        detection_horizon="6h",
        historical_block_count=3,
        sequence_interval="30m",
        signals=("transaction_count",),
        spectral_method="both",
        spectral_minimum_period="1h",
        spectral_maximum_period="4h",
        lomb_frequency_count=2_048,
    )
    features.write_parquet(args.output_directory / "01_scientific_features.parquet")
    features.write_csv(args.output_directory / "01_scientific_features.csv")

    column = (
        "advanced__transaction_count__lomb_scargle_peak_period_seconds__detection_value"
    )
    observed = float(features[column][0])
    relative_error = abs(observed - expected_period) / expected_period
    guardrail = {
        "expected_peak_period_seconds": expected_period,
        "observed_peak_period_seconds": observed,
        "relative_error": relative_error,
        "passes_known_period_guardrail": relative_error <= 0.05,
    }
    (args.output_directory / "02_known_period_guardrail.json").write_text(
        json.dumps(guardrail, indent=2),
        encoding="utf-8",
    )
    print(
        bins.select("state_timestamp", "block_role", "base_interval_transaction_count")
    )
    print(features)
    print(json.dumps(guardrail, indent=2))
    if not guardrail["passes_known_period_guardrail"]:
        raise AssertionError("scientific sequence known-period guardrail failed")


if __name__ == "__main__":
    main()
