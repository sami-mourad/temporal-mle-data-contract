"""Fully visible calculation trace test for decomposed calendar-periodicity weighting.

The example uses one synthetic transaction segment whose amount is the sum of
an hour effect and a weekday effect.  This makes each periodicity component
human-auditable: hour-only and weekday-only historical references must differ.
Every intermediate table is persisted so code review can proceed from source
records to wrapped kernel contributions and final standardised deviations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from temporal_mle.polars_detection_trajectory_feature_engine import (
    PolarsDetectionTrajectoryFeatureEngine,
)


def build_fixture() -> tuple[pl.LazyFrame, pl.LazyFrame]:
    anchor = datetime(2025, 1, 15, 12, 0)
    rows: list[dict[str, object]] = []
    for offset in range(28 * 24):
        timestamp = anchor - timedelta(hours=28 * 24 - offset)
        weekday = timestamp.isoweekday() - 1
        rows.append(
            {
                "AlertID": 1,
                "Timestamp": timestamp,
                "Size": float(10 * timestamp.hour + 100 * weekday),
                "Channel": "credit__card",
            }
        )
    return (
        pl.DataFrame(rows).lazy(),
        pl.DataFrame(
            {
                "AlertID": [1],
                "event_anchor_timestamp": [anchor],
                "final_outcome": ["Reported"],
            }
        ).lazy(),
    )


def write_table(frame: pl.LazyFrame, output: Path, stem: str) -> pl.DataFrame:
    table = frame.collect()
    table.write_parquet(output / f"{stem}.parquet")
    table.write_csv(output / f"{stem}.csv")
    print(f"\n=== {stem} ===")
    print(table)
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-directory", default="data/periodicity_weighting_calculation_trace"
    )
    args = parser.parse_args()
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)

    transactions, anchors = build_fixture()
    engine = PolarsDetectionTrajectoryFeatureEngine(
        transactions,
        anchors,
        optional_label_column="final_outcome",
        base_interval="1h",
    )

    bins = engine.bin_table()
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
    )
    features = engine.historical_features(
        states,
        metric_windows=("1h",),
        detection_horizon="1d",
        history_windows={"14d": "14d"},
        historical_evaluation_interval="1h",
        include_momentum_features=False,
    )
    pooled = engine.pool_detection_trajectory(
        features,
        metric_columns=(
            "transaction_amount_mean",
            "standardized_deviation__14d__transaction_amount_mean",
        ),
    )

    write_table(bins.limit(48), output, "01_transaction_bins_first_48")
    write_table(states, output, "02_detection_states")
    diagnostic_table = write_table(
        diagnostics,
        output,
        "03_periodicity_weighting_diagnostics_terminal_endpoint",
    )
    write_table(
        features.select(
            "AlertID",
            "Channel",
            "state_timestamp",
            "detection_endpoint_index",
            "hour_of_day",
            "weekday",
            "transaction_amount_mean",
            "historical_reference__14d__weighted_mean__transaction_amount_mean",
            "historical_reference__14d__weighted_standard_deviation__transaction_amount_mean",
            "standardized_deviation__14d__transaction_amount_mean",
        ).sort("state_timestamp"),
        output,
        "04_historical_features",
    )
    write_table(pooled, output, "05_pooled_detection_trajectory")

    reconstruction = diagnostic_table.select(
        (
            pl.col("weighted_metric_contribution").sum()
            / pl.col("effective_observation_weight").sum()
        ).alias("manually_reconstructed_weighted_mean")
    )
    reconstruction.write_csv(output / "06_manual_weighted_mean_reconstruction.csv")
    print("\n=== 06_manual_weighted_mean_reconstruction ===")
    print(reconstruction)


if __name__ == "__main__":
    main()
