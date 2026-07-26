"""Auditable SynthAML feature-flow review harness.

This script deliberately separates two populations:

* ``full_selected_history`` is used for every feature calculation;
* ``visible_100_transactions`` is only a human-readable evidence table.

The harness saves narrow intermediate matrices and two independent numerical
reconstructions:

1. a direct raw-event trailing-window calculation versus the engine state;
2. a diagnostic historical weighted mean versus the generated feature column.

Run from the installed temporal-mle-data-contract repository environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl

from temporal_mle.polars_detection_trajectory_feature_engine import (
    PolarsDetectionTrajectoryFeatureEngine,
)
from temporal_mle.temporal_dataset_preparer import PolarsTemporalDatasetPreparer


def write_evidence(
    frame: pl.LazyFrame | pl.DataFrame,
    output: Path,
    stem: str,
    *,
    csv_columns: tuple[str, ...] | None = None,
    csv_limit: int = 500,
) -> pl.DataFrame:
    table = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
    table.write_parquet(output / f"{stem}.parquet")
    visible = table
    if csv_columns is not None:
        existing = [name for name in csv_columns if name in visible.columns]
        visible = visible.select(existing)
    visible.head(csv_limit).write_csv(output / f"{stem}.csv")
    print(f"\n=== {stem} ===")
    print(f"shape={table.shape}")
    print(table.schema)
    print(visible.head(min(csv_limit, 30)))
    return table


def evenly_spaced_rows(
    frame: pl.LazyFrame,
    *,
    entity_column: str,
    timestamp_column: str,
    quota: int,
) -> pl.LazyFrame:
    """Select visually distributed rows without using them for calculation."""
    return (
        frame.sort([entity_column, timestamp_column])
        .with_columns(
            pl.int_range(0, pl.len()).over(entity_column).alias("__row_index"),
            pl.len().over(entity_column).alias("__partition_size"),
        )
        .with_columns(
            (
                pl.col("__row_index").cast(pl.Float64)
                * float(quota)
                / pl.col("__partition_size").cast(pl.Float64)
            )
            .floor()
            .clip(upper_bound=quota - 1)
            .cast(pl.Int64)
            .alias("__display_slot")
        )
        .group_by(entity_column, "__display_slot", maintain_order=True)
        .agg(pl.all().first())
        .drop("__display_slot", "__row_index", "__partition_size")
    )


def direct_terminal_window_guardrail(
    history: pl.LazyFrame,
    states: pl.LazyFrame,
    *,
    entity_id: int,
    channel: str,
    metric_window: str,
    window_seconds: int,
) -> pl.DataFrame:
    terminal = (
        states.filter(
            (pl.col("AlertID") == entity_id)
            & (pl.col("Channel") == channel)
            & (pl.col("metric_window") == metric_window)
        )
        .sort("state_timestamp")
        .tail(1)
        .collect()
    )
    if terminal.height != 1:
        raise RuntimeError("terminal detection state was not uniquely identified")
    endpoint = terminal["state_timestamp"][0]
    lower = endpoint - __import__("datetime").timedelta(seconds=window_seconds)

    direct = (
        history.filter(
            (pl.col("AlertID") == entity_id)
            & (pl.col("Channel") == channel)
            & (pl.col("Timestamp") > pl.lit(lower))
            & (pl.col("Timestamp") <= pl.lit(endpoint))
        )
        .select(
            pl.len().cast(pl.Float64).alias("direct_transaction_count"),
            pl.col("Size").sum().alias("direct_transaction_amount_flow"),
            pl.col("Size").abs().sum().alias("direct_absolute_amount_flow"),
            pl.col("Size").mean().alias("direct_transaction_amount_mean"),
            pl.col("Size").std().alias("direct_transaction_amount_std"),
        )
        .collect()
    )

    engine = terminal.select(
        pl.lit(entity_id).alias("AlertID"),
        pl.lit(channel).alias("Channel"),
        pl.lit(endpoint).alias("state_timestamp"),
        pl.lit(metric_window).alias("metric_window"),
        pl.col("transaction_count").alias("engine_transaction_count"),
        pl.col("transaction_amount_flow").alias("engine_transaction_amount_flow"),
        pl.col("absolute_transaction_amount_flow").alias(
            "engine_absolute_amount_flow"
        ),
        pl.col("transaction_amount_mean").alias("engine_transaction_amount_mean"),
        pl.col("transaction_amount_standard_deviation").alias(
            "engine_transaction_amount_std"
        ),
    )
    return pl.concat([engine, direct], how="horizontal").with_columns(
        (
            pl.col("engine_transaction_count")
            - pl.col("direct_transaction_count")
        ).alias("count_difference"),
        (
            pl.col("engine_transaction_amount_flow")
            - pl.col("direct_transaction_amount_flow")
        ).alias("amount_flow_difference"),
        (
            pl.col("engine_absolute_amount_flow")
            - pl.col("direct_absolute_amount_flow")
        ).alias("absolute_amount_flow_difference"),
        (
            pl.col("engine_transaction_amount_mean")
            - pl.col("direct_transaction_amount_mean")
        ).alias("amount_mean_difference"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alerts", required=True)
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--output-directory", default="data/feature_flow_audit")
    parser.add_argument("--minimum-transaction-count", type=int, default=2_000)
    parser.add_argument("--detection-horizon", default="7d")
    parser.add_argument("--base-interval", default="5m")
    parser.add_argument("--history-window", default="90d")
    parser.add_argument("--historical-evaluation-interval", default="5m")
    args = parser.parse_args()

    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    contract: dict[str, Any] = vars(args)
    (output / "00_run_contract.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )

    preparer = PolarsTemporalDatasetPreparer.from_synthaml_csv(
        args.alerts,
        args.transactions,
    )
    selection = preparer.select_development_segments(
        label_target_counts={"Reported": 2, "Dismissed": 2},
        minimum_transaction_count=args.minimum_transaction_count,
        central_quantile_ranges={
            "interarrival_time_mean_seconds": (0.25, 0.75),
            "history_span_seconds": (0.25, 0.75),
        },
        inspection_entities_per_label=2,
    )
    selected = write_evidence(
        selection["selected_segments"],
        output,
        "01_selected_segments",
    )
    write_evidence(
        selection["development_selection_report"],
        output,
        "02_selection_report",
    )

    full_history = preparer.point_in_time_transactions(
        selected_segments=selection["selected_segments"]
    )
    profile = full_history.group_by("AlertID", "final_outcome").agg(
        pl.len().alias("transaction_count"),
        pl.col("Timestamp").min().alias("first_transaction_timestamp"),
        pl.col("Timestamp").max().alias("last_transaction_timestamp"),
        pl.col("Channel").n_unique().alias("channel_count"),
        pl.col("Size").sum().alias("amount_flow"),
        pl.col("Size").abs().sum().alias("absolute_amount_flow"),
    )
    write_evidence(profile, output, "03_full_history_profile")

    visible_100 = evenly_spaced_rows(
        full_history,
        entity_column="AlertID",
        timestamp_column="Timestamp",
        quota=25,
    ).sort("AlertID", "Timestamp")
    write_evidence(
        visible_100,
        output,
        "04_visible_100_transactions",
        csv_columns=(
            "AlertID",
            "final_outcome",
            "Timestamp",
            "Channel",
            "Size",
            "event_anchor_timestamp",
        ),
        csv_limit=100,
    )

    anchors = selected.lazy().select(
        "AlertID", "event_anchor_timestamp", "final_outcome"
    )
    engine = PolarsDetectionTrajectoryFeatureEngine(
        full_history.select("AlertID", "Timestamp", "Size", "Channel"),
        anchors,
        optional_label_column="final_outcome",
        base_interval=args.base_interval,
    )

    bins = engine.bin_table()
    write_evidence(
        bins,
        output,
        "05_transaction_bins",
        csv_columns=(
            "AlertID",
            "Channel",
            "state_timestamp",
            "base_interval_transaction_count",
            "base_interval_transaction_amount_flow",
            "base_interval_absolute_transaction_amount_flow",
            "base_interval_interarrival_count",
            "base_interval_interarrival_sum_seconds",
        ),
    )

    metric_windows = (args.base_interval, "1h", "6h")
    states = engine.detection_states(
        metric_windows=metric_windows,
        detection_horizon=args.detection_horizon,
    )
    states_table = write_evidence(
        states,
        output,
        "06_detection_states",
        csv_columns=(
            "AlertID",
            "final_outcome",
            "Channel",
            "state_timestamp",
            "detection_endpoint_index",
            "metric_window",
            "transaction_count",
            "transaction_amount_flow",
            "absolute_transaction_amount_flow",
            "transaction_amount_mean",
            "transaction_amount_standard_deviation",
            "interarrival_time_mean_seconds",
            "subhour_slot",
            "hour_of_day",
            "weekday",
            "ordinal_week_of_month",
            "week_of_year",
            "month_of_year",
        ),
    )

    selected_id = int(selected.sort("AlertID")["AlertID"][0])
    channel = (
        full_history.filter(pl.col("AlertID") == selected_id)
        .group_by("Channel")
        .agg(pl.len().alias("n"))
        .sort("n", descending=True)
        .collect()["Channel"][0]
    )

    direct_guardrail = direct_terminal_window_guardrail(
        full_history,
        states,
        entity_id=selected_id,
        channel=channel,
        metric_window="1h",
        window_seconds=3_600,
    )
    write_evidence(direct_guardrail, output, "07_direct_terminal_state_guardrail")

    expected_endpoints = int(
        engine._duration_seconds(args.detection_horizon)
        / engine._base_interval_seconds
    )
    endpoint_counts = (
        states.group_by("AlertID", "Channel", "metric_window")
        .agg(pl.len().alias("actual_endpoint_count"))
        .with_columns(
            pl.lit(expected_endpoints).alias("expected_endpoint_count"),
            (pl.col("actual_endpoint_count") == expected_endpoints).alias("passes"),
        )
    )
    write_evidence(endpoint_counts, output, "08_endpoint_count_guardrails")

    diagnostic_states = states.filter(
        (pl.col("AlertID") == selected_id)
        & (pl.col("Channel") == channel)
        & (pl.col("metric_window") == "1h")
    )
    diagnostics = engine.periodicity_weighting_diagnostics(
        diagnostic_states,
        metric="transaction_amount_mean",
        metric_window="1h",
        history_name="review_history",
        detection_horizon=args.detection_horizon,
        history_windows={"review_history": args.history_window},
        historical_evaluation_interval=args.historical_evaluation_interval,
        entity_value=selected_id,
        channel_value=channel,
        detection_endpoint_index=expected_endpoints,
    )
    diagnostic_table = write_evidence(
        diagnostics,
        output,
        "09_periodicity_weighting_diagnostics",
    )

    contextual = engine.historical_features(
        diagnostic_states,
        metric_windows=("1h",),
        detection_horizon=args.detection_horizon,
        history_windows={"review_history": args.history_window},
        historical_evaluation_interval=args.historical_evaluation_interval,
        include_momentum_features=False,
    )
    contextual_table = write_evidence(
        contextual,
        output,
        "10_contextual_detection_features",
        csv_columns=(
            "AlertID",
            "Channel",
            "state_timestamp",
            "detection_endpoint_index",
            "transaction_amount_mean",
            "historical_reference__review_history__weighted_mean__transaction_amount_mean",
            "historical_reference__review_history__weighted_standard_deviation__transaction_amount_mean",
            "standardized_deviation__review_history__transaction_amount_mean",
        ),
    )

    manual_mean = diagnostic_table.select(
        (
            pl.col("weighted_metric_contribution").sum()
            / pl.col("effective_observation_weight").sum()
        ).alias("manually_reconstructed_weighted_mean")
    )
    generated_mean = (
        contextual_table.filter(
            pl.col("detection_endpoint_index") == expected_endpoints
        )
        .select(
            pl.col(
                "historical_reference__review_history__weighted_mean__transaction_amount_mean"
            ).alias("generated_weighted_mean")
        )
    )
    reconstruction = pl.concat([manual_mean, generated_mean], how="horizontal").with_columns(
        (
            pl.col("manually_reconstructed_weighted_mean")
            - pl.col("generated_weighted_mean")
        ).alias("difference")
    )
    write_evidence(reconstruction, output, "11_weighted_mean_reconstruction")

    pooled = engine.pool_detection_trajectory(
        contextual,
        metric_columns=(
            "transaction_amount_mean",
            "standardized_deviation__review_history__transaction_amount_mean",
        ),
    )
    write_evidence(pooled, output, "12_pooled_detection_features")

    print("\nReview target:")
    print({"AlertID": selected_id, "Channel": channel})
    print("Inspect 07 and 11 first. Any non-zero material difference is a blocker.")


if __name__ == "__main__":
    main()
