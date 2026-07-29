"""End-to-end SynthAML feature-materialization vertical slice.

This demo uses complete selected transaction histories, persists every durable
boundary, calculates static, temporal, pooled, and scientific features, and
assembles one model/Feast-ready row per anchor.  It intentionally stops before
model training so the data and feature contract remains independently reviewable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from temporal_mle import (
    PolarsDetectionTrajectoryFeatureEngine,
    PolarsTemporalDatasetPreparer,
    PolarsTrajectoryFeatureIntegrityAuditor,
    PolarsTransactionSegmentStaticFeatureEngine,
    ScientificSequenceFeatureEngine,
)


def materialize(
    frame: pl.LazyFrame | pl.DataFrame,
    directory: Path,
    name: str,
    *,
    maximum_preview_columns: int = 40,
) -> pl.DataFrame:
    """Persist the complete Parquet table and a bounded human review surface.

    Wide feature snapshots may contain hundreds of legitimate columns. Writing
    every column into a CSV preview is slow, hard to inspect, and has caused
    editor/kernel instability. The Parquet file remains complete; the preview
    retains common identity columns plus the first bounded feature columns.
    """
    table = (
        frame.collect(engine="streaming") if isinstance(frame, pl.LazyFrame) else frame
    ).rechunk()
    table.write_parquet(directory / f"{name}.parquet")
    identity_candidates = (
        "sample_id",
        "AlertID",
        "Channel",
        "state_timestamp",
        "evaluation_timestamp",
        "event_anchor_timestamp",
        "metric_window",
        "final_outcome",
        "feature_schema_version",
    )
    identity = [column for column in identity_candidates if column in table.columns]
    remaining = [column for column in table.columns if column not in identity]
    preview_columns = [
        *identity,
        *remaining[: max(0, int(maximum_preview_columns) - len(identity))],
    ]
    table.select(preview_columns).head(500).write_csv(directory / f"{name}.preview.csv")
    print(
        f"{name}: rows={table.height:,}, columns={table.width:,}, "
        f"preview_columns={len(preview_columns):,}"
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alerts", required=True)
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--output-directory", default="data/end_to_end_feature_demo")
    parser.add_argument("--reported", type=int, default=6)
    parser.add_argument("--dismissed", type=int, default=14)
    parser.add_argument("--minimum-transaction-count", type=int, default=2000)
    parser.add_argument("--base-interval", default="5m")
    parser.add_argument("--detection-horizon", default="7d")
    parser.add_argument("--history-window", default="90d")
    parser.add_argument("--historical-evaluation-interval", default="1h")
    parser.add_argument("--sequence-interval", default="1h")
    parser.add_argument(
        "--minimum-pre-detection-transaction-count", type=int, default=10
    )
    parser.add_argument(
        "--minimum-detection-horizon-transaction-count", type=int, default=10
    )
    parser.add_argument(
        "--metric-window",
        action="append",
        dest="metric_windows",
        help="Repeat to override the default 5m/1h/6h/24h metric grid.",
    )
    args = parser.parse_args()
    out = Path(args.output_directory)
    out.mkdir(parents=True, exist_ok=True)
    (out / "00_run_contract.json").write_text(json.dumps(vars(args), indent=2))

    preparer = PolarsTemporalDatasetPreparer.from_synthaml_csv(
        args.alerts, args.transactions
    )
    selection = preparer.select_development_segments(
        label_target_counts={"Reported": args.reported, "Dismissed": args.dismissed},
        minimum_transaction_count=args.minimum_transaction_count,
        detection_horizon=args.detection_horizon,
        minimum_pre_detection_transaction_count=(
            args.minimum_pre_detection_transaction_count
        ),
        minimum_detection_horizon_transaction_count=(
            args.minimum_detection_horizon_transaction_count
        ),
        central_quantile_ranges={
            "interarrival_time_mean_seconds": (0.25, 0.75),
            "history_span_seconds": (0.25, 0.75),
        },
        inspection_entities_per_label=3,
    )
    selected = materialize(selection["selected_segments"], out, "01_selected_segments")
    materialize(selection["development_selection_report"], out, "02_selection_report")
    history = preparer.point_in_time_transactions(
        selected_segments=selection["selected_segments"]
    )
    history_table = materialize(history, out, "03_complete_selected_history")
    anchors = selected.lazy().select(
        "AlertID", "event_anchor_timestamp", "final_outcome", "alert_raised_timestamp"
    )

    static_engine = PolarsTransactionSegmentStaticFeatureEngine(
        history,
        anchors,
        segment_context_columns=("final_outcome", "alert_raised_timestamp"),
    )
    materialize(static_engine.entity_features(), out, "04_static_entity_features")
    materialize(static_engine.channel_features(), out, "05_static_channel_features")
    channels = sorted(history_table["Channel"].unique().to_list())
    keys = [
        "AlertID",
        "event_anchor_timestamp",
        "final_outcome",
        "alert_raised_timestamp",
    ]
    materialize(
        static_engine.wide_channel_features(channels=channels),
        out,
        "05_static_channel_features_wide",
    )

    trajectory_engine = PolarsDetectionTrajectoryFeatureEngine(
        history.select("AlertID", "Timestamp", "Size", "Channel"),
        anchors,
        optional_label_column="final_outcome",
        anchor_context_columns=("alert_raised_timestamp",),
        base_interval=args.base_interval,
    )
    bins = trajectory_engine.bin_table()
    materialize(bins, out, "06_anchor_relative_bins")
    mass = PolarsTrajectoryFeatureIntegrityAuditor.bin_mass_reconciliation(
        history.select("AlertID", "Timestamp", "Size", "Channel"), bins
    )
    materialize(mass, out, "07_bin_mass_reconciliation")

    metric_windows = tuple(
        dict.fromkeys(args.metric_windows or (args.base_interval, "1h", "6h", "24h"))
    )
    states = trajectory_engine.detection_states(
        metric_windows=metric_windows,
        detection_horizon=args.detection_horizon,
    )
    materialize(states, out, "08_detection_states")
    persisted_states = pl.scan_parquet(out / "08_detection_states.parquet")
    expected = PolarsTrajectoryFeatureIntegrityAuditor.expected_endpoint_count(
        detection_horizon_seconds=trajectory_engine._duration_seconds(
            args.detection_horizon
        ),
        base_interval_seconds=trajectory_engine._base_interval_seconds,
    )
    state_audit = PolarsTrajectoryFeatureIntegrityAuditor.detection_state_integrity(
        persisted_states, expected_endpoint_count=expected
    )
    materialize(state_audit, out, "09_detection_state_integrity")

    required_momentum_windows = {"1h", "6h", "24h"}
    include_momentum_features = required_momentum_windows.issubset(set(metric_windows))
    contextual = trajectory_engine.historical_features(
        persisted_states,
        metric_windows=metric_windows,
        detection_horizon=args.detection_horizon,
        history_windows={"review_history": args.history_window},
        historical_evaluation_interval=args.historical_evaluation_interval,
        include_momentum_features=include_momentum_features,
    )
    contextual_table = materialize(contextual, out, "10_contextual_detection_features")
    persisted_contextual = pl.scan_parquet(
        out / "10_contextual_detection_features.parquet"
    )
    z_columns = [
        c for c in contextual_table.columns if c.startswith("standardized_deviation__")
    ]
    pooled = trajectory_engine.pool_detection_trajectory(
        persisted_contextual,
        metric_columns=(
            "transaction_count",
            "transaction_amount_flow",
            "absolute_transaction_amount_flow",
            "transaction_amount_mean",
            *z_columns[:8],
        ),
    )
    pooled_table = materialize(pooled, out, "11_pooled_detection_features")
    pl.scan_parquet(out / "11_pooled_detection_features.parquet")
    materialize(
        trajectory_engine.wide_pooled_features(
            pooled_table.lazy(),
            channels=channels,
            metric_windows=metric_windows,
        ),
        out,
        "11_pooled_detection_features_wide",
    )

    sequence_interval_seconds = trajectory_engine._duration_seconds(
        args.sequence_interval
    )
    detection_horizon_seconds = trajectory_engine._duration_seconds(
        args.detection_horizon
    )
    spectral_minimum_period = f"{int(2 * sequence_interval_seconds)}s"
    spectral_maximum_period = f"{int(min(3 * 86_400, detection_horizon_seconds))}s"
    scientific = ScientificSequenceFeatureEngine(
        pl.scan_parquet(out / "06_anchor_relative_bins.parquet"),
        optional_label_column="final_outcome",
        anchor_context_columns=("alert_raised_timestamp",),
    ).build(
        detection_horizon=args.detection_horizon,
        historical_block_count=4,
        sequence_interval=args.sequence_interval,
        spectral_method="lomb_scargle",
        spectral_minimum_period=spectral_minimum_period,
        spectral_maximum_period=spectral_maximum_period,
    )
    scientific_table = materialize(scientific, out, "12_scientific_sequence_features")
    scientific_engine = ScientificSequenceFeatureEngine(
        pl.scan_parquet(out / "06_anchor_relative_bins.parquet"),
        optional_label_column="final_outcome",
        anchor_context_columns=("alert_raised_timestamp",),
    )
    materialize(
        scientific_engine.wide_features(scientific_table, channels=channels),
        out,
        "12_scientific_sequence_features_wide",
    )

    # One flat feature snapshot per anchor is the explicit model/Feast boundary.
    # All wide inputs are scanned from durable stage boundaries so the final
    # assembly does not retain the full upstream rolling/scientific graphs.
    final = (
        pl.scan_parquet(out / "04_static_entity_features.parquet")
        .join(
            pl.scan_parquet(out / "05_static_channel_features_wide.parquet"),
            on=keys,
            how="left",
            validate="1:1",
        )
        .join(
            pl.scan_parquet(out / "11_pooled_detection_features_wide.parquet"),
            on=keys,
            how="left",
            validate="1:1",
        )
        .join(
            pl.scan_parquet(out / "12_scientific_sequence_features_wide.parquet"),
            on=keys,
            how="left",
            validate="1:1",
        )
        .with_columns(
            pl.col("event_anchor_timestamp").alias("evaluation_timestamp"),
            pl.concat_str(
                pl.col("AlertID").cast(pl.String),
                pl.col("event_anchor_timestamp").dt.strftime("%Y%m%dT%H%M%S"),
                separator="::",
            ).alias("sample_id"),
            pl.lit("temporal_feature_schema_v3_1").alias("feature_schema_version"),
        )
    )
    final_table = materialize(final, out, "13_final_feature_snapshot_table")
    integrity = final_table.select(
        pl.len().alias("row_count"),
        pl.col("AlertID").n_unique().alias("unique_entity_count"),
        pl.struct("AlertID", "evaluation_timestamp")
        .n_unique()
        .alias("unique_entity_evaluation_count"),
        pl.col("evaluation_timestamp").min().alias("first_evaluation_timestamp"),
        pl.col("evaluation_timestamp").max().alias("last_evaluation_timestamp"),
        (pl.col("evaluation_timestamp") <= pl.col("event_anchor_timestamp"))
        .all()
        .alias("evaluation_not_after_anchor"),
        pl.col("final_outcome")
        .filter(pl.col("final_outcome") == "Reported")
        .len()
        .alias("reported_rows"),
        pl.col("final_outcome")
        .filter(pl.col("final_outcome") == "Dismissed")
        .len()
        .alias("dismissed_rows"),
    ).with_columns(
        (
            (pl.col("row_count") == pl.col("unique_entity_count"))
            & (pl.col("row_count") == pl.col("unique_entity_evaluation_count"))
            & pl.col("evaluation_not_after_anchor")
            & (
                pl.col("reported_rows") + pl.col("dismissed_rows")
                == pl.col("row_count")
            )
        ).alias("passes_final_snapshot_integrity")
    )
    materialize(integrity, out, "14_final_feature_snapshot_integrity")
    if not integrity["passes_final_snapshot_integrity"].all():
        raise AssertionError("final feature snapshot integrity failed")
    print("End-to-end feature-materialization demo complete.")


if __name__ == "__main__":
    main()
