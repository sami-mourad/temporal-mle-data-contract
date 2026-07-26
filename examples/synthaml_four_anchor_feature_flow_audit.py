"""Auditable four-segment SynthAML feature-flow demonstration.

The example deliberately maintains two different data surfaces:

``all_selected_history``
    Complete point-in-time-correct histories for two Reported and two Dismissed
    segments.  All bins, rolling states, historical references, and pooled
    features are calculated from this complete population.
``transactions_100``
    Exactly 25 deterministic inspection rows per segment: an *absolute quota*
    of ten rows from pre-detection history and fifteen rows from the final
    detection horizon.  The values 10 and 15 are row counts per entity, not
    divisors or percentages of the available phase populations.  This table is
    only for human review and never drives feature calculations.

The complete four-entity history is materialized once with Polars' streaming
engine before the audit branches.  This is an intentional notebook/example
boundary: it prevents several independent ``collect`` calls from replaying the
same large lazy graph and avoids retaining multiple Rust execution plans.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import polars as pl

from temporal_mle import (
    PolarsDetectionTrajectoryFeatureEngine,
    PolarsTemporalDatasetPreparer,
    PolarsTemporalHistorySampler,
    PolarsTrajectoryFeatureIntegrityAuditor,
)


def build_audit_sample(
    preparer: PolarsTemporalDatasetPreparer,
    *,
    minimum_transaction_count: int,
    detection_horizon: str,
    historical_rows_per_entity: int = 10,
    detection_rows_per_entity: int = 15,
) -> dict[str, pl.DataFrame]:
    """Select, materialize once, sample for inspection, and verify row laws.

    ``historical_rows_per_entity`` and ``detection_rows_per_entity`` are exact
    maximum row quotas per selected entity.  For four entities, defaults 10 and
    15 therefore produce 40 historical and 60 detection inspection rows when
    each phase has sufficient support.  They do not mean one-in-ten or
    one-in-fifteen sampling.
    """
    selection = preparer.select_development_segments(
        label_target_counts={"Reported": 2, "Dismissed": 2},
        minimum_transaction_count=minimum_transaction_count,
        central_quantile_ranges={
            "interarrival_time_mean_seconds": (0.25, 0.75),
            "history_span_seconds": (0.25, 0.75),
        },
        detection_horizon=detection_horizon,
        minimum_pre_detection_transaction_count=historical_rows_per_entity,
        minimum_detection_horizon_transaction_count=detection_rows_per_entity,
        inspection_entities_per_label=2,
    )

    # Selection tables are tiny and are materialized independently.
    selected_segments = selection["selected_segments"].collect(engine="streaming")
    inspection_segments = selection["inspection_segments"].collect(engine="streaming")
    selection_report = selection["development_selection_report"].collect(engine="streaming")
    if selected_segments.height != 4:
        raise RuntimeError(
            "the requested four-segment audit population was not available; "
            f"selected {selected_segments.height} segments"
        )

    # Materialize the complete selected histories once.  Downstream branches
    # use cheap DataFrame.lazy() plans rather than re-executing source CSV scans,
    # segment aggregation, selection joins, and point-in-time filtering.
    history_columns = [
        "AlertID",
        "Timestamp",
        "Size",
        "Channel",
        "event_anchor_timestamp",
        "final_outcome",
        "alert_raised_timestamp",
    ]
    all_selected_history = (
        preparer.point_in_time_transactions(
            selected_segments=selected_segments.lazy()
        )
        .select(history_columns)
        .sort("AlertID", "Timestamp")
        .collect(engine="streaming")
        .rechunk()
    )

    samples = PolarsTemporalHistorySampler.phase_balanced_inspection_sample(
        all_selected_history.lazy(),
        detection_horizon=detection_horizon,
        historical_rows_per_entity=historical_rows_per_entity,
        detection_rows_per_entity=detection_rows_per_entity,
    )
    historical_sample = samples["historical_sample"].collect(engine="streaming")
    detection_sample = samples["detection_sample"].collect(engine="streaming")
    transactions_100 = (
        samples["combined_sample"].collect(engine="streaming").rechunk()
    )

    expected_historical = 4 * historical_rows_per_entity
    expected_detection = 4 * detection_rows_per_entity
    expected_total = expected_historical + expected_detection
    if historical_sample.height != expected_historical:
        raise AssertionError(
            f"expected {expected_historical} historical inspection rows, "
            f"observed {historical_sample.height}"
        )
    if detection_sample.height != expected_detection:
        raise AssertionError(
            f"expected {expected_detection} detection inspection rows, "
            f"observed {detection_sample.height}"
        )
    if transactions_100.height != expected_total:
        raise AssertionError(
            f"expected {expected_total} total inspection rows, "
            f"observed {transactions_100.height}"
        )

    source_phases = PolarsTemporalHistorySampler.split_history_and_detection(
        all_selected_history.lazy(),
        detection_horizon=detection_horizon,
    )
    source_phase_counts = pl.concat(
        [
            source_phases["historical"]
            .group_by("AlertID")
            .agg(pl.len().alias("available_phase_row_count"))
            .with_columns(pl.lit("historical").alias("sample_phase")),
            source_phases["detection"]
            .group_by("AlertID")
            .agg(pl.len().alias("available_phase_row_count"))
            .with_columns(pl.lit("detection").alias("sample_phase")),
        ],
        how="vertical_relaxed",
    ).collect(engine="streaming")
    requested_quota = pl.DataFrame(
        {
            "sample_phase": ["historical", "detection"],
            "requested_rows_per_entity": [
                historical_rows_per_entity,
                detection_rows_per_entity,
            ],
        }
    )
    phase_counts = (
        transactions_100.group_by("AlertID", "sample_phase")
        .agg(pl.len().alias("sample_row_count"))
        .join(
            source_phase_counts,
            on=["AlertID", "sample_phase"],
            how="left",
            validate="1:1",
        )
        .join(
            requested_quota,
            on="sample_phase",
            how="left",
            validate="m:1",
        )
        .with_columns(
            (
                pl.col("sample_row_count")
                / pl.col("available_phase_row_count").cast(pl.Float64)
            ).alias("realized_phase_sampling_fraction")
        )
        .sort("AlertID", "sample_phase")
    )
    expected_counts = {
        "historical": historical_rows_per_entity,
        "detection": detection_rows_per_entity,
    }
    for row in phase_counts.iter_rows(named=True):
        if row["sample_row_count"] != expected_counts[row["sample_phase"]]:
            raise AssertionError(f"phase quota violation: {row}")

    sample_integrity = PolarsTemporalHistorySampler.inspection_sample_integrity(
        all_selected_history.lazy(),
        transactions_100.lazy(),
    )
    if not sample_integrity["sample_is_contained_in_source"].all():
        raise AssertionError("inspection sample contains rows absent from full history")

    return {
        "selected_segments": selected_segments,
        "inspection_segments": inspection_segments,
        "development_selection_report": selection_report,
        "all_selected_history": all_selected_history,
        "historical_sample": historical_sample,
        "detection_sample": detection_sample,
        "transactions_100": transactions_100,
        "phase_sample_counts": phase_counts,
        "inspection_sample_integrity": sample_integrity,
    }


def persist(table: pl.DataFrame, output: Path, stem: str) -> pl.DataFrame:
    """Write full Parquet evidence and a review-friendly CSV copy."""
    table.write_parquet(output / f"{stem}.parquet")
    table.write_csv(output / f"{stem}.csv")
    print(f"\n=== {stem}: {table.shape} ===")
    with pl.Config(tbl_rows=20, tbl_cols=20, fmt_str_lengths=80):
        print(table.head(20))
    return table


def _collect_and_persist(
    frame: pl.LazyFrame,
    output: Path,
    stem: str,
    *,
    engine: str = "streaming",
) -> pl.DataFrame:
    return persist(frame.collect(engine=engine), output, stem)


def run_feature_flow(
    sample: dict[str, pl.DataFrame],
    *,
    output: Path,
    detection_horizon: str,
    base_interval: str = "5m",
    metric_windows: tuple[str, ...] = ("5m", "1h"),
    historical_evaluation_interval: str = "1h",
) -> dict[str, pl.DataFrame]:
    """Calculate and persist the complete four-segment feature-flow evidence."""
    selected = sample["selected_segments"]
    anchors = selected.lazy().select(
        "AlertID",
        "event_anchor_timestamp",
        "final_outcome",
    )
    engine = PolarsDetectionTrajectoryFeatureEngine(
        sample["all_selected_history"]
        .lazy()
        .select("AlertID", "Timestamp", "Size", "Channel"),
        anchors,
        optional_label_column="final_outcome",
        base_interval=base_interval,
    )

    bins = engine.bin_table()
    states = engine.detection_states(
        metric_windows=metric_windows,
        detection_horizon=detection_horizon,
    )
    bin_mass = PolarsTrajectoryFeatureIntegrityAuditor.bin_mass_reconciliation(
        sample["all_selected_history"]
        .lazy()
        .select("AlertID", "Timestamp", "Size", "Channel"),
        bins,
    )
    expected_endpoint_count = int(
        engine._duration_seconds(detection_horizon)
        / engine._base_interval_seconds
    )
    state_integrity = PolarsTrajectoryFeatureIntegrityAuditor.detection_state_integrity(
        states,
        expected_endpoint_count=expected_endpoint_count,
    )
    if not bin_mass["passes_mass_conservation"].all():
        raise AssertionError("raw-to-bin mass reconciliation failed")
    if not state_integrity["passes_detection_state_integrity"].all():
        raise AssertionError(f"detection state integrity failed:\n{state_integrity}")

    features = engine.historical_features(
        states,
        metric_windows=metric_windows,
        detection_horizon=detection_horizon,
        history_windows={"all": None},
        historical_evaluation_interval=historical_evaluation_interval,
        include_momentum_features=False,
    )
    diagnostic_window = "1h" if "1h" in metric_windows else metric_windows[0]
    diagnostics = engine.periodicity_weighting_diagnostics(
        states.filter(pl.col("metric_window") == diagnostic_window),
        metric="transaction_count",
        metric_window=diagnostic_window,
        history_name="all",
        detection_horizon=detection_horizon,
        history_windows={"all": None},
        historical_evaluation_interval=historical_evaluation_interval,
        detection_endpoint_index=expected_endpoint_count,
    )
    pooled = engine.pool_detection_trajectory(
        features,
        metric_columns=(
            "transaction_count",
            "transaction_amount_mean",
            "standardized_deviation__all__transaction_count",
            "standardized_deviation__all__transaction_amount_mean",
        ),
    )

    results: dict[str, pl.DataFrame] = {
        "base_interval_bins": _collect_and_persist(
            bins, output, "07_base_interval_bins"
        ),
        "bin_mass_reconciliation": persist(
            bin_mass, output, "08_bin_mass_reconciliation"
        ),
        "detection_state_integrity": persist(
            state_integrity, output, "09_detection_state_integrity"
        ),
        "detection_states": _collect_and_persist(
            states.select(
                "AlertID",
                "Channel",
                "state_timestamp",
                "detection_endpoint_index",
                "metric_window",
                "transaction_count",
                "transaction_amount_flow",
                "absolute_transaction_amount_flow",
                "transaction_amount_mean",
                "decayed_transaction_count",
                "decayed_transaction_effective_sample_size",
                "hour_of_day",
                "weekday",
                "ordinal_week_of_month",
                "week_of_year",
                "month_of_year",
            ),
            output,
            "10_detection_states",
        ),
        "periodicity_diagnostics": _collect_and_persist(
            diagnostics,
            output,
            "11_terminal_periodicity_weight_diagnostics",
        ),
        "contextual_features": _collect_and_persist(
            features.select(
                "AlertID",
                "final_outcome",
                "Channel",
                "state_timestamp",
                "metric_window",
                "transaction_count",
                "transaction_amount_mean",
                "historical_reference__all__weighted_mean__transaction_count",
                "historical_reference__all__weighted_mean__transaction_amount_mean",
                "historical_reference__all__is_available__transaction_count",
                "historical_reference__all__is_degenerate__transaction_count",
                "standardized_deviation__all__transaction_count",
                "standardized_deviation__all__transaction_amount_mean",
            ),
            output,
            "12_contextual_detection_features",
        ),
        "pooled_features": _collect_and_persist(
            pooled, output, "13_pooled_features"
        ),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alerts", required=True)
    parser.add_argument("--transactions", required=True)
    parser.add_argument(
        "--output-directory",
        default="data/synthaml_four_anchor_feature_flow_audit",
    )
    parser.add_argument("--minimum-transaction-count", type=int, default=2_000)
    parser.add_argument("--detection-horizon", default="1d")
    parser.add_argument("--base-interval", default="5m")
    parser.add_argument(
        "--metric-window",
        action="append",
        dest="metric_windows",
        help="Repeat to override the bounded default 5m/1h grid.",
    )
    parser.add_argument(
        "--historical-evaluation-interval",
        default="1h",
        help="Use 5m for the full-resolution research run; 1h is the demo default.",
    )
    args = parser.parse_args()

    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    preparer = PolarsTemporalDatasetPreparer.from_synthaml_csv(
        args.alerts,
        args.transactions,
    )
    print(preparer.transactions.select(pl.len()).collect(), preparer.transactions.group_by('AlertID').agg(pl.len()).max().collect())
    sample = build_audit_sample(
        preparer,
        minimum_transaction_count=args.minimum_transaction_count,
        detection_horizon=args.detection_horizon,
    )
    persist(sample["selected_segments"], output, "01_selected_four_segments")
    persist(sample["development_selection_report"], output, "02_selection_report")
    persist(sample["phase_sample_counts"], output, "03_phase_sample_counts")
    persist(
        sample["inspection_sample_integrity"],
        output,
        "04_inspection_sample_integrity",
    )
    persist(sample["all_selected_history"], output, "05_complete_selected_history")
    persist(sample["transactions_100"], output, "06_diverse_100_transactions")
    run_feature_flow(
        sample,
        output=output,
        detection_horizon=args.detection_horizon,
        base_interval=args.base_interval,
        metric_windows=tuple(
            dict.fromkeys(args.metric_windows or (args.base_interval, "1h"))
        ),
        historical_evaluation_interval=args.historical_evaluation_interval,
    )


if __name__ == "__main__":
    main()
