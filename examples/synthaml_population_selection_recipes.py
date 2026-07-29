"""Inspectable SynthAML population-selection and history-trimming recipes.

The canonical ``PolarsTemporalDatasetPreparer`` owns source normalization,
point-in-time eligibility, event anchors, entity support statistics, and
label-controlled development selection.  ``PolarsTemporalHistorySampler`` adds
optional bounded views for notebooks and local smoke runs.

None of these recipes claims that the source process is stationary.  Their
names describe the mechanical property they preserve: temporal coverage,
recency, or deterministic pseudo-random diversity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from temporal_mle import PolarsTemporalDatasetPreparer, PolarsTemporalHistorySampler


def _write(table: pl.DataFrame, output: Path, name: str) -> None:
    table.write_parquet(output / f"{name}.parquet")
    table.head(250).write_csv(output / f"{name}.preview.csv")


def run_recipes(
    *,
    alerts_path: Path,
    transactions_path: Path,
    output_directory: Path,
    reported: int = 2,
    dismissed: int = 2,
    minimum_transaction_count: int = 100,
    detection_horizon: str = "7d",
    maximum_rows_per_entity: int = 200,
) -> dict[str, pl.DataFrame]:
    output_directory.mkdir(parents=True, exist_ok=True)
    preparer = PolarsTemporalDatasetPreparer.from_synthaml_csv(
        str(alerts_path),
        str(transactions_path),
    )
    selection = preparer.select_development_segments(
        label_target_counts={"Reported": reported, "Dismissed": dismissed},
        minimum_transaction_count=minimum_transaction_count,
        detection_horizon=detection_horizon,
        minimum_pre_detection_transaction_count=10,
        minimum_detection_horizon_transaction_count=10,
        central_quantile_ranges={
            "interarrival_time_mean_seconds": (0.10, 0.90),
            "history_span_seconds": (0.10, 0.90),
        },
        inspection_entities_per_label=2,
    )
    selected = selection["selected_segments"].collect(engine="streaming").rechunk()
    complete = (
        preparer.point_in_time_transactions(selected_segments=selected.lazy())
        .collect(engine="streaming")
        .rechunk()
    )

    recipes = {
        "selected_segments": selected,
        "complete_selected_history": complete,
        "coverage_preserving_history": PolarsTemporalHistorySampler.trim_per_entity(
            complete.lazy(),
            maximum_rows_per_entity=maximum_rows_per_entity,
            strategy="coverage_preserving",
        ).collect(engine="streaming"),
        "recent_tail_history": PolarsTemporalHistorySampler.trim_per_entity(
            complete.lazy(),
            maximum_rows_per_entity=maximum_rows_per_entity,
            strategy="recent_tail",
        ).collect(engine="streaming"),
        "deterministic_hash_history": PolarsTemporalHistorySampler.trim_per_entity(
            complete.lazy(),
            maximum_rows_per_entity=maximum_rows_per_entity,
            strategy="deterministic_hash",
            identity_columns=("Size", "Channel"),
            random_seed=42,
        ).collect(engine="streaming"),
    }
    inspection = PolarsTemporalHistorySampler.phase_balanced_inspection_sample(
        complete.lazy(),
        detection_horizon=detection_horizon,
        historical_rows_per_entity=10,
        detection_rows_per_entity=15,
    )
    recipes["phase_balanced_inspection_sample"] = inspection["combined_sample"].collect(
        engine="streaming"
    )
    recipes["phase_balanced_inspection_integrity"] = (
        PolarsTemporalHistorySampler.inspection_sample_integrity(
            complete.lazy(),
            inspection["combined_sample"],
        )
    )

    for name, table in recipes.items():
        _write(table, output_directory, name)

    first_last = (
        complete.sort("AlertID", "Timestamp")
        .group_by("AlertID")
        .agg(
            pl.len().alias("complete_rows"),
            pl.col("Timestamp").first().alias("first_timestamp"),
            pl.col("Timestamp").last().alias("last_timestamp"),
            pl.col("Size").sum().alias("complete_signed_amount_mass"),
            pl.col("Size").abs().sum().alias("complete_absolute_amount_mass"),
        )
        .sort("AlertID")
    )
    _write(first_last, output_directory, "source_first_last_and_mass")
    recipes["source_first_last_and_mass"] = first_last

    contract = {
        "reported_entities": reported,
        "dismissed_entities": dismissed,
        "minimum_transaction_count": minimum_transaction_count,
        "detection_horizon": detection_horizon,
        "maximum_rows_per_entity": maximum_rows_per_entity,
        "feature_calculation_population": "complete_selected_history",
        "bounded_views_are_for": [
            "inspection",
            "notebook pedagogy",
            "local resource smoke tests",
        ],
    }
    (output_directory / "00_population_selection_contract.json").write_text(
        json.dumps(contract, indent=2)
    )
    return recipes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alerts", type=Path, required=True)
    parser.add_argument("--transactions", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--reported", type=int, default=2)
    parser.add_argument("--dismissed", type=int, default=2)
    parser.add_argument("--minimum-transaction-count", type=int, default=100)
    parser.add_argument("--detection-horizon", default="7d")
    parser.add_argument("--maximum-rows-per-entity", type=int, default=200)
    args = parser.parse_args()
    run_recipes(
        alerts_path=args.alerts,
        transactions_path=args.transactions,
        output_directory=args.output_directory,
        reported=args.reported,
        dismissed=args.dismissed,
        minimum_transaction_count=args.minimum_transaction_count,
        detection_horizon=args.detection_horizon,
        maximum_rows_per_entity=args.maximum_rows_per_entity,
    )


if __name__ == "__main__":
    main()
