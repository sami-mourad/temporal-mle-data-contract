"""Cold-start historical initialization for the SynthAML reference dataset.

This script intentionally stops before model training.  It demonstrates the
corrected data-layer contract:

* derive event anchors from terminal transactions;
* preserve alert dates as a separate source clock;
* simulate label-availability events explicitly;
* validate source, segment, and label assets;
* materialize transaction-segment static features;
* optionally persist normalized data to a SQLAlchemy/PostgreSQL repository.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from temporal_mle import (
    HistoricalPostgreSQLRepository,
    PolarsTemporalDatasetPreparer,
    PolarsTransactionSegmentStaticFeatureEngine,
    TemporalLabelAvailabilitySimulator,
    TemporalMLEDataLayerOrchestrator,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alerts", required=True)
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--output-directory", default="data/data_layer_initialization")
    parser.add_argument(
        "--database-url",
        default=None,
        help="PostgreSQL URL or sqlite:///... for a no-Docker local demonstration",
    )
    parser.add_argument("--minimum-transactions", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)

    preparer = PolarsTemporalDatasetPreparer.from_synthaml_csv(
        args.alerts,
        args.transactions,
    )
    repository = (
        HistoricalPostgreSQLRepository(args.database_url)
        if args.database_url
        else None
    )
    orchestrator = TemporalMLEDataLayerOrchestrator(
        historical_repository=repository
    )
    artifacts = orchestrator.initialize_cold_start_history(
        preparer,
        minimum_transaction_count=args.minimum_transactions,
        label_simulator=TemporalLabelAvailabilitySimulator(),
        persist=repository is not None,
    )

    artifacts["segment_metadata"].sink_parquet(output / "segment_metadata.parquet")
    artifacts["historical_transactions"].sink_parquet(
        output / "historical_transactions.parquet"
    )
    artifacts["label_events"].sink_parquet(output / "label_events.parquet")

    static_engine = PolarsTransactionSegmentStaticFeatureEngine(
        artifacts["historical_transactions"],
        artifacts["segment_metadata"],
        segment_context_columns=(
            "final_outcome",
            "alert_raised_timestamp",
            "alert_generation_lag_seconds",
        ),
    )
    static_engine.entity_features().sink_parquet(
        output / "transaction_segment_static_features.parquet"
    )

    for name, report in artifacts["validation_reports"].items():
        (output / f"validation__{name}.json").write_text(
            report.model_dump_json(indent=2)
        )

    print("Cold-start data-layer initialization complete")
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
