"""High-level orchestration for cold-start initialization and delayed replay.

The orchestrator is deliberately thin.  It composes independently testable
components and emits artifacts; it does not hide feature mathematics, database
transactions, validation reports, or supervision policy behind a monolithic
``run`` method.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl

from .historical_store import HistoricalPostgreSQLRepository
from .historical_stream_replay import DelayedSupervisionReplayBuilder
from .temporal_dataset_preparer import PolarsTemporalDatasetPreparer
from .temporal_label_availability import TemporalLabelAvailabilitySimulator
from .validation import PolarsBatchContractValidator


class TemporalMLEDataLayerOrchestrator:
    """Compose source preparation, validation, persistence, and supervision."""

    def __init__(
        self,
        *,
        validator: PolarsBatchContractValidator | None = None,
        historical_repository: HistoricalPostgreSQLRepository | None = None,
    ) -> None:
        self.validator = validator or PolarsBatchContractValidator()
        self.historical_repository = historical_repository

    @staticmethod
    def _records_from_polars(
        frame: pl.LazyFrame,
        *,
        rename: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        result = frame.collect()
        if rename:
            result = result.rename(rename)
        return result.to_dicts()

    def initialize_cold_start_history(
        self,
        preparer: PolarsTemporalDatasetPreparer,
        *,
        selected_segments: pl.LazyFrame | None = None,
        minimum_transaction_count: int = 20,
        label_simulator: TemporalLabelAvailabilitySimulator | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Prepare complete segments, validate them, and optionally persist them."""
        artifacts = preparer.prepare(
            selected_segments=selected_segments,
            minimum_transaction_count=minimum_transaction_count,
        )
        segments = artifacts["segment_metadata"]
        transactions = artifacts["historical_transactions"]
        simulator = label_simulator or TemporalLabelAvailabilitySimulator()
        label_events = simulator.build_label_events(segments)

        transaction_report = self.validator.validate_transaction_events(
            transactions,
            entity_column=preparer.entity_column,
            timestamp_column=preparer.transaction_timestamp_column,
            amount_column=preparer.transaction_amount_column,
            channel_column=preparer.channel_column,
        )
        segment_report = self.validator.validate_segment_metadata(
            segments,
            entity_column=preparer.entity_column,
        )
        label_report = self.validator.validate_label_events(
            label_events,
            entity_column=preparer.entity_column,
        )

        if persist:
            if self.historical_repository is None:
                raise ValueError("persist=True requires historical_repository")
            for report in (transaction_report, segment_report, label_report):
                if not report.successful:
                    failed = [
                        check.check_name for check in report.checks if not check.success
                    ]
                    raise ValueError(
                        f"{report.asset_name} failed validation: {failed or ['empty batch']}"
                    )
            self.historical_repository.create_schema()
            segment_records = self._records_from_polars(
                segments,
                rename={preparer.entity_column: "entity_id"},
            )
            transaction_records = self._records_from_polars(
                transactions.select(
                    preparer.entity_column,
                    preparer.transaction_timestamp_column,
                    preparer.transaction_amount_column,
                    preparer.channel_column,
                ),
                rename={
                    preparer.entity_column: "entity_id",
                    preparer.transaction_timestamp_column: "transaction_timestamp",
                    preparer.transaction_amount_column: "transaction_amount",
                    preparer.channel_column: "channel",
                },
            )
            label_records = self._records_from_polars(
                label_events,
                rename={preparer.entity_column: "entity_id"},
            )
            with self.historical_repository.engine.begin() as connection:
                self.historical_repository.write_segment_metadata(
                    segment_records, connection=connection
                )
                self.historical_repository.write_transaction_events(
                    transaction_records,
                    zone="cold-start",
                    connection=connection,
                )
                self.historical_repository.write_label_events(
                    label_records, connection=connection
                )

        return {
            **artifacts,
            "label_events": label_events,
            "validation_reports": {
                "transactions": transaction_report,
                "segments": segment_report,
                "labels": label_report,
            },
        }

    def assemble_matured_training_examples(
        self,
        *,
        feature_snapshots: pl.LazyFrame,
        label_events: pl.LazyFrame,
        training_cutoff_timestamp: datetime,
        entity_column: str = "AlertID",
    ) -> pl.LazyFrame:
        builder = DelayedSupervisionReplayBuilder(entity_column=entity_column)
        return builder.matured_training_examples(
            feature_snapshots,
            label_events,
            training_cutoff_timestamp=training_cutoff_timestamp,
        )
