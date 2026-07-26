"""Historical event-time replay and delayed-supervision assembly.

Replay emits transaction chunks in event-time order while preserving the fact
that labels arrive independently.  Intermediate feature snapshots are pending;
no default negative label is manufactured.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from uuid import uuid5, NAMESPACE_URL

import polars as pl


class HistoricalStreamReplaySimulator:
    """Create deterministic incoming-event chunks from a historical table."""

    def __init__(
        self,
        transactions: pl.LazyFrame,
        segment_metadata: pl.LazyFrame,
        *,
        entity_column: str = "AlertID",
        transaction_timestamp_column: str = "Timestamp",
        event_anchor_timestamp_column: str = "event_anchor_timestamp",
    ) -> None:
        self.transactions = transactions
        self.segment_metadata = segment_metadata
        self.entity_column = entity_column
        self.transaction_timestamp_column = transaction_timestamp_column
        self.event_anchor_timestamp_column = event_anchor_timestamp_column

    def replay_table(self, *, chunk_interval: str = "1d") -> pl.LazyFrame:
        """Return events annotated with deterministic event-time replay chunks."""
        return (
            self.transactions.join(
                self.segment_metadata.select(
                    self.entity_column, self.event_anchor_timestamp_column
                ),
                on=self.entity_column,
                how="inner",
                validate="m:1",
            )
            .filter(
                pl.col(self.transaction_timestamp_column)
                <= pl.col(self.event_anchor_timestamp_column)
            )
            .with_columns(
                pl.col(self.transaction_timestamp_column)
                .dt.truncate(chunk_interval)
                .alias("replay_chunk_timestamp")
            )
            .sort(["replay_chunk_timestamp", self.transaction_timestamp_column])
        )

    def iter_chunks(
        self,
        *,
        chunk_interval: str = "1d",
    ) -> Iterator[tuple[datetime, pl.DataFrame]]:
        """Yield bounded eager chunks suitable for Redis ingestion demos."""
        table = self.replay_table(chunk_interval=chunk_interval).collect()
        for key, chunk in table.partition_by(
            "replay_chunk_timestamp", as_dict=True, maintain_order=True
        ).items():
            timestamp = key[0] if isinstance(key, tuple) else key
            yield timestamp, chunk

    def evaluation_schedule(
        self,
        *,
        every: str = "7d",
        warmup: str = "30d",
    ) -> pl.LazyFrame:
        """Create feature-evaluation points ending exactly at the event anchor."""
        metadata = self.segment_metadata
        required = {self.entity_column, "segment_start_timestamp", self.event_anchor_timestamp_column}
        missing = required - set(metadata.collect_schema().names())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        return (
            metadata.with_columns(
                pl.datetime_ranges(
                    pl.col("segment_start_timestamp").dt.offset_by(f"+{warmup}"),
                    pl.col(self.event_anchor_timestamp_column),
                    interval=every,
                    closed="both",
                ).alias("evaluation_timestamp")
            )
            .explode("evaluation_timestamp", empty_as_null=True)
            .filter(pl.col("evaluation_timestamp").is_not_null())
            .with_columns(
                pl.concat_str(
                    [
                        pl.col(self.entity_column).cast(pl.String),
                        pl.col("evaluation_timestamp").dt.strftime("%Y%m%dT%H%M%S"),
                    ],
                    separator="::",
                ).alias("sample_id")
            )
        )


class DelayedSupervisionReplayBuilder:
    """Release labels only when their availability timestamp has matured."""

    def __init__(
        self,
        *,
        entity_column: str = "AlertID",
        evaluation_timestamp_column: str = "evaluation_timestamp",
    ) -> None:
        self.entity_column = entity_column
        self.evaluation_timestamp_column = evaluation_timestamp_column

    def annotate_evaluation_schedule(
        self,
        evaluation_schedule: pl.LazyFrame,
        label_events: pl.LazyFrame,
        *,
        replay_clock_timestamp: datetime | None = None,
    ) -> pl.LazyFrame:
        """Attach visible supervision without leaking future outcomes.

        ``replay_clock_timestamp`` models the wall-clock time of a replay run.
        If omitted, each evaluation point is treated as the replay clock.  A
        label is visible only when its availability timestamp is no later than
        that clock.
        """
        joined = evaluation_schedule.join(
            label_events,
            on=self.entity_column,
            how="left",
            validate="m:1",
        )
        visibility_clock = (
            pl.lit(replay_clock_timestamp)
            if replay_clock_timestamp is not None
            else pl.col(self.evaluation_timestamp_column)
        )
        is_observed = pl.col("label_available_timestamp") <= visibility_clock
        return joined.with_columns(
            pl.when(is_observed)
            .then(pl.lit("observed"))
            .otherwise(pl.lit("pending"))
            .alias("supervision_state"),
            pl.when(is_observed)
            .then(pl.col("label_value"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("visible_label_value"),
        )

    def matured_training_examples(
        self,
        feature_snapshots: pl.LazyFrame,
        label_events: pl.LazyFrame,
        *,
        training_cutoff_timestamp: datetime,
    ) -> pl.LazyFrame:
        """Join stored prediction-time features to labels matured by a cutoff."""
        return (
            feature_snapshots.join(
                label_events,
                on=self.entity_column,
                how="inner",
                validate="m:1",
            )
            .filter(
                pl.col("label_available_timestamp")
                <= pl.lit(training_cutoff_timestamp)
            )
            .with_columns(
                pl.lit("observed").alias("supervision_state"),
                pl.lit(training_cutoff_timestamp).alias(
                    "training_assembly_cutoff_timestamp"
                ),
            )
        )
