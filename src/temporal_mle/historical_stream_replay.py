"""Historical event-time replay and delayed-supervision assembly.

Replay emits transaction chunks in event-time order while preserving the fact
that labels arrive independently.  Intermediate feature snapshots are pending;
no default negative label is manufactured.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime

import polars as pl

from .contracts import utc_naive

# Metadata joined offline must not shadow the label-event source or reveal a
# simulated review duration (which itself depends on the final outcome).
_SUPERVISION_FIELDS = (
    "label_value",
    "visible_label_value",
    "final_outcome",
    "label_available_timestamp",
    "simulated_review_delay_days",
    "supervision_state",
)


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
        metadata = self.segment_metadata.drop(*_SUPERVISION_FIELDS, strict=False)
        required = {
            self.entity_column,
            "segment_start_timestamp",
            self.event_anchor_timestamp_column,
        }
        missing = required - set(metadata.collect_schema().names())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        start = pl.col("segment_start_timestamp").dt.offset_by(f"+{warmup}")
        anchor = pl.col(self.event_anchor_timestamp_column)
        # Exclude the right edge from the regular grid, then append it once.
        # Segments shorter than the declared warmup remain unsupported.
        return (
            metadata.filter(start <= anchor)
            .with_columns(
                pl.datetime_ranges(
                    start,
                    anchor,
                    interval=every,
                    closed="left",
                )
                .list.concat(anchor)
                .alias("evaluation_timestamp")
            )
            .explode("evaluation_timestamp", empty_as_null=True)
            .filter(pl.col("evaluation_timestamp").is_not_null())
            .with_columns(
                pl.concat_str(
                    [
                        pl.col(self.entity_column).cast(pl.String),
                        pl.col("evaluation_timestamp").dt.strftime("%Y%m%dT%H%M%S%.f"),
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
        joined = evaluation_schedule.drop(*_SUPERVISION_FIELDS, strict=False).join(
            label_events.select(
                self.entity_column, "label_available_timestamp", "label_value"
            ),
            on=self.entity_column,
            how="left",
            validate="m:1",
        )
        visibility_clock = (
            pl.lit(utc_naive(replay_clock_timestamp))
            if replay_clock_timestamp is not None
            else pl.col(self.evaluation_timestamp_column)
        )
        is_observed = (
            pl.col("label_available_timestamp") <= visibility_clock
        ) & pl.col("label_value").is_not_null()
        return joined.with_columns(
            pl.when(is_observed)
            .then(pl.col("label_available_timestamp"))
            .alias("label_available_timestamp"),
            pl.when(is_observed)
            .then(pl.lit("observed"))
            .otherwise(pl.lit("pending"))
            .alias("supervision_state"),
            pl.when(is_observed)
            .then(pl.col("label_value"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("visible_label_value"),
        ).drop("label_value")

    def matured_training_examples(
        self,
        feature_snapshots: pl.LazyFrame,
        label_events: pl.LazyFrame,
        *,
        training_cutoff_timestamp: datetime,
    ) -> pl.LazyFrame:
        """Join stored prediction-time features to labels matured by a cutoff."""
        cutoff = pl.lit(utc_naive(training_cutoff_timestamp))
        return (
            feature_snapshots.drop(*_SUPERVISION_FIELDS, strict=False)
            .join(
                label_events.select(
                    self.entity_column, "label_available_timestamp", "label_value"
                ),
                on=self.entity_column,
                how="inner",
                validate="m:1",
            )
            .filter(
                (pl.col("label_available_timestamp") <= cutoff)
                & (pl.col(self.evaluation_timestamp_column) <= cutoff)
                & pl.col("label_value").is_not_null()
            )
            .with_columns(
                pl.lit("observed").alias("supervision_state"),
                cutoff.alias("training_assembly_cutoff_timestamp"),
            )
        )
