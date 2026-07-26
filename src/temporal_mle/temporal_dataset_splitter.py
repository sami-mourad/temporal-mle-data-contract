"""Temporal splitting after feature/label assembly.

Cold-start model evaluation splits by event time, ordinarily at quarter
boundaries for SynthAML.  A row is eligible for supervised training only after
its label has matured; the splitter therefore offers an optional availability
cutoff in addition to event-time boundaries.
"""

from __future__ import annotations

from datetime import date, datetime

import polars as pl


class TemporalDatasetSplitter:
    """Create half-open train/validation/test partitions without time leakage."""

    def __init__(
        self,
        *,
        event_timestamp_column: str = "event_anchor_timestamp",
        entity_column: str = "AlertID",
        label_column: str = "label_value",
        label_available_timestamp_column: str = "label_available_timestamp",
    ) -> None:
        self.event_timestamp_column = event_timestamp_column
        self.entity_column = entity_column
        self.label_column = label_column
        self.label_available_timestamp_column = label_available_timestamp_column

    def matured_at(
        self,
        frame: pl.LazyFrame,
        *,
        training_assembly_timestamp: datetime,
    ) -> pl.LazyFrame:
        """Retain only examples whose labels were available by assembly time."""
        if self.label_available_timestamp_column not in frame.collect_schema().names():
            raise ValueError(
                f"missing label availability column: {self.label_available_timestamp_column}"
            )
        return frame.filter(
            pl.col(self.label_available_timestamp_column)
            <= pl.lit(training_assembly_timestamp)
        )

    def split(
        self,
        frame: pl.LazyFrame,
        *,
        training_end: date | datetime,
        validation_end: date | datetime,
        training_assembly_timestamp: datetime | None = None,
    ) -> dict[str, pl.LazyFrame]:
        if validation_end <= training_end:
            raise ValueError("validation_end must be later than training_end")
        eligible = (
            self.matured_at(
                frame,
                training_assembly_timestamp=training_assembly_timestamp,
            )
            if training_assembly_timestamp is not None
            else frame
        )
        training = eligible.filter(
            pl.col(self.event_timestamp_column) < pl.lit(training_end)
        )
        validation = eligible.filter(
            (pl.col(self.event_timestamp_column) >= pl.lit(training_end))
            & (pl.col(self.event_timestamp_column) < pl.lit(validation_end))
        )
        testing = eligible.filter(
            pl.col(self.event_timestamp_column) >= pl.lit(validation_end)
        )
        return {"training": training, "validation": validation, "testing": testing}

    def audit(self, splits: dict[str, pl.LazyFrame]) -> pl.LazyFrame:
        summaries = []
        for split_name, frame in splits.items():
            expressions = [
                pl.lit(split_name).alias("split_name"),
                pl.len().alias("row_count"),
                pl.col(self.entity_column).n_unique().alias("entity_count"),
                pl.col(self.event_timestamp_column)
                .min()
                .alias("minimum_event_timestamp"),
                pl.col(self.event_timestamp_column)
                .max()
                .alias("maximum_event_timestamp"),
            ]
            if self.label_column in frame.collect_schema().names():
                expressions.append(
                    pl.col(self.label_column)
                    .n_unique()
                    .alias("label_class_count")
                )
            summaries.append(frame.select(*expressions))
        return pl.concat(summaries, how="vertical_relaxed")
