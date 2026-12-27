"""Temporal splitting after feature/label assembly.

Cold-start model evaluation splits by event time, ordinarily at quarter
boundaries for SynthAML.  A row is eligible for supervised training only after
its label has matured by the training boundary. An optional earlier assembly
cutoff can narrow eligibility but a later cutoff cannot widen it.
"""

from __future__ import annotations

from datetime import date, datetime

import polars as pl

from .contracts import utc_naive


def _boundary(value: date | datetime) -> datetime:
    if isinstance(value, datetime):
        return utc_naive(value)
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    raise ValueError("expected a date or datetime boundary")


def _clock_column(frame: pl.LazyFrame, name: str) -> pl.Expr:
    schema = frame.collect_schema()
    if name not in schema or schema[name].base_type() not in (
        pl.Date,
        pl.Datetime,
        pl.Null,
    ):
        raise ValueError(f"expected a temporal column: {name}")
    dtype = schema[name]
    if isinstance(dtype, pl.Datetime) and dtype.time_zone:
        return pl.col(name).dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    return pl.col(name)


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
        schema = frame.collect_schema()
        for key in (self.label_available_timestamp_column, self.label_column):
            if key not in schema:
                raise ValueError(f"missing supervised column: {key}")
        return frame.filter(
            (
                _clock_column(frame, self.label_available_timestamp_column)
                <= pl.lit(_boundary(training_assembly_timestamp))
            )
            & pl.col(self.label_column).is_not_null()
        )

    def split(
        self,
        frame: pl.LazyFrame,
        *,
        training_end: date | datetime,
        validation_end: date | datetime,
        training_assembly_timestamp: datetime | None = None,
    ) -> dict[str, pl.LazyFrame]:
        training_end, validation_end = (
            _boundary(training_end),
            _boundary(validation_end),
        )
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
        event_time = _clock_column(frame, self.event_timestamp_column)
        training = self.matured_at(
            eligible.filter(event_time < pl.lit(training_end)),
            training_assembly_timestamp=training_end,
        )
        validation = eligible.filter(
            (event_time >= pl.lit(training_end)) & (event_time < pl.lit(validation_end))
        )
        testing = eligible.filter(event_time >= pl.lit(validation_end))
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
                    pl.col(self.label_column).n_unique().alias("label_class_count")
                )
            summaries.append(frame.select(*expressions))
        return pl.concat(summaries, how="vertical_relaxed")
