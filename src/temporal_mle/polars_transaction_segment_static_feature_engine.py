"""Whole-segment descriptive features anchored to the terminal transaction.

The static engine describes the complete transaction segment available at
``event_anchor_timestamp``.  It is deliberately independent of delayed label
availability and of fine-grained detection trajectories.  These features answer
questions such as "how large, long, dense, volatile, and channel-diverse is this
segment?" rather than "how did anomaly evidence evolve during the final week?".
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl


class PolarsTransactionSegmentStaticFeatureEngine:
    """Generate one static descriptive record per transaction segment."""

    def __init__(
        self,
        transactions: pl.LazyFrame,
        segment_metadata: pl.LazyFrame,
        *,
        entity_column: str = "AlertID",
        event_anchor_timestamp_column: str = "event_anchor_timestamp",
        transaction_timestamp_column: str = "Timestamp",
        transaction_amount_column: str = "Size",
        channel_column: str = "Channel",
        segment_context_columns: Sequence[str] = (),
        activity_interval: str = "5m",
        numerical_epsilon: float = 1e-9,
    ) -> None:
        self.transactions = transactions
        self.segment_metadata = segment_metadata
        self.entity_column = entity_column
        self.event_anchor_timestamp_column = event_anchor_timestamp_column
        self.transaction_timestamp_column = transaction_timestamp_column
        self.transaction_amount_column = transaction_amount_column
        self.channel_column = channel_column
        self.segment_context_columns = tuple(segment_context_columns)
        self.activity_interval = activity_interval
        self.numerical_epsilon = float(numerical_epsilon)
        self._require_columns(
            transactions,
            [
                entity_column,
                transaction_timestamp_column,
                transaction_amount_column,
                channel_column,
            ],
        )
        self._require_columns(
            segment_metadata,
            [entity_column, event_anchor_timestamp_column, *segment_context_columns],
        )

    @staticmethod
    def _require_columns(frame: pl.LazyFrame, columns: Sequence[str]) -> None:
        missing = set(columns) - set(frame.collect_schema().names())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")

    @staticmethod
    def _safe_token(value: str) -> str:
        return (
            value.strip().lower().replace(" ", "_").replace("-", "_").replace("/", "_")
        )

    def _safe_ratio(self, numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
        """Return a signed ratio only when the denominator is materially nonzero."""
        return (
            pl.when(
                denominator.is_not_null() & (denominator.abs() > self.numerical_epsilon)
            )
            .then(numerator / denominator)
            .otherwise(None)
        )

    def _point_in_time_events(self) -> pl.LazyFrame:
        segment_columns = [
            self.entity_column,
            self.event_anchor_timestamp_column,
            *self.segment_context_columns,
        ]
        return self.transactions.join(
            self.segment_metadata.select(segment_columns),
            on=self.entity_column,
            how="inner",
            validate="m:1",
        ).filter(
            pl.col(self.transaction_timestamp_column)
            <= pl.col(self.event_anchor_timestamp_column)
        )

    def _ordered_events(self, *, include_channel: bool) -> pl.LazyFrame:
        keys = [self.entity_column]
        if include_channel:
            keys.append(self.channel_column)
        return (
            self._point_in_time_events()
            .sort([*keys, self.transaction_timestamp_column])
            .with_columns(
                pl.col(self.transaction_timestamp_column)
                .diff()
                .over(keys)
                .dt.total_seconds()
                .cast(pl.Float64)
                .alias("interarrival_time_seconds"),
                pl.col(self.transaction_timestamp_column)
                .dt.truncate(self.activity_interval)
                .alias("activity_interval_start_timestamp"),
            )
        )

    def _summary_aggregations(self) -> list[pl.Expr]:
        amount = pl.col(self.transaction_amount_column)
        interarrival = pl.col("interarrival_time_seconds")
        timestamp = pl.col(self.transaction_timestamp_column)
        return [
            pl.len().alias("transaction_count"),
            timestamp.min().alias("segment_start_timestamp"),
            timestamp.max().alias("segment_end_timestamp"),
            timestamp.sort()
            .tail(2)
            .first()
            .alias("previous_transaction_timestamp_at_event_anchor"),
            pl.col("activity_interval_start_timestamp")
            .n_unique()
            .alias("active_base_interval_count"),
            timestamp.dt.date().n_unique().alias("active_calendar_day_count"),
            pl.col(self.channel_column).n_unique().alias("observed_channel_count"),
            amount.sum().alias("transaction_amount_flow"),
            amount.abs().sum().alias("absolute_transaction_amount_flow"),
            amount.mean().alias("transaction_amount_mean"),
            amount.median().alias("transaction_amount_median"),
            amount.std().alias("transaction_amount_standard_deviation"),
            amount.quantile(0.25).alias("transaction_amount_25th_percentile"),
            amount.quantile(0.75).alias("transaction_amount_75th_percentile"),
            amount.min().alias("transaction_amount_minimum"),
            amount.max().alias("transaction_amount_maximum"),
            amount.skew().alias("transaction_amount_skewness"),
            interarrival.count().alias("interarrival_time_observation_count"),
            interarrival.mean().alias("interarrival_time_mean_seconds"),
            interarrival.median().alias("interarrival_time_median_seconds"),
            interarrival.std().alias("interarrival_time_standard_deviation_seconds"),
            interarrival.quantile(0.25).alias(
                "interarrival_time_25th_percentile_seconds"
            ),
            interarrival.quantile(0.75).alias(
                "interarrival_time_75th_percentile_seconds"
            ),
            interarrival.min().alias("interarrival_time_minimum_seconds"),
            interarrival.max().alias("interarrival_time_maximum_seconds"),
            interarrival.skew().alias("interarrival_time_skewness"),
        ]

    def _derive_features(self, summary: pl.LazyFrame) -> pl.LazyFrame:
        span_seconds = (
            (pl.col("segment_end_timestamp") - pl.col("segment_start_timestamp"))
            .dt.total_seconds()
            .cast(pl.Float64)
        )
        previous_timestamp = (
            pl.when(pl.col("transaction_count") >= 2)
            .then(pl.col("previous_transaction_timestamp_at_event_anchor"))
            .otherwise(pl.lit(None, dtype=pl.Datetime("us")))
        )
        previous_gap = (
            (pl.col(self.event_anchor_timestamp_column) - previous_timestamp)
            .dt.total_seconds()
            .cast(pl.Int64)
        )
        return summary.with_columns(
            previous_timestamp.alias("previous_transaction_timestamp_at_event_anchor"),
            span_seconds.alias("segment_duration_seconds"),
            (span_seconds / 86_400.0).alias("segment_duration_days"),
            previous_gap.alias("seconds_since_previous_transaction_at_event_anchor"),
            (
                pl.col("transaction_amount_75th_percentile")
                - pl.col("transaction_amount_25th_percentile")
            ).alias("transaction_amount_interquartile_range"),
            (
                pl.col("interarrival_time_75th_percentile_seconds")
                - pl.col("interarrival_time_25th_percentile_seconds")
            ).alias("interarrival_time_interquartile_range_seconds"),
            self._safe_ratio(
                pl.col("transaction_amount_standard_deviation"),
                pl.col("transaction_amount_mean").abs(),
            ).alias("transaction_amount_coefficient_of_variation"),
            self._safe_ratio(
                pl.col("interarrival_time_standard_deviation_seconds"),
                pl.col("interarrival_time_mean_seconds").abs(),
            ).alias("interarrival_time_coefficient_of_variation"),
            self._safe_ratio(
                pl.col("transaction_count").cast(pl.Float64),
                (span_seconds / 86_400.0).clip(lower_bound=1.0),
            ).alias("transaction_frequency_per_observed_day"),
            self._safe_ratio(
                pl.col("transaction_count").cast(pl.Float64),
                pl.col("active_calendar_day_count").cast(pl.Float64),
            ).alias("transaction_frequency_per_active_day"),
        )

    def entity_features(self) -> pl.LazyFrame:
        keys = [
            self.entity_column,
            self.event_anchor_timestamp_column,
            *self.segment_context_columns,
        ]
        return self._derive_features(
            self._ordered_events(include_channel=False)
            .group_by(keys)
            .agg(*self._summary_aggregations())
        )

    def channel_features(self) -> pl.LazyFrame:
        keys = [
            self.entity_column,
            self.channel_column,
            self.event_anchor_timestamp_column,
            *self.segment_context_columns,
        ]
        return self._derive_features(
            self._ordered_events(include_channel=True)
            .group_by(keys)
            .agg(*self._summary_aggregations())
        )

    def wide_channel_features(
        self,
        *,
        channels: Sequence[str],
        feature_columns: Sequence[str] | None = None,
    ) -> pl.LazyFrame:
        long = self.channel_features()
        keys = [
            self.entity_column,
            self.event_anchor_timestamp_column,
            *self.segment_context_columns,
        ]
        if feature_columns is None:
            excluded = {*keys, self.channel_column}
            feature_columns = [
                name
                for name, dtype in long.collect_schema().items()
                if name not in excluded and dtype.is_numeric()
            ]
        expressions: list[pl.Expr] = []
        for channel in channels:
            condition = pl.col(self.channel_column) == channel
            token = self._safe_token(channel)
            for feature in feature_columns:
                expressions.append(
                    pl.col(feature)
                    .filter(condition)
                    .first()
                    .alias(f"channel__{token}__{feature}")
                )
        return long.group_by(keys).agg(*expressions)

    def build(
        self,
        *,
        channels: Sequence[str] | None = None,
        channel_feature_columns: Sequence[str] | None = None,
    ) -> dict[str, pl.LazyFrame]:
        artifacts = {
            "transaction_segment_entity_features": self.entity_features(),
            "transaction_segment_channel_features": self.channel_features(),
        }
        if channels is not None:
            artifacts["transaction_segment_wide_channel_features"] = (
                self.wide_channel_features(
                    channels=channels,
                    feature_columns=channel_feature_columns,
                )
            )
        return artifacts
