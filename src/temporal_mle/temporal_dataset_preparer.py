"""Transaction-segment preparation under a two-clock supervision model.

The preparer is the canonical source-normalisation and population-selection
boundary.  It deliberately distinguishes:

* **event time** -- timestamps of transactions and the segment-derived
  ``event_anchor_timestamp`` (the latest transaction in a complete segment);
* **alert time** -- ``alert_raised_timestamp`` supplied by the source system;
* **supervision time** -- a separately produced ``label_available_timestamp``.

The source alert date is never used as the feature anchor.  The final outcome is
retained for offline research and controlled population selection, but replay
components must hide it until a label event becomes available.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl


class PolarsTemporalDatasetPreparer:
    """Normalize source tables and derive transaction-segment metadata.

    The complete transaction segment is the unit of offline cold-start feature
    generation.  Its event anchor is derived, not supplied:

    ``event_anchor_timestamp = max(transaction_timestamp)``

    This makes the preparer suitable for SynthAML and for generic segmented
    historical extracts where the alert/review date may lag event activity.
    """

    _PRIVATE_PREFIX = "__ptdp_"

    def __init__(
        self,
        source_alert_outcomes: pl.LazyFrame,
        transactions: pl.LazyFrame,
        *,
        entity_column: str = "AlertID",
        final_outcome_column: str = "final_outcome",
        alert_raised_timestamp_column: str = "alert_raised_timestamp",
        transaction_timestamp_column: str = "Timestamp",
        transaction_amount_column: str = "Size",
        channel_column: str = "Channel",
        channel_source_columns: Sequence[str] = ("Entry", "Type"),
        channel_separator: str = "__",
        random_seed: int = 42,
    ) -> None:
        self.source_alert_outcomes = source_alert_outcomes
        self.transactions = transactions
        self.entity_column = entity_column
        self.final_outcome_column = final_outcome_column
        self.alert_raised_timestamp_column = alert_raised_timestamp_column
        self.transaction_timestamp_column = transaction_timestamp_column
        self.transaction_amount_column = transaction_amount_column
        self.channel_column = channel_column
        self.channel_source_columns = tuple(channel_source_columns)
        self.channel_separator = channel_separator
        self.random_seed = int(random_seed)

        self._require_columns(
            source_alert_outcomes,
            [entity_column, final_outcome_column, alert_raised_timestamp_column],
        )
        self._require_columns(
            transactions,
            [entity_column, transaction_timestamp_column, transaction_amount_column],
        )
        if channel_column not in transactions.collect_schema().names():
            self._require_columns(transactions, self.channel_source_columns)

    @classmethod
    def from_synthaml_csv(
        cls,
        alerts_path: str,
        transactions_path: str,
        **kwargs: Any,
    ) -> PolarsTemporalDatasetPreparer:
        """Create the corrected contract directly from the SynthAML CSV schema.

        SynthAML ``Date`` is mapped to ``alert_raised_timestamp``.  It is not
        promoted to an event anchor.  ``Outcome`` is mapped to ``final_outcome``
        and remains offline source metadata until delayed-supervision logic
        explicitly releases it.
        """
        alerts = (
            pl.scan_csv(alerts_path, try_parse_dates=True)
            .with_columns(
                pl.col("AlertID").cast(pl.Int64),
                pl.when(
                    pl.col("Outcome")
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase()
                    .is_in(["report", "reported"])
                )
                .then(pl.lit("Reported"))
                .when(
                    pl.col("Outcome")
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase()
                    .is_in(["dismiss", "dismissed"])
                )
                .then(pl.lit("Dismissed"))
                .otherwise(pl.col("Outcome").cast(pl.String).str.strip_chars())
                .alias("final_outcome"),
                pl.col("Date")
                .cast(pl.Date)
                .cast(pl.Datetime("us"))
                .alias("alert_raised_timestamp"),
            )
            .select("AlertID", "final_outcome", "alert_raised_timestamp")
        )
        transactions = pl.scan_csv(
            transactions_path,
            try_parse_dates=True,
        ).with_columns(
            pl.col("AlertID").cast(pl.Int64),
            pl.col("Timestamp").cast(pl.Datetime("us")),
            pl.col("Entry").cast(pl.String),
            pl.col("Type").cast(pl.String),
            pl.col("Size").cast(pl.Float64),
        )
        return cls(alerts, transactions, **kwargs)

    @staticmethod
    def _require_columns(frame: pl.LazyFrame, columns: Sequence[str]) -> None:
        missing = set(columns) - set(frame.collect_schema().names())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")

    def normalized_transactions(self) -> pl.LazyFrame:
        """Return a stable, pre-composed channel column.

        The feature engines consume a generic channel dimension and therefore
        do not own source-specific composition such as ``Entry × Type``.
        """
        frame = self.transactions.with_columns(
            pl.col(self.transaction_timestamp_column).cast(pl.Datetime("us")),
            pl.col(self.transaction_amount_column).cast(pl.Float64),
        )
        if self.channel_column in frame.collect_schema().names():
            return frame.with_columns(
                pl.col(self.channel_column).cast(pl.String).str.to_lowercase()
            )
        return frame.with_columns(
            pl.concat_str(
                [
                    pl.col(column).cast(pl.String).str.to_lowercase()
                    for column in self.channel_source_columns
                ],
                separator=self.channel_separator,
            ).alias(self.channel_column)
        )

    def segment_metadata(self) -> pl.LazyFrame:
        """Derive one transaction-segment record per entity.

        The ordered-event ``shift`` obtains the transaction immediately before
        the terminal event.  The resulting
        ``seconds_since_previous_transaction_at_event_anchor`` is the terminal
        interarrival gap.  A separate "seconds since last transaction" column is
        intentionally omitted because the event anchor is defined as that last
        transaction and the value would therefore be identically zero.
        """
        ordered = (
            self.normalized_transactions()
            .sort([self.entity_column, self.transaction_timestamp_column])
            .with_columns(
                pl.col(self.transaction_timestamp_column)
                .shift(1)
                .over(self.entity_column)
                .alias(f"{self._PRIVATE_PREFIX}previous_transaction_timestamp")
            )
        )
        segments = ordered.group_by(self.entity_column).agg(
            pl.col(self.transaction_timestamp_column)
            .min()
            .alias("segment_start_timestamp"),
            pl.col(self.transaction_timestamp_column)
            .max()
            .alias("event_anchor_timestamp"),
            pl.col(f"{self._PRIVATE_PREFIX}previous_transaction_timestamp")
            .sort_by(self.transaction_timestamp_column)
            .last()
            .alias("previous_transaction_timestamp_at_event_anchor"),
            pl.len().alias("transaction_count"),
            pl.col(self.channel_column).n_unique().alias("observed_channel_count"),
        )
        return segments.join(
            self.source_alert_outcomes,
            on=self.entity_column,
            how="left",
            validate="1:1",
        ).with_columns(
            (
                pl.col(self.alert_raised_timestamp_column)
                - pl.col("event_anchor_timestamp")
            )
            .dt.total_seconds()
            .cast(pl.Int64)
            .alias("alert_generation_lag_seconds"),
            (
                pl.col("event_anchor_timestamp")
                - pl.col("previous_transaction_timestamp_at_event_anchor")
            )
            .dt.total_seconds()
            .cast(pl.Int64)
            .alias("seconds_since_previous_transaction_at_event_anchor"),
        )

    def point_in_time_transactions(
        self,
        *,
        selected_segments: pl.LazyFrame | None = None,
        evaluation_timestamp_column: str = "event_anchor_timestamp",
    ) -> pl.LazyFrame:
        """Attach segment clocks and retain events available at evaluation time.

        ``<=`` is intentional.  The terminal transaction defines the event
        anchor and belongs to the cold-start terminal feature vector.
        """
        segments = self.segment_metadata()
        if selected_segments is not None:
            self._require_columns(selected_segments, [self.entity_column])
            segments = segments.join(
                selected_segments.select(self.entity_column).unique(),
                on=self.entity_column,
                how="semi",
            )
        self._require_columns(segments, [evaluation_timestamp_column])
        return segments.join(
            self.normalized_transactions(),
            on=self.entity_column,
            how="inner",
            validate="1:m",
        ).filter(
            pl.col(self.transaction_timestamp_column)
            <= pl.col(evaluation_timestamp_column)
        )

    def entity_selection_profile(self) -> pl.LazyFrame:
        """Return compact support and density statistics for offline selection."""
        keys = [
            self.entity_column,
            self.final_outcome_column,
            self.alert_raised_timestamp_column,
            "segment_start_timestamp",
            "event_anchor_timestamp",
        ]
        ordered_timestamp = pl.col(self.transaction_timestamp_column).sort()
        interarrival = ordered_timestamp.diff().dt.total_seconds()
        return (
            self.point_in_time_transactions()
            .group_by(keys)
            .agg(
                pl.len().alias("transaction_count"),
                interarrival.mean().alias("interarrival_time_mean_seconds"),
                interarrival.median().alias("interarrival_time_median_seconds"),
                interarrival.std().alias(
                    "interarrival_time_standard_deviation_seconds"
                ),
                pl.col(self.transaction_amount_column)
                .abs()
                .sum()
                .alias("absolute_transaction_amount_flow"),
                pl.col(self.channel_column).n_unique().alias("observed_channel_count"),
            )
            .with_columns(
                (pl.col("event_anchor_timestamp") - pl.col("segment_start_timestamp"))
                .dt.total_seconds()
                .cast(pl.Float64)
                .alias("history_span_seconds"),
            )
        )

    def phase_support_profile(self, *, detection_horizon: str) -> pl.LazyFrame:
        """Count pre-detection and detection-horizon events per segment.

        The boundary matches the rolling-state convention ``(t-W, t]``.  An
        event exactly at ``event_anchor_timestamp - detection_horizon`` belongs
        to pre-detection history; detection-phase events are strictly later.
        This profile is an offline development-selection aid, not a production
        stationarity test.
        """
        if not detection_horizon:
            raise ValueError("detection_horizon must be a non-empty duration")
        detection_start = pl.col("event_anchor_timestamp").dt.offset_by(
            f"-{detection_horizon}"
        )
        timestamp = pl.col(self.transaction_timestamp_column)
        return (
            self.point_in_time_transactions()
            .group_by(self.entity_column)
            .agg(
                (timestamp <= detection_start)
                .sum()
                .cast(pl.UInt32)
                .alias("pre_detection_transaction_count"),
                (timestamp > detection_start)
                .sum()
                .cast(pl.UInt32)
                .alias("detection_horizon_transaction_count"),
                timestamp.filter(timestamp <= detection_start)
                .min()
                .alias("pre_detection_first_transaction_timestamp"),
                timestamp.filter(timestamp <= detection_start)
                .max()
                .alias("pre_detection_last_transaction_timestamp"),
                timestamp.filter(timestamp > detection_start)
                .min()
                .alias("detection_horizon_first_transaction_timestamp"),
                timestamp.filter(timestamp > detection_start)
                .max()
                .alias("detection_horizon_last_transaction_timestamp"),
            )
        )

    def _central_quantile_filter(
        self,
        frame: pl.LazyFrame,
        *,
        central_quantile_ranges: Mapping[str, tuple[float, float]],
    ) -> pl.LazyFrame:
        """Retain label-relative statistical envelopes for review populations."""
        if not central_quantile_ranges:
            return frame
        self._require_columns(frame, list(central_quantile_ranges))
        expressions: list[pl.Expr] = []
        private_bounds: list[str] = []
        for column, (lower_quantile, upper_quantile) in central_quantile_ranges.items():
            if not 0 <= lower_quantile <= upper_quantile <= 1:
                raise ValueError(
                    "quantile ranges must satisfy 0 <= lower <= upper <= 1"
                )
            lower_name = f"{self._PRIVATE_PREFIX}{column}__lower"
            upper_name = f"{self._PRIVATE_PREFIX}{column}__upper"
            expressions.extend(
                [
                    pl.col(column).quantile(lower_quantile).alias(lower_name),
                    pl.col(column).quantile(upper_quantile).alias(upper_name),
                ]
            )
            private_bounds.extend([lower_name, upper_name])
        bounds = frame.group_by(self.final_outcome_column).agg(*expressions)
        filtered = frame.join(
            bounds,
            on=self.final_outcome_column,
            how="left",
            validate="m:1",
        )
        condition = pl.lit(True)
        for column in central_quantile_ranges:
            condition &= pl.col(column).is_between(
                pl.col(f"{self._PRIVATE_PREFIX}{column}__lower"),
                pl.col(f"{self._PRIVATE_PREFIX}{column}__upper"),
                closed="both",
            )
        return filtered.filter(condition).drop(private_bounds)

    def select_development_segments(
        self,
        *,
        label_target_counts: Mapping[Any, int],
        minimum_transaction_count: int = 2_000,
        event_anchor_minimum_timestamp: Any | None = None,
        central_quantile_ranges: Mapping[str, tuple[float, float]] | None = None,
        detection_horizon: str | None = None,
        minimum_pre_detection_transaction_count: int = 0,
        minimum_detection_horizon_transaction_count: int = 0,
        inspection_entities_per_label: int = 3,
    ) -> dict[str, pl.LazyFrame]:
        """Select a dense, recent, label-controlled offline review population.

        This method may inspect the final label because it is an offline dataset
        construction utility.  Its output must not be reused to simulate label
        visibility during replay.
        """
        if not label_target_counts or any(
            int(value) < 1 for value in label_target_counts.values()
        ):
            raise ValueError("label_target_counts must contain positive counts")
        candidates = self.entity_selection_profile().filter(
            pl.col("transaction_count") >= int(minimum_transaction_count)
        )
        if (
            minimum_pre_detection_transaction_count > 0
            or minimum_detection_horizon_transaction_count > 0
        ) and detection_horizon is None:
            raise ValueError(
                "detection_horizon is required when phase-support minima are used"
            )
        if detection_horizon is not None:
            candidates = candidates.join(
                self.phase_support_profile(detection_horizon=detection_horizon),
                on=self.entity_column,
                how="left",
                validate="1:1",
            ).with_columns(
                pl.col("pre_detection_transaction_count").fill_null(0),
                pl.col("detection_horizon_transaction_count").fill_null(0),
            )
            candidates = candidates.filter(
                (
                    pl.col("pre_detection_transaction_count")
                    >= int(minimum_pre_detection_transaction_count)
                )
                & (
                    pl.col("detection_horizon_transaction_count")
                    >= int(minimum_detection_horizon_transaction_count)
                )
            )
        if event_anchor_minimum_timestamp is not None:
            candidates = candidates.filter(
                pl.col("event_anchor_timestamp")
                >= pl.lit(event_anchor_minimum_timestamp)
            )
        candidates = self._central_quantile_filter(
            candidates,
            central_quantile_ranges=central_quantile_ranges or {},
        )
        selected = (
            candidates.with_columns(
                pl.col(self.final_outcome_column)
                .replace_strict(label_target_counts, default=0, return_dtype=pl.Int64)
                .alias(f"{self._PRIVATE_PREFIX}target"),
                pl.struct(
                    [self.entity_column, "event_anchor_timestamp", "transaction_count"]
                )
                .hash(seed=self.random_seed)
                .alias(f"{self._PRIVATE_PREFIX}tiebreaker"),
            )
            .filter(pl.col(f"{self._PRIVATE_PREFIX}target") > 0)
            .sort(
                [
                    self.final_outcome_column,
                    "event_anchor_timestamp",
                    "transaction_count",
                    f"{self._PRIVATE_PREFIX}tiebreaker",
                ],
                descending=[False, True, True, False],
            )
            .with_columns(
                pl.int_range(0, pl.len())
                .over(self.final_outcome_column)
                .alias(f"{self._PRIVATE_PREFIX}rank")
            )
            .filter(
                pl.col(f"{self._PRIVATE_PREFIX}rank")
                < pl.col(f"{self._PRIVATE_PREFIX}target")
            )
        )
        public = selected.select(
            [
                column
                for column in selected.collect_schema().names()
                if not column.startswith(self._PRIVATE_PREFIX)
            ]
        )
        inspection = (
            public.sort(
                [
                    self.final_outcome_column,
                    "transaction_count",
                    "event_anchor_timestamp",
                ],
                descending=[False, True, True],
            )
            .with_columns(
                pl.int_range(0, pl.len())
                .over(self.final_outcome_column)
                .alias(f"{self._PRIVATE_PREFIX}inspection_rank")
            )
            .filter(
                pl.col(f"{self._PRIVATE_PREFIX}inspection_rank")
                < int(inspection_entities_per_label)
            )
            .drop(f"{self._PRIVATE_PREFIX}inspection_rank")
        )
        report_aggregations: list[pl.Expr] = [
            pl.len().alias("selected_segment_count"),
            pl.col("transaction_count").min().alias("minimum_transaction_count"),
            pl.col("transaction_count").median().alias("median_transaction_count"),
            pl.col("event_anchor_timestamp")
            .min()
            .alias("earliest_event_anchor_timestamp"),
            pl.col("event_anchor_timestamp")
            .max()
            .alias("latest_event_anchor_timestamp"),
        ]
        if detection_horizon is not None:
            report_aggregations.extend(
                [
                    pl.col("pre_detection_transaction_count")
                    .min()
                    .alias("minimum_pre_detection_transaction_count"),
                    pl.col("detection_horizon_transaction_count")
                    .min()
                    .alias("minimum_detection_horizon_transaction_count"),
                ]
            )
        report = public.group_by(self.final_outcome_column).agg(*report_aggregations)
        return {
            "selected_segments": public,
            "inspection_segments": inspection,
            "development_selection_report": report,
        }

    def prepare(
        self,
        *,
        selected_segments: pl.LazyFrame | None = None,
        minimum_transaction_count: int = 20,
        history_months: int | None = None,
        history_minimum_timestamp: Any | None = None,
        maximum_transactions_per_entity: int | None = None,
    ) -> dict[str, pl.LazyFrame]:
        """Return the corrected segment, event, and source-supervision assets."""
        profile = self.entity_selection_profile()
        segments = self.segment_metadata()
        if selected_segments is None:
            eligible_ids = profile.filter(
                pl.col("transaction_count") >= int(minimum_transaction_count)
            ).select(self.entity_column)
        else:
            self._require_columns(selected_segments, [self.entity_column])
            eligible_ids = selected_segments.select(self.entity_column).unique()
        selected = segments.join(eligible_ids, on=self.entity_column, how="semi")
        history = self.point_in_time_transactions(selected_segments=selected)
        if history_months is not None:
            history = history.filter(
                pl.col(self.transaction_timestamp_column)
                >= pl.col("event_anchor_timestamp").dt.offset_by(
                    f"-{int(history_months)}mo"
                )
            )
        if history_minimum_timestamp is not None:
            history = history.filter(
                pl.col(self.transaction_timestamp_column)
                >= pl.lit(history_minimum_timestamp)
            )
        if maximum_transactions_per_entity is not None:
            history = (
                history.sort(
                    [self.entity_column, self.transaction_timestamp_column],
                    descending=[False, True],
                )
                .with_columns(
                    pl.int_range(0, pl.len())
                    .over(self.entity_column)
                    .alias(f"{self._PRIVATE_PREFIX}recency_rank")
                )
                .filter(
                    pl.col(f"{self._PRIVATE_PREFIX}recency_rank")
                    < int(maximum_transactions_per_entity)
                )
                .drop(f"{self._PRIVATE_PREFIX}recency_rank")
            )
        retained = history.group_by(self.entity_column).agg(
            pl.len().alias("retained_transaction_count")
        )
        selected = selected.join(
            retained,
            on=self.entity_column,
            how="left",
            validate="1:1",
        ).with_columns(pl.col("retained_transaction_count").fill_null(0))
        return {
            "segment_metadata": selected,
            "historical_transactions": history,
            "source_alert_outcomes": self.source_alert_outcomes,
            "entity_selection_profile": profile,
        }
