"""Synthetic label-availability events for delayed-supervision experiments.

SynthAML exposes final outcomes but not the time at which an investigation
resolved.  This module therefore creates an explicit, versioned simulation
policy.  Simulated timestamps must never be represented as observed source
facts.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from .contracts import LabelAvailabilityPolicyContract


class TemporalLabelAvailabilitySimulator:
    """Generate deterministic label events from alert metadata and a policy."""

    def __init__(
        self,
        policy: LabelAvailabilityPolicyContract | None = None,
        *,
        entity_column: str = "AlertID",
        final_outcome_column: str = "final_outcome",
        alert_raised_timestamp_column: str = "alert_raised_timestamp",
    ) -> None:
        self.policy = policy or LabelAvailabilityPolicyContract()
        self.entity_column = entity_column
        self.final_outcome_column = final_outcome_column
        self.alert_raised_timestamp_column = alert_raised_timestamp_column

    def build_label_events(self, segment_metadata: pl.LazyFrame) -> pl.LazyFrame:
        """Return one supervision event per segment.

        A stable hash maps each entity into the configured inclusive delay range.
        This produces repeatable replay experiments without claiming that the
        delay distribution was observed in the source dataset.
        """
        required = {
            self.entity_column,
            self.final_outcome_column,
            self.alert_raised_timestamp_column,
        }
        missing = required - set(segment_metadata.collect_schema().names())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")

        reported_span = (
            self.policy.reported_maximum_delay_days
            - self.policy.reported_minimum_delay_days
            + 1
        )
        dismissed_span = (
            self.policy.dismissed_maximum_delay_days
            - self.policy.dismissed_minimum_delay_days
            + 1
        )
        stable_hash = pl.struct([self.entity_column, self.final_outcome_column]).hash(
            seed=self.policy.random_seed
        )
        delay_days = (
            pl.when(pl.col(self.final_outcome_column).str.to_lowercase() == "reported")
            .then(
                pl.lit(self.policy.reported_minimum_delay_days)
                + (stable_hash % reported_span).cast(pl.Int64)
            )
            .otherwise(
                pl.lit(self.policy.dismissed_minimum_delay_days)
                + (stable_hash % dismissed_span).cast(pl.Int64)
            )
            .alias("simulated_review_delay_days")
        )
        return (
            segment_metadata.select(
                self.entity_column,
                self.final_outcome_column,
                self.alert_raised_timestamp_column,
            )
            .with_columns(delay_days)
            .with_columns(
                (
                    pl.col(self.alert_raised_timestamp_column)
                    + pl.duration(days=pl.col("simulated_review_delay_days"))
                ).alias("label_available_timestamp"),
                pl.lit("simulated_synthaml_review_latency").alias("label_source"),
                pl.lit(self.policy.policy_name).alias(
                    "label_availability_policy_version"
                ),
                pl.lit(True).alias("label_delay_is_simulated"),
            )
            .rename({self.final_outcome_column: "label_value"})
        )
