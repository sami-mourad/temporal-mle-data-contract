"""Executable property and integrity audits for temporal feature calculations.

The feature engine produces high-dimensional tables.  This module verifies the
relationships that should remain true regardless of model choice or dataset:
row-count laws, source-to-bin conservation, endpoint cardinality, metric-domain
constraints, direct raw-event reconstruction, and historical-moment
reconstruction.  It is intentionally an *audit layer*: methods may collect
bounded tables because they are invoked by tests, notebooks, and demonstration
runs—not by the production lazy feature graph.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from math import isfinite

import polars as pl


class PolarsTrajectoryFeatureIntegrityAuditor:
    """Reconstruct and validate the principal feature-flow invariants."""

    @staticmethod
    def expected_endpoint_count(
        *, detection_horizon_seconds: float, base_interval_seconds: float
    ) -> int:
        if base_interval_seconds <= 0 or detection_horizon_seconds <= 0:
            raise ValueError("durations must be positive")
        quotient = detection_horizon_seconds / base_interval_seconds
        if not quotient.is_integer():
            raise ValueError("detection horizon must divide exactly by base interval")
        return int(quotient)

    @staticmethod
    def bin_mass_reconciliation(
        transactions: pl.LazyFrame,
        bins: pl.LazyFrame,
        *,
        entity_column: str = "AlertID",
        channel_column: str = "Channel",
        amount_column: str = "Size",
    ) -> pl.DataFrame:
        """Compare source and binned count/flow masses by entity and channel."""
        keys = [entity_column, channel_column]
        source = transactions.group_by(keys).agg(
            pl.len().cast(pl.Int64).alias("source_transaction_count"),
            pl.col(amount_column).sum().alias("source_transaction_amount_flow"),
            pl.col(amount_column)
            .abs()
            .sum()
            .alias("source_absolute_transaction_amount_flow"),
        )
        compressed = bins.group_by(keys).agg(
            pl.col("base_interval_transaction_count")
            .sum()
            .cast(pl.Int64)
            .alias("binned_transaction_count"),
            pl.col("base_interval_transaction_amount_flow")
            .sum()
            .alias("binned_transaction_amount_flow"),
            pl.col("base_interval_absolute_transaction_amount_flow")
            .sum()
            .alias("binned_absolute_transaction_amount_flow"),
        )
        return (
            source.join(compressed, on=keys, how="full", coalesce=True)
            .with_columns(
                (
                    pl.col("binned_transaction_count")
                    - pl.col("source_transaction_count")
                ).alias("transaction_count_difference"),
                (
                    pl.col("binned_transaction_amount_flow")
                    - pl.col("source_transaction_amount_flow")
                ).alias("transaction_amount_flow_difference"),
                (
                    pl.col("binned_absolute_transaction_amount_flow")
                    - pl.col("source_absolute_transaction_amount_flow")
                ).alias("absolute_transaction_amount_flow_difference"),
            )
            .with_columns(
                (
                    (pl.col("transaction_count_difference") == 0)
                    & (pl.col("transaction_amount_flow_difference").abs() <= 1e-10)
                    & (
                        pl.col("absolute_transaction_amount_flow_difference").abs()
                        <= 1e-10
                    )
                )
                .fill_null(False)
                .alias("passes_mass_conservation")
            )
            .sort(keys)
            .collect()
        )

    @staticmethod
    def detection_state_integrity(
        states: pl.LazyFrame,
        *,
        expected_endpoint_count: int,
        entity_column: str = "AlertID",
        channel_column: str = "Channel",
    ) -> pl.DataFrame:
        """Audit one row per requested endpoint and core numeric domains."""
        keys = [entity_column, channel_column, "metric_window"]
        return (
            states.group_by(keys)
            .agg(
                pl.len().alias("actual_row_count"),
                pl.col("state_timestamp").n_unique().alias("unique_endpoint_count"),
                pl.col("detection_endpoint_index")
                .min()
                .alias("minimum_endpoint_index"),
                pl.col("detection_endpoint_index")
                .max()
                .alias("maximum_endpoint_index"),
                pl.col("transaction_count").min().alias("minimum_transaction_count"),
                (
                    pl.col("absolute_transaction_amount_flow") + 1e-10
                    >= pl.col("transaction_amount_flow").abs()
                )
                .all()
                .alias("absolute_flow_dominates_signed_flow"),
                (
                    pl.col("observed_base_interval_count")
                    <= pl.col("possible_base_interval_count")
                )
                .all()
                .alias("observed_intervals_within_possible_intervals"),
                (
                    (pl.col("decayed_transaction_effective_sample_size").is_null())
                    | (
                        (pl.col("decayed_transaction_effective_sample_size") >= 0)
                        & (
                            pl.col("decayed_transaction_effective_sample_size")
                            <= pl.col("transaction_count") + 1e-10
                        )
                    )
                )
                .all()
                .alias("decayed_effective_support_in_range"),
            )
            .with_columns(
                pl.lit(expected_endpoint_count).alias("expected_endpoint_count"),
                (
                    (pl.col("actual_row_count") == expected_endpoint_count)
                    & (pl.col("unique_endpoint_count") == expected_endpoint_count)
                    & (pl.col("minimum_endpoint_index") == 1)
                    & (pl.col("maximum_endpoint_index") == expected_endpoint_count)
                    & (pl.col("minimum_transaction_count") >= 0)
                    & pl.col("absolute_flow_dominates_signed_flow")
                    & pl.col("observed_intervals_within_possible_intervals")
                    & pl.col("decayed_effective_support_in_range")
                ).alias("passes_detection_state_integrity"),
            )
            .sort(keys)
            .collect()
        )

    @staticmethod
    def direct_window_reconstruction(
        transactions: pl.LazyFrame,
        states: pl.LazyFrame,
        *,
        entity_value: int | str,
        channel_value: str,
        evaluation_timestamp: datetime,
        metric_window_seconds: int,
        metric_window_name: str,
        entity_column: str = "AlertID",
        channel_column: str = "Channel",
        timestamp_column: str = "Timestamp",
        amount_column: str = "Size",
    ) -> pl.DataFrame:
        """Recalculate one state from raw events without using engine moments."""
        lower = evaluation_timestamp - timedelta(seconds=metric_window_seconds)
        direct = transactions.filter(
            (pl.col(entity_column) == entity_value)
            & (pl.col(channel_column) == channel_value)
            & (pl.col(timestamp_column) > pl.lit(lower))
            & (pl.col(timestamp_column) <= pl.lit(evaluation_timestamp))
        ).select(
            pl.len().cast(pl.Float64).alias("direct_transaction_count"),
            pl.col(amount_column).sum().alias("direct_transaction_amount_flow"),
            pl.col(amount_column)
            .abs()
            .sum()
            .alias("direct_absolute_transaction_amount_flow"),
            pl.col(amount_column).mean().alias("direct_transaction_amount_mean"),
            pl.col(amount_column)
            .std()
            .alias("direct_transaction_amount_standard_deviation"),
        )
        engine = states.filter(
            (pl.col(entity_column) == entity_value)
            & (pl.col(channel_column) == channel_value)
            & (pl.col("state_timestamp") == pl.lit(evaluation_timestamp))
            & (pl.col("metric_window") == metric_window_name)
        ).select(
            pl.col("transaction_count").alias("engine_transaction_count"),
            pl.col("transaction_amount_flow").alias("engine_transaction_amount_flow"),
            pl.col("absolute_transaction_amount_flow").alias(
                "engine_absolute_transaction_amount_flow"
            ),
            pl.col("transaction_amount_mean").alias("engine_transaction_amount_mean"),
            pl.col("transaction_amount_standard_deviation").alias(
                "engine_transaction_amount_standard_deviation"
            ),
        )
        return (
            pl.concat([engine, direct], how="horizontal_extend")
            .with_columns(
                (
                    pl.col("engine_transaction_count")
                    - pl.col("direct_transaction_count")
                ).alias("transaction_count_difference"),
                (
                    pl.col("engine_transaction_amount_flow")
                    - pl.col("direct_transaction_amount_flow")
                ).alias("transaction_amount_flow_difference"),
                (
                    pl.col("engine_absolute_transaction_amount_flow")
                    - pl.col("direct_absolute_transaction_amount_flow")
                ).alias("absolute_transaction_amount_flow_difference"),
                (
                    pl.col("engine_transaction_amount_mean")
                    - pl.col("direct_transaction_amount_mean")
                ).alias("transaction_amount_mean_difference"),
                (
                    pl.col("engine_transaction_amount_standard_deviation")
                    - pl.col("direct_transaction_amount_standard_deviation")
                ).alias("transaction_amount_standard_deviation_difference"),
            )
            .collect()
        )

    @staticmethod
    def historical_moment_reconstruction(
        diagnostics: pl.LazyFrame | pl.DataFrame,
        contextual_features: pl.LazyFrame | pl.DataFrame,
        *,
        history_token: str,
        metric: str,
        numerical_epsilon: float = 1e-9,
    ) -> pl.DataFrame:
        """Reconstruct weighted mean, variance, standard deviation, and z-score."""
        diagnostic_table = (
            diagnostics.collect()
            if isinstance(diagnostics, pl.LazyFrame)
            else diagnostics
        )
        feature_table = (
            contextual_features.collect()
            if isinstance(contextual_features, pl.LazyFrame)
            else contextual_features
        )
        if feature_table.height != 1:
            raise ValueError("expected exactly one feature row")
        if (
            type(numerical_epsilon) not in (int, float)
            or not isfinite(numerical_epsilon)
            or numerical_epsilon <= 0
        ):
            raise ValueError("expected a positive finite epsilon")
        if (diagnostic_table["effective_observation_weight"] < 0).any():
            raise ValueError("negative support")
        sum_w = float(diagnostic_table["effective_observation_weight"].sum())
        sum_wx = float(diagnostic_table["weighted_metric_contribution"].sum())
        sum_wx2 = float(diagnostic_table["weighted_metric_squared_contribution"].sum())
        if not all(isfinite(x) for x in (sum_w, sum_wx, sum_wx2)):
            raise ValueError("nonfinite weighted moment")
        mean = None if sum_w <= numerical_epsilon else sum_wx / sum_w
        variance = None if mean is None else max(0.0, sum_wx2 / sum_w - mean**2)
        standard_deviation = None if variance is None else variance**0.5
        value = feature_table[metric][0]
        z = (
            None
            if mean is None
            or standard_deviation is None
            or standard_deviation <= numerical_epsilon
            or value is None
            else (value - mean) / standard_deviation
        )
        engine_mean = feature_table[
            f"historical_reference__{history_token}__weighted_mean__{metric}"
        ][0]
        engine_std = feature_table[
            f"historical_reference__{history_token}__weighted_standard_deviation__{metric}"
        ][0]
        engine_z = feature_table[f"standardized_deviation__{history_token}__{metric}"][
            0
        ]
        return pl.DataFrame(
            {
                "metric": [metric],
                "reference_state": [
                    "no_support"
                    if standard_deviation is None
                    else "zero_dispersion"
                    if standard_deviation <= numerical_epsilon
                    else "variable"
                ],
                "effective_weight_mass": [sum_w],
                "manual_weighted_mean": [mean],
                "engine_weighted_mean": [engine_mean],
                "mean_difference": [
                    None if mean is None or engine_mean is None else engine_mean - mean
                ],
                "manual_weighted_standard_deviation": [standard_deviation],
                "engine_weighted_standard_deviation": [engine_std],
                "standard_deviation_difference": [
                    None
                    if standard_deviation is None or engine_std is None
                    else engine_std - standard_deviation
                ],
                "manual_standardized_deviation": [z],
                "engine_standardized_deviation": [engine_z],
                "standardized_deviation_difference": [
                    None if z is None or engine_z is None else engine_z - z
                ],
            }
        )
