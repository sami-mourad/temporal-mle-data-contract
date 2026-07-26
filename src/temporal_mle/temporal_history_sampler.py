"""Bounded, deterministic transaction-history sampling for demos and audits.

The canonical preparer owns source normalization, event anchors, label-aware
entity selection, and point-in-time eligibility.  This module has a narrower
responsibility: reduce an already eligible transaction population while making
row-count, boundary, containment, and temporal-coverage properties explicit.

The sampling strategies are deliberately named by their mechanical behavior.
They do *not* claim that the source process is stationary or non-stationary:

``coverage_preserving``
    Select rows nearest to evenly spaced rank positions and retain the first and
    last available row whenever the requested quota is at least two.
``recent_tail``
    Retain the most recent rows by event time.
``deterministic_hash``
    Select a reproducible pseudo-random subset using a content hash.

These operations are suitable for inspection fixtures, bounded local examples,
and resource-constrained development runs.  They are not a substitute for a
statistically justified training-population design.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import polars as pl


HistorySamplingStrategy = Literal[
    "coverage_preserving",
    "recent_tail",
    "deterministic_hash",
]


class PolarsTemporalHistorySampler:
    """Create bounded, inspectable subsets from point-in-time-correct history."""

    _PRIVATE_PREFIX = "__pths_"

    @staticmethod
    def _require_columns(frame: pl.LazyFrame, columns: Sequence[str]) -> None:
        missing = set(columns) - set(frame.collect_schema().names())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")

    @classmethod
    def split_history_and_detection(
        cls,
        frame: pl.LazyFrame,
        *,
        detection_horizon: str,
        timestamp_column: str = "Timestamp",
        anchor_column: str = "event_anchor_timestamp",
    ) -> dict[str, pl.LazyFrame]:
        """Split a complete segment using the rolling-window boundary law.

        For a detection horizon ending at anchor ``T``, the feature trajectory
        uses events in ``(T-H, T]``.  Therefore an event exactly at ``T-H``
        belongs to pre-detection history, not to the detection phase.
        """
        cls._require_columns(frame, [timestamp_column, anchor_column])
        detection_start = pl.col(anchor_column).dt.offset_by(f"-{detection_horizon}")
        return {
            "historical": frame.filter(pl.col(timestamp_column) <= detection_start),
            "detection": frame.filter(pl.col(timestamp_column) > detection_start),
        }

    @classmethod
    def evenly_spaced_rows(
        cls,
        frame: pl.LazyFrame,
        *,
        quota: int,
        group_columns: Sequence[str] = ("AlertID",),
        timestamp_column: str = "Timestamp",
    ) -> pl.LazyFrame:
        """Select exact rank-spaced rows per group when support permits.

        The implementation maps each ordered row to the nearest one of
        ``min(quota, partition_size)`` target positions.  Sorting by the
        distance to that target and keeping the first row per target yields:

        * exactly ``quota`` rows when a group has at least ``quota`` rows;
        * every available row when the group is smaller than ``quota``; and
        * inclusion of both the first and last row whenever the effective quota
          is at least two.
        """
        if int(quota) < 1:
            raise ValueError("quota must be positive")
        groups = list(group_columns)
        cls._require_columns(frame, [*groups, timestamp_column])
        row_index = f"{cls._PRIVATE_PREFIX}row_index"
        partition_size = f"{cls._PRIVATE_PREFIX}partition_size"
        target_count = f"{cls._PRIVATE_PREFIX}target_count"
        continuous_slot = f"{cls._PRIVATE_PREFIX}continuous_slot"
        slot = f"{cls._PRIVATE_PREFIX}slot"
        slot_distance = f"{cls._PRIVATE_PREFIX}slot_distance"

        ordered = frame.sort([*groups, timestamp_column]).with_columns(
            pl.int_range(0, pl.len()).over(groups).alias(row_index),
            pl.len().over(groups).alias(partition_size),
        ).with_columns(
            pl.min_horizontal(
                pl.col(partition_size),
                pl.lit(int(quota)),
            ).alias(target_count)
        )
        normalized = (
            pl.col(row_index).cast(pl.Float64)
            * (pl.col(target_count).cast(pl.Float64) - 1.0)
            / (pl.col(partition_size).cast(pl.Float64) - 1.0)
        )
        ordered = ordered.with_columns(
            pl.when(
                (pl.col(partition_size) <= 1) | (pl.col(target_count) <= 1)
            )
            .then(pl.lit(0.0))
            .otherwise(normalized)
            .alias(continuous_slot)
        ).with_columns(
            pl.col(continuous_slot).round(0).cast(pl.Int64).alias(slot),
            (
                pl.col(continuous_slot)
                - pl.col(continuous_slot).round(0)
            )
            .abs()
            .alias(slot_distance),
        )
        return (
            ordered.sort([*groups, slot, slot_distance, row_index])
            .unique(subset=[*groups, slot], keep="first", maintain_order=True)
            .drop(
                row_index,
                partition_size,
                target_count,
                continuous_slot,
                slot,
                slot_distance,
            )
            .sort([*groups, timestamp_column])
        )

    @classmethod
    def trim_per_entity(
        cls,
        frame: pl.LazyFrame,
        *,
        maximum_rows_per_entity: int,
        minimum_rows_per_entity: int = 1,
        strategy: HistorySamplingStrategy = "coverage_preserving",
        entity_column: str = "AlertID",
        timestamp_column: str = "Timestamp",
        identity_columns: Sequence[str] = (),
        random_seed: int = 42,
    ) -> pl.LazyFrame:
        """Apply an explicit, deterministic bounded-history policy."""
        if maximum_rows_per_entity < 1:
            raise ValueError("maximum_rows_per_entity must be positive")
        if minimum_rows_per_entity < 1:
            raise ValueError("minimum_rows_per_entity must be positive")
        if minimum_rows_per_entity > maximum_rows_per_entity:
            raise ValueError(
                "minimum_rows_per_entity cannot exceed maximum_rows_per_entity"
            )
        cls._require_columns(frame, [entity_column, timestamp_column, *identity_columns])
        eligible = (
            frame.with_columns(
                pl.len().over(entity_column).alias(
                    f"{cls._PRIVATE_PREFIX}available_count"
                )
            )
            .filter(
                pl.col(f"{cls._PRIVATE_PREFIX}available_count")
                >= int(minimum_rows_per_entity)
            )
            .drop(f"{cls._PRIVATE_PREFIX}available_count")
        )
        if strategy == "coverage_preserving":
            return cls.evenly_spaced_rows(
                eligible,
                quota=maximum_rows_per_entity,
                group_columns=(entity_column,),
                timestamp_column=timestamp_column,
            )
        if strategy == "recent_tail":
            rank = f"{cls._PRIVATE_PREFIX}recency_rank"
            return (
                eligible.sort(
                    [entity_column, timestamp_column],
                    descending=[False, True],
                )
                .with_columns(
                    pl.int_range(0, pl.len()).over(entity_column).alias(rank)
                )
                .filter(pl.col(rank) < int(maximum_rows_per_entity))
                .drop(rank)
                .sort([entity_column, timestamp_column])
            )
        if strategy == "deterministic_hash":
            score = f"{cls._PRIVATE_PREFIX}hash_score"
            rank = f"{cls._PRIVATE_PREFIX}hash_rank"
            identity = [entity_column, timestamp_column, *identity_columns]
            return (
                eligible.with_columns(
                    pl.struct(identity).hash(seed=int(random_seed)).alias(score)
                )
                .sort([entity_column, score, timestamp_column])
                .with_columns(
                    pl.int_range(0, pl.len()).over(entity_column).alias(rank)
                )
                .filter(pl.col(rank) < int(maximum_rows_per_entity))
                .drop(score, rank)
                .sort([entity_column, timestamp_column])
            )
        raise ValueError(f"unsupported history sampling strategy: {strategy}")

    @classmethod
    def phase_balanced_inspection_sample(
        cls,
        frame: pl.LazyFrame,
        *,
        detection_horizon: str,
        historical_rows_per_entity: int,
        detection_rows_per_entity: int,
        entity_column: str = "AlertID",
        timestamp_column: str = "Timestamp",
        anchor_column: str = "event_anchor_timestamp",
    ) -> dict[str, pl.LazyFrame]:
        """Build a human-scale sample while retaining complete history elsewhere."""
        phases = cls.split_history_and_detection(
            frame,
            detection_horizon=detection_horizon,
            timestamp_column=timestamp_column,
            anchor_column=anchor_column,
        )
        historical = cls.evenly_spaced_rows(
            phases["historical"],
            quota=historical_rows_per_entity,
            group_columns=(entity_column,),
            timestamp_column=timestamp_column,
        )
        detection = cls.evenly_spaced_rows(
            phases["detection"],
            quota=detection_rows_per_entity,
            group_columns=(entity_column,),
            timestamp_column=timestamp_column,
        )
        combined = pl.concat(
            [
                historical.with_columns(pl.lit("historical").alias("sample_phase")),
                detection.with_columns(pl.lit("detection").alias("sample_phase")),
            ],
            how="vertical_relaxed",
        ).sort([entity_column, timestamp_column])
        return {
            "historical_sample": historical,
            "detection_sample": detection,
            "combined_sample": combined,
        }

    @classmethod
    def inspection_sample_integrity(
        cls,
        complete_history: pl.LazyFrame,
        sample: pl.LazyFrame,
        *,
        entity_column: str = "AlertID",
        timestamp_column: str = "Timestamp",
    ) -> pl.DataFrame:
        """Report containment, row masses, and first/last boundary preservation."""
        cls._require_columns(complete_history, [entity_column, timestamp_column])
        cls._require_columns(sample, [entity_column, timestamp_column])
        source = complete_history.group_by(entity_column).agg(
            pl.len().alias("source_row_count"),
            pl.col(timestamp_column).min().alias("source_first_timestamp"),
            pl.col(timestamp_column).max().alias("source_last_timestamp"),
        )
        sampled = sample.group_by(entity_column).agg(
            pl.len().alias("sample_row_count"),
            pl.col(timestamp_column).min().alias("sample_first_timestamp"),
            pl.col(timestamp_column).max().alias("sample_last_timestamp"),
            pl.col(timestamp_column).n_unique().alias("sample_unique_timestamp_count"),
        )
        unmatched = (
            sample.select(entity_column, timestamp_column)
            .join(
                complete_history.select(entity_column, timestamp_column).unique(),
                on=[entity_column, timestamp_column],
                how="anti",
            )
            .group_by(entity_column)
            .agg(pl.len().alias("unmatched_sample_row_count"))
        )
        return (
            source.join(sampled, on=entity_column, how="left", validate="1:1")
            .join(unmatched, on=entity_column, how="left", validate="1:1")
            .with_columns(
                pl.col("sample_row_count").fill_null(0),
                pl.col("sample_unique_timestamp_count").fill_null(0),
                pl.col("unmatched_sample_row_count").fill_null(0),
            )
            .with_columns(
                (
                    pl.col("sample_row_count") <= pl.col("source_row_count")
                ).alias("sample_mass_within_source"),
                (
                    pl.col("sample_row_count")
                    == pl.col("sample_unique_timestamp_count")
                ).alias("sample_timestamps_unique"),
                (
                    pl.col("unmatched_sample_row_count") == 0
                ).alias("sample_is_contained_in_source"),
                (
                    pl.col("sample_first_timestamp")
                    == pl.col("source_first_timestamp")
                ).alias("first_boundary_preserved"),
                (
                    pl.col("sample_last_timestamp")
                    == pl.col("source_last_timestamp")
                ).alias("last_boundary_preserved"),
            )
            .sort(entity_column)
            .collect(engine="streaming")
        )
