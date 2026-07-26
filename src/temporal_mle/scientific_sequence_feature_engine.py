"""Bounded scientific sequence features for detection and historical blocks.

This module is intentionally eager at a narrow boundary.  Polars first reduces
millions of raw events to compact base-interval bins.  Only then are bounded
regular sequences collected for algorithms whose natural formulation is a
numerical array rather than an additive column expression:

* Sample Entropy for sequence regularity/complexity;
* Lomb--Scargle spectral power (the canonical spectral method in this repo);
* Welch power spectral density as an optional regular-grid comparator.

A detection sequence is one complete event-anchor-relative detection horizon.  Its
historical reference consists of non-overlapping, equal-duration blocks ending
before the detection horizon.  Equal physical duration and equal sampling
cadence are invariants: a seven-day detection sequence is compared only with
seven-day historical sequences sampled at the same interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import exp, log, pi
from typing import Any, Literal

import numpy as np
import polars as pl
from scipy.signal import lombscargle, welch


class ScientificSequenceFeatureEngine:
    """Calculate detection-block and historical-block sequence statistics."""

    _SUPPORTED_SIGNALS = {
        "transaction_count": "base_interval_transaction_count",
        "transaction_amount_flow": "base_interval_transaction_amount_flow",
        "absolute_transaction_amount_flow": (
            "base_interval_absolute_transaction_amount_flow"
        ),
    }

    def __init__(
        self,
        bin_table: pl.LazyFrame,
        *,
        entity_column: str = "AlertID",
        event_anchor_timestamp_column: str = "event_anchor_timestamp",
        optional_label_column: str | None = None,
        channel_column: str = "Channel",
        state_timestamp_column: str = "state_timestamp",
        anchor_context_columns: Sequence[str] = (),
        numerical_epsilon: float = 1e-12,
    ) -> None:
        self.bin_table = bin_table
        self.entity_column = entity_column
        self.event_anchor_timestamp_column = event_anchor_timestamp_column
        self.optional_label_column = optional_label_column
        self._optional_label_columns = (optional_label_column,) if optional_label_column else ()
        self.channel_column = channel_column
        self.state_timestamp_column = state_timestamp_column
        self.anchor_context_columns = tuple(anchor_context_columns)
        self.numerical_epsilon = float(numerical_epsilon)

        self._require_columns(
            bin_table,
            [
                entity_column,
                event_anchor_timestamp_column,
                *self._optional_label_columns,
                channel_column,
                state_timestamp_column,
                *self._SUPPORTED_SIGNALS.values(),
                *anchor_context_columns,
            ],
        )

    @staticmethod
    def _require_columns(frame: pl.LazyFrame, columns: Sequence[str]) -> None:
        missing = set(columns) - set(frame.collect_schema().names())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")

    @staticmethod
    def _duration_seconds(value: str) -> float:
        units = (
            ("s", 1.0),
            ("m", 60.0),
            ("h", 3_600.0),
            ("d", 86_400.0),
            ("w", 604_800.0),
        )
        for suffix, multiplier in units:
            if value.endswith(suffix):
                try:
                    return float(value[: -len(suffix)]) * multiplier
                except ValueError as error:
                    raise ValueError(f"invalid duration: {value}") from error
        raise ValueError(f"unsupported fixed duration: {value}")

    @staticmethod
    def _safe_token(value: str) -> str:
        return (
            value.strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
        )

    @staticmethod
    def _sample_entropy(
        values: np.ndarray,
        *,
        embedding_dimension: int,
        tolerance_ratio: float,
    ) -> float:
        """Return Sample Entropy for one finite, regularly ordered sequence."""
        sequence = np.asarray(values, dtype=float)
        sequence = sequence[np.isfinite(sequence)]
        m = int(embedding_dimension)
        if m < 1:
            raise ValueError("embedding_dimension must be >= 1")
        if sequence.size < m + 2:
            return float("nan")
        tolerance = float(tolerance_ratio) * float(np.std(sequence))
        if tolerance <= 0:
            return 0.0

        def matching_pair_count(length: int) -> int:
            templates = np.lib.stride_tricks.sliding_window_view(sequence, length)
            matches = 0
            for index in range(len(templates) - 1):
                distances = np.max(
                    np.abs(templates[index + 1 :] - templates[index]),
                    axis=1,
                )
                matches += int(np.sum(distances <= tolerance))
            return matches

        matches_m = matching_pair_count(m)
        matches_m_plus_one = matching_pair_count(m + 1)
        if matches_m == 0 or matches_m_plus_one == 0:
            return float("inf")
        return float(-np.log(matches_m_plus_one / matches_m))

    @staticmethod
    def _lomb_scargle_summary(
        values: np.ndarray,
        *,
        sampling_interval_seconds: float,
        minimum_period_seconds: float,
        maximum_period_seconds: float,
        frequency_count: int,
    ) -> dict[str, float]:
        sequence = np.asarray(values, dtype=float)
        valid = np.isfinite(sequence)
        sequence = sequence[valid]
        if sequence.size < 5 or float(np.std(sequence)) <= 0:
            return {
                "peak_power": float("nan"),
                "peak_period_seconds": float("nan"),
                "mean_power": float("nan"),
                "peak_to_mean_power_ratio": float("nan"),
            }
        times = np.arange(sequence.size, dtype=float) * sampling_interval_seconds
        angular_frequencies = np.linspace(
            2.0 * pi / maximum_period_seconds,
            2.0 * pi / minimum_period_seconds,
            int(frequency_count),
        )
        power = lombscargle(
            times,
            sequence,
            angular_frequencies,
            normalize=True,
            floating_mean=True,
        )
        peak_index = int(np.nanargmax(power))
        peak_power = float(power[peak_index])
        mean_power = float(np.nanmean(power))
        return {
            "peak_power": peak_power,
            "peak_period_seconds": float(
                2.0 * pi / angular_frequencies[peak_index]
            ),
            "mean_power": mean_power,
            "peak_to_mean_power_ratio": float(
                peak_power / max(abs(mean_power), 1e-12)
            ),
        }

    @staticmethod
    def _welch_summary(
        values: np.ndarray,
        *,
        sampling_interval_seconds: float,
        minimum_period_seconds: float,
        maximum_period_seconds: float,
    ) -> dict[str, float]:
        sequence = np.asarray(values, dtype=float)
        sequence = sequence[np.isfinite(sequence)]
        if sequence.size < 8 or float(np.std(sequence)) <= 0:
            return {
                "peak_power": float("nan"),
                "peak_period_seconds": float("nan"),
                "mean_power": float("nan"),
                "peak_to_mean_power_ratio": float("nan"),
            }
        frequencies, power = welch(
            sequence,
            fs=1.0 / sampling_interval_seconds,
            nperseg=min(256, sequence.size),
            detrend="constant",
            scaling="density",
        )
        valid = frequencies > 0
        periods = np.full_like(frequencies, np.inf, dtype=float)
        periods[valid] = 1.0 / frequencies[valid]
        valid &= periods >= minimum_period_seconds
        valid &= periods <= maximum_period_seconds
        if not np.any(valid):
            return {
                "peak_power": float("nan"),
                "peak_period_seconds": float("nan"),
                "mean_power": float("nan"),
                "peak_to_mean_power_ratio": float("nan"),
            }
        selected_power = power[valid]
        selected_periods = periods[valid]
        peak_index = int(np.nanargmax(selected_power))
        peak_power = float(selected_power[peak_index])
        mean_power = float(np.nanmean(selected_power))
        return {
            "peak_power": peak_power,
            "peak_period_seconds": float(selected_periods[peak_index]),
            "mean_power": mean_power,
            "peak_to_mean_power_ratio": float(
                peak_power / max(abs(mean_power), 1e-12)
            ),
        }

    def _coarsened_bins(self, sequence_interval: str) -> pl.LazyFrame:
        """Aggregate base bins on the entity's event-anchor-relative clock.

        The source bin table is anchor-relative. Reintroducing wall-clock
        ``group_by_dynamic`` here would shift scientific sequences whenever an
        event anchor is not aligned to ``sequence_interval``. Instead, each base
        bin is assigned to an integer age slot:

        ``slot = floor((anchor - state_timestamp) / sequence_interval)``.

        Slot zero represents ``(anchor - interval, anchor]`` and is labelled by
        the exact event anchor.
        """
        interval_seconds = self._duration_seconds(sequence_interval)
        if interval_seconds <= 0 or not float(interval_seconds).is_integer():
            raise ValueError("sequence_interval must resolve to whole seconds")
        interval_seconds_int = int(interval_seconds)
        keys = [
            self.entity_column,
            self.channel_column,
            self.event_anchor_timestamp_column,
            *self._optional_label_columns,
            *self.anchor_context_columns,
        ]
        slot_column = "__scientific_sequence_slot"
        return (
            self.bin_table.with_columns(
                (
                    (
                        pl.col(self.event_anchor_timestamp_column)
                        - pl.col(self.state_timestamp_column)
                    )
                    .dt.total_seconds()
                    .cast(pl.Int64)
                    // interval_seconds_int
                ).alias(slot_column)
            )
            .group_by([*keys, slot_column])
            .agg(
                pl.col("base_interval_transaction_count")
                .sum()
                .alias("transaction_count"),
                pl.col("base_interval_transaction_amount_flow")
                .sum()
                .alias("transaction_amount_flow"),
                pl.col("base_interval_absolute_transaction_amount_flow")
                .sum()
                .alias("absolute_transaction_amount_flow"),
            )
            .with_columns(
                (
                    pl.col(self.event_anchor_timestamp_column)
                    - pl.duration(
                        seconds=pl.col(slot_column) * interval_seconds_int
                    )
                ).alias(self.state_timestamp_column)
            )
            .drop(slot_column)
            .sort([*keys, self.state_timestamp_column])
        )

    @staticmethod
    def _regular_sequence(
        timestamps_seconds: np.ndarray,
        values: np.ndarray,
        *,
        block_start_seconds: float,
        block_end_seconds: float,
        interval_seconds: float,
    ) -> np.ndarray:
        """Place sparse right-edge bin values on a complete regular block grid."""
        length = int(round((block_end_seconds - block_start_seconds) / interval_seconds))
        output = np.zeros(length, dtype=float)
        if length <= 0:
            return output
        for timestamp, value in zip(timestamps_seconds, values, strict=False):
            if not (block_start_seconds < timestamp <= block_end_seconds):
                continue
            index = int(round((timestamp - block_start_seconds) / interval_seconds)) - 1
            if 0 <= index < length and np.isfinite(value):
                output[index] += float(value)
        return output

    def _sequence_metric_bundle(
        self,
        values: np.ndarray,
        *,
        sample_entropy_embedding_dimension: int,
        sample_entropy_tolerance_ratio: float,
        spectral_method: Literal["lomb_scargle", "welch", "both"],
        sampling_interval_seconds: float,
        spectral_minimum_period_seconds: float,
        spectral_maximum_period_seconds: float,
        lomb_frequency_count: int,
    ) -> dict[str, float]:
        metrics = {
            "sample_entropy": self._sample_entropy(
                values,
                embedding_dimension=sample_entropy_embedding_dimension,
                tolerance_ratio=sample_entropy_tolerance_ratio,
            )
        }
        if spectral_method in {"lomb_scargle", "both"}:
            lomb = self._lomb_scargle_summary(
                values,
                sampling_interval_seconds=sampling_interval_seconds,
                minimum_period_seconds=spectral_minimum_period_seconds,
                maximum_period_seconds=spectral_maximum_period_seconds,
                frequency_count=lomb_frequency_count,
            )
            metrics.update({f"lomb_scargle_{name}": value for name, value in lomb.items()})
        if spectral_method in {"welch", "both"}:
            welch_metrics = self._welch_summary(
                values,
                sampling_interval_seconds=sampling_interval_seconds,
                minimum_period_seconds=spectral_minimum_period_seconds,
                maximum_period_seconds=spectral_maximum_period_seconds,
            )
            metrics.update({f"welch_{name}": value for name, value in welch_metrics.items()})
        return metrics

    def build(
        self,
        *,
        detection_horizon: str = "7d",
        historical_block_count: int = 12,
        sequence_interval: str = "1h",
        signals: Sequence[str] = (
            "transaction_count",
            "transaction_amount_flow",
            "absolute_transaction_amount_flow",
        ),
        sample_entropy_embedding_dimension: int = 2,
        sample_entropy_tolerance_ratio: float = 0.2,
        spectral_method: Literal["lomb_scargle", "welch", "both"] = (
            "lomb_scargle"
        ),
        spectral_minimum_period: str = "30m",
        spectral_maximum_period: str = "3d",
        lomb_frequency_count: int = 256,
    ) -> pl.DataFrame:
        """Return one advanced-sequence feature row per entity and channel.

        ``sequence_interval='5m'`` uses the complete 2,016-point seven-day
        sequence.  ``1h`` (168 points) is a practical first run for Sample
        Entropy, whose straightforward implementation is approximately
        quadratic in sequence length.
        """
        unknown_signals = set(signals) - set(self._SUPPORTED_SIGNALS)
        if unknown_signals:
            raise ValueError(f"unsupported sequence signals: {sorted(unknown_signals)}")
        if historical_block_count < 1:
            raise ValueError("historical_block_count must be >= 1")
        if spectral_method not in {"lomb_scargle", "welch", "both"}:
            raise ValueError("spectral_method must be lomb_scargle, welch, or both")

        interval_seconds = self._duration_seconds(sequence_interval)
        horizon_seconds = self._duration_seconds(detection_horizon)
        if horizon_seconds % interval_seconds != 0:
            raise ValueError("sequence_interval must divide detection_horizon exactly")
        minimum_period_seconds = self._duration_seconds(spectral_minimum_period)
        maximum_period_seconds = self._duration_seconds(spectral_maximum_period)
        if minimum_period_seconds < 2 * interval_seconds:
            raise ValueError(
                "spectral_minimum_period must be at least twice sequence_interval"
            )
        if maximum_period_seconds > horizon_seconds:
            raise ValueError(
                "spectral_maximum_period cannot exceed detection_horizon"
            )

        lower_history_seconds = horizon_seconds * (historical_block_count + 1)
        coarsened = self._coarsened_bins(sequence_interval).filter(
            pl.col(self.state_timestamp_column)
            > pl.col(self.event_anchor_timestamp_column).dt.offset_by(
                f"-{int(lower_history_seconds)}s"
            )
        )
        keys = [
            self.entity_column,
            self.channel_column,
            self.event_anchor_timestamp_column,
            *self._optional_label_columns,
            *self.anchor_context_columns,
        ]
        collected = (
            coarsened.sort([*keys, self.state_timestamp_column])
            .group_by(keys)
            .agg(
                pl.col(self.state_timestamp_column)
                .dt.epoch("s")
                .cast(pl.Float64)
                .alias("sequence_timestamps_seconds"),
                *[
                    pl.col(signal).cast(pl.Float64).alias(signal)
                    for signal in signals
                ],
            )
            .collect()
        )

        output_rows: list[dict[str, Any]] = []
        for record in collected.iter_rows(named=True):
            anchor_seconds = float(record[self.event_anchor_timestamp_column].timestamp())
            detection_start = anchor_seconds - horizon_seconds
            timestamps = np.asarray(record["sequence_timestamps_seconds"], dtype=float)
            row: dict[str, Any] = {
                self.entity_column: record[self.entity_column],
                self.channel_column: record[self.channel_column],
                self.event_anchor_timestamp_column: record[self.event_anchor_timestamp_column],
                "advanced_sequence_interval": sequence_interval,
                "advanced_detection_horizon": detection_horizon,
                "advanced_historical_block_count": historical_block_count,
            }
            if self.optional_label_column is not None:
                row[self.optional_label_column] = record[self.optional_label_column]
            for column in self.anchor_context_columns:
                row[column] = record[column]

            for signal in signals:
                signal_values = np.asarray(record[signal], dtype=float)
                detection_sequence = self._regular_sequence(
                    timestamps,
                    signal_values,
                    block_start_seconds=detection_start,
                    block_end_seconds=anchor_seconds,
                    interval_seconds=interval_seconds,
                )
                detection_metrics = self._sequence_metric_bundle(
                    detection_sequence,
                    sample_entropy_embedding_dimension=(
                        sample_entropy_embedding_dimension
                    ),
                    sample_entropy_tolerance_ratio=sample_entropy_tolerance_ratio,
                    spectral_method=spectral_method,
                    sampling_interval_seconds=interval_seconds,
                    spectral_minimum_period_seconds=minimum_period_seconds,
                    spectral_maximum_period_seconds=maximum_period_seconds,
                    lomb_frequency_count=lomb_frequency_count,
                )

                historical_metrics: list[dict[str, float]] = []
                for block_index in range(historical_block_count):
                    block_end = detection_start - block_index * horizon_seconds
                    block_start = block_end - horizon_seconds
                    historical_sequence = self._regular_sequence(
                        timestamps,
                        signal_values,
                        block_start_seconds=block_start,
                        block_end_seconds=block_end,
                        interval_seconds=interval_seconds,
                    )
                    historical_metrics.append(
                        self._sequence_metric_bundle(
                            historical_sequence,
                            sample_entropy_embedding_dimension=(
                                sample_entropy_embedding_dimension
                            ),
                            sample_entropy_tolerance_ratio=(
                                sample_entropy_tolerance_ratio
                            ),
                            spectral_method=spectral_method,
                            sampling_interval_seconds=interval_seconds,
                            spectral_minimum_period_seconds=(
                                minimum_period_seconds
                            ),
                            spectral_maximum_period_seconds=(
                                maximum_period_seconds
                            ),
                            lomb_frequency_count=lomb_frequency_count,
                        )
                    )

                signal_token = self._safe_token(signal)
                for metric_name, detection_value in detection_metrics.items():
                    metric_token = self._safe_token(metric_name)
                    historical_values = np.asarray(
                        [metrics[metric_name] for metrics in historical_metrics],
                        dtype=float,
                    )
                    finite_history = historical_values[
                        np.isfinite(historical_values)
                    ]
                    baseline_mean = (
                        float(np.mean(finite_history))
                        if finite_history.size
                        else float("nan")
                    )
                    baseline_std = (
                        float(np.std(finite_history, ddof=1))
                        if finite_history.size > 1
                        else float("nan")
                    )
                    prefix = f"advanced__{signal_token}__{metric_token}"
                    row[f"{prefix}__detection_value"] = float(detection_value)
                    row[f"{prefix}__historical_mean"] = baseline_mean
                    row[f"{prefix}__historical_standard_deviation"] = baseline_std
                    row[f"{prefix}__standardized_deviation"] = (
                        float((detection_value - baseline_mean) / baseline_std)
                        if np.isfinite(detection_value)
                        and np.isfinite(baseline_std)
                        and abs(baseline_std) > self.numerical_epsilon
                        else float("nan")
                    )
                    row[f"{prefix}__detection_to_historical_ratio"] = (
                        float(detection_value / baseline_mean)
                        if np.isfinite(detection_value)
                        and np.isfinite(baseline_mean)
                        and abs(baseline_mean) > self.numerical_epsilon
                        else float("nan")
                    )
                    # A signed log is not appropriate for powers/entropy.  The
                    # positive epsilon-stabilised log shift is explicit.
                    row[f"{prefix}__logarithmic_shift"] = (
                        float(
                            log(max(float(detection_value), 0.0) + self.numerical_epsilon)
                            - log(max(baseline_mean, 0.0) + self.numerical_epsilon)
                        )
                        if np.isfinite(detection_value) and np.isfinite(baseline_mean)
                        else float("nan")
                    )
            output_rows.append(row)

        return pl.DataFrame(output_rows)

    def wide_features(
        self,
        features: pl.DataFrame,
        *,
        channels: Sequence[str],
        feature_columns: Sequence[str] | None = None,
    ) -> pl.LazyFrame:
        """Widen channel-specific advanced features to one row per anchor."""
        lazy = features.lazy()
        keys = [
            self.entity_column,
            self.event_anchor_timestamp_column,
            *self._optional_label_columns,
            *self.anchor_context_columns,
        ]
        if feature_columns is None:
            excluded = {*keys, self.channel_column}
            feature_columns = [
                name
                for name, dtype in features.schema.items()
                if name not in excluded and dtype.is_numeric()
            ]
        expressions: list[pl.Expr] = []
        for channel in channels:
            channel_token = self._safe_token(channel)
            condition = pl.col(self.channel_column) == channel
            for feature in feature_columns:
                expressions.append(
                    pl.col(feature)
                    .filter(condition)
                    .first()
                    .alias(f"channel__{channel_token}__{feature}")
                )
        return lazy.group_by(keys).agg(*expressions)
