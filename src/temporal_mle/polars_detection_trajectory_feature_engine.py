"""Fine-grained, event-anchor-relative temporal detection trajectories.

This module defines the Polars-native part of the reference contract.  It does
not train a model and it does not perform scientific sequence algorithms.  Its
responsibility is narrower and mathematically explicit:

1. compress ordered event records into fixed-width additive base intervals;
2. create one event-anchor-relative evaluation endpoint for every base interval in
   the detection horizon;
3. evaluate every requested trailing metric-window width at every endpoint;
4. calculate both literal (unweighted) and exponentially decayed states;
5. construct calendar-phase-aligned historical reference distributions; and
6. standardise each detection state against those historical references.

Canonical temporal vocabulary
-----------------------------
``event_anchor_timestamp``
    The latest transaction timestamp in the complete transaction segment.
    The complete detection trajectory is anchored here; alert and label clocks
    are external metadata and are never used to define feature time.

``base_interval``
    The smallest time quantum represented by the binned event table and the
    detection endpoint lattice, normally ``1m`` or ``5m``.

``detection_horizon``
    The event-anchor-relative interval repeatedly evaluated before the anchor.  A
    seven-day horizon at five-minute resolution contains 2,016 endpoints.

``metric_window``
    The trailing interval summarised at one endpoint, such as ``5m``, ``1h``,
    ``6h``, ``24h``, or ``7d``.  Metric width and evaluation cadence are
    independent: every metric window is evaluated at every base-interval edge.

``historical_reference_window``
    A named historical region ending before the detection horizon.  Its states
    provide a reference distribution for equal-width detection states.

``calendar_periodicity_coordinates``
    Independent recurring positions of an endpoint: subhour slot, hour of day,
    weekday, ordinal week of month, ISO week of year, and month of year.  Each
    coordinate receives a visible importance weight and its own wrapped
    Gaussian distance.  Historical references are assembled additively from
    these coordinate-wise kernels rather than from one opaque joint phase.

Why endpoint-marker rows exist
------------------------------
Polars ``LazyFrame.rolling`` evaluates a trailing window only at index values
present in its input.  Quiet five-minute intervals have no natural transaction
bin, yet they still require feature values (for example, transaction_count=0).
The engine therefore inserts zero-valued endpoint-marker rows.  These rows are
*not transactions*.  They merely place exact timestamps in the rolling index.
When a real bin and a marker share a timestamp, a group-by merges them before
rolling, preserving the real additive values and the marker role.

The code intentionally comments these tabular transformations in detail because
endpoint injection is a query-engine technique rather than a domain event.

In any case this is more optimized than repeated timestamp filtering because
Polars may execute known-index and vector-optimized operations in a precompiled
manner (using C++ under the hood).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import exp, isfinite, log
from typing import Any, ClassVar

import polars as pl


class PolarsDetectionTrajectoryFeatureEngine:
    """Construct event-anchor-relative detection trajectories and historical context.

    Parameters
    ----------
    transactions:
        Point-in-time-correct transaction history.  Required columns are the
        entity key, event timestamp, amount, and a pre-normalised channel.
    anchors:
        One event-time segment record per entity. Required columns are the entity key
        and ``event_anchor_timestamp``. A final label may be included as an
        optional context column for offline analysis but is not required.
    base_interval:
        Fixed time quantum used for transaction bins and detection endpoints.
        It must divide one day exactly; ``1m`` and ``5m`` are recommended.

    Public methods
    --------------
    ``bin_table``
        Return the fixed-width additive transaction-bin table.
    ``detection_states``
        Return every metric state at every base-interval endpoint in the
        detection horizon.
    ``historical_features``
        Add phase-weighted historical means, standard deviations, z-scores,
        meta-volatility, velocity, and acceleration.
    ``pool_detection_trajectory``
        Reduce the long trajectory to explicit alert-level trajectory summaries.
    """

    _PRIVATE_PREFIX = "__pdtfe_"

    # Calendar periodicity is represented as a set of independent, named
    # cyclic coordinate systems.  The coordinates are deliberately not
    # collapsed into one opaque "phase index": doing so would force one
    # arbitrary joint partition (for example weekday x time-of-day) and would
    # prevent month, week-of-year, or billing-cycle proximity from contributing
    # independently.
    _PERIODICITY_COMPONENTS = (
        "subhour_slot",
        "hour_of_day",
        "weekday",
        "ordinal_week_of_month",
        "week_of_year",
        "month_of_year",
    )

    # These are policy defaults, not mathematical constants.  They sum to one
    # and therefore make the relative authority of each calendar coordinate
    # explicit.  Callers may override any or all values; the implementation
    # normalises the active weights again before use.
    _DEFAULT_PERIODICITY_COMPONENT_WEIGHTS: ClassVar[dict[str, float]] = {
        "subhour_slot": 0.10,
        "hour_of_day": 0.25,
        "weekday": 0.25,
        "ordinal_week_of_month": 0.15,
        "week_of_year": 0.15,
        "month_of_year": 0.10,
    }

    # Gaussian bandwidths are expressed in the natural units of each cyclic
    # coordinate.  For example, an hour bandwidth of 1.5 means that a
    # historical state one hour away receives substantial, but smaller,
    # similarity than the exact same hour.
    _DEFAULT_PERIODICITY_BANDWIDTHS: ClassVar[dict[str, float]] = {
        "subhour_slot": 1.0,
        "hour_of_day": 1.5,
        "weekday": 1.0,
        "ordinal_week_of_month": 0.85,
        "week_of_year": 2.0,
        "month_of_year": 1.0,
    }

    # Metrics whose historical distributions are meaningful.  Long names are
    # deliberate: the feature contract should remain intelligible outside the
    # implementation that produced it.
    _REFERENCE_METRICS = (
        "transaction_count",
        "transaction_amount_flow",
        "absolute_transaction_amount_flow",
        "transaction_amount_mean",
        "transaction_amount_median_of_base_interval_medians",
        "transaction_amount_standard_deviation",
        "interarrival_time_mean_seconds",
        "interarrival_time_median_of_base_interval_medians_seconds",
        "interarrival_time_standard_deviation_seconds",
        "decayed_transaction_count",
        "decayed_transaction_amount_flow",
        "decayed_absolute_transaction_amount_flow",
        "decayed_transaction_amount_mean",
        "decayed_transaction_amount_standard_deviation",
        "decayed_interarrival_time_mean_seconds",
        "decayed_interarrival_time_standard_deviation_seconds",
    )

    def __init__(
        self,
        transactions: pl.LazyFrame,
        anchors: pl.LazyFrame,
        *,
        entity_column: str = "AlertID",
        event_anchor_timestamp_column: str = "event_anchor_timestamp",
        optional_label_column: str | None = None,
        transaction_timestamp_column: str = "Timestamp",
        transaction_amount_column: str = "Size",
        channel_column: str = "Channel",
        anchor_context_columns: Sequence[str] = (),
        base_interval: str = "5m",
        numerical_epsilon: float = 1e-9,
    ) -> None:
        self.transactions = transactions
        self.anchors = anchors
        self.entity_column = entity_column
        self.event_anchor_timestamp_column = event_anchor_timestamp_column
        self.optional_label_column = optional_label_column
        self._optional_label_columns = (
            (optional_label_column,) if optional_label_column else ()
        )
        self.transaction_timestamp_column = transaction_timestamp_column
        self.transaction_amount_column = transaction_amount_column
        self.channel_column = channel_column
        self.anchor_context_columns = tuple(anchor_context_columns)
        self.base_interval = base_interval
        if (
            type(numerical_epsilon) not in (int, float)
            or not isfinite(numerical_epsilon)
            or numerical_epsilon <= 0
        ):
            raise ValueError("numerical_epsilon must be finite and positive")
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
            anchors,
            [
                entity_column,
                event_anchor_timestamp_column,
                *self._optional_label_columns,
                *anchor_context_columns,
            ],
        )

        self._base_interval_seconds = self._duration_seconds(base_interval)
        if self._base_interval_seconds < 60:
            raise ValueError("base_interval must be at least one minute")
        if 86_400 % int(self._base_interval_seconds) != 0:
            raise ValueError("base_interval must divide one day exactly")
        if 3_600 % int(self._base_interval_seconds) != 0:
            raise ValueError(
                "base_interval must divide one hour exactly so subhour calendar "
                "coordinates remain stable"
            )

        self._slots_per_hour = int(3_600 // self._base_interval_seconds)
        self._slots_per_day = int(86_400 // self._base_interval_seconds)
        self._slots_per_week = self._slots_per_day * 7

        # Construct the immutable lazy bin plan once.  Reusing the same plan
        # avoids rebuilding Python expression trees; execution remains lazy.
        self._bins = self._build_bin_table()

    # ==================================================================
    # I. General expression and duration vocabulary
    # ==================================================================

    @staticmethod
    def _require_columns(frame: pl.LazyFrame, columns: Sequence[str]) -> None:
        missing = set(columns) - set(frame.collect_schema().names())
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")

    def _optional_label_first_aggregations(self) -> list[pl.Expr]:
        """Return label-preserving aggregations only when a label column exists."""
        if self.optional_label_column is None:
            return []
        return [pl.first(self.optional_label_column).alias(self.optional_label_column)]

    def _optional_label_last_aggregations(self) -> list[pl.Expr]:
        """Return label-preserving endpoint aggregations for offline analysis."""
        if self.optional_label_column is None:
            return []
        return [
            pl.col(self.optional_label_column)
            .drop_nulls()
            .last()
            .alias(self.optional_label_column)
        ]

    @staticmethod
    def _duration_seconds(value: str) -> float:
        """Parse a fixed-duration string accepted by this feature contract."""
        units = (
            ("ms", 1e-3),
            ("us", 1e-6),
            ("ns", 1e-9),
            ("s", 1.0),
            ("m", 60.0),
            ("h", 3_600.0),
            ("d", 86_400.0),
            ("w", 604_800.0),
        )
        for suffix, multiplier in units:
            if value.endswith(suffix):
                try:
                    seconds = float(value[: -len(suffix)]) * multiplier
                    if not isfinite(seconds):
                        raise ValueError("expected a finite duration")
                    return seconds
                except ValueError as error:
                    raise ValueError(f"invalid fixed duration: {value}") from error
        raise ValueError(f"duration must be fixed, for example 5m, 1h, or 7d: {value}")

    def _require_duration_multiple(
        self,
        value: str,
        *,
        quantum_seconds: float,
        parameter_name: str,
    ) -> float:
        """Validate that a fixed duration lies exactly on a declared time grid.

        Predictable endpoint counts and exact rolling support require integer
        lattice relationships.  Silent ceiling or truncation would change the
        feature definition, so non-integral durations fail at configuration
        time instead of producing approximately correct tables.
        """
        seconds = self._duration_seconds(value)
        if seconds <= 0:
            raise ValueError(f"{parameter_name} must be positive")
        quotient = seconds / float(quantum_seconds)
        if abs(quotient - round(quotient)) > 1e-12:
            raise ValueError(
                f"{parameter_name}={value!r} must be an integer multiple of "
                f"{quantum_seconds:g} seconds"
            )
        return seconds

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

    def _standardized_deviation(
        self,
        value: pl.Expr,
        historical_mean: pl.Expr,
        historical_standard_deviation: pl.Expr,
    ) -> pl.Expr:
        """Return a z-score only when the reference distribution is usable.

        Numerical epsilon is a floating-point guardrail, not a substitute for
        historical support.  A missing reference or a distribution whose
        standard deviation is effectively zero has no defensible standardized
        deviation; the result is therefore null rather than an arbitrarily huge
        value produced by division by epsilon.
        """
        usable = (
            value.is_not_null()
            & historical_mean.is_not_null()
            & historical_standard_deviation.is_not_null()
            & (historical_standard_deviation.abs() > self.numerical_epsilon)
        )
        return (
            pl.when(usable)
            .then((value - historical_mean) / historical_standard_deviation)
            .otherwise(None)
        )

    def _calendar_periodicity_component_expressions(
        self,
        timestamp_column: str,
    ) -> list[pl.Expr]:
        """Decompose a timestamp into named cyclic calendar coordinates.

        The coordinates are zero-based because zero-based modular arithmetic
        makes wrap-around distances unambiguous:

        * ``subhour_slot``: base-interval position inside the hour;
        * ``hour_of_day``: 0 through 23;
        * ``weekday``: Monday=0 through Sunday=6;
        * ``ordinal_week_of_month``: days 1-7 => 0, 8-14 => 1, ...;
        * ``week_of_year``: ISO week 1-53 mapped to 0-52; and
        * ``month_of_year``: January=0 through December=11.

        The ordinal week of month is intentionally a *billing-cycle*
        coordinate rather than an ISO week.  It makes first-week, second-week,
        and month-end payment behaviour directly comparable across months.
        """
        timestamp = pl.col(timestamp_column)
        seconds_inside_hour = timestamp.dt.minute().cast(
            pl.Int64
        ) * 60 + timestamp.dt.second().cast(pl.Int64)
        return [
            (seconds_inside_hour // int(self._base_interval_seconds)).alias(
                "subhour_slot"
            ),
            timestamp.dt.hour().cast(pl.Int64).alias("hour_of_day"),
            (timestamp.dt.weekday().cast(pl.Int64) - 1).alias("weekday"),
            ((timestamp.dt.day().cast(pl.Int64) - 1) // 7).alias(
                "ordinal_week_of_month"
            ),
            (timestamp.dt.week().cast(pl.Int64) - 1).alias("week_of_year"),
            (timestamp.dt.month().cast(pl.Int64) - 1).alias("month_of_year"),
        ]

    def _periodicity_component_specifications(
        self,
        *,
        component_weights: Mapping[str, float] | None,
        component_bandwidths: Mapping[str, float] | None,
    ) -> dict[str, dict[str, float | int]]:
        """Return validated and normalised periodicity component metadata.

        The *importance* weights express the relative authority of calendar
        coordinates and are normalised to sum to one.  The bandwidths control
        local smoothness inside each coordinate.  These are separate concepts:
        increasing a bandwidth broadens which neighbouring slots are similar;
        increasing an importance weight gives that entire coordinate more
        influence in the final historical reference.
        """
        periods = {
            "subhour_slot": self._slots_per_hour,
            "hour_of_day": 24,
            "weekday": 7,
            "ordinal_week_of_month": 5,
            "week_of_year": 53,
            "month_of_year": 12,
        }
        weights = dict(self._DEFAULT_PERIODICITY_COMPONENT_WEIGHTS)
        bandwidths = dict(self._DEFAULT_PERIODICITY_BANDWIDTHS)
        for overrides in (component_weights, component_bandwidths):
            if overrides and any(
                type(value) not in (int, float) or not isfinite(value)
                for value in overrides.values()
            ):
                raise ValueError("periodicity parameters must be finite numbers")
        if component_weights:
            unknown = set(component_weights) - set(self._PERIODICITY_COMPONENTS)
            if unknown:
                raise ValueError(
                    f"unsupported periodicity component weights: {sorted(unknown)}"
                )
            weights.update(
                {key: float(value) for key, value in component_weights.items()}
            )
        if component_bandwidths:
            unknown = set(component_bandwidths) - set(self._PERIODICITY_COMPONENTS)
            if unknown:
                raise ValueError(
                    f"unsupported periodicity bandwidths: {sorted(unknown)}"
                )
            bandwidths.update(
                {key: float(value) for key, value in component_bandwidths.items()}
            )

        if self._slots_per_hour == 1:
            # With one-hour bins there is no meaningful subhour coordinate.
            weights["subhour_slot"] = 0.0
        if any(value < 0 for value in weights.values()):
            raise ValueError("periodicity component weights cannot be negative")
        if any(value <= 0 for value in bandwidths.values()):
            raise ValueError("periodicity bandwidths must be positive")
        total = sum(weights.values())
        if not isfinite(total) or total <= 0:
            raise ValueError(
                "at least one periodicity component must have positive weight"
            )

        return {
            component: {
                "period": periods[component],
                "importance": weights[component] / total,
                "bandwidth": bandwidths[component],
            }
            for component in self._PERIODICITY_COMPONENTS
            if weights[component] > 0
        }

    def _default_decay_half_life_seconds(self, metric_window: str) -> float:
        """Use half of the metric-window width as the default decay half-life."""
        return max(
            self._base_interval_seconds,
            self._duration_seconds(metric_window) / 2.0,
        )

    # ==================================================================
    # II. Source normalisation and fixed-width transaction bins
    # ==================================================================

    def _point_in_time_transactions(self) -> pl.LazyFrame:
        """Attach the anchor once and remove same-time/future transactions."""
        anchor_columns = [
            self.entity_column,
            self.event_anchor_timestamp_column,
            *self._optional_label_columns,
            *self.anchor_context_columns,
        ]
        return self.transactions.join(
            self.anchors.select(anchor_columns),
            on=self.entity_column,
            how="inner",
            validate="m:1",  # many-to-one, duplicates common event anchor ts
        ).filter(
            pl.col(self.transaction_timestamp_column)
            <= pl.col(self.event_anchor_timestamp_column)
        )

    def _build_bin_table(self) -> pl.LazyFrame:
        """Compress events into anchor-relative, right-closed base intervals.

        Mathematical interval contract
        ------------------------------
        For base width ``Δ`` and event anchor ``T``, bin index ``k`` represents

        ``(T - (k + 1)Δ, T - kΔ]``.

        Therefore ``k=0`` is the terminal interval ending exactly at the most
        recent transaction timestamp.  A transaction occurring at ``T`` is
        necessarily included in that terminal bin.  This avoids the correctness
        defect created by global wall-clock bins whose right-edge label can lie
        after an unsnapped anchor (for example, a 12:03 event labelled 12:05).

        Tabular technique
        -----------------
        Polars first attaches the one anchor row to each event, computes the
        non-negative event age, and maps that age to an integer bin coordinate
        with floor division.  A columnar ``group_by`` over the integer coordinate
        then produces additive sufficient statistics.  ``group_by_dynamic`` is
        intentionally not used here because its global clock grid cannot express
        a different anchor-relative origin for every entity.

        Interarrival times are still calculated on the ordered event-level
        sequence before compression.  Counts, sums, and sums of squares remain
        exact; medians are stored as base-interval summaries.
        """
        keys = [self.entity_column, self.channel_column]
        interval_microseconds = round(self._base_interval_seconds * 1_000_000)
        bin_index_column = f"{self._PRIVATE_PREFIX}base_interval_index"
        event_age_column = f"{self._PRIVATE_PREFIX}event_age_microseconds"

        ordered = self._point_in_time_transactions().sort(
            [*keys, self.transaction_timestamp_column]
        )
        event_level = ordered.with_columns(
            pl.col(self.transaction_timestamp_column)
            .diff()
            .over(keys)
            .dt.total_seconds()
            .cast(pl.Float64)
            .alias(f"{self._PRIVATE_PREFIX}interarrival_seconds"),
            (
                pl.col(self.event_anchor_timestamp_column).dt.epoch("us")
                - pl.col(self.transaction_timestamp_column).dt.epoch("us")
            )
            .cast(pl.Int64)
            .alias(event_age_column),
        ).with_columns(
            (pl.col(event_age_column) // pl.lit(interval_microseconds))
            .cast(pl.Int64)
            .alias(bin_index_column)
        )

        grouped = event_level.group_by([*keys, bin_index_column]).agg(
            pl.len().cast(pl.UInt32).alias("base_interval_transaction_count"),
            pl.col(self.transaction_amount_column)
            .sum()
            .alias("base_interval_transaction_amount_flow"),
            pl.col(self.transaction_amount_column)
            .abs()
            .sum()
            .alias("base_interval_absolute_transaction_amount_flow"),
            (pl.col(self.transaction_amount_column) ** 2)
            .sum()
            .alias("base_interval_transaction_amount_sum_of_squares"),
            pl.col(self.transaction_amount_column)
            .median()
            .alias("base_interval_transaction_amount_median"),
            pl.col(f"{self._PRIVATE_PREFIX}interarrival_seconds")
            .count()
            .cast(pl.UInt32)
            .alias("base_interval_interarrival_count"),
            pl.col(f"{self._PRIVATE_PREFIX}interarrival_seconds")
            .sum()
            .alias("base_interval_interarrival_sum_seconds"),
            (pl.col(f"{self._PRIVATE_PREFIX}interarrival_seconds") ** 2)
            .sum()
            .alias("base_interval_interarrival_sum_of_squares_seconds"),
            pl.col(f"{self._PRIVATE_PREFIX}interarrival_seconds")
            .median()
            .alias("base_interval_interarrival_median_seconds"),
            pl.first(self.event_anchor_timestamp_column).alias(
                self.event_anchor_timestamp_column
            ),
            *self._optional_label_first_aggregations(),
            *[pl.first(column).alias(column) for column in self.anchor_context_columns],
        )

        right_edge_epoch_microseconds = pl.col(
            self.event_anchor_timestamp_column
        ).dt.epoch("us") - pl.col(bin_index_column) * pl.lit(interval_microseconds)
        left_edge_epoch_microseconds = right_edge_epoch_microseconds - pl.lit(
            interval_microseconds
        )
        return (
            grouped.with_columns(
                right_edge_epoch_microseconds.cast(pl.Datetime("us")).alias(
                    "state_timestamp"
                ),
                left_edge_epoch_microseconds.cast(pl.Datetime("us")).alias(
                    "base_interval_start_timestamp"
                ),
                pl.col(bin_index_column).alias("base_interval_index_before_anchor"),
                pl.lit(True).alias("contains_observed_transactions"),
                pl.lit(False).alias("is_evaluation_endpoint_marker"),
            )
            .drop(bin_index_column)
            .sort([*keys, "state_timestamp"])
        )

    def bin_table(self) -> pl.LazyFrame:
        """Return the reusable, point-in-time-correct transaction-bin table."""
        return self._bins

    # ==================================================================
    # III. Event-anchor-relative endpoint lattices
    # ==================================================================

    def _entity_channels(self) -> pl.LazyFrame:
        return self._bins.select(self.entity_column, self.channel_column).unique()

    def _detection_endpoint_lattice(self, detection_horizon: str) -> pl.LazyFrame:
        """Create every base-interval endpoint in the one anchored trajectory.

        For an anchor at 1 January and a seven-day horizon, ``closed='right'``
        excludes 25 December 00:00 and includes 1 January 00:00.  The resulting
        2,016 timestamps are all positions in *one* trajectory anchored at
        1 January; no endpoint starts a new detection horizon.
        """
        horizon_seconds = self._duration_seconds(detection_horizon)
        if horizon_seconds <= 0:
            raise ValueError("detection_horizon must be positive")

        # Augment/Factor entities-anchor-ts pairs (and contexts, incl. labels for ML)
        context = self.anchors.join(
            self._entity_channels(),  # unique entity-channel (ignoring ts) occurrances
            on=self.entity_column,
            how="inner",
            validate="1:m",
        )
        return (
            context.with_columns(
                pl.datetime_ranges(
                    pl.col(self.event_anchor_timestamp_column).dt.offset_by(
                        f"-{detection_horizon}"
                    ),
                    pl.col(self.event_anchor_timestamp_column),
                    interval=self.base_interval,
                    closed="right",  # ANCHOR INCLUSIVE (consistent with real bins) / "left" would include data outside detection window ! (bin use ceil tx time label)
                ).alias("state_timestamp")
            )
            .explode(
                "state_timestamp", empty_as_null=True
            )  # each channel gets dt range
            .with_columns(
                pl.lit("detection").alias("endpoint_role"),  # dup str-obj (literal) val
                (pl.col(self.event_anchor_timestamp_column) - pl.col("state_timestamp"))
                .dt.total_seconds()
                .cast(pl.Int64)
                .alias("seconds_before_anchor"),  # note to self: is this historical?
                *self._calendar_periodicity_component_expressions("state_timestamp"),
            )
        )  # Every observed channel receives the same entity anchor lattice.

    def _historical_endpoint_lattice(
        self,
        *,
        detection_horizon: str,
        history_windows: Mapping[str, str | None],
        historical_evaluation_interval: str,
    ) -> pl.LazyFrame:
        """Create anchor-aligned historical endpoints before detection starts.

        Every endpoint belongs to the same entity-specific clock established by
        ``event_anchor_timestamp``.  Finite historical windows must be exact
        multiples of the historical evaluation interval.  For ``None`` (all
        available history), the oldest endpoint is rounded *toward the detection
        start* onto that same lattice so that no forward-shifted or off-grid
        historical coordinate is manufactured.

        The upper boundary is excluded.  The detection-start timestamp itself
        therefore belongs to neither emitted historical endpoints nor emitted
        detection endpoints; it is the explicit separation boundary between the
        two trajectories.
        """
        self._require_duration_multiple(
            detection_horizon,
            quantum_seconds=self._base_interval_seconds,
            parameter_name="detection_horizon",
        )
        historical_interval_seconds = self._require_duration_multiple(
            historical_evaluation_interval,
            quantum_seconds=self._base_interval_seconds,
            parameter_name="historical_evaluation_interval",
        )
        historical_interval_microseconds = round(
            historical_interval_seconds * 1_000_000
        )

        finite_durations: list[tuple[str, str, float]] = []
        for name, duration in history_windows.items():
            if duration is None:
                continue
            seconds = self._require_duration_multiple(
                duration,
                quantum_seconds=historical_interval_seconds,
                parameter_name=f"history_windows[{name!r}]",
            )
            finite_durations.append((name, duration, seconds))
        requires_all_history = any(
            duration is None for duration in history_windows.values()
        )
        if not requires_all_history and not finite_durations:
            raise ValueError("at least one historical window is required")

        first_bin = self._bins.group_by([self.entity_column, self.channel_column]).agg(
            pl.col("state_timestamp").min().alias("first_state_timestamp")
        )
        context = (
            self.anchors.join(
                self._entity_channels(),
                on=self.entity_column,
                how="inner",
                validate="1:m",
            )
            .join(
                first_bin,
                on=[self.entity_column, self.channel_column],
                how="left",
                validate="1:1",
            )
            .with_columns(
                pl.col(self.event_anchor_timestamp_column)
                .dt.offset_by(f"-{detection_horizon}")
                .alias(f"{self._PRIVATE_PREFIX}detection_start")
            )
        )

        detection_start_epoch = pl.col(
            f"{self._PRIVATE_PREFIX}detection_start"
        ).dt.epoch("us")
        if requires_all_history:
            available_microseconds = (
                detection_start_epoch - pl.col("first_state_timestamp").dt.epoch("us")
            ).clip(lower_bound=0)
            complete_steps = available_microseconds // pl.lit(
                historical_interval_microseconds
            )
            lower = (
                detection_start_epoch
                - complete_steps * pl.lit(historical_interval_microseconds)
            ).cast(pl.Datetime("us"))
        else:
            _, longest_duration, _ = max(
                finite_durations,
                key=lambda item: item[2],
            )
            lower = pl.col(f"{self._PRIVATE_PREFIX}detection_start").dt.offset_by(
                f"-{longest_duration}"
            )

        return (
            context.with_columns(
                pl.datetime_ranges(
                    lower,
                    pl.col(f"{self._PRIVATE_PREFIX}detection_start"),
                    interval=historical_evaluation_interval,
                    closed="left",
                ).alias("state_timestamp")
            )
            .explode("state_timestamp", empty_as_null=True)
            .filter(pl.col("state_timestamp").is_not_null())
            .with_columns(
                pl.lit("historical").alias("endpoint_role"),
                (
                    pl.col(f"{self._PRIVATE_PREFIX}detection_start")
                    - pl.col("state_timestamp")
                )
                .dt.total_seconds()
                .cast(pl.Int64)
                .alias("seconds_before_detection_start"),
                *self._calendar_periodicity_component_expressions("state_timestamp"),
            )
        )

    def _endpoint_marker_columns(self, endpoints: pl.LazyFrame) -> pl.LazyFrame:
        """Attach structural zeros required to insert timestamps into rolling.

        Structural zero versus missing value
        ------------------------------------
        Counts and flows are zero because no transaction is represented by an
        endpoint marker.  Medians are null because "no observations" has no
        median.  The marker flag survives the subsequent merge and identifies
        which timestamps should be emitted after rolling.
        """
        # This should match (so far) the bin table (self._build_bin_table()
        return endpoints.with_columns(
            pl.lit(0, dtype=pl.UInt32).alias("base_interval_transaction_count"),
            pl.lit(0.0).alias("base_interval_transaction_amount_flow"),
            pl.lit(0.0).alias("base_interval_absolute_transaction_amount_flow"),
            pl.lit(0.0).alias("base_interval_transaction_amount_sum_of_squares"),
            pl.lit(None, dtype=pl.Float64).alias(
                "base_interval_transaction_amount_median"
            ),
            pl.lit(0, dtype=pl.UInt32).alias("base_interval_interarrival_count"),
            pl.lit(0.0).alias("base_interval_interarrival_sum_seconds"),
            pl.lit(0.0).alias("base_interval_interarrival_sum_of_squares_seconds"),
            pl.lit(None, dtype=pl.Float64).alias(
                "base_interval_interarrival_median_seconds"
            ),
            pl.lit(False).alias("contains_observed_transactions"),
            pl.lit(True).alias("is_evaluation_endpoint_marker"),
        )  # That's right, except for state_timestamp / label / anchor context

    def _merge_bins_and_endpoints(self, endpoints: pl.LazyFrame) -> pl.LazyFrame:
        """Merge real bins and marker rows at identical tabular coordinates.

        ``diagonal_relaxed`` permits the endpoint table to carry trajectory
        metadata absent from ordinary bins.  The following group-by is not a
        business aggregation: it is a tabular coalescing operation.  If a real
        bin and endpoint marker share a timestamp, additive bin values are
        summed (marker contributes zero) and marker metadata is retained.
        """

        # State timestamp is in both self bin table (the tx) and endpoints (diagonal-vertical relaxed concat)

        # Endpoints is a virtual lattice of rollback "anchor" times to calculate,
        # but at bin_table base_duration_intervals. Therefore, combo adds bin sums to endpoint struc zeros without mutation
        keys = [self.entity_column, self.channel_column, "state_timestamp"]

        # Explicitly align metadata columns before concatenation.  Although
        # ``diagonal_relaxed`` can fill missing columns, adding typed nulls here
        # keeps the lazy schema fully resolvable inside the following group-by.
        real_bins = self._bins.with_columns(
            pl.lit(None, dtype=pl.String).alias("endpoint_role"),
            pl.lit(None, dtype=pl.Int64).alias(
                "seconds_before_anchor"
            ),  # from endpoints
            pl.lit(None, dtype=pl.Int64).alias("seconds_before_detection_start"),
            pl.lit(None, dtype=pl.Int64).alias("subhour_slot"),
            pl.lit(None, dtype=pl.Int64).alias("hour_of_day"),
            pl.lit(None, dtype=pl.Int64).alias("weekday"),
            pl.lit(None, dtype=pl.Int64).alias("ordinal_week_of_month"),
            pl.lit(None, dtype=pl.Int64).alias("week_of_year"),
            pl.lit(None, dtype=pl.Int64).alias("month_of_year"),
        )
        endpoint_rows = self._endpoint_marker_columns(endpoints)
        endpoint_schema = (
            endpoint_rows.collect_schema().names()
        )  # Endpoints are _widened_ with metrics col name
        if (
            "seconds_before_anchor" not in endpoint_schema
        ):  # originally in DETECTION WINDOW
            endpoint_rows = endpoint_rows.with_columns(
                pl.lit(None, dtype=pl.Int64).alias("seconds_before_anchor")
            )
        if (
            "seconds_before_detection_start" not in endpoint_schema
        ):  # originally in HISTORICAL WINDOW
            endpoint_rows = endpoint_rows.with_columns(
                pl.lit(None, dtype=pl.Int64).alias("seconds_before_detection_start")
            )
        combined = pl.concat(  # Vertically  (i.e. repeat "key" rows from both tables; fill column missing with nulls)
            [real_bins, endpoint_rows],
            how="diagonal_relaxed",  #  Diagonal method makes for schema union - but still stack (rows) vertically
        )
        return (
            combined.group_by(
                keys
            )  # grouping by entity, channel and bin_ceil_timestamp / bin_ceil @ base_dur_interval
            .agg(
                pl.col("base_interval_transaction_count").sum(),  # adding zero
                pl.col("base_interval_transaction_amount_flow").sum(),  # adding zero
                pl.col(
                    "base_interval_absolute_transaction_amount_flow"
                ).sum(),  # adding zero
                pl.col(
                    "base_interval_transaction_amount_sum_of_squares"
                ).sum(),  # adding zero
                pl.col("base_interval_transaction_amount_median").drop_nulls().last(),
                pl.col("base_interval_interarrival_count").sum(),  # adding zero
                pl.col("base_interval_interarrival_sum_seconds").sum(),  # adding zero
                pl.col(
                    "base_interval_interarrival_sum_of_squares_seconds"
                ).sum(),  # adding zero
                pl.col("base_interval_interarrival_median_seconds").drop_nulls().last(),
                pl.col("contains_observed_transactions").max(),
                pl.col("is_evaluation_endpoint_marker").max(),
                pl.col("endpoint_role").drop_nulls().last(),
                pl.col("seconds_before_anchor").drop_nulls().last(),
                pl.col("seconds_before_detection_start").drop_nulls().last(),
                pl.col("subhour_slot").drop_nulls().last().alias("subhour_slot"),
                pl.col("hour_of_day").drop_nulls().last().alias("hour_of_day"),
                pl.col("weekday").drop_nulls().last().alias("weekday"),
                pl.col("ordinal_week_of_month")
                .drop_nulls()
                .last()
                .alias("ordinal_week_of_month"),
                pl.col("week_of_year").drop_nulls().last().alias("week_of_year"),
                pl.col("month_of_year").drop_nulls().last().alias("month_of_year"),
                pl.col(self.event_anchor_timestamp_column).drop_nulls().last(),
                *self._optional_label_last_aggregations(),
                *[
                    pl.col(column).drop_nulls().last().alias(column)
                    for column in self.anchor_context_columns
                ],
            )
            .sort(keys)
        )

    # ==================================================================
    # IV. Literal and exponentially decayed rolling-state expressions
    # ==================================================================

    def _rolling_state_expressions(
        self,
        metric_window: str,
        decay_half_life_seconds: float,
    ) -> list[pl.Expr]:
        """Define literal and exponentially weighted trailing-window states.

        Literal moments
        ---------------
        Counts, sums, and sample variances are reconstructed exactly from the
        additive base-interval sufficient statistics.  Empty bins contribute
        structural zeros to counts and flows.  Medians remain explicitly named
        as medians of base-interval medians because medians are not additive.

        Decayed moments
        ---------------
        Every transaction in a bin receives the bin's exponential recency
        weight ``2 ** (-age / half_life)``.  Weighted sample variance uses the
        unbiased reliability-weight denominator

        ``sum(w) - sum(w^2) / sum(w)``.

        The resulting effective sample size ``sum(w)^2 / sum(w^2)`` is emitted
        for both transaction amounts and interarrival times.  This makes the
        stability cost of aggressive decay visible rather than implicit.
        """
        transaction_count = (
            pl.col("base_interval_transaction_count").sum().cast(pl.Float64)
        )
        amount_flow = pl.col("base_interval_transaction_amount_flow").sum()
        absolute_amount_flow = pl.col(
            "base_interval_absolute_transaction_amount_flow"
        ).sum()
        amount_sum_of_squares = pl.col(
            "base_interval_transaction_amount_sum_of_squares"
        ).sum()
        amount_mean = self._safe_ratio(amount_flow, transaction_count)
        amount_variance = (
            pl.when(transaction_count > 1)
            .then(
                (amount_sum_of_squares - amount_flow**2 / transaction_count)
                / (transaction_count - 1)
            )
            .otherwise(None)
        )

        interarrival_count = (
            pl.col("base_interval_interarrival_count").sum().cast(pl.Float64)
        )
        interarrival_sum = pl.col("base_interval_interarrival_sum_seconds").sum()
        interarrival_sum_of_squares = pl.col(
            "base_interval_interarrival_sum_of_squares_seconds"
        ).sum()
        interarrival_mean = self._safe_ratio(interarrival_sum, interarrival_count)
        interarrival_variance = (
            pl.when(interarrival_count > 1)
            .then(
                (interarrival_sum_of_squares - interarrival_sum**2 / interarrival_count)
                / (interarrival_count - 1)
            )
            .otherwise(None)
        )

        metric_window_seconds = self._require_duration_multiple(
            metric_window,
            quantum_seconds=self._base_interval_seconds,
            parameter_name="metric_window",
        )
        possible_base_intervals = round(
            metric_window_seconds / self._base_interval_seconds
        )
        count_sum_of_squares = (
            pl.col("base_interval_transaction_count").cast(pl.Float64) ** 2
        ).sum()
        base_count_mean = transaction_count / float(possible_base_intervals)
        base_count_variance = (
            pl.when(pl.lit(possible_base_intervals) > 1)
            .then(
                (
                    count_sum_of_squares
                    - transaction_count**2 / float(possible_base_intervals)
                )
                / float(possible_base_intervals - 1)
            )
            .otherwise(None)
        )

        endpoint_timestamp = pl.col("state_timestamp").max()
        age_seconds = (
            (endpoint_timestamp - pl.col("state_timestamp"))
            .dt.total_seconds()
            .cast(pl.Float64)
        )
        decay_weight = (-log(2.0) * age_seconds / float(decay_half_life_seconds)).exp()
        squared_decay_weight = decay_weight**2

        transaction_bin_count = pl.col("base_interval_transaction_count").cast(
            pl.Float64
        )
        decayed_transaction_weight_sum = (transaction_bin_count * decay_weight).sum()
        decayed_transaction_weight_squared_sum = (
            transaction_bin_count * squared_decay_weight
        ).sum()
        decayed_amount_flow = (
            pl.col("base_interval_transaction_amount_flow") * decay_weight
        ).sum()
        decayed_absolute_amount_flow = (
            pl.col("base_interval_absolute_transaction_amount_flow") * decay_weight
        ).sum()
        decayed_amount_sum_of_squares = (
            pl.col("base_interval_transaction_amount_sum_of_squares") * decay_weight
        ).sum()
        decayed_amount_mean = self._safe_ratio(
            decayed_amount_flow,
            decayed_transaction_weight_sum,
        )
        decayed_amount_variance_denominator = (
            decayed_transaction_weight_sum
            - self._safe_ratio(
                decayed_transaction_weight_squared_sum,
                decayed_transaction_weight_sum,
            )
        )
        decayed_amount_variance_numerator = (
            decayed_amount_sum_of_squares
            - self._safe_ratio(
                decayed_amount_flow**2,
                decayed_transaction_weight_sum,
            )
        )
        decayed_amount_variance = (
            pl.when(decayed_amount_variance_denominator > self.numerical_epsilon)
            .then(
                decayed_amount_variance_numerator / decayed_amount_variance_denominator
            )
            .otherwise(None)
        )
        decayed_transaction_effective_sample_size = self._safe_ratio(
            decayed_transaction_weight_sum**2,
            decayed_transaction_weight_squared_sum,
        )

        interarrival_bin_count = pl.col("base_interval_interarrival_count").cast(
            pl.Float64
        )
        decayed_interarrival_weight_sum = (interarrival_bin_count * decay_weight).sum()
        decayed_interarrival_weight_squared_sum = (
            interarrival_bin_count * squared_decay_weight
        ).sum()
        decayed_interarrival_sum = (
            pl.col("base_interval_interarrival_sum_seconds") * decay_weight
        ).sum()
        decayed_interarrival_sum_of_squares = (
            pl.col("base_interval_interarrival_sum_of_squares_seconds") * decay_weight
        ).sum()
        decayed_interarrival_mean = self._safe_ratio(
            decayed_interarrival_sum,
            decayed_interarrival_weight_sum,
        )
        decayed_interarrival_variance_denominator = (
            decayed_interarrival_weight_sum
            - self._safe_ratio(
                decayed_interarrival_weight_squared_sum,
                decayed_interarrival_weight_sum,
            )
        )
        decayed_interarrival_variance_numerator = (
            decayed_interarrival_sum_of_squares
            - self._safe_ratio(
                decayed_interarrival_sum**2,
                decayed_interarrival_weight_sum,
            )
        )
        decayed_interarrival_variance = (
            pl.when(decayed_interarrival_variance_denominator > self.numerical_epsilon)
            .then(
                decayed_interarrival_variance_numerator
                / decayed_interarrival_variance_denominator
            )
            .otherwise(None)
        )
        decayed_interarrival_effective_sample_size = self._safe_ratio(
            decayed_interarrival_weight_sum**2,
            decayed_interarrival_weight_squared_sum,
        )

        return [
            transaction_count.alias("transaction_count"),
            amount_flow.alias("transaction_amount_flow"),
            absolute_amount_flow.alias("absolute_transaction_amount_flow"),
            amount_mean.alias("transaction_amount_mean"),
            pl.col("base_interval_transaction_amount_median")
            .median()
            .alias("transaction_amount_median_of_base_interval_medians"),
            amount_variance.clip(lower_bound=0.0)
            .sqrt()
            .alias("transaction_amount_standard_deviation"),
            interarrival_mean.alias("interarrival_time_mean_seconds"),
            pl.col("base_interval_interarrival_median_seconds")
            .median()
            .alias("interarrival_time_median_of_base_interval_medians_seconds"),
            interarrival_variance.clip(lower_bound=0.0)
            .sqrt()
            .alias("interarrival_time_standard_deviation_seconds"),
            base_count_mean.alias("base_interval_transaction_count_mean"),
            base_count_variance.clip(lower_bound=0.0).alias(
                "base_interval_transaction_count_variance"
            ),
            pl.col("contains_observed_transactions")
            .sum()
            .alias("observed_base_interval_count"),
            pl.lit(possible_base_intervals).alias("possible_base_interval_count"),
            decayed_transaction_weight_sum.alias("decayed_transaction_count"),
            decayed_amount_flow.alias("decayed_transaction_amount_flow"),
            decayed_absolute_amount_flow.alias(
                "decayed_absolute_transaction_amount_flow"
            ),
            decayed_amount_mean.alias("decayed_transaction_amount_mean"),
            decayed_amount_variance.clip(lower_bound=0.0)
            .sqrt()
            .alias("decayed_transaction_amount_standard_deviation"),
            decayed_transaction_effective_sample_size.alias(
                "decayed_transaction_effective_sample_size"
            ),
            decayed_interarrival_mean.alias("decayed_interarrival_time_mean_seconds"),
            decayed_interarrival_variance.clip(lower_bound=0.0)
            .sqrt()
            .alias("decayed_interarrival_time_standard_deviation_seconds"),
            decayed_interarrival_effective_sample_size.alias(
                "decayed_interarrival_effective_sample_size"
            ),
        ]

    def _rolling_states_for_endpoints(
        self,
        endpoints: pl.LazyFrame,
        *,
        metric_windows: Sequence[str],
        decay_half_lives: Mapping[str, str] | None,
    ) -> pl.LazyFrame:
        """Evaluate every metric-window width at every requested endpoint.

        The merged support table contains observed anchor-relative bins plus
        zero-valued endpoint markers.  ``rolling`` uses observed bins as support
        and the markers as query coordinates; only marker rows are emitted.
        Every metric width is required to be an exact multiple of the base
        interval, making row counts and support masses predictable.
        """
        metric_windows = tuple(dict.fromkeys(metric_windows))
        if not metric_windows:
            raise ValueError("metric_windows cannot be empty")

        combined = self._merge_bins_and_endpoints(endpoints)
        groups = [self.entity_column, self.channel_column]
        frames: list[pl.LazyFrame] = []

        for metric_window in metric_windows:
            self._require_duration_multiple(
                metric_window,
                quantum_seconds=self._base_interval_seconds,
                parameter_name="metric_window",
            )
            half_life_seconds = (
                self._duration_seconds(decay_half_lives[metric_window])
                if decay_half_lives and metric_window in decay_half_lives
                else self._default_decay_half_life_seconds(metric_window)
            )
            if half_life_seconds <= 0:
                raise ValueError("decay half-lives must be positive")

            frame = (
                combined.rolling(
                    index_column="state_timestamp",
                    period=metric_window,
                    group_by=groups,
                    closed="right",
                )
                .agg(
                    *self._rolling_state_expressions(
                        metric_window,
                        half_life_seconds,
                    ),
                    pl.col("is_evaluation_endpoint_marker")
                    .last()
                    .alias(f"{self._PRIVATE_PREFIX}is_requested_endpoint"),
                    pl.col("endpoint_role").drop_nulls().last().alias("endpoint_role"),
                    pl.col("seconds_before_anchor")
                    .drop_nulls()
                    .last()
                    .alias("seconds_before_anchor"),
                    pl.col("seconds_before_detection_start")
                    .drop_nulls()
                    .last()
                    .alias("seconds_before_detection_start"),
                    *[
                        pl.col(component).drop_nulls().last().alias(component)
                        for component in self._PERIODICITY_COMPONENTS
                    ],
                    pl.col(self.event_anchor_timestamp_column)
                    .drop_nulls()
                    .last()
                    .alias(self.event_anchor_timestamp_column),
                    *self._optional_label_last_aggregations(),
                    *[
                        pl.col(column).drop_nulls().last().alias(column)
                        for column in self.anchor_context_columns
                    ],
                )
                .filter(pl.col(f"{self._PRIVATE_PREFIX}is_requested_endpoint"))
                .drop(f"{self._PRIVATE_PREFIX}is_requested_endpoint")
                .with_columns(
                    pl.lit(metric_window).alias("metric_window"),
                    pl.lit(float(half_life_seconds)).alias("decay_half_life_seconds"),
                    self._safe_ratio(
                        pl.col("transaction_amount_standard_deviation"),
                        pl.col("transaction_amount_mean").abs(),
                    ).alias("transaction_amount_coefficient_of_variation"),
                    self._safe_ratio(
                        pl.col("interarrival_time_standard_deviation_seconds"),
                        pl.col("interarrival_time_mean_seconds").abs(),
                    ).alias("interarrival_time_coefficient_of_variation"),
                    self._safe_ratio(
                        pl.col("base_interval_transaction_count_variance"),
                        pl.col("base_interval_transaction_count_mean"),
                    ).alias("base_interval_transaction_count_fano_factor"),
                )
            )
            frames.append(frame)

        return pl.concat(frames, how="vertical_relaxed")

    # ==================================================================
    # V. Detection states and compact calendar-phase historical profiles
    # ==================================================================

    def detection_states(
        self,
        *,
        metric_windows: Sequence[str] = ("5m", "1h", "6h", "24h", "7d"),
        detection_horizon: str = "7d",
        decay_half_lives: Mapping[str, str] | None = None,
    ) -> pl.LazyFrame:
        """Evaluate all metric windows on one exact anchor-relative lattice."""
        horizon_seconds = self._require_duration_multiple(
            detection_horizon,
            quantum_seconds=self._base_interval_seconds,
            parameter_name="detection_horizon",
        )
        endpoints = self._detection_endpoint_lattice(detection_horizon)
        return self._rolling_states_for_endpoints(
            endpoints,
            metric_windows=metric_windows,
            decay_half_lives=decay_half_lives,
        ).with_columns(
            (
                (horizon_seconds - pl.col("seconds_before_anchor").cast(pl.Float64))
                / self._base_interval_seconds
            )
            .round(0)
            .cast(pl.Int64)
            .alias("detection_endpoint_index")
        )

    def _historical_state_counts(
        self,
        states: pl.LazyFrame,
        *,
        history_windows: Mapping[str, str | None],
    ) -> pl.LazyFrame:
        """Count eligible historical metric states before calendar weighting.

        This count is a support diagnostic, not a kernel denominator.  The
        periodicity kernel later assigns a continuous weight to every eligible
        historical state; this table preserves the unweighted number of states
        available for each entity/channel/window/reference horizon.
        """
        keys = [self.entity_column, self.channel_column, "metric_window"]
        expressions: list[pl.Expr] = []
        for history_name, duration in history_windows.items():
            token = self._safe_token(history_name)
            eligible = pl.lit(True)
            if duration is not None:
                eligible = pl.col(
                    "seconds_before_detection_start"
                ) <= self._duration_seconds(duration)
            expressions.append(
                eligible.cast(pl.UInt32)
                .sum()
                .alias(f"historical_reference__{token}__raw_state_count")
            )
        return states.group_by(keys).agg(*expressions)

    def _historical_component_profiles(
        self,
        *,
        metric_windows: Sequence[str],
        detection_horizon: str,
        history_windows: Mapping[str, str | None],
        decay_half_lives: Mapping[str, str] | None,
        historical_evaluation_interval: str,
    ) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        """Aggregate history independently along each calendar coordinate.

        Mathematical purpose
        --------------------
        Let ``x_h`` be one historical metric state and let ``d`` denote one
        detection endpoint.  The requested additive calendar kernel is

        ``w(d, h) = sum_c alpha_c * K_c(d_c, h_c)``

        where ``c`` ranges over subhour slot, hour, weekday, ordinal week of
        month, ISO week of year, and month of year.  ``alpha_c`` is the
        caller-visible importance of the coordinate and ``K_c`` is a circular
        Gaussian similarity.

        By distributivity,

        ``sum_h w(d,h) x_h = sum_c alpha_c * sum_h K_c(d_c,h_c) x_h``.

        Consequently, the engine does *not* need a detection-by-every-history
        Cartesian join.  It can first reduce historical states into marginal
        sufficient statistics for each calendar coordinate, then apply a small
        coordinate kernel.  This is the tabular equivalent of multiplying
        wrapped calendar-kernel matrices by historical moment vectors.

        Returned tables
        ---------------
        ``profiles`` contains count/sum/sum-of-squares by calendar component
        and component value. ``raw_counts`` records the unweighted number of
        historical states for diagnostics.
        """
        endpoints = self._historical_endpoint_lattice(
            detection_horizon=detection_horizon,
            history_windows=history_windows,
            historical_evaluation_interval=historical_evaluation_interval,
        )
        states = self._rolling_states_for_endpoints(
            endpoints,
            metric_windows=metric_windows,
            decay_half_lives=decay_half_lives,
        ).with_columns(
            *self._calendar_periodicity_component_expressions("state_timestamp")
        )
        raw_counts = self._historical_state_counts(
            states,
            history_windows=history_windows,
        )

        profile_frames: list[pl.LazyFrame] = []
        for component in self._PERIODICITY_COMPONENTS:
            keys = [
                self.entity_column,
                self.channel_column,
                "metric_window",
                "periodicity_component",
                "historical_component_value",
            ]
            aggregations: list[pl.Expr] = []
            for history_name, duration in history_windows.items():
                token = self._safe_token(history_name)
                eligible = pl.lit(True)
                if duration is not None:
                    eligible = pl.col(
                        "seconds_before_detection_start"
                    ) <= self._duration_seconds(duration)
                for metric in self._REFERENCE_METRICS:
                    valid = eligible & pl.col(metric).is_not_null()
                    prefix = f"historical_profile__{token}__{metric}"
                    aggregations.extend(
                        [
                            valid.cast(pl.UInt32).sum().alias(f"{prefix}__count"),
                            pl.col(metric).filter(valid).sum().alias(f"{prefix}__sum"),
                            (pl.col(metric) ** 2)
                            .filter(valid)
                            .sum()
                            .alias(f"{prefix}__sum_of_squares"),
                        ]
                    )
            profile_frames.append(
                states.with_columns(
                    pl.lit(component).alias("periodicity_component"),
                    pl.col(component)
                    .cast(pl.Int64)
                    .alias("historical_component_value"),
                )
                .group_by(keys)
                .agg(*aggregations)
            )
        return pl.concat(profile_frames, how="vertical_relaxed"), raw_counts

    def _periodicity_kernel_map(
        self,
        *,
        component_weights: Mapping[str, float] | None,
        component_bandwidths: Mapping[str, float] | None,
    ) -> pl.LazyFrame:
        """Return the finite wrapped-distance kernel for every calendar axis.

        Each component is a small cyclic matrix.  Rows index a detection
        coordinate and columns index a historical coordinate.  Raw Gaussian
        similarities are normalised across historical coordinate values for
        each detection coordinate.  The resulting per-component probabilities
        sum to one; multiplying them by the normalised component importance
        makes the *calendar-component* contributions sum to one as well.

        Historical-state frequency is incorporated later through profile
        counts.  The final historical mean is divided by its effective sum of
        weights, so the weights over actual historical observations also sum to
        one for every detection endpoint and metric.
        """
        specifications = self._periodicity_component_specifications(
            component_weights=component_weights,
            component_bandwidths=component_bandwidths,
        )
        rows: list[dict[str, Any]] = []
        for component, specification in specifications.items():
            period = int(specification["period"])
            importance = float(specification["importance"])
            bandwidth = float(specification["bandwidth"])
            for detection_value in range(period):
                unnormalised: list[tuple[int, int, float]] = []
                for historical_value in range(period):
                    direct = abs(detection_value - historical_value)
                    circular_distance = min(direct, period - direct)
                    similarity = exp(-0.5 * (circular_distance / bandwidth) ** 2)
                    unnormalised.append(
                        (historical_value, circular_distance, similarity)
                    )
                normaliser = sum(item[2] for item in unnormalised)
                for historical_value, circular_distance, similarity in unnormalised:
                    probability = similarity / normaliser
                    rows.append(
                        {
                            "periodicity_component": component,
                            "detection_component_value": detection_value,
                            "historical_component_value": historical_value,
                            "periodicity_circular_distance": circular_distance,
                            "periodicity_component_importance": importance,
                            "periodicity_kernel_similarity": similarity,
                            "periodicity_kernel_probability": probability,
                            "periodicity_contribution_weight": (
                                importance * probability
                            ),
                        }
                    )
        return pl.DataFrame(rows).lazy()

    def _detection_periodicity_rows(
        self,
        current: pl.LazyFrame,
    ) -> pl.LazyFrame:
        """Represent each detection state once for every calendar coordinate.

        This is a controlled six-fold expansion, not a detection-by-history
        expansion.  Every emitted row carries one named coordinate and one
        coordinate value.  It is the row-oriented representation of a detection
        calendar vector and is used to multiply the six small kernel matrices.
        """
        current = current.with_columns(
            *self._calendar_periodicity_component_expressions("state_timestamp")
        )
        return pl.concat(
            [
                current.with_columns(
                    pl.lit(component).alias("periodicity_component"),
                    pl.col(component).cast(pl.Int64).alias("detection_component_value"),
                )
                for component in self._PERIODICITY_COMPONENTS
            ],
            how="vertical_relaxed",
        )

    def _historical_weighting_expansion(
        self,
        current: pl.LazyFrame,
        profiles: pl.LazyFrame,
        *,
        component_weights: Mapping[str, float] | None,
        component_bandwidths: Mapping[str, float] | None,
    ) -> pl.LazyFrame:
        """Attach kernel rows and compact historical moments to detections.

        Join 1 maps a detection calendar coordinate to every wrapped historical
        coordinate for that *same* component.  Join 2 retrieves the already
        aggregated historical moments for the entity, channel, metric window,
        component, and historical coordinate.  No raw transaction row and no
        individual historical state is replicated by these joins.
        """
        kernels = self._periodicity_kernel_map(
            component_weights=component_weights,
            component_bandwidths=component_bandwidths,
        )
        return (
            self._detection_periodicity_rows(current)
            .join(
                kernels,
                on=["periodicity_component", "detection_component_value"],
                how="inner",
                validate="m:m",
            )
            .join(
                profiles,
                on=[
                    self.entity_column,
                    self.channel_column,
                    "metric_window",
                    "periodicity_component",
                    "historical_component_value",
                ],
                how="left",
                validate="m:1",
            )
        )

    def _precomputed_kernel_moments(
        self,
        current: pl.LazyFrame,
        profiles: pl.LazyFrame,
        *,
        component_weights: Mapping[str, float] | None,
        component_bandwidths: Mapping[str, float] | None,
    ) -> pl.LazyFrame:
        """Apply the kernel once per coordinate value shared by many endpoints."""
        kernels = self._periodicity_kernel_map(
            component_weights=component_weights,
            component_bandwidths=component_bandwidths,
        )
        keys = [
            self.entity_column,
            self.channel_column,
            "metric_window",
            "periodicity_component",
            "detection_component_value",
        ]
        weight = pl.col("periodicity_contribution_weight")
        moments = [
            (weight * pl.col(name)).sum().alias(name)
            for name in profiles.collect_schema().names()
            if name.startswith("historical_profile__")
        ]
        precomputed = (
            profiles.join(
                kernels,
                on=["periodicity_component", "historical_component_value"],
                how="inner",
            )
            .group_by(keys)
            .agg(*moments)
        )
        # Values already include the kernel weights. A unit multiplier keeps
        # the final cross-component reduction common to both execution plans.
        return (
            self._detection_periodicity_rows(current)
            .join(precomputed, on=keys, how="left", validate="m:1")
            .with_columns(pl.lit(1.0).alias("periodicity_contribution_weight"))
        )

    def periodicity_weighting_diagnostics(
        self,
        detection_states: pl.LazyFrame | None = None,
        *,
        metric: str = "transaction_count",
        metric_window: str = "1h",
        history_name: str = "90d",
        detection_horizon: str = "7d",
        history_windows: Mapping[str, str | None] | None = None,
        decay_half_lives: Mapping[str, str] | None = None,
        historical_evaluation_interval: str | None = None,
        periodicity_component_weights: Mapping[str, float] | None = None,
        periodicity_component_bandwidths: Mapping[str, float] | None = None,
        entity_value: Any | None = None,
        channel_value: Any | None = None,
        detection_endpoint_index: int | None = None,
    ) -> pl.LazyFrame:
        """Expose the exact component/slot contributions for calculation-trace testing.

        This is intentionally a diagnostic API.  On a small entity subset it
        makes the historical reference visually auditable: every row shows the
        detection calendar value, a wrapped historical value, circular
        distance, component authority, Gaussian similarity, profile support,
        effective weight, and weighted metric contribution.
        """
        if metric not in self._REFERENCE_METRICS:
            raise ValueError(f"unsupported diagnostic metric: {metric}")
        history_windows = history_windows or {history_name: history_name}
        if history_name not in history_windows:
            raise ValueError("history_name must be present in history_windows")
        historical_evaluation_interval = (
            historical_evaluation_interval or self.base_interval
        )
        current = (
            detection_states
            if detection_states is not None
            else self.detection_states(
                metric_windows=(metric_window,),
                detection_horizon=detection_horizon,
                decay_half_lives=decay_half_lives,
            )
        ).filter(pl.col("metric_window") == metric_window)
        if entity_value is not None:
            current = current.filter(pl.col(self.entity_column) == entity_value)
        if channel_value is not None:
            current = current.filter(pl.col(self.channel_column) == channel_value)
        if detection_endpoint_index is not None:
            current = current.filter(
                pl.col("detection_endpoint_index") == int(detection_endpoint_index)
            )

        profiles, _ = self._historical_component_profiles(
            metric_windows=(metric_window,),
            detection_horizon=detection_horizon,
            history_windows=history_windows,
            decay_half_lives=decay_half_lives,
            historical_evaluation_interval=historical_evaluation_interval,
        )
        expanded = self._historical_weighting_expansion(
            current,
            profiles,
            component_weights=periodicity_component_weights,
            component_bandwidths=periodicity_component_bandwidths,
        )
        token = self._safe_token(history_name)
        count_column = f"historical_profile__{token}__{metric}__count"
        sum_column = f"historical_profile__{token}__{metric}__sum"
        sumsq_column = f"historical_profile__{token}__{metric}__sum_of_squares"
        return (
            expanded.with_columns(
                pl.col(count_column).fill_null(0).alias("historical_state_count"),
                self._safe_ratio(
                    pl.col(sum_column).fill_null(0.0),
                    pl.col(count_column).fill_null(0).cast(pl.Float64),
                ).alias("historical_slot_metric_mean"),
                self._safe_ratio(
                    pl.col(sumsq_column).fill_null(0.0),
                    pl.col(count_column).fill_null(0).cast(pl.Float64),
                ).alias("historical_slot_metric_second_moment"),
                (
                    pl.col("periodicity_contribution_weight")
                    * pl.col(count_column).fill_null(0).cast(pl.Float64)
                ).alias("effective_observation_weight"),
                (
                    pl.col("periodicity_contribution_weight")
                    * pl.col(sum_column).fill_null(0.0)
                ).alias("weighted_metric_contribution"),
                (
                    pl.col("periodicity_contribution_weight")
                    * pl.col(sumsq_column).fill_null(0.0)
                ).alias("weighted_metric_squared_contribution"),
            )
            .select(
                self.entity_column,
                self.channel_column,
                "state_timestamp",
                "detection_endpoint_index",
                "metric_window",
                pl.lit(history_name).alias("history_window"),
                pl.lit(metric).alias("metric"),
                "periodicity_component",
                "detection_component_value",
                "historical_component_value",
                "periodicity_circular_distance",
                "periodicity_component_importance",
                "periodicity_kernel_similarity",
                "periodicity_kernel_probability",
                "periodicity_contribution_weight",
                "historical_state_count",
                "historical_slot_metric_mean",
                "historical_slot_metric_second_moment",
                "effective_observation_weight",
                "weighted_metric_contribution",
                "weighted_metric_squared_contribution",
            )
            .sort(
                [
                    self.entity_column,
                    self.channel_column,
                    "state_timestamp",
                    "periodicity_component",
                    "historical_component_value",
                ]
            )
        )

    def historical_features(
        self,
        detection_states: pl.LazyFrame | None = None,
        *,
        metric_windows: Sequence[str] = ("5m", "1h", "6h", "24h", "7d"),
        detection_horizon: str = "7d",
        history_windows: Mapping[str, str | None] | None = None,
        decay_half_lives: Mapping[str, str] | None = None,
        historical_evaluation_interval: str | None = None,
        periodicity_component_weights: Mapping[str, float] | None = None,
        periodicity_component_bandwidths: Mapping[str, float] | None = None,
        kernel_mode: str = "expanded",
        include_momentum_features: bool = True,
        momentum_metric_windows: tuple[str, str, str] = ("1h", "6h", "24h"),
    ) -> pl.LazyFrame:
        """Standardise detection states against additive calendar kernels.

        Set kernel_mode="precomputed" to reuse weighted moments at repeated
        calendar coordinates. The default "expanded" path retains an explicit
        row per historical coordinate for comparison and diagnostics.

        Calendar weighting contract
        ---------------------------
        Datetimes are decomposed into independent cyclic coordinates.  Each
        coordinate receives a caller-visible importance weight; coordinate
        weights are normalised to sum to one.  Circular Gaussian distances are
        calculated continuously between the detection coordinate and *every*
        possible historical coordinate value.  Historical moments are then
        multiplied by those wrapped weights and reduced to one mean and
        standard deviation per detection state.

        This is intentionally different from joining on one combined
        weekday/time slot.  A historical state can contribute because it is in
        the same billing week even when its weekday differs, or because it is in
        the same month even when its hour differs.  The additive kernel lets
        those calendar explanations coexist rather than requiring an exact
        multi-dimensional match.
        """
        if kernel_mode not in ("expanded", "precomputed"):
            raise ValueError("kernel_mode must be expanded or precomputed")
        metric_windows = tuple(dict.fromkeys(metric_windows))
        history_windows = history_windows or {"90d": "90d"}
        historical_evaluation_interval = (
            historical_evaluation_interval or self.base_interval
        )
        if self._duration_seconds(historical_evaluation_interval) <= 0:
            raise ValueError("historical_evaluation_interval must be positive")

        current = (
            detection_states
            if detection_states is not None
            else self.detection_states(
                metric_windows=metric_windows,
                detection_horizon=detection_horizon,
                decay_half_lives=decay_half_lives,
            )
        )

        # Window partitioning is an execution boundary only.  The mathematical
        # contract is identical for every metric width; processing one width at
        # a time keeps the lazy graph inspectable and permits callers to
        # materialise expensive partitions independently.
        if len(metric_windows) > 1:
            per_window = [
                self.historical_features(
                    current.filter(pl.col("metric_window") == metric_window),
                    metric_windows=(metric_window,),
                    detection_horizon=detection_horizon,
                    history_windows=history_windows,
                    decay_half_lives=decay_half_lives,
                    historical_evaluation_interval=historical_evaluation_interval,
                    periodicity_component_weights=periodicity_component_weights,
                    periodicity_component_bandwidths=(periodicity_component_bandwidths),
                    kernel_mode=kernel_mode,
                    include_momentum_features=False,
                    momentum_metric_windows=momentum_metric_windows,
                )
                for metric_window in metric_windows
            ]
            combined_reference = pl.concat(per_window, how="vertical_relaxed")
            if include_momentum_features:
                combined_reference = self._add_momentum_features(
                    combined_reference,
                    short_window=momentum_metric_windows[0],
                    medium_window=momentum_metric_windows[1],
                    long_window=momentum_metric_windows[2],
                )
            return combined_reference

        profiles, raw_counts = self._historical_component_profiles(
            metric_windows=metric_windows,
            detection_horizon=detection_horizon,
            history_windows=history_windows,
            decay_half_lives=decay_half_lives,
            historical_evaluation_interval=historical_evaluation_interval,
        )
        apply_kernel = (
            self._precomputed_kernel_moments
            if kernel_mode == "precomputed"
            else self._historical_weighting_expansion
        )
        expanded = apply_kernel(
            current,
            profiles,
            component_weights=periodicity_component_weights,
            component_bandwidths=periodicity_component_bandwidths,
        )

        keys = [
            self.entity_column,
            self.channel_column,
            "state_timestamp",
            self.event_anchor_timestamp_column,
            *self._optional_label_columns,
            *self.anchor_context_columns,
            "metric_window",
            "detection_endpoint_index",
            "seconds_before_anchor",
            "decay_half_life_seconds",
            *self._PERIODICITY_COMPONENTS,
        ]
        aggregations: list[pl.Expr] = [
            *[pl.first(metric).alias(metric) for metric in self._REFERENCE_METRICS],
            pl.first("base_interval_transaction_count_mean").alias(
                "base_interval_transaction_count_mean"
            ),
            pl.first("base_interval_transaction_count_variance").alias(
                "base_interval_transaction_count_variance"
            ),
            pl.first("base_interval_transaction_count_fano_factor").alias(
                "base_interval_transaction_count_fano_factor"
            ),
            pl.first("transaction_amount_coefficient_of_variation").alias(
                "transaction_amount_coefficient_of_variation"
            ),
            pl.first("interarrival_time_coefficient_of_variation").alias(
                "interarrival_time_coefficient_of_variation"
            ),
            pl.first("observed_base_interval_count").alias(
                "observed_base_interval_count"
            ),
            pl.first("possible_base_interval_count").alias(
                "possible_base_interval_count"
            ),
        ]
        temporary_columns: list[str] = []

        for history_name in history_windows:
            token = self._safe_token(history_name)
            for metric in self._REFERENCE_METRICS:
                count_column = f"historical_profile__{token}__{metric}__count"
                sum_column = f"historical_profile__{token}__{metric}__sum"
                sumsq_column = f"historical_profile__{token}__{metric}__sum_of_squares"
                component_weight = pl.col("periodicity_contribution_weight")
                prefix = f"{self._PRIVATE_PREFIX}{token}__{metric}"
                aggregations.extend(
                    [
                        (
                            component_weight
                            * pl.col(count_column).fill_null(0).cast(pl.Float64)
                        )
                        .sum()
                        .alias(f"{prefix}__sum_of_weights"),
                        (component_weight * pl.col(sum_column).fill_null(0.0))
                        .sum()
                        .alias(f"{prefix}__weighted_sum"),
                        (component_weight * pl.col(sumsq_column).fill_null(0.0))
                        .sum()
                        .alias(f"{prefix}__weighted_sum_of_squares"),
                    ]
                )
                temporary_columns.extend(
                    [
                        f"{prefix}__sum_of_weights",
                        f"{prefix}__weighted_sum",
                        f"{prefix}__weighted_sum_of_squares",
                    ]
                )

        reference = expanded.group_by(keys).agg(*aggregations)
        reference = reference.join(
            raw_counts,
            on=[self.entity_column, self.channel_column, "metric_window"],
            how="left",
            validate="m:1",
        )

        mean_expressions: list[pl.Expr] = []
        standard_deviation_expressions: list[pl.Expr] = []
        for history_name in history_windows:
            token = self._safe_token(history_name)
            for metric in self._REFERENCE_METRICS:
                prefix = f"{self._PRIVATE_PREFIX}{token}__{metric}"
                sum_of_weights = pl.col(f"{prefix}__sum_of_weights")
                has_support = sum_of_weights > self.numerical_epsilon
                mean_name = f"historical_reference__{token}__weighted_mean__{metric}"
                standard_deviation_name = (
                    f"historical_reference__{token}__weighted_standard_deviation__"
                    f"{metric}"
                )
                support_name = (
                    f"historical_reference__{token}__weighted_support_mass__{metric}"
                )
                availability_name = (
                    f"historical_reference__{token}__is_available__{metric}"
                )
                mean_expressions.extend(
                    [
                        sum_of_weights.alias(support_name),
                        has_support.alias(availability_name),
                        pl.when(has_support)
                        .then(pl.col(f"{prefix}__weighted_sum") / sum_of_weights)
                        .otherwise(None)
                        .alias(mean_name),
                    ]
                )
                variance = (
                    pl.when(has_support)
                    .then(
                        pl.col(f"{prefix}__weighted_sum_of_squares") / sum_of_weights
                        - pl.col(mean_name) ** 2
                    )
                    .otherwise(None)
                )
                standard_deviation_expressions.extend(
                    [
                        variance.clip(lower_bound=0.0)
                        .sqrt()
                        .alias(standard_deviation_name),
                    ]
                )
        reference = reference.with_columns(*mean_expressions)
        reference = reference.with_columns(*standard_deviation_expressions)
        degeneracy_expressions: list[pl.Expr] = []
        for history_name in history_windows:
            token = self._safe_token(history_name)
            for metric in self._REFERENCE_METRICS:
                standard_deviation_name = (
                    f"historical_reference__{token}__weighted_standard_deviation__"
                    f"{metric}"
                )
                degeneracy_expressions.append(
                    (
                        pl.col(standard_deviation_name).is_null()
                        | (
                            pl.col(standard_deviation_name).abs()
                            <= self.numerical_epsilon
                        )
                    ).alias(f"historical_reference__{token}__is_degenerate__{metric}")
                )
        reference = reference.with_columns(*degeneracy_expressions)

        standardized_deviation_expressions: list[pl.Expr] = []
        meta_volatility_expressions: list[pl.Expr] = []
        for history_name in history_windows:
            token = self._safe_token(history_name)
            for metric in self._REFERENCE_METRICS:
                standardized_deviation_expressions.append(
                    self._standardized_deviation(
                        pl.col(metric),
                        pl.col(
                            f"historical_reference__{token}__weighted_mean__{metric}"
                        ),
                        pl.col(
                            f"historical_reference__{token}__"
                            f"weighted_standard_deviation__{metric}"
                        ),
                    ).alias(f"standardized_deviation__{token}__{metric}")
                )
            meta_volatility_expressions.extend(
                [
                    self._standardized_deviation(
                        pl.col("transaction_amount_standard_deviation"),
                        pl.col(
                            f"historical_reference__{token}__weighted_mean__"
                            "transaction_amount_standard_deviation"
                        ),
                        pl.col(
                            f"historical_reference__{token}__"
                            "weighted_standard_deviation__"
                            "transaction_amount_standard_deviation"
                        ),
                    ).alias(f"meta_volatility__{token}__transaction_amount"),
                    self._standardized_deviation(
                        pl.col("interarrival_time_standard_deviation_seconds"),
                        pl.col(
                            f"historical_reference__{token}__weighted_mean__"
                            "interarrival_time_standard_deviation_seconds"
                        ),
                        pl.col(
                            f"historical_reference__{token}__"
                            "weighted_standard_deviation__"
                            "interarrival_time_standard_deviation_seconds"
                        ),
                    ).alias(f"meta_volatility__{token}__interarrival_time"),
                ]
            )

        reference = reference.with_columns(
            *standardized_deviation_expressions,
            *meta_volatility_expressions,
        ).drop(temporary_columns)

        if include_momentum_features:
            reference = self._add_momentum_features(
                reference,
                short_window=momentum_metric_windows[0],
                medium_window=momentum_metric_windows[1],
                long_window=momentum_metric_windows[2],
            )
        return reference

    def _add_momentum_features(
        self,
        features: pl.LazyFrame,
        *,
        short_window: str,
        medium_window: str,
        long_window: str,
    ) -> pl.LazyFrame:
        """Add rate velocity and non-cancelling rate acceleration."""
        keys = [
            self.entity_column,
            self.channel_column,
            "state_timestamp",
            self.event_anchor_timestamp_column,
            *self._optional_label_columns,
            *self.anchor_context_columns,
            "detection_endpoint_index",
            "seconds_before_anchor",
        ]
        source_metrics = (
            "transaction_count",
            "transaction_amount_flow",
            "absolute_transaction_amount_flow",
            "decayed_transaction_count",
            "decayed_transaction_amount_flow",
            "decayed_absolute_transaction_amount_flow",
        )
        # The feature plan is referenced once for the long output and once for
        # cross-window conditional aggregation.  ``cache`` prevents the complete
        # historical-reference graph from being recomputed for the momentum join.
        cached_features = features.cache()
        expressions: list[pl.Expr] = []
        for metric in source_metrics:
            for window in (short_window, medium_window, long_window):
                expressions.append(
                    pl.col(metric)
                    .filter(pl.col("metric_window") == window)
                    .first()
                    .alias(
                        f"{self._PRIVATE_PREFIX}{metric}__{self._safe_token(window)}"
                    )
                )
        wide = cached_features.group_by(keys).agg(*expressions)

        additions: list[pl.Expr] = []
        short_seconds = self._duration_seconds(short_window)
        medium_seconds = self._duration_seconds(medium_window)
        long_seconds = self._duration_seconds(long_window)
        for metric in source_metrics:
            short_rate = self._safe_ratio(
                pl.col(
                    f"{self._PRIVATE_PREFIX}{metric}__{self._safe_token(short_window)}"
                ),
                pl.lit(short_seconds),
            )
            medium_rate = self._safe_ratio(
                pl.col(
                    f"{self._PRIVATE_PREFIX}{metric}__{self._safe_token(medium_window)}"
                ),
                pl.lit(medium_seconds),
            )
            long_rate = self._safe_ratio(
                pl.col(
                    f"{self._PRIVATE_PREFIX}{metric}__{self._safe_token(long_window)}"
                ),
                pl.lit(long_seconds),
            )
            additions.extend(
                [
                    self._safe_ratio(short_rate, long_rate).alias(
                        f"velocity__{metric}__{self._safe_token(short_window)}_vs_"
                        f"{self._safe_token(long_window)}"
                    ),
                    self._safe_ratio(
                        self._safe_ratio(short_rate, medium_rate),
                        self._safe_ratio(medium_rate, long_rate),
                    ).alias(
                        f"acceleration__{metric}__{self._safe_token(short_window)}_"
                        f"{self._safe_token(medium_window)}_"
                        f"{self._safe_token(long_window)}"
                    ),
                ]
            )
        private_source_columns = [
            column
            for column in wide.collect_schema().names()
            if column.startswith(self._PRIVATE_PREFIX)
        ]
        momentum = wide.with_columns(*additions).drop(private_source_columns)
        return cached_features.join(momentum, on=keys, how="left", validate="m:1")

    def pool_detection_trajectory(
        self,
        features: pl.LazyFrame,
        *,
        metric_columns: Sequence[str],
        standardized_deviation_thresholds: Sequence[float] = (2.0, 3.0),
    ) -> pl.LazyFrame:
        """Reduce endpoint trajectories while preserving anomaly shape.

        The output remains one row per entity/channel/metric-window.  Channel
        and metric-window widening should occur later at the model/Feast
        boundary, after feature selection has stabilised.
        """
        self._require_columns(
            features,
            [
                self.entity_column,
                self.channel_column,
                "state_timestamp",
                self.event_anchor_timestamp_column,
                *self._optional_label_columns,
                "metric_window",
                "detection_endpoint_index",
                *metric_columns,
            ],
        )
        keys = [
            self.entity_column,
            self.channel_column,
            self.event_anchor_timestamp_column,
            *self._optional_label_columns,
            *self.anchor_context_columns,
            "metric_window",
        ]
        endpoint_index = pl.col("detection_endpoint_index").cast(pl.Float64)
        endpoint_index_mean = endpoint_index.mean()
        endpoint_index_variance = ((endpoint_index - endpoint_index_mean) ** 2).sum()

        aggregations: list[pl.Expr] = []
        for metric in metric_columns:
            value = pl.col(metric)
            metric_token = self._safe_token(metric)
            slope = (
                (endpoint_index - endpoint_index_mean) * (value - value.mean())
            ).sum() / endpoint_index_variance.clip(lower_bound=self.numerical_epsilon)
            aggregations.extend(
                [
                    value.sort_by("state_timestamp")
                    .last()
                    .alias(f"trajectory_last__{metric_token}"),
                    value.mean().alias(f"trajectory_mean__{metric_token}"),
                    value.std().alias(f"trajectory_standard_deviation__{metric_token}"),
                    value.min().alias(f"trajectory_minimum__{metric_token}"),
                    value.max().alias(f"trajectory_maximum__{metric_token}"),
                    value.quantile(0.95).alias(
                        f"trajectory_95th_percentile__{metric_token}"
                    ),
                    value.abs()
                    .mean()
                    .alias(f"trajectory_mean_absolute_value__{metric_token}"),
                    value.abs()
                    .max()
                    .alias(f"trajectory_maximum_absolute_value__{metric_token}"),
                    slope.alias(f"trajectory_linear_slope__{metric_token}"),
                    value.diff()
                    .max()
                    .alias(f"trajectory_maximum_first_difference__{metric_token}"),
                    value.diff()
                    .min()
                    .alias(f"trajectory_minimum_first_difference__{metric_token}"),
                ]
            )
            if metric.startswith("standardized_deviation__"):
                for threshold in standardized_deviation_thresholds:
                    threshold_token = str(threshold).replace(".", "p")
                    exceedance = value.abs() > float(threshold)
                    aggregations.extend(
                        [
                            exceedance.sum().alias(
                                f"trajectory_absolute_threshold_{threshold_token}_"
                                f"exceedance_count__{metric_token}"
                            ),
                            exceedance.mean().alias(
                                f"trajectory_absolute_threshold_{threshold_token}_"
                                f"exceedance_fraction__{metric_token}"
                            ),
                            pl.col("state_timestamp")
                            .filter(exceedance)
                            .min()
                            .alias(
                                f"trajectory_first_absolute_threshold_"
                                f"{threshold_token}_crossing_timestamp__{metric_token}"
                            ),
                        ]
                    )
        return features.group_by(keys).agg(*aggregations)

    def wide_pooled_features(
        self,
        pooled_features: pl.LazyFrame,
        *,
        channels: Sequence[str],
        metric_windows: Sequence[str],
        feature_columns: Sequence[str] | None = None,
    ) -> pl.LazyFrame:
        """Widen approved pooled trajectory features to one row per anchor.

        The long table remains the canonical research representation.  Widening
        is an explicit model/Feast boundary because it freezes channel, window,
        and feature vocabularies into deterministic column names.
        """
        keys = [
            self.entity_column,
            self.event_anchor_timestamp_column,
            *self._optional_label_columns,
            *self.anchor_context_columns,
        ]
        self._require_columns(
            pooled_features,
            [*keys, self.channel_column, "metric_window"],
        )
        if feature_columns is None:
            excluded = {*keys, self.channel_column, "metric_window"}
            feature_columns = [
                name
                for name, dtype in pooled_features.collect_schema().items()
                if name not in excluded and dtype.is_numeric()
            ]
        expressions: list[pl.Expr] = []
        for channel in channels:
            channel_token = self._safe_token(channel)
            for metric_window in metric_windows:
                window_token = self._safe_token(metric_window)
                condition = (pl.col(self.channel_column) == channel) & (
                    pl.col("metric_window") == metric_window
                )
                for feature in feature_columns:
                    expressions.append(
                        pl.col(feature)
                        .filter(condition)
                        .first()
                        .alias(
                            f"channel__{channel_token}__metric_window__"
                            f"{window_token}__{feature}"
                        )
                    )
        return pooled_features.group_by(keys).agg(*expressions)

    def add_momentum_features(
        self,
        features: pl.LazyFrame,
        *,
        short_window: str = "1h",
        medium_window: str = "6h",
        long_window: str = "24h",
    ) -> pl.LazyFrame:
        """Add endpoint-level velocity and acceleration to a materialised trajectory.

        For large multi-window plans, first materialise each metric-window
        partition, scan the partitions, and call this method once.  This avoids
        recomputing expensive rolling and historical-reference graphs merely to
        perform a cross-window conditional aggregation.
        """
        return self._add_momentum_features(
            features,
            short_window=short_window,
            medium_window=medium_window,
            long_window=long_window,
        )
