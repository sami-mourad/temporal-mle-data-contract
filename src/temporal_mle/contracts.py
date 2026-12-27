"""Canonical boundary contracts for the temporal MLE data layer.

The models in this module validate *records, commands, configuration, and
manifests*.  They are intentionally not used to instantiate one Pydantic object
for every row in a sixteen-million-row transaction table.  Large tabular assets
are validated with Polars expressions and Great Expectations checkpoints; the
Pydantic models define the same vocabulary at service and persistence edges.

Two clocks are never conflated:

``event_anchor_timestamp``
    The maximum transaction event time in a complete transaction segment.
    Detection features are anchored here.

``label_available_timestamp``
    The time at which the final supervised outcome is legally/operationally
    available to the learning system.  Before this timestamp the example is
    pending, not negative.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

EntityIdentifier = StrictInt | Annotated[str, Field(min_length=1)]


def _validate_clock(value: Any) -> datetime | str:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]{1,6})?)?(Z|[+-][0-9]{2}:[0-9]{2})?",
        value,
    ):
        return value
    raise ValueError(
        "expected datetime or ISO timestamp with at most microsecond precision"
    )


def utc_naive(value: datetime) -> datetime:
    """Preserve the UTC-naive SQL convention across equivalent offsets."""
    if not isinstance(value, datetime):
        raise TypeError("expected datetime")
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


UtcTimestamp = Annotated[
    datetime, BeforeValidator(_validate_clock), AfterValidator(utc_naive)
]


def stream_position(value: str) -> tuple[int, int]:
    """Parse a canonical Redis stream ID without lexical ordering mistakes."""
    if not isinstance(value, str) or not re.fullmatch(
        r"(?:0|[1-9][0-9]{0,19})-(?:0|[1-9][0-9]{0,19})", value
    ):
        raise ValueError("invalid stream ID")
    ms, seq = map(int, value.split("-"))
    if max(ms, seq) >= 1 << 64:
        raise ValueError("stream ID component exceeds uint64")
    return ms, seq


STREAM_OFFSETS = tuple(
    f"last_{family}_stream_id"
    for family in ("transaction", "label", "feature", "prediction")
)


def validate_watermark(offsets: dict[str, str]) -> None:
    if set(offsets) != set(STREAM_OFFSETS):
        raise ValueError("expected all four stream offsets")
    for value in offsets.values():
        stream_position(value)


class FinalOutcome(StrEnum):
    """Canonical binary outcome vocabulary."""

    REPORTED = "Reported"
    DISMISSED = "Dismissed"


class SupervisionState(StrEnum):
    """Whether a target may be consumed by supervised learning."""

    PENDING = "pending"
    OBSERVED = "observed"


class ValidationDisposition(StrEnum):
    """Operational effect of a validation result."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class ContractModel(BaseModel):
    """Strict, assignment-validating base class for external boundaries."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        revalidate_instances="always",
        arbitrary_types_allowed=False,
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )


class TransactionEventContract(ContractModel):
    """One normalized transaction event accepted by replay or ingestion APIs."""

    entity_id: EntityIdentifier
    transaction_timestamp: UtcTimestamp
    transaction_amount: StrictFloat
    channel: str = Field(min_length=1)
    transaction_id: str | None = None
    source_partition: str | None = None
    ingestion_timestamp: UtcTimestamp | None = None


class SourceAlertOutcomeContract(ContractModel):
    """Source alert metadata supplied by SynthAML or an institutional system.

    ``alert_raised_timestamp`` is not the event anchor and is not automatically
    the label-availability timestamp.  ``final_outcome`` may be known in an
    offline research extract even though replay code must hide it until a
    separately defined label-availability event.
    """

    entity_id: EntityIdentifier
    alert_raised_timestamp: UtcTimestamp
    final_outcome: FinalOutcome

    @field_validator("final_outcome", mode="before")
    @classmethod
    def normalize_outcome(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized == "reported":
                return FinalOutcome.REPORTED
            if normalized == "dismissed":
                return FinalOutcome.DISMISSED
        return value


class TransactionSegmentMetadataContract(ContractModel):
    """Transaction-derived identity and temporal extent of one segment."""

    entity_id: EntityIdentifier
    segment_start_timestamp: UtcTimestamp
    event_anchor_timestamp: UtcTimestamp
    previous_transaction_timestamp_at_anchor: UtcTimestamp | None = None
    transaction_count: int = Field(ge=1)
    observed_channel_count: int = Field(ge=1)
    alert_raised_timestamp: UtcTimestamp | None = None
    final_outcome: FinalOutcome | None = None
    alert_generation_lag_seconds: int | None = None

    @model_validator(mode="after")
    def validate_temporal_order(self) -> TransactionSegmentMetadataContract:
        if self.segment_start_timestamp > self.event_anchor_timestamp:
            raise ValueError(
                "segment_start_timestamp cannot exceed event_anchor_timestamp"
            )
        if (
            self.previous_transaction_timestamp_at_anchor is not None
            and self.previous_transaction_timestamp_at_anchor
            > self.event_anchor_timestamp
        ):
            raise ValueError(
                "previous_transaction_timestamp_at_anchor cannot exceed event_anchor_timestamp"
            )
        return self


class DetectionTrajectoryPolicyContract(ContractModel):
    """Versioned mathematical policy for anchor-relative trajectory features.

    The policy is intentionally serialisable.  A model artifact must be able to
    state the exact base interval, horizon, metric-window vocabulary, decay
    profiles, and historical evaluation cadence that produced its features.
    """

    policy_version: str = "detection_trajectory_v3"
    base_interval: str = "5m"
    detection_horizon: str = "7d"
    metric_windows: tuple[str, ...] = ("5m", "1h", "6h", "24h", "7d")
    historical_evaluation_interval: str = "5m"
    historical_reference_windows: dict[str, str | None] = Field(
        default_factory=lambda: dict[str, str | None]({"90d": "90d", "180d": "180d"})
    )
    decay_profiles: dict[str, dict[str, str | None]] = Field(
        default_factory=lambda: dict[str, dict[str, str | None]](
            {
                "literal": {},
                "slow": {"1h": "30m", "6h": "3h", "24h": "12h", "7d": "84h"},
                "fast": {"1h": "15m", "6h": "90m", "24h": "6h", "7d": "42h"},
            }
        )
    )

    @staticmethod
    def _duration_seconds(value: str) -> float:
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
                seconds = float(value[: -len(suffix)]) * multiplier
                if not math.isfinite(seconds):
                    raise ValueError("duration must be finite")
                return seconds
        raise ValueError(f"unsupported fixed duration: {value}")

    @model_validator(mode="after")
    def validate_temporal_grid(self) -> DetectionTrajectoryPolicyContract:
        base = self._duration_seconds(self.base_interval)
        horizon = self._duration_seconds(self.detection_horizon)
        historical_interval = self._duration_seconds(
            self.historical_evaluation_interval
        )
        if base < 60 or 3_600 % base != 0:
            raise ValueError("base_interval must be >=1m and divide one hour")
        if horizon <= 0 or horizon % base != 0:
            raise ValueError(
                "detection_horizon must be a positive base-interval multiple"
            )
        if not self.metric_windows:
            raise ValueError("metric_windows cannot be empty")
        for window in self.metric_windows:
            seconds = self._duration_seconds(window)
            if seconds < base or seconds % base != 0:
                raise ValueError(
                    f"metric window {window} must be a base-interval multiple"
                )
        if historical_interval <= 0:
            raise ValueError("historical_evaluation_interval must be positive")
        for name, duration in self.historical_reference_windows.items():
            if not name.strip():
                raise ValueError("historical reference names cannot be empty")
            if duration is not None and self._duration_seconds(duration) <= 0:
                raise ValueError("historical reference durations must be positive")
        for profile, mapping in self.decay_profiles.items():
            if not profile.strip():
                raise ValueError("decay profile names cannot be empty")
            for window, half_life in mapping.items():
                if window not in self.metric_windows:
                    raise ValueError(
                        f"decay profile references unknown metric window {window}"
                    )
                if half_life is not None and self._duration_seconds(half_life) <= 0:
                    raise ValueError("decay half-lives must be positive")
        return self


class HistoricalPeriodicityPolicyContract(ContractModel):
    """Named calendar coordinates, authorities, and wrapped-kernel bandwidths."""

    policy_version: str = "decomposed_calendar_periodicity_v3"
    component_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "subhour_slot": 0.10,
            "hour_of_day": 0.25,
            "weekday": 0.25,
            "ordinal_week_of_month": 0.15,
            "week_of_year": 0.15,
            "month_of_year": 0.10,
        }
    )
    component_bandwidths: dict[str, float] = Field(
        default_factory=lambda: {
            "subhour_slot": 1.0,
            "hour_of_day": 1.5,
            "weekday": 1.0,
            "ordinal_week_of_month": 0.85,
            "week_of_year": 2.0,
            "month_of_year": 1.0,
        }
    )

    @model_validator(mode="after")
    def validate_components(self) -> HistoricalPeriodicityPolicyContract:
        allowed = {
            "subhour_slot",
            "hour_of_day",
            "weekday",
            "ordinal_week_of_month",
            "week_of_year",
            "month_of_year",
        }
        unknown = (
            set(self.component_weights) | set(self.component_bandwidths)
        ) - allowed
        if unknown:
            raise ValueError(f"unsupported periodicity components: {sorted(unknown)}")
        if any(value < 0 for value in self.component_weights.values()):
            raise ValueError("periodicity component weights cannot be negative")
        if (
            not math.isfinite(sum(self.component_weights.values()))
            or sum(self.component_weights.values()) <= 0
        ):
            raise ValueError("at least one periodicity component must have authority")
        if any(value <= 0 for value in self.component_bandwidths.values()):
            raise ValueError("periodicity bandwidths must be positive")
        return self


class LabelAvailabilityPolicyContract(ContractModel):
    """Deterministic policy for simulating otherwise unobserved label latency."""

    policy_name: str = "synthaml_outcome_dependent_review_latency_v1"
    reported_minimum_delay_days: int = Field(default=30, ge=0)
    reported_maximum_delay_days: int = Field(default=120, ge=0)
    dismissed_minimum_delay_days: int = Field(default=7, ge=0)
    dismissed_maximum_delay_days: int = Field(default=30, ge=0)
    random_seed: int = 42

    @model_validator(mode="after")
    def validate_ranges(self) -> LabelAvailabilityPolicyContract:
        if self.reported_maximum_delay_days < self.reported_minimum_delay_days:
            raise ValueError("reported delay maximum must be >= minimum")
        if self.dismissed_maximum_delay_days < self.dismissed_minimum_delay_days:
            raise ValueError("dismissed delay maximum must be >= minimum")
        return self


class LabelEventContract(ContractModel):
    """One independently arriving supervision event."""

    entity_id: EntityIdentifier
    label_value: FinalOutcome
    label_available_timestamp: UtcTimestamp
    alert_raised_timestamp: UtcTimestamp | None = None
    label_source: str = "simulated"
    label_availability_policy_version: str | None = None
    label_delay_is_simulated: bool = True

    @model_validator(mode="after")
    def validate_availability_order(self) -> LabelEventContract:
        if (
            self.alert_raised_timestamp is not None
            and self.label_available_timestamp < self.alert_raised_timestamp
        ):
            raise ValueError(
                "label_available_timestamp cannot precede alert_raised_timestamp"
            )
        return self


class EvaluationSnapshotContract(ContractModel):
    """One point at which features and a prediction may be produced."""

    sample_id: str
    entity_id: EntityIdentifier
    evaluation_timestamp: UtcTimestamp
    event_anchor_timestamp: UtcTimestamp
    supervision_state: SupervisionState = SupervisionState.PENDING
    label_value: FinalOutcome | None = None

    @model_validator(mode="after")
    def validate_label_visibility(self) -> EvaluationSnapshotContract:
        if (
            self.supervision_state is SupervisionState.PENDING
            and self.label_value is not None
        ):
            raise ValueError("pending evaluation snapshots must not expose a label")
        if (
            self.supervision_state is SupervisionState.OBSERVED
            and self.label_value is None
        ):
            raise ValueError("observed evaluation snapshots require label_value")
        if self.evaluation_timestamp > self.event_anchor_timestamp:
            raise ValueError(
                "evaluation_timestamp cannot exceed event_anchor_timestamp"
            )
        return self


class FeatureSnapshotContract(ContractModel):
    """Versioned point-in-time feature payload stored offline or served online."""

    sample_id: str = Field(min_length=1)
    entity_id: EntityIdentifier
    evaluation_timestamp: UtcTimestamp
    feature_service_name: str = Field(min_length=1)
    feature_schema_version: str = Field(min_length=1)
    features: dict[str, StrictFloat | StrictInt | StrictBool | None] = Field(
        min_length=1
    )
    event_anchor_timestamp: UtcTimestamp | None = None
    created_timestamp: UtcTimestamp | None = None

    @model_validator(mode="after")
    def validate_feature_clock(self) -> FeatureSnapshotContract:
        if (
            self.event_anchor_timestamp is not None
            and self.evaluation_timestamp > self.event_anchor_timestamp
        ):
            raise ValueError(
                "evaluation_timestamp cannot exceed event_anchor_timestamp"
            )
        if (
            self.created_timestamp is not None
            and self.created_timestamp < self.evaluation_timestamp
        ):
            raise ValueError("created_timestamp cannot precede evaluation_timestamp")
        return self


class PredictionEventContract(ContractModel):
    """Immutable prediction event emitted before supervision is available."""

    prediction_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    entity_id: EntityIdentifier
    prediction_timestamp: UtcTimestamp
    evaluation_timestamp: UtcTimestamp
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    fraud_probability: StrictFloat = Field(ge=0.0, le=1.0)
    decision_threshold: StrictFloat = Field(ge=0.0, le=1.0)
    predicted_positive: StrictBool
    feature_schema_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_prediction_integrity(self) -> PredictionEventContract:
        if self.prediction_timestamp < self.evaluation_timestamp:
            raise ValueError("prediction_timestamp cannot precede evaluation_timestamp")
        expected_positive = self.fraud_probability >= self.decision_threshold
        if self.predicted_positive is not expected_positive:
            raise ValueError(
                "predicted_positive must equal fraud_probability >= decision_threshold"
            )
        return self


class RealtimeEntityStateContract(ContractModel):
    """Low-latency, pseudonymous state cached for online inference."""

    entity_id: EntityIdentifier
    zone: str = Field(min_length=1)
    event_time_watermark: UtcTimestamp | None = None
    latest_feature_evaluation_timestamp: UtcTimestamp | None = None
    latest_prediction_timestamp: UtcTimestamp | None = None
    supervision_state: SupervisionState = SupervisionState.PENDING
    label_available_timestamp: UtcTimestamp | None = None

    @model_validator(mode="after")
    def validate_supervision_state(self) -> RealtimeEntityStateContract:
        if (
            self.supervision_state is SupervisionState.OBSERVED
            and self.label_available_timestamp is None
        ):
            raise ValueError(
                "observed realtime state requires label_available_timestamp"
            )
        return self


class HistoricalBatchManifestContract(ContractModel):
    """Auditable manifest for a transactional historical-store update."""

    batch_id: str
    source_name: str
    zone: str
    started_timestamp: UtcTimestamp
    completed_timestamp: UtcTimestamp
    # Legacy aggregate transaction-stream fields retained for compatibility.
    source_stream_start_id: str | None = None
    source_stream_end_id: str | None = None
    transaction_stream_start_id: str | None = None
    transaction_stream_end_id: str | None = None
    label_stream_start_id: str | None = None
    label_stream_end_id: str | None = None
    feature_stream_start_id: str | None = None
    feature_stream_end_id: str | None = None
    prediction_stream_start_id: str | None = None
    prediction_stream_end_id: str | None = None
    transaction_event_count: int = Field(ge=0)
    label_event_count: int = Field(ge=0)
    feature_snapshot_count: int = Field(ge=0)
    prediction_event_count: int = Field(default=0, ge=0)
    validation_disposition: ValidationDisposition
    schema_version: str
    policy_version: str
    checksum: str | None = None
    expected_watermark: dict[str, str] | None = None

    @model_validator(mode="after")
    def validate_batch_interval(self) -> HistoricalBatchManifestContract:
        if self.expected_watermark is not None:
            validate_watermark(self.expected_watermark)
        for key in type(self).model_fields:
            if key.endswith(("_stream_start_id", "_stream_end_id")):
                value = getattr(self, key)
                if value is not None:
                    stream_position(value)
        if self.completed_timestamp < self.started_timestamp:
            raise ValueError("completed_timestamp cannot precede started_timestamp")
        return self


class ValidationCheckResultContract(ContractModel):
    """One named validation assertion and its operational interpretation."""

    check_name: str
    success: bool
    disposition: ValidationDisposition
    observed_value: Any = None
    expected_description: str
    details: dict[str, Any] = Field(default_factory=dict)


class BatchValidationReportContract(ContractModel):
    """Compact validation evidence emitted at every durable stage boundary."""

    stage_name: str
    asset_name: str
    evaluated_timestamp: UtcTimestamp
    row_count: int = Field(ge=0)
    checks: list[ValidationCheckResultContract]

    @property
    def successful(self) -> bool:
        return (
            self.row_count > 0
            and bool(self.checks)
            and all(
                check.success or check.disposition is ValidationDisposition.WARN
                for check in self.checks
            )
        )
