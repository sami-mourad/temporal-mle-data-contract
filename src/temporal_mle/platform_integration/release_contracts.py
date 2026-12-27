"""Immutable integration contracts shared by registry, serving, and monitoring.

The temporal repository owns feature and supervision truth.  A broader platform
may own execution and deployment, but it must consume an immutable release
identity rather than infer compatibility from a mutable alias such as
``champion`` or ``latest``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)


class _BaseContract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @field_validator(
        "created_timestamp",
        "label_maturity_cutoff",
        "prediction_timestamp",
        "evaluation_timestamp",
        check_fields=False,
        mode="before",
    )
    @classmethod
    def require_clock(cls, value: object) -> object:
        if (
            value is not None
            and not isinstance(value, datetime)
            and not (isinstance(value, str) and "T" in value)
        ):
            raise ValueError("expected a datetime or ISO timestamp with offset")
        return value


class TrainingDatasetManifest(_BaseContract):
    """Identity and integrity summary of the table used for supervised training."""

    dataset_uri: str
    row_count: StrictInt = Field(ge=1)
    feature_count: StrictInt = Field(ge=1)
    feature_columns: tuple[str, ...]
    target_column: str
    entity_column: str = "AlertID"
    evaluation_timestamp_column: str = "evaluation_timestamp"
    feature_schema_version: str
    split_policy: str
    label_maturity_cutoff: AwareDatetime | None = None
    content_sha256: str | None = None

    @model_validator(mode="after")
    def validate_feature_count(self) -> TrainingDatasetManifest:
        if len(self.feature_columns) != self.feature_count:
            raise ValueError("feature_count must equal the number of feature_columns")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("feature_columns must be unique")
        if self.target_column in self.feature_columns:
            raise ValueError("target column cannot also be a model feature")
        return self


class ModelReleaseManifest(_BaseContract):
    """Immutable handoff from training authority to serving authority."""

    release_id: str
    created_timestamp: AwareDatetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    registered_model_name: str
    model_version: StrictInt = Field(ge=1)
    mlflow_run_id: str
    mlflow_model_uri: str
    candidate_alias: str = "candidate"
    champion_alias: str | None = None
    feature_service_name: str
    feature_schema_version: str
    decision_threshold: StrictFloat = Field(ge=0.0, le=1.0)
    training_dataset_manifest: TrainingDatasetManifest
    code_revision: str | None = None
    metrics: dict[str, StrictFloat] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)

    def write_json(self, path: str | Path) -> Path:
        checked = type(self).model_validate(self.model_dump(mode="python"))
        payload = checked.model_dump_json(indent=2)
        if type(self).model_validate_json(payload) != checked:
            raise ValueError("candidate changed during serialization")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        return output


class PredictionTraceContract(_BaseContract):
    """One serving observation with enough identity for delayed evaluation."""

    sample_id: str
    entity_id: int | str
    evaluation_timestamp: AwareDatetime
    prediction_timestamp: AwareDatetime
    release_id: str
    model_version: StrictInt = Field(ge=1)
    feature_schema_version: str
    fraud_probability: StrictFloat = Field(ge=0.0, le=1.0)
    decision_threshold: StrictFloat = Field(ge=0.0, le=1.0)
    decision: StrictBool
    feature_values: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_decision(self) -> PredictionTraceContract:
        expected = self.fraud_probability >= self.decision_threshold
        if self.decision is not expected:
            raise ValueError("decision must equal probability >= decision_threshold")
        if self.prediction_timestamp < self.evaluation_timestamp:
            raise ValueError("prediction_timestamp cannot precede evaluation_timestamp")
        return self
