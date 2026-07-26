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

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainingDatasetManifest(BaseModel):
    """Identity and integrity summary of the table used for supervised training."""

    model_config = ConfigDict(extra="forbid")

    dataset_uri: str
    row_count: int = Field(ge=1)
    feature_count: int = Field(ge=1)
    feature_columns: tuple[str, ...]
    target_column: str
    entity_column: str = "AlertID"
    evaluation_timestamp_column: str = "evaluation_timestamp"
    feature_schema_version: str
    split_policy: str
    label_maturity_cutoff: datetime | None = None
    content_sha256: str | None = None

    @model_validator(mode="after")
    def validate_feature_count(self) -> "TrainingDatasetManifest":
        if len(self.feature_columns) != self.feature_count:
            raise ValueError("feature_count must equal the number of feature_columns")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("feature_columns must be unique")
        if self.target_column in self.feature_columns:
            raise ValueError("target column cannot also be a model feature")
        return self


class ModelReleaseManifest(BaseModel):
    """Immutable handoff from training authority to serving authority."""

    model_config = ConfigDict(extra="forbid")

    release_id: str
    created_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    registered_model_name: str
    model_version: int = Field(ge=1)
    mlflow_run_id: str
    mlflow_model_uri: str
    candidate_alias: str = "candidate"
    champion_alias: str | None = None
    feature_service_name: str
    feature_schema_version: str
    decision_threshold: float = Field(ge=0.0, le=1.0)
    training_dataset_manifest: TrainingDatasetManifest
    code_revision: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    tags: dict[str, str] = Field(default_factory=dict)

    def write_json(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.model_dump_json(indent=2))
        return output


class PredictionTraceContract(BaseModel):
    """One serving observation with enough identity for delayed evaluation."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    entity_id: int | str
    evaluation_timestamp: datetime
    prediction_timestamp: datetime
    release_id: str
    model_version: int = Field(ge=1)
    feature_schema_version: str
    fraud_probability: float = Field(ge=0.0, le=1.0)
    decision_threshold: float = Field(ge=0.0, le=1.0)
    decision: bool
    feature_values: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_decision(self) -> "PredictionTraceContract":
        expected = self.fraud_probability >= self.decision_threshold
        if self.decision is not expected:
            raise ValueError("decision must equal probability >= decision_threshold")
        if self.prediction_timestamp < self.evaluation_timestamp:
            raise ValueError("prediction_timestamp cannot precede evaluation_timestamp")
        return self
