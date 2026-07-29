"""Release-specific Feast repository configuration.

Feast imports repository Python modules while applying a registry.  Import-time
Parquet scanning makes that process dependent on the caller's working directory
and on a mutable data file.  This module separates the two phases:

1. ``configure_feast_release.py`` inspects one approved feature snapshot once
   and writes an immutable JSON release contract; and
2. ``feature_repo/feature_definitions.py`` reads only that JSON contract when
   Feast imports the repository.

The release contract contains the source path, schema, schema version, object
names, and content hash.  Feature calculation remains outside Feast.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .feast_feature_definitions import FeastFeatureDefinitions

FeastDType = Literal["BOOL", "FLOAT64", "INT64", "STRING"]


class FeastRepositoryReleaseConfig(BaseModel):
    """Immutable inputs required to construct one Feast repository release."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    release_id: str = Field(min_length=1)
    parquet_path: str = Field(min_length=1)
    parquet_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    feature_schema_version: str = Field(min_length=1)
    feature_schema: dict[str, FeastDType]
    entity_name: str = "aml_alert"
    join_key: str = "AlertID"
    feature_view_name: str = "aml_temporal_detection_features_v3_1"
    feature_service_name: str = "aml_temporal_detection_service_v3_1"
    event_timestamp_column: str = "evaluation_timestamp"
    created_timestamp_column: str | None = None
    ttl_days: int = Field(default=370, ge=1)

    @field_validator("feature_schema")
    @classmethod
    def _feature_schema_cannot_be_empty(
        cls,
        value: Mapping[str, FeastDType],
    ) -> dict[str, FeastDType]:
        if not value:
            raise ValueError("feature_schema cannot be empty")
        return dict(value)

    @staticmethod
    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @classmethod
    def read_json(cls, path: str | Path) -> FeastRepositoryReleaseConfig:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def write_json(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return destination

    def resolve_parquet_path(self, config_path: str | Path) -> Path:
        """Resolve a portable path relative to the JSON contract, not CWD."""
        source = Path(self.parquet_path).expanduser()
        if not source.is_absolute():
            source = Path(config_path).resolve().parent / source
        return source.resolve()

    def validate_source(
        self,
        config_path: str | Path,
        *,
        verify_hash: bool = True,
    ) -> Path:
        source = self.resolve_parquet_path(config_path)
        if not source.is_file():
            raise FileNotFoundError(
                f"Feast release source does not exist: {source}. "
                "Regenerate feature_repo/release_config.json for this checkout."
            )
        if verify_hash:
            actual = self.sha256(source)
            if actual != self.parquet_sha256:
                raise ValueError(
                    "Feast release source hash does not match release_config.json: "
                    f"expected {self.parquet_sha256}, observed {actual}"
                )
        return source

    def build_objects(self, config_path: str | Path) -> dict[str, object]:
        """Build Feast objects from the explicit release contract."""
        from datetime import timedelta

        # Feast imports this module during registry discovery. Resolve and check
        # existence here, but leave the potentially expensive content-hash proof
        # to tools/verify_feast_release.py.
        source = self.validate_source(config_path, verify_hash=False)
        return FeastFeatureDefinitions.build(
            parquet_path=str(source),
            feature_schema=self.feature_schema,
            entity_name=self.entity_name,
            join_key=self.join_key,
            feature_view_name=self.feature_view_name,
            feature_service_name=self.feature_service_name,
            event_timestamp_column=self.event_timestamp_column,
            created_timestamp_column=self.created_timestamp_column,
            time_to_live=timedelta(days=self.ttl_days),
        )

    def summary(self, config_path: str | Path) -> dict[str, object]:
        return {
            "release_id": self.release_id,
            "feature_schema_version": self.feature_schema_version,
            "feature_count": len(self.feature_schema),
            "feature_view_name": self.feature_view_name,
            "feature_service_name": self.feature_service_name,
            "parquet_path": str(self.resolve_parquet_path(config_path)),
            "parquet_sha256": self.parquet_sha256,
        }
