"""Dependency-light tests for release-specific Feast repository construction."""

from __future__ import annotations

from pathlib import Path

import pytest

from temporal_mle import FeastRepositoryReleaseConfig


def _config(source: Path) -> FeastRepositoryReleaseConfig:
    return FeastRepositoryReleaseConfig(
        release_id="demo-v1",
        parquet_path=source.name,
        parquet_sha256=FeastRepositoryReleaseConfig.sha256(source),
        feature_schema_version="temporal_feature_schema_v3_1",
        feature_schema={
            "transaction_count": "FLOAT64",
            "reference_available": "BOOL",
        },
    )


def test_release_config_resolves_relative_to_json_not_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "feature_repo"
    repository.mkdir()
    source = repository / "features.parquet"
    source.write_bytes(b"approved-feature-release")
    config_path = repository / "release_config.json"
    _config(source).write_json(config_path)

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    loaded = FeastRepositoryReleaseConfig.read_json(config_path)
    assert loaded.validate_source(config_path) == source.resolve()


def test_release_config_detects_mutated_source(tmp_path: Path) -> None:
    source = tmp_path / "features.parquet"
    source.write_bytes(b"release-a")
    config_path = tmp_path / "release_config.json"
    _config(source).write_json(config_path)
    source.write_bytes(b"release-b")

    loaded = FeastRepositoryReleaseConfig.read_json(config_path)
    with pytest.raises(ValueError, match="hash does not match"):
        loaded.validate_source(config_path)


def test_release_config_requires_at_least_one_feature(tmp_path: Path) -> None:
    source = tmp_path / "features.parquet"
    source.write_bytes(b"x")
    with pytest.raises(ValueError, match="feature_schema cannot be empty"):
        FeastRepositoryReleaseConfig(
            release_id="demo-v1",
            parquet_path=source.name,
            parquet_sha256=FeastRepositoryReleaseConfig.sha256(source),
            feature_schema_version="temporal_feature_schema_v3_1",
            feature_schema={},
        )
