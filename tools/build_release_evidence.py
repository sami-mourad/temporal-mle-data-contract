"""Build a compact, portable evidence bundle for one tagged local release.

The tool consumes outputs from ``local_complete_platform_demo.py`` plus the
final snapshot and integrity artifact. It validates the release-critical
contracts, removes machine-specific absolute paths, writes small human-readable
summaries, and creates one ZIP suitable for a GitHub Release asset.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PACKAGE_NAMES = (
    "temporal-mle",
    "polars",
    "pandas",
    "pyarrow",
    "feast",
    "mlflow",
    "bentoml",
    "evidently",
    "scikit-learn",
)


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"required release artifact is missing: {path}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(_require(path).read_text())
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _portable_path(value: str, *, repository_root: Path) -> str:
    candidate = Path(value)
    if not candidate.is_absolute():
        return value
    try:
        return candidate.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError:
        return candidate.name


def _sanitize_paths(value: Any, *, repository_root: Path) -> Any:
    if isinstance(value, dict):
        return {
            key: _sanitize_paths(item, repository_root=repository_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _sanitize_paths(item, repository_root=repository_root) for item in value
        ]
    if isinstance(value, str):
        return _portable_path(value, repository_root=repository_root)
    return value


def _read_table(path: Path) -> pd.DataFrame:
    path = _require(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"unsupported table type: {path}")


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().eq("true")


def _installed_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_release_evidence(
    *,
    platform_release_directory: Path,
    feature_snapshot_path: Path,
    snapshot_integrity_path: Path,
    output_directory: Path,
    archive_path: Path,
    release_version: str,
    repository_url: str,
    allow_dirty: bool = False,
) -> dict[str, Path]:
    repository_root = Path.cwd().resolve()
    platform_root = _require(platform_release_directory).resolve()
    feature_snapshot_path = _require(feature_snapshot_path).resolve()
    snapshot_integrity_path = _require(snapshot_integrity_path).resolve()

    source_paths = {
        "complete_manifest": platform_root / "00_complete_platform_demo_manifest.json",
        "feast_manifest": platform_root / "01_feast" / "00_feast_parity_manifest.json",
        "feast_bounded_snapshot": (
            platform_root / "01_feast" / "01_approved_feast_feature_snapshot.parquet"
        ),
        "feast_parity": platform_root
        / "01_feast"
        / "04_feast_offline_online_parity.csv",
        "feature_contract": platform_root
        / "01_feast"
        / "05_model_feature_contract.json",
        "model_release_manifest": (
            platform_root
            / "02_registry_and_release"
            / "release"
            / "model_release_manifest.json"
        ),
        "training_dataset_manifest": (
            platform_root
            / "02_registry_and_release"
            / "release"
            / "training_dataset_manifest.json"
        ),
        "validation_predictions": (
            platform_root
            / "02_registry_and_release"
            / "release"
            / "validation_predictions.parquet"
        ),
        "prediction_events": platform_root / "03_prediction_events.parquet",
        "monitoring_summary": platform_root
        / "04_monitoring"
        / "monitoring_summary.json",
        "drift_report": (
            platform_root / "04_monitoring" / "data_and_feature_drift_report.json"
        ),
        "matured_performance_report": (
            platform_root / "04_monitoring" / "matured_label_performance_report.json"
        ),
    }
    for path in source_paths.values():
        _require(path)

    complete_manifest = _read_json(source_paths["complete_manifest"])
    feast_manifest = _read_json(source_paths["feast_manifest"])
    feature_contract = _read_json(source_paths["feature_contract"])
    model_release_manifest = _read_json(source_paths["model_release_manifest"])
    training_dataset_manifest = _read_json(source_paths["training_dataset_manifest"])
    monitoring_summary = _read_json(source_paths["monitoring_summary"])

    parity = _read_table(source_paths["feast_parity"])
    required_parity_columns = {
        "AlertID",
        "feature_name",
        "offline_value",
        "online_value",
        "absolute_difference",
        "passes_parity",
    }
    missing_parity_columns = required_parity_columns - set(parity.columns)
    if missing_parity_columns:
        raise ValueError(
            f"Feast parity table is missing columns: {sorted(missing_parity_columns)}"
        )
    parity_passes = _bool_series(parity["passes_parity"])
    failed_comparisons = int((~parity_passes).sum())
    if failed_comparisons:
        raise AssertionError(
            f"cannot package a failed Feast release: {failed_comparisons} comparisons failed"
        )
    differences = pd.to_numeric(parity["absolute_difference"], errors="coerce")
    maximum_difference = (
        float(differences.dropna().max()) if differences.notna().any() else 0.0
    )

    model_features = tuple(training_dataset_manifest.get("feature_columns", ()))
    release_training_manifest = model_release_manifest.get(
        "training_dataset_manifest",
        {},
    )
    release_model_features = tuple(release_training_manifest.get("feature_columns", ()))
    complete_manifest_features = tuple(complete_manifest.get("feature_columns", ()))
    feast_manifest_features = tuple(feast_manifest.get("selected_features", ()))
    selected_features = tuple(feature_contract.get("selected_model_features", ()))
    feast_features = tuple(feature_contract.get("feast_published_features", ()))
    registered_features = tuple(feature_contract.get("mlflow_registered_features", ()))
    if not model_features:
        raise ValueError("training dataset manifest does not contain feature_columns")
    if not (
        model_features
        == release_model_features
        == complete_manifest_features
        == feast_manifest_features
        == selected_features
        == feast_features
        == registered_features
    ):
        raise AssertionError(
            "feature-contract mismatch across selected, Feast, and MLflow features"
        )
    if feature_contract.get("exact_order_match") is not True:
        raise AssertionError("feature contract does not record exact_order_match=true")

    parity_feature_names = tuple(dict.fromkeys(parity["feature_name"].astype(str)))
    if set(parity_feature_names) != set(model_features):
        raise AssertionError(
            "Feast parity rows do not cover the exact registered model feature set"
        )
    entity_count = int(parity["AlertID"].nunique())
    expected_comparisons = entity_count * len(model_features)
    if len(parity) != expected_comparisons:
        raise AssertionError(
            "Feast parity row count does not equal entity_count × model_feature_count"
        )
    if parity.duplicated(["AlertID", "feature_name"]).any():
        raise AssertionError("Feast parity contains duplicate entity-feature rows")

    bounded_snapshot = pd.read_parquet(source_paths["feast_bounded_snapshot"])
    bounded_features = tuple(
        column
        for column in bounded_snapshot.columns
        if column not in {"AlertID", "evaluation_timestamp"}
    )
    if bounded_features != model_features:
        raise AssertionError(
            "bounded Feast snapshot features differ from the MLflow training manifest"
        )

    snapshot = pd.read_parquet(feature_snapshot_path)
    metadata_columns = [
        name
        for name in (
            "sample_id",
            "AlertID",
            "evaluation_timestamp",
            "event_anchor_timestamp",
            "label_available_timestamp",
            "final_outcome",
            "feature_schema_version",
        )
        if name in snapshot.columns
    ]
    missing_model_features = set(model_features) - set(snapshot.columns)
    if missing_model_features:
        raise ValueError(
            "feature snapshot is missing registered model features: "
            f"{sorted(missing_model_features)}"
        )
    sample_columns = [*metadata_columns, *model_features]
    snapshot_sample = snapshot.loc[:, sample_columns].head(8).copy()

    integrity = _read_table(snapshot_integrity_path)
    integrity_pass_columns = [
        column
        for column in integrity.columns
        if column.startswith("passes_") or column.endswith("_passed")
    ]
    if not integrity_pass_columns:
        raise ValueError(
            "snapshot integrity table has no recognizable pass/fail column"
        )
    integrity_passed = all(
        _bool_series(integrity[column]).all() for column in integrity_pass_columns
    )
    if not integrity_passed:
        raise AssertionError("cannot package a release whose snapshot integrity failed")

    prediction_events = pd.read_parquet(source_paths["prediction_events"])
    validation_predictions = pd.read_parquet(source_paths["validation_predictions"])

    git_commit = _git_value("rev-parse", "HEAD")
    git_branch = _git_value("rev-parse", "--abbrev-ref", "HEAD")
    git_status = _git_value("status", "--porcelain")
    if git_status is not None and git_status and not allow_dirty:
        raise RuntimeError(
            "Git worktree is dirty. Commit the release patch first or pass --allow-dirty."
        )

    if output_directory.exists():
        shutil.rmtree(output_directory)
    output_directory.mkdir(parents=True)

    _write_json(
        output_directory / "00_complete_platform_demo_manifest.json",
        _sanitize_paths(complete_manifest, repository_root=repository_root),
    )
    _write_json(
        output_directory / "01_feast_parity_manifest.json",
        _sanitize_paths(feast_manifest, repository_root=repository_root),
    )
    _write_json(
        output_directory / "02_model_feature_contract.json",
        feature_contract,
    )
    _write_json(
        output_directory / "03_model_release_manifest.json",
        model_release_manifest,
    )
    _write_json(
        output_directory / "04_training_dataset_manifest.json",
        training_dataset_manifest,
    )
    _write_json(
        output_directory / "05_monitoring_summary.json",
        monitoring_summary,
    )
    shutil.copy2(
        source_paths["drift_report"],
        output_directory / "06_data_and_feature_drift_report.json",
    )
    shutil.copy2(
        source_paths["matured_performance_report"],
        output_directory / "07_matured_label_performance_report.json",
    )

    parity.to_csv(output_directory / "08_feast_offline_online_parity.csv", index=False)
    integrity.to_csv(output_directory / "09_final_snapshot_integrity.csv", index=False)
    snapshot_sample.to_csv(
        output_directory / "10_final_feature_snapshot_sample.csv",
        index=False,
    )
    prediction_sample_columns = [
        name
        for name in (
            "sample_id",
            "AlertID",
            "evaluation_timestamp",
            "prediction_timestamp",
            "fraud_probability",
            "decision_threshold",
            "decision",
            "release_id",
            "model_version",
            "feature_schema_version",
        )
        if name in prediction_events.columns
    ]
    prediction_events.loc[:, prediction_sample_columns].head(8).to_csv(
        output_directory / "11_prediction_events_sample.csv",
        index=False,
    )
    validation_predictions.to_parquet(
        output_directory / "12_validation_predictions.parquet",
        index=False,
    )

    environment = {
        "generated_timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "repository_url": repository_url,
        "release_version": release_version,
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_worktree_clean": (git_status == "" if git_status is not None else None),
        "packages": _installed_versions(),
    }
    _write_json(output_directory / "13_environment.json", environment)

    release_summary = {
        "release_version": release_version,
        "repository_url": repository_url,
        "git_commit": git_commit,
        "release_scope": "bounded_local_reference",
        "feature_snapshot": _portable_path(
            str(feature_snapshot_path), repository_root=repository_root
        ),
        "snapshot_rows": len(snapshot),
        "snapshot_columns": len(snapshot.columns),
        "snapshot_integrity_passed": integrity_passed,
        "feature_view_name": feature_contract.get("feature_view_name"),
        "feature_service_name": feature_contract.get("feature_service_name"),
        "model_feature_count": len(model_features),
        "model_features": list(model_features),
        "feature_contract_exact_order_match": True,
        "feast_entity_count": entity_count,
        "feast_comparison_count": len(parity),
        "feast_failed_comparison_count": failed_comparisons,
        "feast_maximum_absolute_difference": maximum_difference,
        "feast_parity_passed": True,
        "registered_model_name": model_release_manifest.get("registered_model_name"),
        "model_version": model_release_manifest.get("model_version"),
        "release_id": model_release_manifest.get("release_id"),
        "prediction_event_count": len(prediction_events),
        "validation_prediction_count": len(validation_predictions),
        "claims": [
            "point-in-time-safe temporal feature snapshot",
            "exact model-feature publication through Feast",
            "historical/online retrieval parity",
            "local MLflow registration and immutable release manifest",
            "BentoML model import and prediction identity",
            "delayed-label-aware Evidently report generation",
        ],
        "non_claims": [
            "production throughput or high availability",
            "independent batch-versus-streaming feature computation parity",
            "validated AML model quality from the bounded smoke population",
            "cloud deployment or production HTTP serving",
        ],
    }
    _write_json(output_directory / "14_release_summary.json", release_summary)

    readme = f"""# Temporal MLE Data Contract v{release_version} — Release Evidence

This compact bundle was generated from one clean bounded local release journey.
It is intended as review evidence, not as a replacement for the source repository.

## Acceptance results

- Final snapshot integrity: **passed**
- Exact Feast/MLflow model-feature contract: **passed**
- Feast historical/online comparisons: **{len(parity)} passed, 0 failed**
- Maximum Feast absolute difference: **{maximum_difference}**
- Prediction events: **{len(prediction_events)}**

## Scope

The bundle proves temporal snapshot integrity, exact model-feature publication,
Feast retrieval parity, and local SDK contract compatibility across MLflow,
BentoML, and Evidently. It does not claim production throughput, distributed
availability, model-quality validation, or independent streaming computation.

See `14_release_summary.json` for the machine-readable summary.
"""
    (output_directory / "README.md").write_text(readme)

    checksum_lines = []
    for path in sorted(output_directory.iterdir(), key=lambda item: item.name):
        if path.name == "SHA256SUMS.txt" or not path.is_file():
            continue
        checksum_lines.append(f"{_sha256(path)}  {path.name}")
    (output_directory / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n")

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists():
        archive_path.unlink()
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(output_directory.iterdir(), key=lambda item: item.name):
            archive.write(path, arcname=f"{output_directory.name}/{path.name}")

    return {
        "evidence_directory": output_directory,
        "release_summary": output_directory / "14_release_summary.json",
        "checksums": output_directory / "SHA256SUMS.txt",
        "archive": archive_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform-release-directory", type=Path, required=True)
    parser.add_argument("--feature-snapshot", type=Path, required=True)
    parser.add_argument("--snapshot-integrity", type=Path, required=True)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("dist/release-evidence-v4.0.0"),
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("dist/temporal-mle-v4.0.0-release-evidence.zip"),
    )
    parser.add_argument("--release-version", default="4.0.0")
    parser.add_argument(
        "--repository-url",
        default="https://github.com/sami-mourad/temporal-mle-data-contract",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow packaging from an uncommitted worktree (not recommended).",
    )
    args = parser.parse_args()
    outputs = build_release_evidence(
        platform_release_directory=args.platform_release_directory,
        feature_snapshot_path=args.feature_snapshot,
        snapshot_integrity_path=args.snapshot_integrity,
        output_directory=args.output_directory,
        archive_path=args.archive,
        release_version=args.release_version,
        repository_url=args.repository_url,
        allow_dirty=args.allow_dirty,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
