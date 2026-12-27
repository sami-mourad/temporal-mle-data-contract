"""Register one temporal feature classifier and publish a release manifest."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from temporal_mle.platform_integration import MLflowLocalRegistryTrainer
from temporal_mle.platform_integration.evidence import utc_instant


def run_demo(
    *,
    training_table_path: Path,
    output_directory: Path,
    feature_columns: tuple[str, ...],
    target_column: str,
    label_maturity_cutoff: datetime,
    feature_schema_version: str,
    feature_service_name: str,
) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(training_table_path)
    trainer = MLflowLocalRegistryTrainer(
        tracking_uri=f"sqlite:///{(output_directory / 'mlflow.db').resolve()}",
        artifact_root=output_directory / "mlflow_artifacts",
    )
    result = trainer.train_register_release(
        training_table=table,
        feature_columns=feature_columns,
        target_column=target_column,
        feature_schema_version=feature_schema_version,
        feature_service_name=feature_service_name,
        output_directory=output_directory / "release",
        label_maturity_cutoff=label_maturity_cutoff,
    )
    return result.release_manifest_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-table", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--feature", action="append", dest="features", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--maturity-cutoff", type=utc_instant, required=True)
    parser.add_argument("--feature-schema-version", default="v3_1")
    parser.add_argument(
        "--feature-service-name",
        default="aml_temporal_detection_service_v3_1",
    )
    args = parser.parse_args()
    path = run_demo(
        training_table_path=args.training_table,
        output_directory=args.output_directory,
        feature_columns=tuple(args.features),
        target_column=args.target,
        label_maturity_cutoff=args.maturity_cutoff,
        feature_schema_version=args.feature_schema_version,
        feature_service_name=args.feature_service_name,
    )
    print(path)


if __name__ == "__main__":
    main()
