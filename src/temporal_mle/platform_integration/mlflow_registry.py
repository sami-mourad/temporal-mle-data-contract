"""Narrow local MLflow training and registry lifecycle for the demo scaffold.

This module is intentionally not a general AutoML framework.  It proves the
minimum production-shaped model lifecycle consumed by the lifelong platform:

* deterministic feature/target validation;
* a time-ordered holdout when an evaluation timestamp is available;
* model, signature, parameters, metrics, and dataset manifest logging;
* registered model creation;
* explicit candidate/champion aliases; and
* an immutable release manifest for BentoML or another serving authority.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from .release_contracts import ModelReleaseManifest, TrainingDatasetManifest


@dataclass(frozen=True)
class TrainedModelResult:
    """Bounded result returned after one registered training run."""

    release_manifest: ModelReleaseManifest
    release_manifest_path: Path
    predictions: pd.DataFrame


class MLflowLocalRegistryTrainer:
    """Train one deterministic sklearn classifier and register it in MLflow."""

    def __init__(
        self,
        *,
        tracking_uri: str,
        artifact_root: str | Path,
        experiment_name: str = "temporal_mle_demo",
        registered_model_name: str = "synthaml_fraud_detector",
    ) -> None:
        import mlflow
        from mlflow.tracking import MlflowClient

        self.tracking_uri = tracking_uri
        self.artifact_root = Path(artifact_root).resolve()
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.registered_model_name = registered_model_name
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri)
        existing = self.client.get_experiment_by_name(experiment_name)
        if existing is None:
            self.experiment_id = self.client.create_experiment(
                experiment_name,
                artifact_location=self.artifact_root.as_uri(),
            )
        else:
            self.experiment_id = existing.experiment_id

    @staticmethod
    def _frame_content_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
        serialized = pd.util.hash_pandas_object(
            frame.loc[:, list(columns)],
            index=True,
        ).values.tobytes()
        return hashlib.sha256(serialized).hexdigest()

    @staticmethod
    def _validate_training_frame(
        frame: pd.DataFrame,
        *,
        feature_columns: Sequence[str],
        target_column: str,
        timestamp_column: str | None,
    ) -> None:
        missing = set(feature_columns) | {target_column}
        if timestamp_column:
            missing.add(timestamp_column)
        missing -= set(frame.columns)
        if missing:
            raise ValueError(f"training table is missing columns: {sorted(missing)}")
        if not feature_columns:
            raise ValueError("feature_columns cannot be empty")
        if frame.empty:
            raise ValueError("training table cannot be empty")
        if frame[target_column].isna().any():
            raise ValueError("target column cannot contain nulls")
        if frame[target_column].nunique() < 2:
            raise ValueError("target column must contain at least two classes")
        feature_frame = frame.loc[:, list(feature_columns)]
        if feature_frame.isna().any().any():
            raise ValueError("model feature columns cannot contain nulls")
        unsupported = [
            name
            for name in feature_columns
            if not pd.api.types.is_numeric_dtype(feature_frame[name])
            and not pd.api.types.is_bool_dtype(feature_frame[name])
        ]
        if unsupported:
            raise ValueError(
                f"only numeric/bool model features are supported: {unsupported}"
            )
        if timestamp_column and not pd.api.types.is_datetime64_any_dtype(
            frame[timestamp_column]
        ):
            raise ValueError("timestamp_column must be a pandas datetime dtype")

    @staticmethod
    def _time_ordered_split(
        frame: pd.DataFrame,
        *,
        target_column: str,
        timestamp_column: str | None,
        validation_fraction: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return a strict prefix/suffix split with both classes in training.

        The split boundary may move later than the requested fraction when the
        earlier prefix does not yet contain every target class.  Rows are never
        moved individually across the boundary, so every training timestamp
        remains earlier than or equal to every validation timestamp.
        """
        if not 0.1 <= validation_fraction <= 0.5:
            raise ValueError("validation_fraction must be between 0.1 and 0.5")
        ordered = (
            frame.sort_values(timestamp_column, kind="stable")
            if timestamp_column
            else frame.sort_index(kind="stable")
        ).reset_index(drop=True)
        if len(ordered) < 2:
            raise ValueError("at least two rows are required for a holdout split")
        all_classes = set(ordered[target_column].tolist())
        desired = max(
            1,
            min(len(ordered) - 1, int(len(ordered) * (1 - validation_fraction))),
        )
        split_at = next(
            (
                index
                for index in range(desired, len(ordered))
                if set(ordered.iloc[:index][target_column].tolist()) == all_classes
                and index < len(ordered)
            ),
            None,
        )
        if split_at is None:
            raise ValueError(
                "no strict time-ordered holdout leaves every class in training"
            )
        train = ordered.iloc[:split_at].copy()
        validation = ordered.iloc[split_at:].copy()
        if train.empty or validation.empty:
            raise ValueError(
                "training and validation partitions must both be non-empty"
            )
        return train, validation

    def train_register_release(
        self,
        *,
        training_table: pd.DataFrame,
        feature_columns: Sequence[str],
        target_column: str,
        feature_schema_version: str,
        feature_service_name: str,
        output_directory: str | Path,
        entity_column: str = "AlertID",
        evaluation_timestamp_column: str | None = "evaluation_timestamp",
        decision_threshold: float = 0.5,
        validation_fraction: float = 0.25,
        candidate_alias: str = "candidate",
        promote_to_champion: bool = False,
        code_revision: str | None = None,
        run_tags: Mapping[str, str] | None = None,
        model_parameters: Mapping[str, Any] | None = None,
    ) -> TrainedModelResult:
        """Train, log, register, alias, and emit one immutable release manifest."""
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            brier_score_loss,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        if not 0.0 <= decision_threshold <= 1.0:
            raise ValueError("decision_threshold must be in [0, 1]")
        feature_columns = tuple(feature_columns)
        self._validate_training_frame(
            training_table,
            feature_columns=feature_columns,
            target_column=target_column,
            timestamp_column=evaluation_timestamp_column,
        )

        ordered = (
            training_table.sort_values(evaluation_timestamp_column, kind="stable")
            if evaluation_timestamp_column
            else training_table.sort_index(kind="stable")
        ).reset_index(drop=True)
        train, validation = self._time_ordered_split(
            ordered,
            target_column=target_column,
            timestamp_column=evaluation_timestamp_column,
            validation_fraction=validation_fraction,
        )

        x_train = train.loc[:, feature_columns].astype(float)
        y_train = train[target_column].astype(int)
        x_validation = validation.loc[:, feature_columns].astype(float)
        y_validation = validation[target_column].astype(int)

        parameters = {
            "max_iter": 500,
            "class_weight": "balanced",
            "random_state": 42,
            "solver": "liblinear",
        }
        parameters.update(dict(model_parameters or {}))
        model = LogisticRegression(**parameters)
        model.fit(x_train, y_train)
        validation_probability = model.predict_proba(x_validation)[:, 1]
        validation_decision = validation_probability >= float(decision_threshold)

        metrics: dict[str, float] = {
            "validation_accuracy": float(
                accuracy_score(y_validation, validation_decision)
            ),
            "validation_precision": float(
                precision_score(y_validation, validation_decision, zero_division=0)
            ),
            "validation_recall": float(
                recall_score(y_validation, validation_decision, zero_division=0)
            ),
            "validation_f1": float(
                f1_score(y_validation, validation_decision, zero_division=0)
            ),
            "validation_brier_score": float(
                brier_score_loss(y_validation, validation_probability)
            ),
            "training_rows": float(len(train)),
            "validation_rows": float(len(validation)),
            "positive_training_rows": float(y_train.sum()),
            "positive_validation_rows": float(y_validation.sum()),
        }
        if y_validation.nunique() == 2:
            metrics["validation_roc_auc"] = float(
                roc_auc_score(y_validation, validation_probability)
            )
            metrics["validation_average_precision"] = float(
                average_precision_score(y_validation, validation_probability)
            )

        output = Path(output_directory)
        output.mkdir(parents=True, exist_ok=True)
        dataset_hash = self._frame_content_hash(
            ordered,
            [
                *([entity_column] if entity_column in ordered.columns else []),
                *(
                    [evaluation_timestamp_column]
                    if evaluation_timestamp_column
                    and evaluation_timestamp_column in ordered.columns
                    else []
                ),
                *feature_columns,
                target_column,
            ],
        )
        dataset_manifest = TrainingDatasetManifest(
            dataset_uri="in_memory://training_table",
            row_count=len(ordered),
            feature_count=len(feature_columns),
            feature_columns=feature_columns,
            target_column=target_column,
            entity_column=entity_column,
            evaluation_timestamp_column=(evaluation_timestamp_column or "not_provided"),
            feature_schema_version=feature_schema_version,
            split_policy=(
                f"time_ordered_tail_{validation_fraction:.3f}"
                if evaluation_timestamp_column
                else f"stable_index_tail_{validation_fraction:.3f}"
            ),
            content_sha256=dataset_hash,
        )
        dataset_manifest_path = output / "training_dataset_manifest.json"
        dataset_manifest_path.write_text(dataset_manifest.model_dump_json(indent=2))

        mlflow.set_tracking_uri(self.tracking_uri)
        tags = {
            "feature_schema_version": feature_schema_version,
            "feature_service_name": feature_service_name,
            "temporal_contract": "event_anchor_delayed_supervision_v3_1",
            **dict(run_tags or {}),
        }
        with mlflow.start_run(experiment_id=self.experiment_id, tags=tags) as run:
            mlflow.log_params(
                {
                    **parameters,
                    "decision_threshold": decision_threshold,
                    "validation_fraction": validation_fraction,
                    "feature_count": len(feature_columns),
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_text(
                json.dumps(list(feature_columns), indent=2), "feature_columns.json"
            )
            mlflow.log_artifact(str(dataset_manifest_path), artifact_path="manifests")
            signature = infer_signature(x_train, model.predict_proba(x_train))
            mlflow.sklearn.log_model(
                sk_model=model,
                name="classifier",
                signature=signature,
                input_example=x_train.head(min(3, len(x_train))),
                registered_model_name=self.registered_model_name,
                pyfunc_predict_fn="predict_proba",
                metadata={
                    "feature_schema_version": feature_schema_version,
                    "feature_service_name": feature_service_name,
                },
            )
            run_id = run.info.run_id

        versions = self.client.search_model_versions(
            f"name='{self.registered_model_name}'",
            order_by=["version_number DESC"],
        )
        registered_version = next(
            version for version in versions if version.run_id == run_id
        )
        version_number = int(registered_version.version)
        self.client.set_registered_model_alias(
            self.registered_model_name,
            candidate_alias,
            str(version_number),
        )
        champion_alias = None
        if promote_to_champion:
            champion_alias = "champion"
            self.client.set_registered_model_alias(
                self.registered_model_name,
                champion_alias,
                str(version_number),
            )

        release = ModelReleaseManifest(
            release_id=f"temporal-demo-{uuid4().hex[:12]}",
            registered_model_name=self.registered_model_name,
            model_version=version_number,
            mlflow_run_id=run_id,
            mlflow_model_uri=f"models:/{self.registered_model_name}/{version_number}",
            candidate_alias=candidate_alias,
            champion_alias=champion_alias,
            feature_service_name=feature_service_name,
            feature_schema_version=feature_schema_version,
            decision_threshold=decision_threshold,
            training_dataset_manifest=dataset_manifest,
            code_revision=code_revision,
            metrics=metrics,
            tags=tags,
        )
        release_path = release.write_json(output / "model_release_manifest.json")
        predictions = validation.loc[
            :,
            [
                *([entity_column] if entity_column in validation.columns else []),
                *(
                    [evaluation_timestamp_column]
                    if evaluation_timestamp_column
                    and evaluation_timestamp_column in validation.columns
                    else []
                ),
                target_column,
            ],
        ].copy()
        predictions["fraud_probability"] = validation_probability
        predictions["decision_threshold"] = decision_threshold
        predictions["decision"] = validation_decision
        predictions["model_version"] = version_number
        predictions["release_id"] = release.release_id
        predictions.to_parquet(output / "validation_predictions.parquet", index=False)
        return TrainedModelResult(
            release_manifest=release,
            release_manifest_path=release_path,
            predictions=predictions,
        )

    def load_registered_model(self, *, alias_or_version: str = "candidate") -> Any:
        """Load a model by immutable version or explicit registry alias."""
        import mlflow.pyfunc

        reference = (
            f"models:/{self.registered_model_name}/{alias_or_version}"
            if str(alias_or_version).isdigit()
            else f"models:/{self.registered_model_name}@{alias_or_version}"
        )
        return mlflow.pyfunc.load_model(reference)
