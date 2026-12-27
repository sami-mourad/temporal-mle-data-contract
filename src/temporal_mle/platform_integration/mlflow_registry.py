"""Narrow local MLflow training and registry lifecycle for the demo scaffold.

This module is intentionally not a general AutoML framework.  It proves the
minimum production-shaped model lifecycle consumed by the lifelong platform:

* deterministic feature/target validation;
* a chronological holdout with explicit label availability and review cutoff;
* model, signature, parameters, metrics, and dataset manifest logging;
* immutable candidate registration without alias writes; and
* an immutable release manifest for BentoML or another serving authority.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from .evidence import utc_instant, utc_series, validate_numeric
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
        self._client = MlflowClient(tracking_uri=tracking_uri)
        existing = self._client.get_experiment_by_name(experiment_name)
        if existing is None:
            self.experiment_id = self._client.create_experiment(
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
        timestamp_column: str,
    ) -> None:
        missing = (set(feature_columns) | {target_column, timestamp_column}) - set(
            frame.columns
        )
        if missing:
            raise ValueError(f"training table is missing columns: {sorted(missing)}")
        if not frame.columns.is_unique or frame.empty:
            raise ValueError("training requires rows and unique column names")
        if not feature_columns or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("feature_columns must be nonempty and unique")
        if {
            target_column,
            timestamp_column,
            "label_value",
            "final_outcome",
        }.intersection(feature_columns):
            raise ValueError("outcome or evaluation clock cannot be a model feature")
        for name in feature_columns:
            validate_numeric(frame[name])
        utc_series(frame[timestamp_column])

    @staticmethod
    def _time_ordered_split(
        frame: pd.DataFrame,
        *,
        target_column: str,
        timestamp_column: str,
        validation_fraction: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Freeze the validation suffix before observing any outcomes.

        All rows tied at the requested boundary enter validation. Fitting
        eligibility and class support are checked only *after* this cut.
        """
        del target_column
        if (
            type(validation_fraction) not in (int, float)
            or not 0.1 <= validation_fraction <= 0.5
        ):
            raise ValueError("validation_fraction must be between 0.1 and 0.5")
        if len(frame) < 2:
            raise ValueError("at least two rows are required for a holdout split")
        ordered = frame.copy()
        ordered[timestamp_column] = utc_series(ordered[timestamp_column])
        ordered = ordered.sort_values(timestamp_column, kind="stable").reset_index(
            drop=True
        )
        desired = max(1, int(len(ordered) * (1 - validation_fraction)))
        first_validation = ordered[timestamp_column].iloc[desired]
        prefix = ordered[timestamp_column] < first_validation
        if not prefix.any():
            raise ValueError("no strict time-ordered holdout before the tied boundary")
        return ordered.loc[prefix].copy(), ordered.loc[~prefix].copy()

    @classmethod
    def _mature_partitions(
        cls,
        frame: pd.DataFrame,
        *,
        target_column: str,
        timestamp_column: str,
        entity_column: str,
        label_available_timestamp_column: str,
        label_maturity_cutoff: datetime,
        validation_fraction: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, int]:
        cutoff = utc_instant(label_maturity_cutoff)
        if entity_column not in frame or label_available_timestamp_column not in frame:
            raise ValueError("entity and label availability columns are required")
        if (
            len(
                {
                    entity_column,
                    target_column,
                    timestamp_column,
                    label_available_timestamp_column,
                }
            )
            != 4
        ):
            raise ValueError(
                "entity, target, evaluation and availability columns must be distinct"
            )
        frame = frame.copy()
        frame[timestamp_column] = utc_series(frame[timestamp_column])
        if (
            frame[entity_column].isna().any()
            or frame.duplicated([entity_column, timestamp_column]).any()
        ):
            raise ValueError(
                "entity and evaluation timestamp must identify a unique case"
            )
        if (frame[timestamp_column] > cutoff).any():
            raise ValueError("evaluation timestamp is after the review cutoff")
        frame[label_available_timestamp_column] = utc_series(
            frame[label_available_timestamp_column], allow_pending=True
        )
        if (frame[label_available_timestamp_column] < frame[timestamp_column]).any():
            raise ValueError("label availability precedes evaluation")
        train, validation = cls._time_ordered_split(
            frame.sort_values([timestamp_column, entity_column]),
            target_column=target_column,
            timestamp_column=timestamp_column,
            validation_fraction=validation_fraction,
        )
        fit_cutoff = train[timestamp_column].max()
        eligible = train[label_available_timestamp_column] <= fit_cutoff
        pending = int((~eligible).sum())
        train = train.loc[eligible].copy()
        if not (validation[label_available_timestamp_column] <= cutoff).all():
            raise ValueError("hold: validation cohort has pending outcomes")
        for name, partition in (("training", train), ("validation", validation)):
            labels = partition[target_column]
            validate_numeric(labels)
            if not labels.isin([0, 1]).all():
                raise ValueError(f"{name} target must be binary 0 or 1")
            if labels.nunique() != 2:
                raise ValueError(f"hold: {name} needs both classes at the frozen cut")
        return train, validation, fit_cutoff, pending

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
        evaluation_timestamp_column: str = "evaluation_timestamp",
        label_available_timestamp_column: str = "label_available_timestamp",
        label_maturity_cutoff: datetime,
        decision_threshold: float = 0.5,
        validation_fraction: float = 0.25,
        code_revision: str | None = None,
        run_tags: Mapping[str, str] | None = None,
        model_parameters: Mapping[str, Any] | None = None,
    ) -> TrainedModelResult:
        """Register a versioned candidate only. An independent owner controls activation."""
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

        if (
            type(decision_threshold) not in (int, float)
            or not 0.0 <= decision_threshold <= 1.0
        ):
            raise ValueError("decision_threshold must be in [0, 1]")
        feature_columns = tuple(feature_columns)
        if {entity_column, label_available_timestamp_column}.intersection(
            feature_columns
        ):
            raise ValueError("entity and availability columns cannot be features")
        self._validate_training_frame(
            training_table,
            feature_columns=feature_columns,
            target_column=target_column,
            timestamp_column=evaluation_timestamp_column,
        )

        train, validation, fit_cutoff, pending = self._mature_partitions(
            training_table,
            target_column=target_column,
            entity_column=entity_column,
            timestamp_column=evaluation_timestamp_column,
            validation_fraction=validation_fraction,
            label_available_timestamp_column=label_available_timestamp_column,
            label_maturity_cutoff=label_maturity_cutoff,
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
        if (
            not np.isfinite(validation_probability).all()
            or not ((validation_probability >= 0) & (validation_probability <= 1)).all()
        ):
            raise ValueError(
                "computed validation probabilities must be finite and in [0, 1]"
            )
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

        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("computed validation metrics must be finite")
        output = Path(output_directory)
        output.mkdir(parents=True, exist_ok=True)
        observed = pd.concat([train, validation], ignore_index=True)
        dataset_hash = self._frame_content_hash(
            observed,
            [
                entity_column,
                evaluation_timestamp_column,
                label_available_timestamp_column,
                *feature_columns,
                target_column,
            ],
        )
        dataset_manifest = TrainingDatasetManifest(
            dataset_uri="in_memory://training_table",
            row_count=len(observed),
            feature_count=len(feature_columns),
            feature_columns=feature_columns,
            target_column=target_column,
            entity_column=entity_column,
            evaluation_timestamp_column=evaluation_timestamp_column,
            feature_schema_version=feature_schema_version,
            split_policy=f"time_ordered_tail_{validation_fraction:.3f}_ties_in_validation",
            label_maturity_cutoff=fit_cutoff.to_pydatetime(),
            content_sha256=dataset_hash,
        )
        dataset_manifest_path = output / "training_dataset_manifest.json"
        with dataset_manifest_path.open("x", encoding="utf-8") as stream:
            stream.write(dataset_manifest.model_dump_json(indent=2))

        mlflow.set_tracking_uri(self.tracking_uri)
        tags = {
            **dict(run_tags or {}),
            "aliases_published": "false",
            "pending_training_rows": str(pending),
            "label_available_timestamp_column": label_available_timestamp_column,
            "review_cutoff": utc_instant(label_maturity_cutoff).isoformat(),
            "feature_schema_version": feature_schema_version,
            "feature_service_name": feature_service_name,
            "temporal_contract": "event_anchor_delayed_supervision_v3_1",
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

        versions = self._client.search_model_versions(
            f"name='{self.registered_model_name}'",
            order_by=["version_number DESC"],
        )
        registered_version = next(
            version for version in versions if version.run_id == run_id
        )
        version_number = int(registered_version.version)
        release = ModelReleaseManifest(
            release_id=f"temporal-demo-{uuid4().hex[:12]}",
            registered_model_name=self.registered_model_name,
            model_version=version_number,
            mlflow_run_id=run_id,
            mlflow_model_uri=f"models:/{self.registered_model_name}/{version_number}",
            feature_service_name=feature_service_name,
            feature_schema_version=feature_schema_version,
            decision_threshold=decision_threshold,
            training_dataset_manifest=dataset_manifest,
            code_revision=code_revision,
            metrics=metrics,
            tags=tags,
        )
        predictions = validation.loc[
            :,
            [
                entity_column,
                evaluation_timestamp_column,
                label_available_timestamp_column,
                target_column,
            ],
        ].copy()
        predictions["fraud_probability"] = validation_probability
        predictions["decision_threshold"] = decision_threshold
        predictions["decision"] = validation_decision
        predictions["model_version"] = version_number
        predictions["release_id"] = release.release_id
        predictions.to_parquet(output / "validation_predictions.parquet", index=False)
        # Only complete candidates have a serialized manifest.
        release_path = release.write_json(output / "model_release_manifest.json")
        return TrainedModelResult(
            release_manifest=release,
            release_manifest_path=release_path,
            predictions=predictions,
        )

    def load_registered_model(self, *, alias_or_version: str) -> Any:
        """Load a model by immutable version or explicit registry alias."""
        import mlflow.pyfunc

        reference = (
            f"models:/{self.registered_model_name}/{alias_or_version}"
            if str(alias_or_version).isdigit()
            else f"models:/{self.registered_model_name}@{alias_or_version}"
        )
        return mlflow.pyfunc.load_model(reference)
