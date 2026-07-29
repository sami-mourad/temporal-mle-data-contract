"""BentoML handoff for immutable MLflow model releases.

The broader lifelong platform may own the HTTP service and Bento build.  This
adapter proves the narrower cross-repository contract: a specific registered
MLflow model version identified by ``ModelReleaseManifest`` can be imported into
BentoML's model store, loaded, and scored with the release's exact feature
schema.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from .release_contracts import ModelReleaseManifest, PredictionTraceContract


class BentoModelReleaseAdapter:
    """Import and load one immutable MLflow release through BentoML."""

    def __init__(self, *, model_name: str = "synthaml_fraud_detector") -> None:
        self.model_name = model_name

    def import_release(self, manifest: ModelReleaseManifest) -> Any:
        """Import the manifest's immutable MLflow model URI into BentoML."""
        import bentoml.mlflow

        return bentoml.mlflow.import_model(
            self.model_name,
            manifest.mlflow_model_uri,
            labels={
                "release_id": manifest.release_id,
                "feature_schema_version": manifest.feature_schema_version,
                "registered_model_name": manifest.registered_model_name,
                "model_version": str(manifest.model_version),
            },
            metadata={
                "mlflow_run_id": manifest.mlflow_run_id,
                "feature_service_name": manifest.feature_service_name,
                "decision_threshold": manifest.decision_threshold,
                "feature_columns": list(
                    manifest.training_dataset_manifest.feature_columns
                ),
            },
            signatures={"predict": {"batchable": True}},
        )

    @staticmethod
    def load_model(bento_model: str | Any) -> Any:
        """Load the imported MLflow pyfunc model from BentoML's model store."""
        import bentoml.mlflow

        return bentoml.mlflow.load_model(bento_model)

    @staticmethod
    def predict_probability(model: Any, features: pd.DataFrame) -> np.ndarray:
        """Return a one-dimensional positive-class probability vector.

        MLflow sklearn pyfunc models may expose either a 1-D positive-class
        vector or a 2-D probability matrix depending on their configured
        predict function.  The adapter normalizes both representations.
        """
        raw = np.asarray(model.predict(features))
        if raw.ndim == 2:
            if raw.shape[1] < 2:
                return raw[:, 0].astype(float)
            return raw[:, 1].astype(float)
        return raw.astype(float).reshape(-1)

    @classmethod
    def prediction_trace(
        cls,
        *,
        manifest: ModelReleaseManifest,
        model: Any,
        entity_id: int | str,
        evaluation_timestamp: datetime,
        feature_values: Mapping[str, float | int | bool],
    ) -> PredictionTraceContract:
        """Score one feature row and return a fully identified prediction event."""
        ordered_columns = manifest.training_dataset_manifest.feature_columns
        missing = set(ordered_columns) - set(feature_values)
        if missing:
            raise ValueError(
                f"prediction features are missing columns: {sorted(missing)}"
            )
        frame = pd.DataFrame([{name: feature_values[name] for name in ordered_columns}])
        probability = float(cls.predict_probability(model, frame)[0])
        now = datetime.now(timezone.utc)
        if evaluation_timestamp.tzinfo is None:
            evaluation_timestamp = evaluation_timestamp.replace(tzinfo=timezone.utc)
        return PredictionTraceContract(
            sample_id=uuid4().hex,
            entity_id=entity_id,
            evaluation_timestamp=evaluation_timestamp,
            prediction_timestamp=max(now, evaluation_timestamp),
            release_id=manifest.release_id,
            model_version=manifest.model_version,
            feature_schema_version=manifest.feature_schema_version,
            fraud_probability=probability,
            decision_threshold=manifest.decision_threshold,
            decision=probability >= manifest.decision_threshold,
            feature_values=dict(feature_values),
        )
