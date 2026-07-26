"""Executable local MLflow tracking, registry, alias, and load contract."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("sklearn")

from temporal_mle.platform_integration import MLflowLocalRegistryTrainer


def _training_table() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for index in range(80):
        amount = float((index % 11) - 5)
        count = float(1 + index % 7)
        interarrival_mean = float(60 + (index % 5) * 30)
        label = int((amount > 1 and count >= 4) or interarrival_mean > 150)
        rows.append(
            {
                "AlertID": index + 1,
                "evaluation_timestamp": start + timedelta(hours=index),
                "transaction_count": count,
                "absolute_transaction_amount_flow": abs(amount) * count,
                "interarrival_time_mean_seconds": interarrival_mean,
                "label": label,
            }
        )
    return pd.DataFrame(rows)


def test_mlflow_registered_model_alias_and_release_manifest(tmp_path: Path) -> None:
    database = tmp_path / "mlflow.db"
    trainer = MLflowLocalRegistryTrainer(
        tracking_uri=f"sqlite:///{database}",
        artifact_root=tmp_path / "artifacts",
        registered_model_name="synthaml_fraud_detector_test",
    )
    table = _training_table()
    result = trainer.train_register_release(
        training_table=table,
        feature_columns=(
            "transaction_count",
            "absolute_transaction_amount_flow",
            "interarrival_time_mean_seconds",
        ),
        target_column="label",
        feature_schema_version="temporal_feature_schema_v3_1",
        feature_service_name="aml_temporal_detection_service_v3_1",
        output_directory=tmp_path / "release",
        promote_to_champion=True,
        code_revision="test-revision",
    )

    manifest = result.release_manifest
    assert manifest.model_version >= 1
    assert manifest.champion_alias == "champion"
    assert result.release_manifest_path.exists()
    assert (tmp_path / "release" / "validation_predictions.parquet").exists()
    assert set(result.predictions["decision"].unique()) <= {True, False}
    assert result.predictions["fraud_probability"].between(0.0, 1.0).all()

    candidate = trainer.load_registered_model(alias_or_version="candidate")
    champion = trainer.load_registered_model(alias_or_version="champion")
    sample = table.loc[
        :2,
        [
            "transaction_count",
            "absolute_transaction_amount_flow",
            "interarrival_time_mean_seconds",
        ],
    ]
    candidate_prediction = np.asarray(candidate.predict(sample))
    champion_prediction = np.asarray(champion.predict(sample))
    assert np.allclose(candidate_prediction, champion_prediction)
