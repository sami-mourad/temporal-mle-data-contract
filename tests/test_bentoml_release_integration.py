"""Executable immutable MLflow-to-Bento model handoff contract."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("sklearn")
pytest.importorskip("bentoml")

from temporal_mle.platform_integration import (
    BentoModelReleaseAdapter,
    MLflowLocalRegistryTrainer,
)


def _table() -> pd.DataFrame:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for index in range(60):
        count = float(1 + index % 6)
        flow = float((index % 13) - 6)
        acceleration = float((index % 7) - 3)
        interarrival_mean = float(60 + (index % 5) * 30)
        rows.append(
            {
                "AlertID": index + 1,
                "evaluation_timestamp": start + timedelta(hours=index),
                "label_available_timestamp": start + timedelta(hours=index + 2),
                "transaction_count": count,
                "absolute_transaction_amount_flow": abs(flow) * count,
                "interarrival_time_mean_seconds": interarrival_mean,
                "label": int((count >= 4 and abs(flow) >= 3) or acceleration >= 2),
            }
        )
    return pd.DataFrame(rows)


def test_mlflow_release_imports_and_scores_through_bentoml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BENTOML_HOME", str(tmp_path / "bentoml_home"))
    trainer = MLflowLocalRegistryTrainer(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_root=tmp_path / "artifacts",
        registered_model_name="synthaml_bento_handoff_test",
    )
    table = _table()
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
        label_maturity_cutoff=datetime(2025, 2, 1, tzinfo=timezone.utc),
    )

    adapter = BentoModelReleaseAdapter(model_name="synthaml_bento_handoff_test")
    imported = adapter.import_release(result.release_manifest)
    loaded = adapter.load_model(imported)
    sample = table.loc[
        :3,
        [
            "transaction_count",
            "absolute_transaction_amount_flow",
            "interarrival_time_mean_seconds",
        ],
    ]
    bento_probability = adapter.predict_probability(loaded, sample)
    mlflow_probability = np.asarray(
        trainer.load_registered_model(
            alias_or_version=str(result.release_manifest.model_version)
        ).predict(sample)
    )
    if mlflow_probability.ndim == 2:
        mlflow_probability = mlflow_probability[:, 1]
    assert np.allclose(bento_probability, mlflow_probability)

    trace = adapter.prediction_trace(
        manifest=result.release_manifest,
        model=loaded,
        entity_id=999,
        evaluation_timestamp=datetime.now(timezone.utc) - timedelta(minutes=1),
        feature_values=sample.iloc[0].to_dict(),
    )
    assert 0.0 <= trace.fraud_probability <= 1.0
    assert trace.decision == (trace.fraud_probability >= trace.decision_threshold)
    assert trace.release_id == result.release_manifest.release_id


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), None, True, 1.1, -1, "0.8"]
)
def test_invalid_binary_runtime_output_is_refused(value):
    class InvalidModel:
        def predict(self, _):
            return [value]

    with pytest.raises(ValueError):
        BentoModelReleaseAdapter.predict_probability(
            InvalidModel(), pd.DataFrame({"a": [1.0]})
        )
