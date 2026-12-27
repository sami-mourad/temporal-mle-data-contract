"""Executable drift and matured-label monitoring contract."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("evidently")

from temporal_mle.platform_integration import DelayedSupervisionMonitoringBuilder


def _predictions(*, offset: int, size: int = 60) -> pd.DataFrame:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for index in range(size):
        probability = min(0.99, max(0.01, 0.08 + ((index + offset) % 10) / 11))
        rows.append(
            {
                "sample_id": f"s-{offset}-{index}",
                "evaluation_timestamp": start + timedelta(hours=index),
                "fraud_probability": probability,
                "decision": probability >= 0.5,
                "transaction_count": float(1 + (index + offset) % 8),
                "absolute_transaction_amount_flow": float(
                    (1 + (index + offset) % 8) * (2 + (index + offset) % 5)
                ),
            }
        )
    return pd.DataFrame(rows)


def _labels(predictions: pd.DataFrame, *, pending_tail: int) -> pd.DataFrame:
    cutoff = datetime(2025, 2, 1, tzinfo=timezone.utc)
    rows = []
    for position, row in predictions.reset_index(drop=True).iterrows():
        positive = bool(
            row["transaction_count"] >= 5
            or row["absolute_transaction_amount_flow"] >= 28
        )
        rows.append(
            {
                "sample_id": row["sample_id"],
                "label_value": "Reported" if positive else "Dismissed",
                "label_available_timestamp": (
                    cutoff + timedelta(days=10)
                    if position >= len(predictions) - pending_tail
                    else cutoff - timedelta(days=1)
                ),
            }
        )
    return pd.DataFrame(rows)


def test_delayed_supervision_summary_and_evidently_reports(tmp_path: Path) -> None:
    cutoff = datetime(2025, 2, 1, tzinfo=timezone.utc)
    reference_predictions = _predictions(offset=0)
    current_predictions = _predictions(offset=3)
    reference = DelayedSupervisionMonitoringBuilder.prepare_population(
        predictions=reference_predictions,
        labels=_labels(reference_predictions, pending_tail=0),
        monitoring_cutoff=cutoff,
    )
    current = DelayedSupervisionMonitoringBuilder.prepare_population(
        predictions=current_predictions,
        labels=_labels(current_predictions, pending_tail=12),
        monitoring_cutoff=cutoff,
    )
    summary = DelayedSupervisionMonitoringBuilder.summary(current)
    assert summary["prediction_count"] == 60
    assert summary["matured_prediction_count"] == 48
    assert summary["pending_prediction_count"] == 12
    assert summary["matured_fraction"] == pytest.approx(0.8)

    outputs = DelayedSupervisionMonitoringBuilder.run_reports(
        reference_population=reference,
        current_population=current,
        feature_columns=(
            "transaction_count",
            "absolute_transaction_amount_flow",
        ),
        output_directory=tmp_path / "monitoring",
        model_id="synthaml_fraud_detector:1",
        reference_id="reference-window-v1",
    )
    assert set(outputs) == {
        "drift_html",
        "drift_json",
        "performance_html",
        "performance_json",
        "summary",
    }
    assert all(path.exists() and path.stat().st_size > 0 for path in outputs.values())


def test_monitoring_writes_explicit_status_when_performance_is_unsupported(
    tmp_path: Path,
) -> None:
    cutoff = datetime(2025, 2, 1, tzinfo=timezone.utc)
    reference_predictions = _predictions(offset=0, size=12)
    current_predictions = _predictions(offset=1, size=12)
    # Both matured windows contain one class only. Drift remains valid, while
    # classification performance must be explicitly unavailable rather than
    # raising or implying health.
    reference_labels = pd.DataFrame(
        {
            "sample_id": reference_predictions["sample_id"],
            "label_value": ["Dismissed"] * 12,
            "label_available_timestamp": [cutoff - timedelta(days=1)] * 12,
        }
    )
    current_labels = pd.DataFrame(
        {
            "sample_id": current_predictions["sample_id"],
            "label_value": ["Reported"] * 12,
            "label_available_timestamp": [cutoff - timedelta(days=1)] * 12,
        }
    )
    reference = DelayedSupervisionMonitoringBuilder.prepare_population(
        predictions=reference_predictions,
        labels=reference_labels,
        monitoring_cutoff=cutoff,
    )
    current = DelayedSupervisionMonitoringBuilder.prepare_population(
        predictions=current_predictions,
        labels=current_labels,
        monitoring_cutoff=cutoff,
    )
    outputs = DelayedSupervisionMonitoringBuilder.run_reports(
        reference_population=reference,
        current_population=current,
        feature_columns=("transaction_count",),
        output_directory=tmp_path / "monitoring",
    )
    assert "performance_status" in outputs
    assert "performance_html" not in outputs
    assert outputs["performance_status"].exists()


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf"), None, True, 1.1, -1, "0.8"]
)
def test_invalid_probability_never_enters_monitoring(value):
    predictions = _predictions(offset=0)
    labels = _labels(predictions, pending_tail=10)
    predictions["fraud_probability"] = value
    with pytest.raises(ValueError, match="fraud_probability"):
        DelayedSupervisionMonitoringBuilder.prepare_population(
            predictions=predictions,
            labels=labels,
            monitoring_cutoff=datetime(2025, 2, 1, tzinfo=timezone.utc),
        )
