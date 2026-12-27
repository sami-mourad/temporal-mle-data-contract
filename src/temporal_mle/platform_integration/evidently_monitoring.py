"""Delayed-supervision monitoring and Evidently report generation.

Monitoring consumes prediction events, feature snapshots, and independently
arriving label events.  Pending predictions remain visible in operational
counts and drift analysis, but model-performance metrics use only observations
whose labels are mature at the monitoring cutoff.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd

from .evidence import utc_instant, utc_series, validate_numeric


class DelayedSupervisionMonitoringBuilder:
    """Join predictions to label events without treating pending as negative."""

    @staticmethod
    def prepare_population(
        *,
        predictions: pd.DataFrame,
        labels: pd.DataFrame,
        monitoring_cutoff: datetime,
        sample_id_column: str = "sample_id",
        label_column: str = "label_value",
        label_available_timestamp_column: str = "label_available_timestamp",
        label_mapping: Mapping[object, int] | None = None,
    ) -> pd.DataFrame:
        required_predictions = {
            sample_id_column,
            "fraud_probability",
            "decision",
        }
        required_labels = {
            sample_id_column,
            label_column,
            label_available_timestamp_column,
        }
        missing_predictions = required_predictions - set(predictions.columns)
        missing_labels = required_labels - set(labels.columns)
        if missing_predictions:
            raise ValueError(
                f"prediction table is missing columns: {sorted(missing_predictions)}"
            )
        if missing_labels:
            raise ValueError(
                f"label table is missing columns: {sorted(missing_labels)}"
            )
        if predictions.empty:
            raise ValueError("prediction population cannot be empty")
        if (
            predictions[sample_id_column].isna().any()
            or labels[sample_id_column].isna().any()
        ):
            raise ValueError("sample identifiers cannot be null")
        validate_numeric(predictions["fraud_probability"])
        if not predictions["fraud_probability"].between(0, 1).all():
            raise ValueError("fraud_probability must be in [0, 1]")
        if predictions["decision"].isna().any() or not pd.api.types.is_bool_dtype(
            predictions["decision"]
        ):
            raise ValueError("decision must be a boolean")
        if predictions[sample_id_column].duplicated().any():
            raise ValueError("prediction sample identifiers must be unique")
        if labels[sample_id_column].duplicated().any():
            raise ValueError("label sample identifiers must be unique")

        cutoff = utc_instant(monitoring_cutoff)
        label_table = labels.copy()
        label_table[label_available_timestamp_column] = utc_series(
            label_table[label_available_timestamp_column], allow_pending=True
        )
        joined = predictions.merge(
            label_table[
                [
                    sample_id_column,
                    label_column,
                    label_available_timestamp_column,
                ]
            ],
            on=sample_id_column,
            how="left",
            validate="one_to_one",
        )
        if "evaluation_timestamp" in joined:
            clock = utc_series(joined["evaluation_timestamp"])
            if (clock > cutoff).any() or (
                joined[label_available_timestamp_column] < clock
            ).any():
                raise ValueError(
                    "evaluation after cutoff or label available before evaluation"
                )
        joined["label_is_mature"] = joined[label_available_timestamp_column].notna() & (
            joined[label_available_timestamp_column] <= cutoff
        )
        joined["supervision_state"] = joined["label_is_mature"].map(
            {True: "observed", False: "pending"}
        )
        mapping = dict(
            label_mapping
            or {
                "Reported": 1,
                "Dismissed": 0,
                "reported": 1,
                "dismissed": 0,
                True: 1,
                False: 0,
            }
        )
        mapped = joined[label_column].map(mapping)
        unknown_mature = joined["label_is_mature"] & mapped.isna()
        if unknown_mature.any():
            unknown = sorted(
                joined.loc[unknown_mature, label_column].dropna().unique().tolist(),
                key=str,
            )
            raise ValueError(
                f"mature labels cannot be mapped to binary targets: {unknown}"
            )
        if not mapped[joined["label_is_mature"]].isin([0, 1]).all():
            raise ValueError("mapped targets must be binary")
        joined["target"] = mapped.where(joined["label_is_mature"], pd.NA).astype(
            "Int64"
        )
        joined["prediction"] = joined["decision"].astype(int)
        joined["prediction_proba"] = joined["fraud_probability"].astype(float)
        return joined

    @staticmethod
    def summary(population: pd.DataFrame) -> dict[str, float | int | None]:
        """Return operational counts plus metrics on the mature subset only."""
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            brier_score_loss,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        if population.empty:
            raise ValueError("prediction population cannot be empty")
        mature = population.loc[population["label_is_mature"]].copy()
        result: dict[str, float | int | None] = {
            "prediction_count": len(population),
            "matured_prediction_count": len(mature),
            "pending_prediction_count": int((~population["label_is_mature"]).sum()),
            "decision_rate": float(population["decision"].astype(float).mean()),
            "mean_fraud_probability": float(population["fraud_probability"].mean()),
            "matured_fraction": float(population["label_is_mature"].mean()),
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "brier_score": None,
            "roc_auc": None,
            "average_precision": None,
        }
        if mature.empty:
            return result
        target = mature["target"].astype(int)
        decision = mature["prediction"].astype(int)
        probability = mature["prediction_proba"].astype(float)
        result.update(
            {
                "accuracy": float(accuracy_score(target, decision)),
                "precision": float(precision_score(target, decision, zero_division=0)),
                "recall": float(recall_score(target, decision, zero_division=0)),
                "f1": float(f1_score(target, decision, zero_division=0)),
                "brier_score": float(brier_score_loss(target, probability)),
            }
        )
        if target.nunique() == 2:
            result["roc_auc"] = float(roc_auc_score(target, probability))
            result["average_precision"] = float(
                average_precision_score(target, probability)
            )
        return result

    @classmethod
    def run_reports(
        cls,
        *,
        reference_population: pd.DataFrame,
        current_population: pd.DataFrame,
        feature_columns: Sequence[str],
        output_directory: str | Path,
        model_id: str | None = None,
        reference_id: str | None = None,
    ) -> dict[str, Path]:
        """Write data-drift and matured-performance Evidently reports."""
        from evidently import BinaryClassification, DataDefinition, Dataset, Report
        from evidently.presets import ClassificationPreset, DataDriftPreset

        feature_columns = tuple(feature_columns)
        if not feature_columns:
            raise ValueError("feature_columns cannot be empty")
        missing = set(feature_columns) - set(reference_population.columns)
        missing |= set(feature_columns) - set(current_population.columns)
        if missing:
            raise ValueError(
                f"monitoring feature columns are missing: {sorted(missing)}"
            )
        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError("monitoring feature columns must be unique")
        for population in (reference_population, current_population):
            if population.empty:
                raise ValueError("monitoring population cannot be empty")
            for feature in feature_columns:
                validate_numeric(population[feature])
        output = Path(output_directory)
        output.mkdir(parents=True, exist_ok=True)

        drift_definition = DataDefinition(numerical_columns=list(feature_columns))
        reference_drift = Dataset.from_pandas(
            reference_population.loc[:, list(feature_columns)],
            data_definition=drift_definition,
        )
        current_drift = Dataset.from_pandas(
            current_population.loc[:, list(feature_columns)],
            data_definition=drift_definition,
        )
        drift_snapshot = Report(
            [DataDriftPreset(columns=list(feature_columns))],
            model_id=model_id,
            reference_id=reference_id,
        ).run(current_drift, reference_drift)
        drift_html = output / "data_and_feature_drift_report.html"
        drift_json = output / "data_and_feature_drift_report.json"
        drift_snapshot.save_html(str(drift_html))
        drift_snapshot.save_json(str(drift_json))

        reference_mature = reference_population.loc[
            reference_population["label_is_mature"]
        ].copy()
        current_mature = current_population.loc[
            current_population["label_is_mature"]
        ].copy()
        results: dict[str, Path] = {
            "drift_html": drift_html,
            "drift_json": drift_json,
        }
        performance_is_supported = (
            not reference_mature.empty
            and not current_mature.empty
            and reference_mature["target"].nunique() == 2
            and current_mature["target"].nunique() == 2
        )
        if performance_is_supported:
            classification_definition = DataDefinition(
                numerical_columns=list(feature_columns),
                classification=[
                    BinaryClassification(
                        target="target",
                        prediction_labels="prediction",
                        prediction_probas="prediction_proba",
                        pos_label=1,
                    )
                ],
            )
            reference_dataset = Dataset.from_pandas(
                reference_mature.loc[
                    :,
                    [
                        *feature_columns,
                        "target",
                        "prediction",
                        "prediction_proba",
                    ],
                ].astype({"target": int, "prediction": int}),
                data_definition=classification_definition,
            )
            current_dataset = Dataset.from_pandas(
                current_mature.loc[
                    :,
                    [
                        *feature_columns,
                        "target",
                        "prediction",
                        "prediction_proba",
                    ],
                ].astype({"target": int, "prediction": int}),
                data_definition=classification_definition,
            )
            performance_snapshot = Report(
                [ClassificationPreset()],
                model_id=model_id,
                reference_id=reference_id,
            ).run(current_dataset, reference_dataset)
            performance_html = output / "matured_label_performance_report.html"
            performance_json = output / "matured_label_performance_report.json"
            performance_snapshot.save_html(str(performance_html))
            performance_snapshot.save_json(str(performance_json))
            results.update(
                {
                    "performance_html": performance_html,
                    "performance_json": performance_json,
                }
            )
        else:
            status_path = output / "matured_label_performance_status.json"
            status_path.write_text(
                json.dumps(
                    {
                        "status": "insufficient_class_support",
                        "reference_matured_rows": len(reference_mature),
                        "current_matured_rows": len(current_mature),
                        "reference_target_classes": int(
                            reference_mature["target"].nunique()
                        ),
                        "current_target_classes": int(
                            current_mature["target"].nunique()
                        ),
                    },
                    indent=2,
                )
            )
            results["performance_status"] = status_path

        summary = {
            "reference": cls.summary(reference_population),
            "current": cls.summary(current_population),
            "feature_columns": list(feature_columns),
            "model_id": model_id,
            "reference_id": reference_id,
        }
        summary_path = output / "monitoring_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False))
        results["summary"] = summary_path
        return results
