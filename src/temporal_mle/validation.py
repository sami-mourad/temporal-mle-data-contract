"""Layered schema, semantic, and batch-quality validation.

Validation responsibilities are intentionally separated:

* Pydantic models validate individual records, API payloads, commands, and
  manifests at Python/service boundaries.
* Polars expressions validate large in-memory or lazy tabular assets without
  converting millions of rows into Python objects.
* Great Expectations validates persisted or bounded batch assets and produces
  durable validation evidence/Data Docs at operational checkpoints.
* Feast validates feature definitions, entity keys, timestamps, and retrieval
  compatibility at the feature-store boundary; Feast is not a replacement for
  source-data quality validation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

import polars as pl

from .contracts import (
    BatchValidationReportContract,
    ValidationCheckResultContract,
    ValidationDisposition,
    utc_naive,
)


class PolarsBatchContractValidator:
    """Evaluate compact schema and semantic assertions over LazyFrames."""

    @staticmethod
    def _check(
        name: str,
        success: bool,
        expected: str,
        observed: Any,
        *,
        disposition: ValidationDisposition = ValidationDisposition.FAIL,
        details: dict[str, Any] | None = None,
    ) -> ValidationCheckResultContract:
        return ValidationCheckResultContract(
            check_name=name,
            success=bool(success),
            disposition=disposition,
            observed_value=observed,
            expected_description=expected,
            details=details or {},
        )

    def validate_transaction_events(
        self,
        frame: pl.LazyFrame,
        *,
        asset_name: str = "transaction_events",
        entity_column: str = "AlertID",
        timestamp_column: str = "Timestamp",
        amount_column: str = "Size",
        channel_column: str = "Channel",
    ) -> BatchValidationReportContract:
        schema = frame.collect_schema()
        required = [entity_column, timestamp_column, amount_column, channel_column]
        missing = [column for column in required if column not in schema.names()]
        checks = [
            self._check(
                "required_columns_present",
                not missing,
                f"required columns present: {required}",
                missing,
            )
        ]
        if missing:
            return BatchValidationReportContract(
                stage_name="source_ingestion",
                asset_name=asset_name,
                evaluated_timestamp=datetime.now(timezone.utc),
                row_count=0,
                checks=checks,
            )
        metrics = (
            frame.select(
                pl.len().alias("row_count"),
                pl.col(entity_column).null_count().alias("null_entity_count"),
                pl.col(timestamp_column).null_count().alias("null_timestamp_count"),
                pl.col(amount_column).null_count().alias("null_amount_count"),
                pl.col(channel_column).null_count().alias("null_channel_count"),
                pl.col(timestamp_column).min().alias("minimum_timestamp"),
                pl.col(timestamp_column).max().alias("maximum_timestamp"),
                pl.col(amount_column).is_finite().all().alias("all_amounts_finite"),
            )
            .collect()
            .row(0, named=True)
        )
        checks.extend(
            [
                self._check(
                    "entity_key_non_null",
                    metrics["null_entity_count"] == 0,
                    "no null entity identifiers",
                    metrics["null_entity_count"],
                ),
                self._check(
                    "transaction_timestamp_non_null",
                    metrics["null_timestamp_count"] == 0,
                    "no null transaction timestamps",
                    metrics["null_timestamp_count"],
                ),
                self._check(
                    "transaction_amount_non_null",
                    metrics["null_amount_count"] == 0,
                    "no null transaction amounts",
                    metrics["null_amount_count"],
                ),
                self._check(
                    "transaction_amount_finite",
                    bool(metrics["all_amounts_finite"]),
                    "all transaction amounts finite",
                    metrics["all_amounts_finite"],
                ),
                self._check(
                    "channel_non_null",
                    metrics["null_channel_count"] == 0,
                    "no null channel identifiers",
                    metrics["null_channel_count"],
                ),
                self._check(
                    "timestamp_range_observed",
                    metrics["minimum_timestamp"] is not None,
                    "at least one timestamp and an ordered observed range",
                    {
                        "minimum": metrics["minimum_timestamp"],
                        "maximum": metrics["maximum_timestamp"],
                    },
                ),
            ]
        )
        return BatchValidationReportContract(
            stage_name="source_ingestion",
            asset_name=asset_name,
            evaluated_timestamp=datetime.now(timezone.utc),
            row_count=int(metrics["row_count"]),
            checks=checks,
        )

    def validate_segment_metadata(
        self,
        frame: pl.LazyFrame,
        *,
        asset_name: str = "transaction_segment_metadata",
        entity_column: str = "AlertID",
    ) -> BatchValidationReportContract:
        required = [
            entity_column,
            "segment_start_timestamp",
            "event_anchor_timestamp",
            "transaction_count",
            "observed_channel_count",
        ]
        missing = set(required) - set(frame.collect_schema().names())
        checks = [
            self._check(
                "required_columns_present",
                not missing,
                f"required columns present: {required}",
                sorted(missing),
            )
        ]
        if missing:
            return BatchValidationReportContract(
                stage_name="segment_crystallization",
                asset_name=asset_name,
                evaluated_timestamp=datetime.now(timezone.utc),
                row_count=0,
                checks=checks,
            )
        metrics = (
            frame.select(
                pl.len().alias("row_count"),
                pl.col(entity_column)
                .drop_nulls()
                .n_unique()
                .alias("unique_entity_count"),
                (pl.col("segment_start_timestamp") <= pl.col("event_anchor_timestamp"))
                .fill_null(False)
                .all()
                .alias("ordered_segments"),
                (pl.col("transaction_count") >= 1)
                .fill_null(False)
                .all()
                .alias("positive_counts"),
                (pl.col("observed_channel_count") >= 1)
                .fill_null(False)
                .all()
                .alias("positive_channel_counts"),
            )
            .collect()
            .row(0, named=True)
        )
        checks.extend(
            [
                self._check(
                    "one_segment_per_entity",
                    metrics["row_count"] == metrics["unique_entity_count"],
                    "exactly one segment metadata row per entity",
                    {
                        "rows": metrics["row_count"],
                        "entities": metrics["unique_entity_count"],
                    },
                ),
                self._check(
                    "segment_time_order",
                    bool(metrics["ordered_segments"]),
                    "segment_start_timestamp <= event_anchor_timestamp",
                    metrics["ordered_segments"],
                ),
                self._check(
                    "positive_transaction_support",
                    bool(metrics["positive_counts"]),
                    "transaction_count >= 1",
                    metrics["positive_counts"],
                ),
                self._check(
                    "positive_channel_support",
                    bool(metrics["positive_channel_counts"]),
                    "observed_channel_count >= 1",
                    metrics["positive_channel_counts"],
                ),
            ]
        )
        return BatchValidationReportContract(
            stage_name="segment_crystallization",
            asset_name=asset_name,
            evaluated_timestamp=datetime.now(timezone.utc),
            row_count=int(metrics["row_count"]),
            checks=checks,
        )

    def validate_label_events(
        self,
        frame: pl.LazyFrame,
        *,
        asset_name: str = "label_events",
        entity_column: str = "AlertID",
    ) -> BatchValidationReportContract:
        required = [entity_column, "label_value", "label_available_timestamp"]
        missing = set(required) - set(frame.collect_schema().names())
        checks = [
            self._check(
                "required_columns_present",
                not missing,
                f"required columns present: {required}",
                sorted(missing),
            )
        ]
        if missing:
            return BatchValidationReportContract(
                stage_name="supervision_event_generation",
                asset_name=asset_name,
                evaluated_timestamp=datetime.now(timezone.utc),
                row_count=0,
                checks=checks,
            )
        metrics = (
            frame.select(
                pl.len().alias("row_count"),
                pl.col(entity_column)
                .drop_nulls()
                .n_unique()
                .alias("unique_entity_count"),
                pl.col("label_available_timestamp")
                .null_count()
                .alias("null_availability_count"),
                pl.col("label_value")
                .is_in(["Reported", "Dismissed"])
                .fill_null(False)
                .all()
                .alias("valid_outcome_vocabulary"),
            )
            .collect()
            .row(0, named=True)
        )
        checks.extend(
            [
                self._check(
                    "one_label_event_per_segment",
                    metrics["row_count"] == metrics["unique_entity_count"],
                    "one label event per entity in the reference dataset",
                    metrics,
                ),
                self._check(
                    "label_availability_non_null",
                    metrics["null_availability_count"] == 0,
                    "all labels have availability timestamps",
                    metrics["null_availability_count"],
                ),
                self._check(
                    "label_vocabulary",
                    bool(metrics["valid_outcome_vocabulary"]),
                    "label_value belongs to Reported/Dismissed",
                    metrics["valid_outcome_vocabulary"],
                ),
            ]
        )
        return BatchValidationReportContract(
            stage_name="supervision_event_generation",
            asset_name=asset_name,
            evaluated_timestamp=datetime.now(timezone.utc),
            row_count=int(metrics["row_count"]),
            checks=checks,
        )

    def validate_feature_snapshots(
        self,
        frame: pl.LazyFrame,
        *,
        asset_name: str = "feature_snapshots",
        entity_column: str = "entity_id",
        sample_id_column: str = "sample_id",
        evaluation_timestamp_column: str = "evaluation_timestamp",
        event_anchor_timestamp_column: str | None = "event_anchor_timestamp",
        feature_schema_version_column: str = "feature_schema_version",
        numerical_feature_columns: Sequence[str] = (),
    ) -> BatchValidationReportContract:
        """Validate point-in-time identity, uniqueness, and numeric finiteness."""
        required = [
            entity_column,
            sample_id_column,
            evaluation_timestamp_column,
            feature_schema_version_column,
            *numerical_feature_columns,
        ]
        if event_anchor_timestamp_column is not None:
            required.append(event_anchor_timestamp_column)
        missing = set(required) - set(frame.collect_schema().names())
        checks = [
            self._check(
                "required_columns_present",
                not missing,
                f"required columns present: {required}",
                sorted(missing),
            )
        ]
        if missing:
            return BatchValidationReportContract(
                stage_name="feature_materialization",
                asset_name=asset_name,
                evaluated_timestamp=datetime.now(timezone.utc),
                row_count=0,
                checks=checks,
            )
        expressions = [
            pl.len().alias("row_count"),
            pl.col(sample_id_column)
            .drop_nulls()
            .n_unique()
            .alias("unique_sample_count"),
            pl.col(entity_column).null_count().alias("null_entity_count"),
            pl.col(evaluation_timestamp_column)
            .null_count()
            .alias("null_evaluation_timestamp_count"),
            pl.col(feature_schema_version_column)
            .null_count()
            .alias("null_schema_version_count"),
        ]
        if event_anchor_timestamp_column is not None:
            expressions.append(
                (
                    pl.col(evaluation_timestamp_column)
                    <= pl.col(event_anchor_timestamp_column)
                )
                .all()
                .alias("point_in_time_ordered")
            )
        for column in numerical_feature_columns:
            expressions.append(
                pl.col(column).drop_nulls().is_finite().all().alias(f"finite__{column}")
            )
        metrics = frame.select(*expressions).collect().row(0, named=True)
        checks.extend(
            [
                self._check(
                    "sample_id_unique",
                    metrics["row_count"] == metrics["unique_sample_count"],
                    "sample_id uniquely identifies a feature snapshot",
                    {
                        "rows": metrics["row_count"],
                        "unique_samples": metrics["unique_sample_count"],
                    },
                ),
                self._check(
                    "feature_identity_non_null",
                    metrics["null_entity_count"] == 0
                    and metrics["null_evaluation_timestamp_count"] == 0,
                    "entity and evaluation timestamp are non-null",
                    {
                        "null_entities": metrics["null_entity_count"],
                        "null_evaluation_timestamps": metrics[
                            "null_evaluation_timestamp_count"
                        ],
                    },
                ),
                self._check(
                    "feature_schema_version_non_null",
                    metrics["null_schema_version_count"] == 0,
                    "every feature snapshot names its schema version",
                    metrics["null_schema_version_count"],
                ),
            ]
        )
        if event_anchor_timestamp_column is not None:
            checks.append(
                self._check(
                    "feature_point_in_time_order",
                    bool(metrics["point_in_time_ordered"]),
                    "evaluation_timestamp <= event_anchor_timestamp",
                    metrics["point_in_time_ordered"],
                )
            )
        for column in numerical_feature_columns:
            checks.append(
                self._check(
                    f"finite_feature__{column}",
                    bool(metrics[f"finite__{column}"]),
                    f"all non-null values in {column} are finite",
                    metrics[f"finite__{column}"],
                )
            )
        return BatchValidationReportContract(
            stage_name="feature_materialization",
            asset_name=asset_name,
            evaluated_timestamp=datetime.now(timezone.utc),
            row_count=int(metrics["row_count"]),
            checks=checks,
        )

    def validate_prediction_events(
        self,
        frame: pl.LazyFrame,
        *,
        asset_name: str = "prediction_events",
    ) -> BatchValidationReportContract:
        """Validate immutable model outputs and probability/threshold ranges."""
        required = [
            "prediction_id",
            "sample_id",
            "entity_id",
            "prediction_timestamp",
            "evaluation_timestamp",
            "fraud_probability",
            "decision_threshold",
            "predicted_positive",
            "model_name",
            "model_version",
            "feature_schema_version",
        ]
        missing = set(required) - set(frame.collect_schema().names())
        checks = [
            self._check(
                "required_columns_present",
                not missing,
                f"required columns present: {required}",
                sorted(missing),
            )
        ]
        if missing:
            return BatchValidationReportContract(
                stage_name="prediction_emission",
                asset_name=asset_name,
                evaluated_timestamp=datetime.now(timezone.utc),
                row_count=0,
                checks=checks,
            )
        metrics = (
            frame.select(
                pl.len().alias("row_count"),
                pl.col("prediction_id").n_unique().alias("unique_prediction_count"),
                pl.all_horizontal(pl.col(required).is_not_null())
                .all()
                .alias("complete_prediction"),
                pl.col("fraud_probability")
                .is_between(0.0, 1.0, closed="both")
                .all()
                .alias("probability_in_range"),
                pl.col("decision_threshold")
                .is_between(0.0, 1.0, closed="both")
                .all()
                .alias("threshold_in_range"),
                (pl.col("prediction_timestamp") >= pl.col("evaluation_timestamp"))
                .all()
                .alias("prediction_after_evaluation"),
                (
                    pl.col("predicted_positive")
                    == (pl.col("fraud_probability") >= pl.col("decision_threshold"))
                )
                .all()
                .alias("decision_consistent_with_probability"),
            )
            .collect()
            .row(0, named=True)
        )
        checks.extend(
            [
                self._check(
                    "prediction_inputs_present",
                    bool(metrics["complete_prediction"]),
                    "required prediction fields are non-null",
                    metrics["complete_prediction"],
                ),
                self._check(
                    "prediction_id_unique",
                    metrics["row_count"] == metrics["unique_prediction_count"],
                    "prediction_id is unique",
                    metrics,
                ),
                self._check(
                    "fraud_probability_range",
                    bool(metrics["probability_in_range"]),
                    "fraud_probability in [0, 1]",
                    metrics["probability_in_range"],
                ),
                self._check(
                    "decision_threshold_range",
                    bool(metrics["threshold_in_range"]),
                    "decision_threshold in [0, 1]",
                    metrics["threshold_in_range"],
                ),
                self._check(
                    "prediction_temporal_order",
                    bool(metrics["prediction_after_evaluation"]),
                    "prediction_timestamp >= evaluation_timestamp",
                    metrics["prediction_after_evaluation"],
                ),
                self._check(
                    "prediction_decision_consistency",
                    bool(metrics["decision_consistent_with_probability"]),
                    "predicted_positive equals fraud_probability >= decision_threshold",
                    metrics["decision_consistent_with_probability"],
                ),
            ]
        )
        return BatchValidationReportContract(
            stage_name="prediction_emission",
            asset_name=asset_name,
            evaluated_timestamp=datetime.now(timezone.utc),
            row_count=int(metrics["row_count"]),
            checks=checks,
        )

    def validate_matured_training_examples(
        self,
        frame: pl.LazyFrame,
        *,
        asset_name: str = "matured_training_examples",
        training_cutoff_timestamp: datetime,
        label_column: str = "label_value",
        label_available_timestamp_column: str = "label_available_timestamp",
    ) -> BatchValidationReportContract:
        """Prove that a supervised table contains no unavailable targets."""
        required = [label_column, label_available_timestamp_column]
        missing = set(required) - set(frame.collect_schema().names())
        checks = [
            self._check(
                "required_columns_present",
                not missing,
                f"required columns present: {required}",
                sorted(missing),
            )
        ]
        if missing:
            return BatchValidationReportContract(
                stage_name="training_example_assembly",
                asset_name=asset_name,
                evaluated_timestamp=datetime.now(timezone.utc),
                row_count=0,
                checks=checks,
            )
        metrics = (
            frame.select(
                pl.len().alias("row_count"),
                pl.col(label_column).null_count().alias("null_label_count"),
                (
                    pl.col(label_available_timestamp_column)
                    <= pl.lit(utc_naive(training_cutoff_timestamp))
                )
                .fill_null(False)
                .all()
                .alias("all_labels_matured"),
            )
            .collect()
            .row(0, named=True)
        )
        checks.extend(
            [
                self._check(
                    "training_labels_non_null",
                    metrics["null_label_count"] == 0,
                    "all supervised targets are observed",
                    metrics["null_label_count"],
                ),
                self._check(
                    "training_labels_available_by_cutoff",
                    bool(metrics["all_labels_matured"]),
                    "label_available_timestamp <= training cutoff",
                    metrics["all_labels_matured"],
                ),
            ]
        )
        return BatchValidationReportContract(
            stage_name="training_example_assembly",
            asset_name=asset_name,
            evaluated_timestamp=datetime.now(timezone.utc),
            row_count=int(metrics["row_count"]),
            checks=checks,
        )


class GreatExpectationsBatchValidator:
    """Optional GX adapter for bounded DataFrames or persisted SQL tables.

    Large Polars LazyFrames should first be persisted or validated through a
    bounded sample/aggregate.  The adapter converts only a caller-controlled
    bounded frame to pandas for the in-memory GX path.
    """

    def validate_polars_dataframe(
        self,
        frame: pl.LazyFrame | pl.DataFrame,
        *,
        asset_name: str,
        expectations: Sequence[Mapping[str, Any]],
        maximum_rows: int = 100_000,
    ) -> dict[str, Any]:
        try:
            import great_expectations as gx
        except ImportError as error:
            raise RuntimeError(
                "install the validation extra: pip install '.[validation]'"
            ) from error

        lazy = frame if isinstance(frame, pl.LazyFrame) else frame.lazy()
        row_count = lazy.select(pl.len()).collect().item()
        if row_count > maximum_rows:
            raise ValueError(
                "in-memory GX validation is bounded; validate the persisted SQL/Parquet "
                "asset or pass an explicit sample below maximum_rows"
            )
        pandas_frame = lazy.collect().to_pandas()
        context = gx.get_context(mode="ephemeral")
        source_name = f"source__{asset_name}"
        data_source = context.data_sources.add_pandas(name=source_name)
        asset = data_source.add_dataframe_asset(name=asset_name)
        batch_definition = asset.add_batch_definition_whole_dataframe("whole_dataframe")
        batch = batch_definition.get_batch(batch_parameters={"dataframe": pandas_frame})

        results = []
        for specification in expectations:
            expectation_type = specification["type"]
            expectation_class = getattr(gx.expectations, expectation_type)
            kwargs = {
                key: value for key, value in specification.items() if key != "type"
            }
            result = batch.validate(expectation_class(**kwargs))
            results.append(
                {
                    "expectation": expectation_type,
                    "success": bool(result.success),
                    "result": dict(result.result),
                }
            )
        return {
            "asset_name": asset_name,
            "row_count": int(row_count),
            "success": all(item["success"] for item in results),
            "results": results,
        }
