"""One local Feast → MLflow → BentoML → Evidently release journey.

This is the bridge from the temporal/data-contract authority into the lifelong
platform scaffold.  It intentionally remains local and bounded: the purpose is
to prove contract compatibility and preserve evidence, not to replace the
lifelong repository's orchestration, Docker, HTTP, or cloud layers.

Input
-----
An approved final feature snapshot table produced by
``synthaml_end_to_end_feature_pipeline.py``.  The table must contain one row per
``AlertID × evaluation_timestamp`` and a canonical ``final_outcome`` label.

Output
------
* Feast point-in-time and online parity evidence;
* a local MLflow experiment and registered model;
* an immutable release manifest;
* a BentoML model-store import and prediction-event table; and
* Evidently feature-drift and matured-label performance reports.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from examples.feast_offline_online_parity import (
    FEATURE_SERVICE_NAME,
    FEATURE_VIEW_NAME,
    run_parity_demo,
)
from temporal_mle.platform_integration import (
    BentoModelReleaseAdapter,
    DelayedSupervisionMonitoringBuilder,
    MLflowLocalRegistryTrainer,
)
from temporal_mle.platform_integration.evidence import utc_instant, utc_series

NON_FEATURE_COLUMNS = {
    "AlertID",
    "evaluation_timestamp",
    "event_anchor_timestamp",
    "alert_raised_timestamp",
    "label_available_timestamp",
    "final_outcome",
    "label_value",
    "target",
    "sample_id",
    "feature_schema_version",
    "created_timestamp",
}


def select_demo_features(
    table: pd.DataFrame,
    *,
    requested: Sequence[str] = (),
    maximum_feature_count: int = 12,
) -> tuple[str, ...]:
    """Select a bounded, finite, non-constant numeric feature surface."""
    if requested:
        if set(requested) & NON_FEATURE_COLUMNS:
            raise ValueError("requested feature is an identity, outcome or clock")
        missing = set(requested) - set(table.columns)
        if missing:
            raise ValueError(f"requested model features are missing: {sorted(missing)}")
        candidates = list(requested)
    else:
        preferred_tokens = (
            "transaction_count",
            "absolute_transaction_amount_flow",
            "transaction_amount_mean",
            "interarrival_time_mean",
            "trajectory_last",
            "trajectory_mean_absolute_value",
            "trajectory_linear_slope",
            "standardized_deviation",
            "sample_entropy",
            "lomb_scargle_peak_power",
        )
        candidates = [
            column
            for column in table.columns
            if column not in NON_FEATURE_COLUMNS
            and (
                pd.api.types.is_numeric_dtype(table[column])
                or pd.api.types.is_bool_dtype(table[column])
            )
        ]
        candidates.sort(
            key=lambda name: (
                next(
                    (
                        index
                        for index, token in enumerate(preferred_tokens)
                        if token in name
                    ),
                    len(preferred_tokens),
                ),
                name,
            )
        )

    accepted: list[str] = []
    for column in candidates:
        series = table[column]
        if pd.api.types.is_bool_dtype(series) or series.isna().any():
            continue
        numeric = series.astype(float)
        if not np.isfinite(numeric.to_numpy()).all():
            continue
        if numeric.nunique(dropna=True) <= 1:
            continue
        accepted.append(column)
        if len(accepted) >= int(maximum_feature_count):
            break
    if not accepted:
        raise ValueError(
            "no finite, non-null, non-constant numeric model features were available"
        )
    return tuple(accepted)


def run_complete_demo(
    *,
    feature_snapshot_path: Path,
    output_directory: Path,
    label_maturity_cutoff: datetime,
    simulate_label_delay_hours: int | None = None,
    requested_features: Sequence[str] = (),
    maximum_feature_count: int = 12,
) -> dict[str, Path]:
    source = feature_snapshot_path.resolve()
    output = output_directory.resolve()
    if output == source.parent or output in source.parents:
        raise ValueError("output_directory cannot contain the feature snapshot source")
    if output_directory.exists() and any(output_directory.iterdir()):
        raise ValueError("use a new or empty directory to preserve prior evidence")
    output_directory.mkdir(parents=True, exist_ok=True)

    snapshot = pd.read_parquet(feature_snapshot_path)
    required = {"AlertID", "evaluation_timestamp", "final_outcome"}
    missing = required - set(snapshot.columns)
    if missing:
        raise ValueError(f"feature snapshot is missing columns: {sorted(missing)}")
    if snapshot.empty or len(snapshot) < 8:
        raise ValueError(
            "the complete platform demo requires at least eight feature rows"
        )
    if snapshot[["AlertID", "evaluation_timestamp"]].duplicated().any():
        raise ValueError(
            "feature snapshot grain must be unique by AlertID/evaluation_timestamp"
        )
    if pd.api.types.is_datetime64_dtype(snapshot["evaluation_timestamp"]):
        # v3.1 local fixture stores UTC as a timezone-naive Parquet timestamp.
        snapshot["evaluation_timestamp"] = snapshot[
            "evaluation_timestamp"
        ].dt.tz_localize("UTC")
    snapshot["evaluation_timestamp"] = utc_series(snapshot["evaluation_timestamp"])
    cutoff = utc_instant(label_maturity_cutoff)
    if simulate_label_delay_hours is not None:
        if simulate_label_delay_hours < 0 or "label_available_timestamp" in snapshot:
            raise ValueError(
                "simulation needs a nonnegative delay and no observed label clock"
            )
        snapshot["label_available_timestamp"] = snapshot[
            "evaluation_timestamp"
        ] + timedelta(hours=simulate_label_delay_hours)
    if "feature_schema_version" in snapshot:
        versions = snapshot["feature_schema_version"].dropna().astype(str).unique()
        if len(versions) != 1:
            raise ValueError(
                "feature snapshot must contain exactly one feature_schema_version; "
                f"observed {sorted(versions.tolist())}"
            )
    snapshot["target"] = snapshot["final_outcome"].map({"Reported": 1, "Dismissed": 0})
    if snapshot["target"].isna().any() or snapshot["target"].nunique() < 2:
        raise ValueError("final_outcome must contain both Reported and Dismissed")
    if "sample_id" not in snapshot:
        snapshot["sample_id"] = snapshot.apply(
            lambda row: f"{row['AlertID']}::{row['evaluation_timestamp'].isoformat()}",
            axis=1,
        )
    fit_rows, _, _, _ = MLflowLocalRegistryTrainer._mature_partitions(
        snapshot,
        target_column="target",
        timestamp_column="evaluation_timestamp",
        entity_column="AlertID",
        label_available_timestamp_column="label_available_timestamp",
        label_maturity_cutoff=cutoff,
        validation_fraction=0.25,
    )
    feature_columns = select_demo_features(
        fit_rows,
        requested=requested_features,
        maximum_feature_count=maximum_feature_count,
    )

    feast_outputs = run_parity_demo(
        feature_snapshot_path=feature_snapshot_path,
        output_directory=output_directory / "01_feast",
        maximum_feature_count=len(feature_columns),
        requested_features=feature_columns,
    )
    published = pd.read_parquet(feast_outputs["feature_snapshot"])
    published_features = tuple(
        column
        for column in published.columns
        if column not in {"AlertID", "evaluation_timestamp"}
    )

    if published_features != feature_columns:
        raise AssertionError(
            "Feast parity features differ from the MLflow model features: "
            f"model={feature_columns}, Feast={published_features}"
        )

    registry_directory = output_directory / "02_registry_and_release"
    trainer = MLflowLocalRegistryTrainer(
        tracking_uri=f"sqlite:///{(registry_directory / 'mlflow.db').resolve()}",
        artifact_root=registry_directory / "mlflow_artifacts",
        experiment_name="temporal_mle_local_reference_release",
        registered_model_name="synthaml_fraud_detector",
    )
    training_result = trainer.train_register_release(
        training_table=snapshot,
        feature_columns=feature_columns,
        target_column="target",
        feature_schema_version=(
            str(snapshot["feature_schema_version"].iloc[0])
            if "feature_schema_version" in snapshot
            else "temporal_feature_schema_v3_1"
        ),
        feature_service_name=FEATURE_SERVICE_NAME,
        output_directory=registry_directory / "release",
        label_maturity_cutoff=cutoff,
        run_tags={
            "journey": "local_complete_platform",
            "label_clock": (
                "observed"
                if simulate_label_delay_hours is None
                else f"simulated_{simulate_label_delay_hours}h"
            ),
            "release_scope": "bounded_local_reference",
        },
    )
    registered_features = tuple(
        training_result.release_manifest.training_dataset_manifest.feature_columns
    )
    if registered_features != feature_columns:
        raise AssertionError(
            "MLflow training manifest features differ from the selected model features: "
            f"selected={feature_columns}, registered={registered_features}"
        )
    if published_features != registered_features:
        raise AssertionError(
            "Feast parity features differ from the registered MLflow model features: "
            f"Feast={published_features}, MLflow={registered_features}"
        )

    feature_contract_path = (
        output_directory / "01_feast" / "05_model_feature_contract.json"
    )
    feature_contract_path.write_text(
        json.dumps(
            {
                "feature_view_name": FEATURE_VIEW_NAME,
                "feature_service_name": FEATURE_SERVICE_NAME,
                "feature_count": len(feature_columns),
                "selected_model_features": list(feature_columns),
                "feast_published_features": list(published_features),
                "mlflow_registered_features": list(registered_features),
                "exact_order_match": True,
            },
            indent=2,
        )
    )

    bento_home = output_directory / "03_bentoml_home"
    os.environ["BENTOML_HOME"] = str(bento_home)
    bento = BentoModelReleaseAdapter(model_name="synthaml_fraud_detector")
    imported = bento.import_release(training_result.release_manifest)
    serving_model = bento.load_model(imported)
    model_input = snapshot.loc[:, list(feature_columns)].astype(float)
    probability = bento.predict_probability(serving_model, model_input)
    threshold = training_result.release_manifest.decision_threshold
    prediction_events = snapshot.loc[
        :,
        ["sample_id", "AlertID", "evaluation_timestamp", *feature_columns],
    ].copy()
    prediction_events["prediction_timestamp"] = pd.Timestamp.now(tz="UTC")
    prediction_events["fraud_probability"] = probability
    prediction_events["decision_threshold"] = threshold
    prediction_events["decision"] = probability >= threshold
    prediction_events["release_id"] = training_result.release_manifest.release_id
    prediction_events["model_version"] = training_result.release_manifest.model_version
    prediction_events["feature_schema_version"] = (
        training_result.release_manifest.feature_schema_version
    )
    prediction_events_path = output_directory / "03_prediction_events.parquet"
    prediction_events.to_parquet(prediction_events_path, index=False)

    ordered = prediction_events.sort_values("evaluation_timestamp").reset_index(
        drop=True
    )
    split_at = max(1, len(ordered) // 2)
    reference_predictions = ordered.iloc[:split_at].copy()
    current_predictions = ordered.iloc[split_at:].copy()
    outcome_by_sample = snapshot.set_index("sample_id")["final_outcome"].to_dict()

    def label_events(
        predictions: pd.DataFrame, *, pending_tail_fraction: float
    ) -> pd.DataFrame:
        if simulate_label_delay_hours is None:
            return snapshot.loc[
                snapshot["sample_id"].isin(predictions["sample_id"]),
                ["sample_id", "final_outcome", "label_available_timestamp"],
            ].rename(columns={"final_outcome": "label_value"})
        # Separate synthetic stress test for a delayed monitoring feed.
        pending_start = int(len(predictions) * (1.0 - pending_tail_fraction))
        rows = []
        for position, sample_id in enumerate(predictions["sample_id"].tolist()):
            rows.append(
                {
                    "sample_id": sample_id,
                    "label_value": outcome_by_sample[sample_id],
                    "label_available_timestamp": (
                        cutoff + timedelta(days=30)
                        if position >= pending_start
                        else cutoff
                    ),
                }
            )
        return pd.DataFrame(rows)

    reference_population = DelayedSupervisionMonitoringBuilder.prepare_population(
        predictions=reference_predictions,
        labels=label_events(reference_predictions, pending_tail_fraction=0.0),
        monitoring_cutoff=cutoff,
    )
    current_population = DelayedSupervisionMonitoringBuilder.prepare_population(
        predictions=current_predictions,
        labels=label_events(current_predictions, pending_tail_fraction=0.25),
        monitoring_cutoff=cutoff,
    )
    monitoring_outputs = DelayedSupervisionMonitoringBuilder.run_reports(
        reference_population=reference_population,
        current_population=current_population,
        feature_columns=feature_columns,
        output_directory=output_directory / "04_monitoring",
        model_id=(
            f"{training_result.release_manifest.registered_model_name}:"
            f"{training_result.release_manifest.model_version}"
        ),
        reference_id="first_half_evaluation_time",
    )

    manifest = {
        "feature_snapshot": str(feature_snapshot_path.resolve()),
        "feature_columns": list(feature_columns),
        "feature_view_name": FEATURE_VIEW_NAME,
        "feature_service_name": FEATURE_SERVICE_NAME,
        "feature_contract": str(feature_contract_path),
        "feast_outputs": {name: str(path) for name, path in feast_outputs.items()},
        "release_manifest": str(training_result.release_manifest_path),
        "bentoml_model_tag": str(imported.tag),
        "prediction_events": str(prediction_events_path),
        "monitoring_outputs": {
            name: str(path) for name, path in monitoring_outputs.items()
        },
    }
    manifest_path = output_directory / "00_complete_platform_demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return {
        "manifest": manifest_path,
        "feature_contract": feature_contract_path,
        "release_manifest": training_result.release_manifest_path,
        "prediction_events": prediction_events_path,
        **{f"monitoring_{name}": path for name, path in monitoring_outputs.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-snapshot", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--feature", action="append", default=[])
    parser.add_argument("--maturity-cutoff", type=utc_instant, required=True)
    parser.add_argument("--simulate-label-delay-hours", type=int)
    parser.add_argument("--maximum-feature-count", type=int, default=12)
    args = parser.parse_args()
    outputs = run_complete_demo(
        feature_snapshot_path=args.feature_snapshot,
        output_directory=args.output_directory,
        requested_features=tuple(args.feature),
        label_maturity_cutoff=args.maturity_cutoff,
        simulate_label_delay_hours=args.simulate_label_delay_hours,
        maximum_feature_count=args.maximum_feature_count,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
