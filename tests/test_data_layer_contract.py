from __future__ import annotations

from datetime import datetime
from pathlib import Path

import fakeredis
import polars as pl
import pytest

from temporal_mle import (
    DelayedSupervisionReplayBuilder,
    FeatureSnapshotContract,
    HistoricalPostgreSQLRepository,
    HistoricalStreamReplaySimulator,
    LabelAvailabilityPolicyContract,
    NightlyHistoricalBatchCoordinator,
    PolarsBatchContractValidator,
    PolarsDetectionTrajectoryFeatureEngine,
    PolarsTemporalDatasetPreparer,
    PolarsTransactionSegmentStaticFeatureEngine,
    RedisRealtimeStateStore,
    TemporalLabelAvailabilitySimulator,
    TransactionEventContract,
)


def sample_frames() -> tuple[pl.LazyFrame, pl.LazyFrame]:
    alerts = pl.DataFrame(
        {
            "AlertID": [1, 2],
            "final_outcome": ["Reported", "Dismissed"],
            "alert_raised_timestamp": [
                datetime(2021, 1, 10),
                datetime(2021, 1, 15),
            ],
        }
    ).lazy()
    transactions = pl.DataFrame(
        {
            "AlertID": [1, 1, 1, 2, 2, 2],
            "Timestamp": [
                datetime(2021, 1, 1, 0, 0),
                datetime(2021, 1, 1, 0, 5),
                datetime(2021, 1, 2, 0, 0),
                datetime(2021, 1, 3, 0, 0),
                datetime(2021, 1, 3, 1, 0),
                datetime(2021, 1, 4, 0, 0),
            ],
            "Entry": ["Credit", "Debit", "Credit", "Debit", "Debit", "Credit"],
            "Type": ["Card", "Wire", "Cash", "Card", "Wire", "Card"],
            "Size": [1.0, 2.0, -1.0, 3.0, 4.0, 5.0],
        }
    ).lazy()
    return alerts, transactions


def prepared() -> tuple[PolarsTemporalDatasetPreparer, dict[str, pl.LazyFrame]]:
    alerts, transactions = sample_frames()
    preparer = PolarsTemporalDatasetPreparer(alerts, transactions)
    return preparer, preparer.prepare(minimum_transaction_count=1)


def test_event_anchor_is_latest_transaction_not_alert_date() -> None:
    preparer, artifacts = prepared()
    metadata = artifacts["segment_metadata"].sort("AlertID").collect()
    assert metadata[0, "event_anchor_timestamp"] == datetime(2021, 1, 2)
    assert metadata[0, "alert_raised_timestamp"] == datetime(2021, 1, 10)
    assert metadata[0, "alert_generation_lag_seconds"] == 8 * 86_400
    assert (
        metadata[0, "seconds_since_previous_transaction_at_event_anchor"]
        == 23 * 3600 + 55 * 60
    )
    channels = preparer.normalized_transactions().select("Channel").unique().collect()
    assert "credit__card" in channels["Channel"].to_list()


def test_static_features_use_terminal_event_anchor() -> None:
    _, artifacts = prepared()
    engine = PolarsTransactionSegmentStaticFeatureEngine(
        artifacts["historical_transactions"],
        artifacts["segment_metadata"],
        segment_context_columns=("final_outcome", "alert_raised_timestamp"),
    )
    features = engine.entity_features().sort("AlertID").collect()
    assert "seconds_since_last_transaction_at_event_anchor" not in features.columns
    assert (
        features[0, "seconds_since_previous_transaction_at_event_anchor"]
        == 23 * 3600 + 55 * 60
    )
    assert features[0, "transaction_count"] == 3


def test_label_availability_is_separate_and_deterministic() -> None:
    _, artifacts = prepared()
    policy = LabelAvailabilityPolicyContract(
        reported_minimum_delay_days=30,
        reported_maximum_delay_days=30,
        dismissed_minimum_delay_days=7,
        dismissed_maximum_delay_days=7,
    )
    simulator = TemporalLabelAvailabilitySimulator(policy)
    labels = (
        simulator.build_label_events(artifacts["segment_metadata"])
        .sort("AlertID")
        .collect()
    )
    assert labels[0, "label_available_timestamp"] == datetime(2021, 2, 9)
    assert labels[1, "label_available_timestamp"] == datetime(2021, 1, 22)
    assert labels[0, "label_delay_is_simulated"] is True


def test_replay_never_defaults_pending_to_dismissed() -> None:
    _, artifacts = prepared()
    labels = TemporalLabelAvailabilitySimulator(
        LabelAvailabilityPolicyContract(
            reported_minimum_delay_days=30,
            reported_maximum_delay_days=30,
            dismissed_minimum_delay_days=7,
            dismissed_maximum_delay_days=7,
        )
    ).build_label_events(artifacts["segment_metadata"])
    schedule = pl.DataFrame(
        {
            "AlertID": [1, 1],
            "sample_id": ["1::early", "1::late"],
            "evaluation_timestamp": [datetime(2021, 1, 2), datetime(2021, 2, 10)],
            "event_anchor_timestamp": [datetime(2021, 1, 2), datetime(2021, 1, 2)],
        }
    ).lazy()
    builder = DelayedSupervisionReplayBuilder()
    early = builder.annotate_evaluation_schedule(
        schedule.filter(pl.col("sample_id") == "1::early"), labels
    ).collect()
    assert early[0, "supervision_state"] == "pending"
    assert early[0, "visible_label_value"] is None
    late = builder.annotate_evaluation_schedule(
        schedule.filter(pl.col("sample_id") == "1::late"),
        labels,
        replay_clock_timestamp=datetime(2021, 2, 10),
    ).collect()
    assert late[0, "supervision_state"] == "observed"
    assert late[0, "visible_label_value"] == "Reported"


def test_detection_engine_requires_no_label_and_uses_event_anchor() -> None:
    _, artifacts = prepared()
    segments = artifacts["segment_metadata"].select("AlertID", "event_anchor_timestamp")
    engine = PolarsDetectionTrajectoryFeatureEngine(
        artifacts["historical_transactions"].select(
            "AlertID", "Timestamp", "Size", "Channel"
        ),
        segments,
        base_interval="5m",
    )
    states = engine.detection_states(metric_windows=("5m",), detection_horizon="1h")
    counts = states.group_by("AlertID", "Channel").agg(pl.len().alias("n")).collect()
    # Each entity/channel receives exactly twelve five-minute endpoints in one hour.
    assert set(counts["n"].to_list()) == {12}
    assert "final_outcome" not in states.collect_schema().names()


def test_polars_validation_reports_temporal_contract() -> None:
    _preparer, artifacts = prepared()
    validator = PolarsBatchContractValidator()
    tx_report = validator.validate_transaction_events(
        artifacts["historical_transactions"],
        entity_column="AlertID",
        timestamp_column="Timestamp",
        amount_column="Size",
        channel_column="Channel",
    )
    segment_report = validator.validate_segment_metadata(artifacts["segment_metadata"])
    assert tx_report.successful
    assert segment_report.successful


def test_redis_realtime_store_holds_bounded_serving_state() -> None:
    client = fakeredis.FakeRedis()
    store = RedisRealtimeStateStore(client, zone_count=4)
    event = TransactionEventContract(
        entity_id=1,
        transaction_timestamp=datetime(2021, 1, 1, 12, 0),
        transaction_amount=10.0,
        channel="credit__card",
        transaction_id="tx-1",
    )
    ids = store.append_transaction_events([event])
    assert len(ids) == 1
    recent = store.read_recent_transactions(
        entity_id=1,
        start_timestamp=datetime(2021, 1, 1),
        end_timestamp=datetime(2021, 1, 2),
    )
    assert recent[0]["transaction_id"] == "tx-1"
    store.write_feature_snapshot(
        FeatureSnapshotContract(
            sample_id="sample-1",
            entity_id=1,
            evaluation_timestamp=datetime(2021, 1, 1, 12, 0),
            event_anchor_timestamp=datetime(2021, 1, 1, 12, 0),
            feature_service_name="aml_detection",
            feature_schema_version="v1",
            features={"count_1h": 3, "z_count_1h": 2.1},
        )
    )
    assert (
        store.read_feature_snapshot(entity_id=1, feature_service_name="aml_detection")[
            "features"
        ]["count_1h"]
        == 3
    )


def test_historical_repository_and_nightly_compaction(tmp_path: Path) -> None:
    client = fakeredis.FakeRedis()
    realtime = RedisRealtimeStateStore(client, zone_count=1)
    repository = HistoricalPostgreSQLRepository(f"sqlite:///{tmp_path / 'history.db'}")
    repository.create_schema()
    realtime.append_transaction_events(
        [
            TransactionEventContract(
                entity_id=10,
                transaction_timestamp=datetime(2021, 1, 1, 0, 0),
                transaction_amount=5.0,
                channel="debit__wire",
                transaction_id="tx-10",
            )
        ]
    )
    zone = realtime.zone_for_entity(10)
    coordinator = NightlyHistoricalBatchCoordinator(realtime, repository)
    manifest = coordinator.compact_zone(zone=zone)
    assert manifest.transaction_event_count == 1
    assert repository.table_dataframe("transaction_events").height == 1
    # Idempotent second run sees no entries after the committed watermark.
    second = coordinator.compact_zone(zone=zone)
    assert second.transaction_event_count == 0
    assert repository.table_dataframe("transaction_events").height == 1


def test_historical_stream_replay_chunks_by_event_time() -> None:
    _, artifacts = prepared()
    replay = HistoricalStreamReplaySimulator(
        artifacts["historical_transactions"], artifacts["segment_metadata"]
    )
    chunks = list(replay.iter_chunks(chunk_interval="1d"))
    assert chunks
    assert chunks[0][0] <= chunks[-1][0]


def test_matured_training_assembly_uses_availability_cutoff() -> None:
    _, artifacts = prepared()
    labels = TemporalLabelAvailabilitySimulator(
        LabelAvailabilityPolicyContract(
            reported_minimum_delay_days=30,
            reported_maximum_delay_days=30,
            dismissed_minimum_delay_days=7,
            dismissed_maximum_delay_days=7,
        )
    ).build_label_events(artifacts["segment_metadata"])
    features = pl.DataFrame(
        {
            "AlertID": [1, 2],
            "sample_id": ["s1", "s2"],
            "evaluation_timestamp": [datetime(2021, 1, 2), datetime(2021, 1, 4)],
            "feature_x": [1.0, 2.0],
        }
    ).lazy()
    builder = DelayedSupervisionReplayBuilder()
    january = builder.matured_training_examples(
        features,
        labels,
        training_cutoff_timestamp=datetime(2021, 1, 31),
    ).collect()
    assert january["AlertID"].to_list() == [2]
    february = builder.matured_training_examples(
        features,
        labels,
        training_cutoff_timestamp=datetime(2021, 2, 28),
    ).collect()
    assert sorted(february["AlertID"].to_list()) == [1, 2]


def test_pydantic_pending_snapshot_cannot_expose_label() -> None:
    from pydantic import ValidationError

    from temporal_mle import EvaluationSnapshotContract

    with pytest.raises(ValidationError):
        EvaluationSnapshotContract(
            sample_id="bad",
            entity_id=1,
            evaluation_timestamp=datetime(2021, 1, 1),
            event_anchor_timestamp=datetime(2021, 1, 2),
            supervision_state="pending",
            label_value="Dismissed",
        )


def test_temporal_splitter_can_require_matured_labels() -> None:
    from temporal_mle import TemporalDatasetSplitter

    frame = pl.DataFrame(
        {
            "AlertID": [1, 2, 3],
            "event_anchor_timestamp": [
                datetime(2020, 6, 1),
                datetime(2020, 11, 1),
                datetime(2021, 2, 1),
            ],
            "label_available_timestamp": [
                datetime(2020, 7, 1),
                datetime(2021, 1, 15),
                datetime(2021, 6, 1),
            ],
            "label_value": ["Dismissed", "Reported", "Reported"],
        }
    ).lazy()
    splitter = TemporalDatasetSplitter()
    splits = splitter.split(
        frame,
        training_end=datetime(2020, 10, 1),
        validation_end=datetime(2021, 1, 1),
        training_assembly_timestamp=datetime(2021, 3, 1),
    )
    assert splits["training"].collect().height == 1
    assert splits["validation"].collect().height == 1
    assert splits["testing"].collect().height == 0


def test_nightly_compaction_persists_feature_and_prediction_streams(
    tmp_path: Path,
) -> None:
    from temporal_mle import PredictionEventContract

    client = fakeredis.FakeRedis()
    realtime = RedisRealtimeStateStore(client, zone_count=1)
    repository = HistoricalPostgreSQLRepository(
        f"sqlite:///{tmp_path / 'history_features.db'}"
    )
    repository.create_schema()

    realtime.write_feature_snapshot(
        FeatureSnapshotContract(
            sample_id="sample-42",
            entity_id=42,
            evaluation_timestamp=datetime(2021, 1, 1, 12, 0),
            event_anchor_timestamp=datetime(2021, 1, 2, 0, 0),
            feature_service_name="aml_detection",
            feature_schema_version="v2",
            features={"transaction_count_1h": 4, "z_count_1h": 2.5},
        )
    )
    realtime.write_prediction_event(
        PredictionEventContract(
            prediction_id="prediction-42",
            sample_id="sample-42",
            entity_id=42,
            prediction_timestamp=datetime(2021, 1, 1, 12, 0, 1),
            evaluation_timestamp=datetime(2021, 1, 1, 12, 0),
            model_name="aml_detector",
            model_version="1",
            fraud_probability=0.81,
            decision_threshold=0.65,
            predicted_positive=True,
            feature_schema_version="v2",
        )
    )
    coordinator = NightlyHistoricalBatchCoordinator(realtime, repository)
    manifest = coordinator.compact_zone(zone=realtime.zone_for_entity(42))
    assert manifest.feature_snapshot_count == 1
    assert manifest.prediction_event_count == 1
    assert repository.table_dataframe("feature_snapshots").height == 1
    assert repository.table_dataframe("prediction_events").height == 1


def test_great_expectations_adapter_validates_bounded_frame() -> None:
    from temporal_mle import GreatExpectationsBatchValidator

    result = GreatExpectationsBatchValidator().validate_polars_dataframe(
        pl.DataFrame({"entity_id": ["a", "b"]}).lazy(),
        asset_name="bounded_entity_frame",
        expectations=[
            {
                "type": "ExpectColumnValuesToNotBeNull",
                "column": "entity_id",
            }
        ],
    )
    assert result["success"] is True


def test_realtime_supervision_state_is_monotonic_after_label_arrival() -> None:
    client = fakeredis.FakeRedis()
    store = RedisRealtimeStateStore(client, zone_count=1)
    from temporal_mle import LabelEventContract

    store.append_label_events(
        [
            LabelEventContract(
                entity_id=99,
                label_value="Reported",
                label_available_timestamp=datetime(2021, 2, 1),
            )
        ]
    )
    store.append_transaction_events(
        [
            TransactionEventContract(
                entity_id=99,
                transaction_timestamp=datetime(2021, 2, 2),
                transaction_amount=1.0,
                channel="credit__card",
                transaction_id="later-event",
            )
        ]
    )
    assert store.read_entity_state(99).supervision_state == "observed"


def test_realtime_latest_feature_rejects_stale_replacement() -> None:
    client = fakeredis.FakeRedis()
    store = RedisRealtimeStateStore(client, zone_count=1)
    newer = FeatureSnapshotContract(
        sample_id="new",
        entity_id=1,
        evaluation_timestamp=datetime(2021, 1, 2),
        event_anchor_timestamp=datetime(2021, 1, 2),
        feature_service_name="svc",
        feature_schema_version="v1",
        features={"x": 2.0},
    )
    older = FeatureSnapshotContract(
        sample_id="old",
        entity_id=1,
        evaluation_timestamp=datetime(2021, 1, 1),
        event_anchor_timestamp=datetime(2021, 1, 2),
        feature_service_name="svc",
        feature_schema_version="v1",
        features={"x": 1.0},
    )
    store.write_feature_snapshot(newer)
    with pytest.raises(ValueError):
        store.write_feature_snapshot(older)


def test_single_event_segment_has_no_previous_transaction_gap() -> None:
    transactions = pl.DataFrame(
        {
            "AlertID": [99],
            "Timestamp": [datetime(2025, 1, 1)],
            "Size": [10.0],
            "Channel": ["credit__card"],
        }
    ).lazy()
    segments = pl.DataFrame(
        {
            "AlertID": [99],
            "event_anchor_timestamp": [datetime(2025, 1, 1)],
        }
    ).lazy()
    features = (
        PolarsTransactionSegmentStaticFeatureEngine(transactions, segments)
        .entity_features()
        .collect()
    )
    assert features[0, "previous_transaction_timestamp_at_event_anchor"] is None
    assert features[0, "seconds_since_previous_transaction_at_event_anchor"] is None
