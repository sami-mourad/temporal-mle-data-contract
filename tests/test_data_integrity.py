"""Failure injection and replay checks for the four-stream writer and data cuts."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import fakeredis
import polars as pl
import pytest
from sqlalchemy import func, select

from temporal_mle import (
    DelayedSupervisionReplayBuilder,
    FeatureSnapshotContract,
    HistoricalPostgreSQLRepository,
    HistoricalStreamReplaySimulator,
    NightlyHistoricalBatchCoordinator,
    PolarsBatchContractValidator,
    RedisRealtimeStateStore,
    TemporalDatasetSplitter,
    TransactionEventContract,
)

NOW = datetime(2024, 1, 1, tzinfo=UTC).replace(tzinfo=None)
LATER = NOW + timedelta(days=1)
ZONE = "zone-00"


@pytest.fixture
def db(tmp_path):
    repo = HistoricalPostgreSQLRepository(f"sqlite:///{tmp_path / 'history.db'}")
    repo.create_schema()
    return repo


@pytest.fixture
def store():
    return RedisRealtimeStateStore(fakeredis.FakeRedis(), zone_count=1)


def event(at=NOW, amount=1):
    return {
        "transaction_timestamp": at,
        "transaction_amount": amount,
        "entity_id": 1,
        "channel": "card",
        "transaction_id": str(at),
    }


def snapshot(at=NOW, x=1, service="a"):
    return {
        "entity_id": 1,
        "evaluation_timestamp": at,
        "sample_id": str(at),
        "feature_service_name": service,
        "feature_schema_version": "1",
        "features": {"x": x},
    }


def prediction(at=NOW):
    return {
        "entity_id": 1,
        "evaluation_timestamp": NOW,
        "sample_id": "s",
        "prediction_id": str(at),
        "prediction_timestamp": at,
        "model_name": "m",
        "model_version": "1",
        "feature_schema_version": "1",
        "fraud_probability": 0.5,
        "decision_threshold": 0.5,
        "predicted_positive": True,
    }


def rows(db, table):
    with db.engine.connect() as conn:
        return conn.scalar(select(func.count()).select_from(table))


def cursor(db):
    return db.get_watermark(source_name="redis_realtime_ingestion", zone=ZONE)


@pytest.mark.parametrize("value", [True, 0, "12345", "2024-01-01T00:00:00+28:00"])
def test_invalid_event_times(value):
    with pytest.raises(ValueError):
        TransactionEventContract.model_validate(event(value))


@pytest.mark.parametrize(
    "value", [True, "1", float("nan"), float("inf"), float("-inf")]
)
def test_bad_amounts_or_probabilities_never_published(store, value):
    with pytest.raises(ValueError):
        store.append_transaction_events([event(amount=value)])
    with pytest.raises(ValueError):
        store.write_prediction_event({**prediction(), "fraud_probability": value})
    assert not store.client.keys()


def test_nested_mutation_revalidated(store):
    value = FeatureSnapshotContract.model_validate(snapshot())
    value.features["x"] = float("nan")
    with pytest.raises(ValueError):
        store.write_feature_snapshot(value)
    assert not store.client.keys()


def test_canonical_digest_and_pinned_retry(store, db):
    key = store.transaction_stream_key(ZONE)
    row = TransactionEventContract.model_validate(event()).model_dump(mode="json")
    store.client.xadd(key, {"payload": json.dumps(row)}, id="1-0")
    before = cursor(db)
    writer = NightlyHistoricalBatchCoordinator(store, db)
    original = writer.compact_zone(zone=ZONE)
    assert writer.compact_zone(zone=ZONE, expected_watermark=before) == original
    assert writer.compact_zone(zone=ZONE).transaction_event_count == 0
    assert rows(db, db.batch_manifests) == 1
    # Same Redis ID, altered content. This is no longer an exact retry.
    store.client.delete(key)
    row["transaction_amount"] = 999
    store.client.xadd(key, {"payload": json.dumps(row)}, id="1-0")
    with pytest.raises(RuntimeError, match="stale"):
        writer.compact_zone(zone=ZONE, expected_watermark=before)
    assert rows(db, db.batch_manifests) == 1
    assert db.table_dataframe("transaction_events")["transaction_amount"].item() == 1


def test_failed_compaction_is_atomic(db, store, monkeypatch):
    store.append_transaction_events([event()])
    store.write_feature_snapshot(snapshot())
    store.write_prediction_event(prediction())
    store.append_label_events(
        [
            {
                "entity_id": 1,
                "label_available_timestamp": LATER,
                "label_value": "Reported",
            }
        ]
    )
    writer = NightlyHistoricalBatchCoordinator(store, db)
    before = cursor(db)
    original = db.write_batch_manifest

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected loss before commit")

    with monkeypatch.context() as m:
        m.setattr(db, "write_batch_manifest", fail)
        with pytest.raises(RuntimeError, match="injected"):
            writer.compact_zone(zone=ZONE)
    assert cursor(db) == before
    tables = (
        db.transaction_events,
        db.feature_snapshots,
        db.prediction_events,
        db.label_events,
        db.batch_manifests,
    )
    assert all(rows(db, table) == 0 for table in tables)
    writer.compact_zone(zone=ZONE)
    assert all(rows(db, table) == 1 for table in tables)
    assert all(value != "0-0" for value in cursor(db).values())


def test_two_compactors_race_with_distinct_slices(store, db, monkeypatch):
    store.append_transaction_events([event(), event(LATER)])
    writer = NightlyHistoricalBatchCoordinator(store, db)
    barrier = threading.Barrier(2)
    read_initial = db.get_watermark

    def read(**kwargs):
        initial = read_initial(**kwargs)
        barrier.wait(timeout=10)
        return initial

    def run(count):
        try:
            return writer.compact_zone(zone=ZONE, maximum_stream_entries=count)
        except RuntimeError as exc:
            assert "stale" in str(exc)
            return None

    with monkeypatch.context() as m:
        m.setattr(db, "get_watermark", read)
        with ThreadPoolExecutor(max_workers=2) as pool:
            winners = [m for m in pool.map(run, [1, 2]) if m is not None]
    assert len(winners) == rows(db, db.batch_manifests) == 1
    assert (
        cursor(db)["last_transaction_stream_id"] == winners[0].transaction_stream_end_id
    )
    assert rows(db, db.transaction_events) == winners[0].transaction_event_count


@pytest.mark.parametrize(
    "invalid",
    ["0", "1-1-1", "01-0", "1--1", "1e2-0", "18446744073709551616-0", True, None],
)
def test_invalid_cursor_is_refused(db, store, invalid):
    before = cursor(db)
    with pytest.raises(ValueError, match="stream"):
        NightlyHistoricalBatchCoordinator(store, db).compact_zone(
            zone=ZONE, expected_watermark={**before, "last_feature_stream_id": invalid}
        )
    assert cursor(db) == before


def test_delayed_events_never_regress_online_state(store):
    store.append_label_events(
        [
            {"entity_id": 1, "label_available_timestamp": at, "label_value": "Reported"}
            for at in [LATER, NOW]
        ]
    )
    store.write_feature_snapshot(snapshot(LATER))
    store.write_feature_snapshot(snapshot(NOW, service="b"))
    store.write_prediction_event(prediction(LATER))
    # A TTL on the online value must not erase the acknowledged maximum.
    store.client.delete(
        store._entity_key(1, "features:a"), store._entity_key(1, "latest_prediction")
    )
    with pytest.raises(ValueError, match="stale"):
        store.write_feature_snapshot(snapshot())
    with pytest.raises(ValueError, match="stale"):
        store.write_prediction_event(prediction())
    store.write_feature_snapshot(snapshot(), allow_stale_write=True)
    store.write_prediction_event(prediction(), allow_stale_write=True)
    state = store.read_entity_state(1)
    assert state.latest_prediction_timestamp == LATER
    assert state.latest_feature_evaluation_timestamp == LATER
    assert state.label_available_timestamp == LATER
    assert store.read_feature_snapshot(entity_id=1, feature_service_name="a") is None


def test_racing_event_retries_redis_transaction(store, monkeypatch):
    pipeline = store.client.pipeline
    raced = False

    def intercepted(**kwargs):
        pipe = pipeline(**kwargs)
        execute = pipe.execute

        def concurrent_write():
            nonlocal raced
            if not raced:
                raced = True
                store.append_transaction_events([event(LATER)])
            return execute()

        pipe.execute = concurrent_write
        return pipe

    monkeypatch.setattr(store.client, "pipeline", intercepted)
    store.append_transaction_events([event()])
    assert raced
    assert store.read_entity_state(1).event_time_watermark == LATER
    assert store.client.xlen(store.transaction_stream_key(ZONE)) == 2


def test_utc_and_equal_instant_conflicts(store):
    store.write_feature_snapshot(snapshot("2024-01-01T01:00:00+01:00"))
    assert store.read_entity_state(1).latest_feature_evaluation_timestamp == NOW
    with pytest.raises(ValueError, match="conflict"):
        store.write_feature_snapshot(snapshot("2024-01-01T00:00:00Z", x=2))


def test_only_matured_labels_at_training_cut():
    frame = pl.LazyFrame(
        {
            "AlertID": [1, 2, 3, 4],
            "event_anchor_timestamp": [NOW, NOW, NOW, LATER],
            "label_value": ["Reported", "Reported", None, "Dismissed"],
            "label_available_timestamp": [
                LATER,
                LATER + timedelta(seconds=1),
                NOW,
                LATER,
            ],
        }
    )
    for assembly in [None, LATER + timedelta(days=2)]:
        splits = TemporalDatasetSplitter().split(
            frame,
            training_end=LATER,
            validation_end=LATER + timedelta(days=1),
            training_assembly_timestamp=assembly,
        )
        assert splits["training"].collect()["AlertID"].to_list() == [1]
        assert splits["validation"].collect()["AlertID"].to_list() == [4]
    with pytest.raises(ValueError, match="label_available_timestamp"):
        TemporalDatasetSplitter().split(
            frame.drop("label_available_timestamp"),
            training_end=LATER,
            validation_end=LATER + timedelta(days=1),
        )


def test_pending_rows_hide_raw_outcome_and_delay_and_never_fit_future_features():
    schedule = pl.LazyFrame(
        {
            "AlertID": [1, 2],
            "evaluation_timestamp": [NOW, LATER],
            "final_outcome": ["Reported", "Dismissed"],
        }
    )
    labels = pl.LazyFrame(
        {
            "AlertID": [1, 2],
            "label_available_timestamp": [LATER, NOW],
            "label_value": ["Reported", "Dismissed"],
            "simulated_review_delay_days": [1, 0],
        }
    )
    replay = DelayedSupervisionReplayBuilder()
    pending = replay.annotate_evaluation_schedule(schedule, labels).collect()
    assert "label_value" not in pending.columns
    assert "final_outcome" not in pending.columns
    assert "simulated_review_delay_days" not in pending.columns
    assert pending["visible_label_value"][0] is None
    assert (
        replay.matured_training_examples(
            schedule.drop("final_outcome"), labels, training_cutoff_timestamp=NOW
        )
        .collect()
        .is_empty()
    )


def test_nulls_and_empty_batches_do_not_pass_by_reduction():
    validator = PolarsBatchContractValidator()
    frame = pl.LazyFrame(
        {
            "label_available_timestamp": [NOW, None],
            "label_value": ["Reported", "Dismissed"],
        }
    )
    for invalid in [frame, frame.limit(0)]:
        assert not validator.validate_matured_training_examples(
            invalid, training_cutoff_timestamp=NOW
        ).successful
    predictions = pl.LazyFrame(
        [prediction(), {**prediction(LATER), "fraud_probability": None}]
    )
    assert not validator.validate_prediction_events(predictions).successful


def test_schedule_includes_terminal_anchor_once():
    end = LATER + timedelta(minutes=5)
    segments = pl.LazyFrame(
        {
            "AlertID": [1, 2, 3],
            "segment_start_timestamp": [NOW] * 3,
            "event_anchor_timestamp": [LATER, end, NOW],
            "final_outcome": ["Reported"] * 3,
        }
    )
    schedule = (
        HistoricalStreamReplaySimulator(pl.LazyFrame(), segments)
        .evaluation_schedule(warmup="1d", every="1d")
        .collect()
    )
    assert schedule["evaluation_timestamp"].to_list() == [LATER, LATER, end]
    assert "final_outcome" not in schedule.columns
    assert schedule["sample_id"].n_unique() == 3


def test_immutable_payload_and_direct_sql_validation(db):
    assert db.write_transaction_events([event(), event()], zone=ZONE) == 1
    assert db.write_transaction_events([event()], zone=ZONE) == 0
    with pytest.raises(ValueError, match="conflict"):
        db.write_transaction_events([event(LATER), event(amount=4)], zone=ZONE)
    assert rows(db, db.transaction_events) == 1
    with pytest.raises(ValueError):
        db.write_feature_snapshots([snapshot(x=float("inf"))])
    with pytest.raises(ValueError):
        db.write_prediction_events([{**prediction(), "predicted_positive": False}])
    assert rows(db, db.feature_snapshots) == rows(db, db.prediction_events) == 0


def test_cold_start_validates_before_writes(db):
    from temporal_mle import (
        PolarsTemporalDatasetPreparer,
        TemporalMLEDataLayerOrchestrator,
    )

    def initialize(amount):
        return TemporalMLEDataLayerOrchestrator(
            historical_repository=db
        ).initialize_cold_start_history(
            PolarsTemporalDatasetPreparer(
                pl.LazyFrame(
                    {
                        "AlertID": [1],
                        "alert_raised_timestamp": [LATER],
                        "final_outcome": ["Reported"],
                    }
                ),
                pl.LazyFrame(
                    {
                        "AlertID": [1],
                        "Timestamp": [NOW],
                        "Size": [amount],
                        "Channel": ["cash"],
                    }
                ),
            ),
            minimum_transaction_count=1,
            persist=True,
        )

    with pytest.raises(ValueError, match="transaction_amount_finite"):
        initialize(float("nan"))
    assert rows(db, db.segment_metadata) == 0
    initialize(1.0)
    initialize(1.0)
    assert (
        rows(db, db.segment_metadata)
        == rows(db, db.label_events)
        == rows(db, db.transaction_events)
        == 1
    )


def test_stream_ambiguity_and_bad_cached_bytes_are_refused(store, db):
    store.write_feature_snapshot(snapshot())
    store.client.hset(store._entity_key(1, "features:a"), "features", '{"x":NaN}')
    with pytest.raises(ValueError):
        store.read_feature_snapshot(entity_id=1, feature_service_name="a")
    store.client.xadd(
        store.feature_stream_key(ZONE), {"payload": '{"entity_id":1,"entity_id":2}'}
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        NightlyHistoricalBatchCoordinator(store, db).compact_zone(zone=ZONE)
    assert rows(db, db.feature_snapshots) == rows(db, db.batch_manifests) == 0


def test_repeated_physical_deliveries_have_one_logical_effect(store, db):
    for _ in range(2):
        store.write_prediction_event(prediction())
        store.write_feature_snapshot(snapshot())
        store.append_label_events(
            [
                {
                    "entity_id": 1,
                    "label_available_timestamp": LATER,
                    "label_value": "Reported",
                }
            ]
        )
    manifest = NightlyHistoricalBatchCoordinator(store, db).compact_zone(zone=ZONE)
    assert (
        manifest.prediction_event_count
        == manifest.feature_snapshot_count
        == manifest.label_event_count
        == 2
    )
    assert (
        rows(db, db.label_events)
        == rows(db, db.prediction_events)
        == rows(db, db.feature_snapshots)
        == 1
    )


def test_fitting_cut_honours_timezone_offsets():
    from datetime import timezone

    offset = timezone(timedelta(hours=2))
    frame = pl.LazyFrame(
        {
            "event_anchor_timestamp": [LATER.replace(tzinfo=offset)],
            "label_available_timestamp": [LATER.replace(tzinfo=timezone.utc)],
            "label_value": ["Reported"],
        }
    )
    split = TemporalDatasetSplitter().split(
        frame, training_end=LATER, validation_end=LATER + timedelta(days=1)
    )
    assert split["training"].collect().height == 1


def test_process_exit_before_commit_and_restart(store, db):
    import os
    import subprocess
    import sys
    from pathlib import Path

    key = store.transaction_stream_key(ZONE)
    data = TransactionEventContract.model_validate(event()).model_dump_json()
    store.client.xadd(key, {"payload": data}, id="1-0")
    source = Path(__file__).resolve().parents[1] / "src"
    child = """
import os,sys
import fakeredis
from temporal_mle import HistoricalPostgreSQLRepository,NightlyHistoricalBatchCoordinator,RedisRealtimeStateStore
repo=HistoricalPostgreSQLRepository(sys.argv[1])
store=RedisRealtimeStateStore(fakeredis.FakeRedis(),zone_count=1)
store.client.xadd(sys.argv[2],{"payload":sys.argv[3]},id="1-0")
original=repo.write_batch_manifest
def stop(*args,**kwargs):
    original(*args,**kwargs)
    os._exit(91)
repo.write_batch_manifest=stop
NightlyHistoricalBatchCoordinator(store,repo).compact_zone(zone="zone-00")
"""
    result = subprocess.run(
        [sys.executable, "-c", child, db.connection_url, key, data],
        env={**os.environ, "PYTHONPATH": str(source)},
        check=False,  # The child intentionally exits with code 91 before commit.
        timeout=45,
    )
    assert result.returncode == 91
    before = cursor(db)
    assert set(before.values()) == {"0-0"}
    assert rows(db, db.transaction_events) == rows(db, db.batch_manifests) == 0
    writer = NightlyHistoricalBatchCoordinator(store, db)
    committed = writer.compact_zone(zone=ZONE)
    assert writer.compact_zone(zone=ZONE, expected_watermark=before) == committed
    assert rows(db, db.transaction_events) == rows(db, db.batch_manifests) == 1


def test_utc_clock_helper_preserves_sql_convention():
    from temporal_mle.contracts import utc_naive

    assert utc_naive(NOW) == utc_naive(NOW.replace(tzinfo=UTC)) == NOW
    with pytest.raises(TypeError, match="expected datetime"):
        utc_naive("2024-01-01")
