"""Simulate transaction streaming, Redis state, nightly compaction, and labels.

The demo uses fakeredis and SQLite by default, so it requires neither Docker nor
a running Redis/PostgreSQL service.  Replace those clients with real connection
URLs without changing the data-layer interfaces.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import fakeredis
import polars as pl

from temporal_mle import (
    HistoricalPostgreSQLRepository,
    HistoricalStreamReplaySimulator,
    LabelAvailabilityPolicyContract,
    NightlyHistoricalBatchCoordinator,
    PolarsTemporalDatasetPreparer,
    RedisRealtimeStateStore,
    TemporalLabelAvailabilitySimulator,
    TransactionEventContract,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alerts", required=True)
    parser.add_argument("--transactions", required=True)
    parser.add_argument("--work-directory", default="data/replay_demo")
    parser.add_argument("--entity-limit", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    work = Path(args.work_directory)
    work.mkdir(parents=True, exist_ok=True)

    preparer = PolarsTemporalDatasetPreparer.from_synthaml_csv(
        args.alerts,
        args.transactions,
    )
    segments = (
        preparer.segment_metadata()
        .sort("event_anchor_timestamp", descending=True)
        .head(args.entity_limit)
    )
    transactions = preparer.point_in_time_transactions(selected_segments=segments)

    replay = HistoricalStreamReplaySimulator(transactions, segments)
    redis_store = RedisRealtimeStateStore(fakeredis.FakeRedis(), zone_count=4)
    history = HistoricalPostgreSQLRepository(f"sqlite:///{work / 'replay_history.db'}")
    history.create_schema()
    coordinator = NightlyHistoricalBatchCoordinator(redis_store, history)

    for chunk_timestamp, chunk in replay.iter_chunks(chunk_interval="1d"):
        events = [
            TransactionEventContract(
                entity_id=row["AlertID"],
                transaction_timestamp=row["Timestamp"],
                transaction_amount=row["Size"],
                channel=row["Channel"],
                source_partition=chunk_timestamp.isoformat(),
                ingestion_timestamp=chunk_timestamp,
            )
            for row in chunk.iter_rows(named=True)
        ]
        redis_store.append_transaction_events(events)
        for zone in sorted(
            {redis_store.zone_for_entity(event.entity_id) for event in events}
        ):
            coordinator.compact_zone(zone=zone)

    policy = LabelAvailabilityPolicyContract(
        reported_minimum_delay_days=30,
        reported_maximum_delay_days=120,
        dismissed_minimum_delay_days=7,
        dismissed_maximum_delay_days=30,
    )
    label_events = (
        TemporalLabelAvailabilitySimulator(policy)
        .build_label_events(segments)
        .collect()
    )
    # In a real replay, append each label only when the replay clock reaches its
    # label_available_timestamp.  The compact demo publishes them after the
    # transaction replay to demonstrate the independent stream.
    redis_store.append_label_events(
        label_events.select(
            pl.col("AlertID").alias("entity_id"),
            "label_value",
            "label_available_timestamp",
            "alert_raised_timestamp",
            "label_source",
            "label_availability_policy_version",
            "label_delay_is_simulated",
        ).to_dicts()
    )
    for zone in sorted(
        {
            redis_store.zone_for_entity(entity)
            for entity in label_events["AlertID"].to_list()
        }
    ):
        coordinator.compact_zone(zone=zone)

    print("Delayed-supervision replay complete")
    print(history.table_dataframe("historical_batch_manifests"))


if __name__ == "__main__":
    main()
