"""Transactional nightly compaction from Redis streams into historical storage.

The coordinator implements an at-least-once ingestion protocol with idempotent
historical writes:

1. read from the durable Redis stream after the persisted watermark;
2. validate each decoded record with Pydantic and the batch with Polars;
3. write events and a batch manifest inside one database transaction;
4. advance watermarks only after all writes succeed.

Redis stream retention can be managed separately after downstream durability is
confirmed.  The reference implementation does not delete source entries.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from uuid import uuid4

import polars as pl

from .contracts import (
    HistoricalBatchManifestContract,
    FeatureSnapshotContract,
    LabelEventContract,
    PredictionEventContract,
    TransactionEventContract,
    ValidationDisposition,
)
from .historical_store import HistoricalPostgreSQLRepository
from .realtime_state_store import RedisRealtimeStateStore
from .validation import PolarsBatchContractValidator


class NightlyHistoricalBatchCoordinator:
    """Compact one zone's Redis streams into the historical repository."""

    def __init__(
        self,
        realtime_store: RedisRealtimeStateStore,
        historical_repository: HistoricalPostgreSQLRepository,
        *,
        source_name: str = "redis_realtime_ingestion",
        schema_version: str = "3.0.0",
        policy_version: str = "nightly_compaction_v1",
        validator: PolarsBatchContractValidator | None = None,
    ) -> None:
        self.realtime_store = realtime_store
        self.historical_repository = historical_repository
        self.source_name = source_name
        self.schema_version = schema_version
        self.policy_version = policy_version
        self.validator = validator or PolarsBatchContractValidator()

    @staticmethod
    def _utcnow() -> datetime:
        return datetime.now(timezone.utc).replace(tzinfo=None)

    def compact_zone(
        self,
        *,
        zone: str,
        maximum_stream_entries: int = 100_000,
    ) -> HistoricalBatchManifestContract:
        """Compact four independently advancing Redis streams atomically.

        Transaction, label, feature-snapshot, and prediction streams have
        separate watermarks because delayed supervision and model inference do
        not advance in lockstep with event ingestion.  Every non-empty family is
        validated before the database transaction.  Watermarks advance only
        after all writes, the manifest, and the watermark row commit together.
        """
        if maximum_stream_entries < 1:
            raise ValueError("maximum_stream_entries must be positive")

        started = self._utcnow()
        watermark = self.historical_repository.get_watermark(
            source_name=self.source_name,
            zone=zone,
        )
        transaction_entries = self.realtime_store.read_stream_since(
            stream_key=self.realtime_store.transaction_stream_key(zone),
            last_id=watermark["last_transaction_stream_id"],
            count=maximum_stream_entries,
        )
        label_entries = self.realtime_store.read_stream_since(
            stream_key=self.realtime_store.label_stream_key(zone),
            last_id=watermark["last_label_stream_id"],
            count=maximum_stream_entries,
        )
        feature_entries = self.realtime_store.read_stream_since(
            stream_key=self.realtime_store.feature_stream_key(zone),
            last_id=watermark["last_feature_stream_id"],
            count=maximum_stream_entries,
        )
        prediction_entries = self.realtime_store.read_stream_since(
            stream_key=self.realtime_store.prediction_stream_key(zone),
            last_id=watermark["last_prediction_stream_id"],
            count=maximum_stream_entries,
        )

        transactions = [
            TransactionEventContract.model_validate(
                {key: value for key, value in payload.items() if key != "zone"}
            ).model_dump()
            for _, payload in transaction_entries
        ]
        labels = [
            LabelEventContract.model_validate(payload).model_dump()
            for _, payload in label_entries
        ]
        features = [
            FeatureSnapshotContract.model_validate(payload).model_dump()
            for _, payload in feature_entries
        ]
        predictions = [
            PredictionEventContract.model_validate(payload).model_dump()
            for _, payload in prediction_entries
        ]

        validation_reports = []
        if transactions:
            validation_reports.append(
                self.validator.validate_transaction_events(
                    pl.DataFrame(transactions).lazy(),
                    entity_column="entity_id",
                    timestamp_column="transaction_timestamp",
                    amount_column="transaction_amount",
                    channel_column="channel",
                )
            )
        if labels:
            validation_reports.append(
                self.validator.validate_label_events(
                    pl.DataFrame(labels).lazy(),
                    entity_column="entity_id",
                )
            )
        if features:
            validation_reports.append(
                self.validator.validate_feature_snapshots(
                    pl.DataFrame(features).lazy(),
                    entity_column="entity_id",
                )
            )
        if predictions:
            validation_reports.append(
                self.validator.validate_prediction_events(
                    pl.DataFrame(predictions).lazy()
                )
            )
        disposition = (
            ValidationDisposition.PASS
            if all(report.successful for report in validation_reports)
            else ValidationDisposition.FAIL
        )

        def first_id(entries: list[tuple[str, dict[str, object]]]) -> str | None:
            return entries[0][0] if entries else None

        def last_id(
            entries: list[tuple[str, dict[str, object]]],
            prior: str,
        ) -> str:
            return entries[-1][0] if entries else prior

        transaction_end = last_id(
            transaction_entries,
            watermark["last_transaction_stream_id"],
        )
        label_end = last_id(label_entries, watermark["last_label_stream_id"])
        feature_end = last_id(feature_entries, watermark["last_feature_stream_id"])
        prediction_end = last_id(
            prediction_entries,
            watermark["last_prediction_stream_id"],
        )

        completed = self._utcnow()
        digest_payload = json.dumps(
            {
                "zone": zone,
                "transaction_ids": [entry_id for entry_id, _ in transaction_entries],
                "label_ids": [entry_id for entry_id, _ in label_entries],
                "feature_ids": [entry_id for entry_id, _ in feature_entries],
                "prediction_ids": [entry_id for entry_id, _ in prediction_entries],
                "validation_reports": [
                    report.model_dump(mode="json") for report in validation_reports
                ],
            },
            sort_keys=True,
        )
        manifest = HistoricalBatchManifestContract(
            batch_id=f"batch-{uuid4().hex}",
            source_name=self.source_name,
            zone=zone,
            started_timestamp=started,
            completed_timestamp=completed,
            source_stream_start_id=(
                first_id(transaction_entries)
                or watermark["last_transaction_stream_id"]
            ),
            source_stream_end_id=transaction_end,
            transaction_stream_start_id=first_id(transaction_entries),
            transaction_stream_end_id=transaction_end,
            label_stream_start_id=first_id(label_entries),
            label_stream_end_id=label_end,
            feature_stream_start_id=first_id(feature_entries),
            feature_stream_end_id=feature_end,
            prediction_stream_start_id=first_id(prediction_entries),
            prediction_stream_end_id=prediction_end,
            transaction_event_count=len(transactions),
            label_event_count=len(labels),
            feature_snapshot_count=len(features),
            prediction_event_count=len(predictions),
            validation_disposition=disposition,
            schema_version=self.schema_version,
            policy_version=self.policy_version,
            checksum=sha256(digest_payload.encode()).hexdigest(),
        )
        if disposition is ValidationDisposition.FAIL:
            return manifest

        with self.historical_repository.engine.begin() as connection:
            self.historical_repository.write_transaction_events(
                transactions,
                zone=zone,
                connection=connection,
            )
            self.historical_repository.write_label_events(
                labels,
                connection=connection,
            )
            self.historical_repository.write_feature_snapshots(
                features,
                connection=connection,
            )
            self.historical_repository.write_prediction_events(
                predictions,
                connection=connection,
            )
            self.historical_repository.write_batch_manifest(
                manifest.model_dump(mode="python"),
                connection=connection,
            )
            self.historical_repository.set_watermark(
                source_name=self.source_name,
                zone=zone,
                last_transaction_stream_id=transaction_end,
                last_label_stream_id=label_end,
                last_feature_stream_id=feature_end,
                last_prediction_stream_id=prediction_end,
                connection=connection,
            )
        return manifest
