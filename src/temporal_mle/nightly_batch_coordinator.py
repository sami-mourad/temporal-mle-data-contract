"""Transactional nightly compaction from Redis streams into historical storage.

The coordinator implements an at-least-once ingestion protocol with idempotent
historical writes:

1. read from the durable Redis stream after the persisted watermark;
2. validate each decoded record with Pydantic and the batch with Polars;
3. claim all four expected cursors and write events plus manifest in one transaction;
4. expose the new watermarks only after all writes succeed.

Redis stream retention can be managed separately after downstream durability is
confirmed.  The reference implementation does not delete source entries.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from hashlib import sha256

import polars as pl

from .contracts import (
    FeatureSnapshotContract,
    HistoricalBatchManifestContract,
    LabelEventContract,
    PredictionEventContract,
    TransactionEventContract,
    ValidationDisposition,
    stream_position,
    validate_watermark,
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
        policy_version: str = "nightly_compaction_v2",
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
        expected_watermark: dict[str, str] | None = None,
    ) -> HistoricalBatchManifestContract:
        """Compact four independently advancing Redis streams atomically.

        Transaction, label, feature-snapshot, and prediction streams have
        separate watermarks because delayed supervision and model inference do
        not advance in lockstep with event ingestion.  Every non-empty family is
        validated before the database transaction.  Watermarks advance only
        after all writes, the manifest, and the watermark row commit together.
        """
        if type(maximum_stream_entries) is not int or maximum_stream_entries < 1:
            raise ValueError("maximum_stream_entries must be positive")

        started = self._utcnow()
        watermark = (
            dict(expected_watermark)
            if expected_watermark is not None
            else self.historical_repository.get_watermark(
                source_name=self.source_name,
                zone=zone,
            )
        )
        validate_watermark(watermark)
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

        streams = {
            "transaction": transaction_entries,
            "label": label_entries,
            "feature": feature_entries,
            "prediction": prediction_entries,
        }
        for family, entries in streams.items():
            prior = stream_position(watermark[f"last_{family}_stream_id"])
            for entry_id, payload in entries:
                current = stream_position(entry_id)
                if current <= prior:
                    raise ValueError(f"{family} stream IDs must be strictly increasing")
                if (
                    payload.get("zone", zone) != zone
                    or self.realtime_store.zone_for_entity(payload["entity_id"]) != zone
                ):
                    raise ValueError(f"wrong zone for {family} stream entry {entry_id}")
                prior = current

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

        # Preserve physical delivery counts in the receipt. Repeated identical
        # messages are one logical record for validation and insertion.
        def distinct(records: list[dict]) -> list[dict]:
            return list(
                {
                    json.dumps(
                        record,
                        default=datetime.isoformat,
                        sort_keys=True,
                        allow_nan=False,
                    ): record
                    for record in records
                }.values()
            )

        labels = distinct(labels)
        features = distinct(features)
        predictions = distinct(predictions)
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
        if not validation_reports:
            disposition = ValidationDisposition.WARN
        elif all(report.successful for report in validation_reports):
            disposition = ValidationDisposition.PASS
        else:
            disposition = ValidationDisposition.FAIL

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
        # Commit to the decoded physical records and their stream positions.
        # Runtime validation timestamps would make identical retries distinct.
        digest_payload = json.dumps(
            {
                "source_name": self.source_name,
                "zone": zone,
                "schema_version": self.schema_version,
                "policy_version": self.policy_version,
                "expected_watermark": watermark,
                "streams": streams,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        checksum = sha256(digest_payload.encode()).hexdigest()
        manifest = HistoricalBatchManifestContract(
            batch_id=f"batch-{checksum}",
            expected_watermark=watermark,
            source_name=self.source_name,
            zone=zone,
            started_timestamp=started,
            completed_timestamp=completed,
            source_stream_start_id=(
                first_id(transaction_entries) or watermark["last_transaction_stream_id"]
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
            label_event_count=len(label_entries),
            feature_snapshot_count=len(feature_entries),
            prediction_event_count=len(prediction_entries),
            validation_disposition=disposition,
            schema_version=self.schema_version,
            policy_version=self.policy_version,
            checksum=checksum,
        )
        if disposition is ValidationDisposition.FAIL:
            return manifest

        if not any(streams.values()):
            # Preserve the historical empty response without publishing empty evidence.
            if (
                expected_watermark is not None
                and watermark
                != self.historical_repository.get_watermark(
                    source_name=self.source_name, zone=zone
                )
            ):
                raise RuntimeError("stale stream watermark")
            return manifest

        with self.historical_repository.engine.begin() as connection:
            claimed = self.historical_repository.set_watermark(
                expected=watermark,
                source_name=self.source_name,
                zone=zone,
                last_transaction_stream_id=transaction_end,
                last_label_stream_id=label_end,
                last_feature_stream_id=feature_end,
                last_prediction_stream_id=prediction_end,
                connection=connection,
            )
            if not claimed:
                prior_manifest = self.historical_repository.read_batch_manifest(
                    manifest.batch_id, connection=connection
                )
                volatile = {"started_timestamp", "completed_timestamp"}
                if prior_manifest is not None and prior_manifest.model_dump(
                    exclude=volatile
                ) == manifest.model_dump(exclude=volatile):
                    return prior_manifest
                raise RuntimeError("stale stream watermark")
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
        return manifest
