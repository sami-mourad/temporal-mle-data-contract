"""Durable historical persistence for transaction, feature, prediction, and label events.

The repository is written against SQLAlchemy Core and is PostgreSQL-oriented,
but its tests use SQLite so the complete data layer can be exercised without
Docker.  PostgreSQL supplies the intended durable analytics/operational store;
Redis remains an ephemeral low-latency state layer.

For large production loads, replace row-oriented inserts with PostgreSQL COPY
or a warehouse-native bulk loader.  The table contracts and transaction
boundaries remain the same.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any

import polars as pl
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    and_,
    create_engine,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, Engine

from .contracts import (
    FeatureSnapshotContract,
    HistoricalBatchManifestContract,
    LabelEventContract,
    PredictionEventContract,
    TransactionEventContract,
    stream_position,
    validate_watermark,
)


class HistoricalPostgreSQLRepository:
    """Transactional persistence facade for the historical data layer."""

    def __init__(self, connection_url: str, *, schema: str | None = None) -> None:
        self.connection_url = connection_url
        self.engine: Engine = create_engine(connection_url, future=True)
        self.metadata = MetaData(schema=schema)
        self._define_tables()

    def _define_tables(self) -> None:
        self.transaction_events = Table(
            "transaction_events",
            self.metadata,
            Column("transaction_event_id", String(128), primary_key=True),
            Column("entity_id", String(128), nullable=False, index=True),
            Column(
                "transaction_timestamp",
                DateTime(timezone=False),
                nullable=False,
                index=True,
            ),
            Column("transaction_amount", Float, nullable=False),
            Column("channel", String(128), nullable=False),
            Column("zone", String(64), nullable=False, index=True),
            Column("source_partition", String(256)),
            Column("ingestion_timestamp", DateTime(timezone=False), nullable=False),
            Column("payload", JSON, nullable=False),
        )
        self.segment_metadata = Table(
            "transaction_segment_metadata",
            self.metadata,
            Column("entity_id", String(128), primary_key=True),
            Column("segment_start_timestamp", DateTime(timezone=False), nullable=False),
            Column(
                "event_anchor_timestamp",
                DateTime(timezone=False),
                nullable=False,
                index=True,
            ),
            Column(
                "previous_transaction_timestamp_at_anchor", DateTime(timezone=False)
            ),
            Column("transaction_count", BigInteger, nullable=False),
            Column("observed_channel_count", Integer, nullable=False),
            Column("alert_raised_timestamp", DateTime(timezone=False)),
            Column("final_outcome", String(32)),
            Column("alert_generation_lag_seconds", BigInteger),
            Column("updated_timestamp", DateTime(timezone=False), nullable=False),
        )
        self.label_events = Table(
            "label_events",
            self.metadata,
            Column("label_event_id", String(128), primary_key=True),
            Column("entity_id", String(128), nullable=False, index=True),
            Column("label_value", String(32), nullable=False),
            Column(
                "label_available_timestamp",
                DateTime(timezone=False),
                nullable=False,
                index=True,
            ),
            Column("alert_raised_timestamp", DateTime(timezone=False)),
            Column("label_source", String(128), nullable=False),
            Column("label_availability_policy_version", String(128)),
            Column("label_delay_is_simulated", Boolean, nullable=False),
            Column("payload", JSON, nullable=False),
        )
        self.feature_snapshots = Table(
            "feature_snapshots",
            self.metadata,
            Column("sample_id", String(256), primary_key=True),
            Column("entity_id", String(128), nullable=False, index=True),
            Column(
                "evaluation_timestamp",
                DateTime(timezone=False),
                nullable=False,
                index=True,
            ),
            Column("event_anchor_timestamp", DateTime(timezone=False)),
            Column("feature_service_name", String(128), nullable=False),
            Column("feature_schema_version", String(128), nullable=False),
            Column("features", JSON, nullable=False),
            Column("created_timestamp", DateTime(timezone=False), nullable=False),
        )
        self.prediction_events = Table(
            "prediction_events",
            self.metadata,
            Column("prediction_id", String(128), primary_key=True),
            Column("sample_id", String(256), nullable=False, index=True),
            Column("entity_id", String(128), nullable=False, index=True),
            Column("prediction_timestamp", DateTime(timezone=False), nullable=False),
            Column("evaluation_timestamp", DateTime(timezone=False), nullable=False),
            Column("model_name", String(128), nullable=False),
            Column("model_version", String(128), nullable=False),
            Column("fraud_probability", Float, nullable=False),
            Column("decision_threshold", Float, nullable=False),
            Column("predicted_positive", Boolean, nullable=False),
            Column("feature_schema_version", String(128), nullable=False),
            Column("payload", JSON, nullable=False),
        )
        self.batch_manifests = Table(
            "historical_batch_manifests",
            self.metadata,
            Column("batch_id", String(128), primary_key=True),
            Column("source_name", String(128), nullable=False),
            Column("zone", String(64), nullable=False),
            Column("started_timestamp", DateTime(timezone=False), nullable=False),
            Column("completed_timestamp", DateTime(timezone=False), nullable=False),
            Column("source_stream_start_id", String(64)),
            Column("source_stream_end_id", String(64)),
            Column("transaction_stream_start_id", String(64)),
            Column("transaction_stream_end_id", String(64)),
            Column("label_stream_start_id", String(64)),
            Column("label_stream_end_id", String(64)),
            Column("feature_stream_start_id", String(64)),
            Column("feature_stream_end_id", String(64)),
            Column("prediction_stream_start_id", String(64)),
            Column("prediction_stream_end_id", String(64)),
            Column("transaction_event_count", BigInteger, nullable=False),
            Column("label_event_count", BigInteger, nullable=False),
            Column("feature_snapshot_count", BigInteger, nullable=False),
            Column("prediction_event_count", BigInteger, nullable=False),
            Column("validation_disposition", String(16), nullable=False),
            Column("schema_version", String(128), nullable=False),
            Column("policy_version", String(128), nullable=False),
            Column("checksum", String(128)),
            Column("payload", JSON, nullable=False),
        )
        self.ingestion_watermarks = Table(
            "ingestion_watermarks",
            self.metadata,
            Column("source_name", String(128), primary_key=True),
            Column("zone", String(64), primary_key=True),
            Column(
                "last_transaction_stream_id", String(64), nullable=False, default="0-0"
            ),
            Column("last_label_stream_id", String(64), nullable=False, default="0-0"),
            Column("last_feature_stream_id", String(64), nullable=False, default="0-0"),
            Column(
                "last_prediction_stream_id", String(64), nullable=False, default="0-0"
            ),
            Column("updated_timestamp", DateTime(timezone=False), nullable=False),
        )
        self.entity_zone_assignments = Table(
            "entity_zone_assignments",
            self.metadata,
            Column("entity_id", String(128), primary_key=True),
            Column("zone", String(64), nullable=False, index=True),
            Column("assignment_policy_version", String(128), nullable=False),
            Column("assigned_timestamp", DateTime(timezone=False), nullable=False),
        )

    def create_schema(self) -> None:
        self.metadata.create_all(self.engine)

    @staticmethod
    def _utcnow_naive() -> datetime:
        return datetime.now(timezone.utc).replace(tzinfo=None)

    @staticmethod
    def _canonical_payload(record: Mapping[str, Any]) -> dict[str, Any]:
        def convert(value: Any) -> Any:
            if isinstance(value, datetime):
                return value.isoformat()
            if hasattr(value, "item"):
                return value.item()
            return value

        return {str(key): convert(value) for key, value in record.items()}

    @staticmethod
    def _identifier(prefix: str, record: Mapping[str, Any]) -> str:
        payload = json.dumps(
            HistoricalPostgreSQLRepository._canonical_payload(record),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return f"{prefix}:{sha256(payload.encode()).hexdigest()[:32]}"

    def _replace_rows(
        self,
        table: Table,
        records: Sequence[dict[str, Any]],
        *,
        conflict_columns: Sequence[str],
        connection: Any | None = None,
    ) -> int:
        """Portable deterministic upsert used by the no-Docker reference path."""
        if not records:
            return 0
        if not conflict_columns:
            raise ValueError("a replacement requires conflict keys")
        if connection is None:
            with self.engine.begin() as owned:
                return self._replace_rows(
                    table, records, conflict_columns=conflict_columns, connection=owned
                )
        for record in records:
            predicate = and_(
                *(table.c[column] == record[column] for column in conflict_columns)
            )
            connection.execute(delete(table).where(predicate))
        connection.execute(insert(table), records)
        return len(records)

    @staticmethod
    def _insert_once(table: Table, connection: Connection):
        if connection.dialect.name == "postgresql":
            return pg_insert(table)
        if connection.dialect.name == "sqlite":
            return sqlite_insert(table)
        raise NotImplementedError("historical writes require PostgreSQL or SQLite")

    def _append_rows(
        self,
        table: Table,
        records: Sequence[dict[str, Any]],
        *,
        identity: str,
        connection: Connection | None,
    ) -> int:
        """Keep the original accepted row on replay. A key is not a revision."""
        if not records:
            return 0
        if connection is None:
            with self.engine.begin() as conn:
                return self._append_rows(
                    table, records, identity=identity, connection=conn
                )
        statement = self._insert_once(table, connection).on_conflict_do_nothing(
            index_elements=[identity]
        )
        inserted = 0
        for record in records:
            if connection.execute(statement, record).rowcount == 1:
                inserted += 1
                continue
            prior = (
                connection.execute(
                    select(table).where(table.c[identity] == record[identity])
                )
                .mappings()
                .one()
            )

            # Ignore wall-clock defaults. Transaction payload still binds any
            # explicitly supplied ingestion time.
            def content(row: Mapping[str, Any]) -> str:
                return json.dumps(
                    self._canonical_payload(
                        {
                            key: value
                            for key, value in row.items()
                            if key not in ("created_timestamp", "ingestion_timestamp")
                        }
                    ),
                    sort_keys=True,
                    allow_nan=False,
                )

            if content(dict(prior)) != content(record):
                raise ValueError(f"conflicting {table.name} content for {identity}")
        return inserted

    def write_transaction_events(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        zone: str,
        connection: Any | None = None,
    ) -> int:
        now = self._utcnow_naive()
        rows = []
        for record in records:
            raw = TransactionEventContract.model_validate(record).model_dump(
                exclude_unset=True
            )
            payload = self._canonical_payload(raw)
            event_id = str(raw.get("transaction_id") or self._identifier("tx", raw))
            rows.append(
                {
                    "transaction_event_id": event_id,
                    "entity_id": str(raw["entity_id"]),
                    "transaction_timestamp": raw["transaction_timestamp"],
                    "transaction_amount": float(raw["transaction_amount"]),
                    "channel": str(raw["channel"]),
                    "zone": zone,
                    "source_partition": raw.get("source_partition"),
                    "ingestion_timestamp": raw.get("ingestion_timestamp") or now,
                    "payload": payload,
                }
            )
        return self._append_rows(
            self.transaction_events,
            rows,
            identity="transaction_event_id",
            connection=connection,
        )

    def write_label_events(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        connection: Any | None = None,
    ) -> int:
        rows = []
        for record in records:
            # Cold-start labels can include a source ID and simulated delay.
            core = LabelEventContract.model_validate(
                {
                    key: val
                    for key, val in record.items()
                    if key not in ("label_event_id", "simulated_review_delay_days")
                }
            )
            raw = {**record, **core.model_dump(exclude_unset=True)}
            event_id = str(raw.get("label_event_id") or self._identifier("label", raw))
            rows.append(
                {
                    "label_event_id": event_id,
                    "entity_id": str(raw["entity_id"]),
                    "label_value": str(raw["label_value"]),
                    "label_available_timestamp": raw["label_available_timestamp"],
                    "alert_raised_timestamp": raw.get("alert_raised_timestamp"),
                    "label_source": str(raw.get("label_source", "unknown")),
                    "label_availability_policy_version": raw.get(
                        "label_availability_policy_version"
                    ),
                    "label_delay_is_simulated": bool(
                        raw.get("label_delay_is_simulated", False)
                    ),
                    "payload": self._canonical_payload(raw),
                }
            )
        return self._append_rows(
            self.label_events,
            rows,
            identity="label_event_id",
            connection=connection,
        )

    def write_feature_snapshots(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        connection: Any | None = None,
    ) -> int:
        now = self._utcnow_naive()
        rows = [
            {
                "sample_id": str(raw["sample_id"]),
                "entity_id": str(raw["entity_id"]),
                "evaluation_timestamp": raw["evaluation_timestamp"],
                "event_anchor_timestamp": raw.get("event_anchor_timestamp"),
                "feature_service_name": str(raw["feature_service_name"]),
                "feature_schema_version": str(raw["feature_schema_version"]),
                "features": self._canonical_payload(raw["features"]),
                "created_timestamp": raw.get("created_timestamp") or now,
            }
            for raw in (
                FeatureSnapshotContract.model_validate(record).model_dump()
                for record in records
            )
        ]
        return self._append_rows(
            self.feature_snapshots,
            rows,
            identity="sample_id",
            connection=connection,
        )

    def write_prediction_events(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        connection: Any | None = None,
    ) -> int:
        rows = [
            {
                "prediction_id": str(raw["prediction_id"]),
                "sample_id": str(raw["sample_id"]),
                "entity_id": str(raw["entity_id"]),
                "prediction_timestamp": raw["prediction_timestamp"],
                "evaluation_timestamp": raw["evaluation_timestamp"],
                "model_name": str(raw["model_name"]),
                "model_version": str(raw["model_version"]),
                "fraud_probability": float(raw["fraud_probability"]),
                "decision_threshold": float(raw["decision_threshold"]),
                "predicted_positive": bool(raw["predicted_positive"]),
                "feature_schema_version": str(raw["feature_schema_version"]),
                "payload": self._canonical_payload(raw),
            }
            for raw in (
                PredictionEventContract.model_validate(record).model_dump()
                for record in records
            )
        ]
        return self._append_rows(
            self.prediction_events,
            rows,
            identity="prediction_id",
            connection=connection,
        )

    def write_segment_metadata(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        connection: Any | None = None,
    ) -> int:
        now = self._utcnow_naive()
        rows = [
            {
                "entity_id": str(raw["entity_id"]),
                "segment_start_timestamp": raw["segment_start_timestamp"],
                "event_anchor_timestamp": raw["event_anchor_timestamp"],
                "previous_transaction_timestamp_at_anchor": raw.get(
                    "previous_transaction_timestamp_at_anchor"
                ),
                "transaction_count": int(raw["transaction_count"]),
                "observed_channel_count": int(raw["observed_channel_count"]),
                "alert_raised_timestamp": raw.get("alert_raised_timestamp"),
                "final_outcome": raw.get("final_outcome"),
                "alert_generation_lag_seconds": raw.get("alert_generation_lag_seconds"),
                "updated_timestamp": now,
            }
            for raw in records
        ]
        return self._replace_rows(
            self.segment_metadata,
            rows,
            conflict_columns=["entity_id"],
            connection=connection,
        )

    def write_batch_manifest(
        self,
        manifest: Mapping[str, Any],
        *,
        connection: Any | None = None,
    ) -> int:
        value = HistoricalBatchManifestContract.model_validate(manifest)
        row = value.model_dump(exclude={"expected_watermark"})
        # The JSON payload also records all starting cursors without a table migration.
        row["payload"] = value.model_dump(mode="json")
        if connection is None:
            with self.engine.begin() as conn:
                return self.write_batch_manifest(manifest, connection=conn)
        connection.execute(insert(self.batch_manifests), row)
        return 1

    def read_batch_manifest(
        self, batch_id: str, *, connection: Connection
    ) -> HistoricalBatchManifestContract | None:
        payload = connection.scalar(
            select(self.batch_manifests.c.payload).where(
                self.batch_manifests.c.batch_id == batch_id
            )
        )
        return (
            HistoricalBatchManifestContract.model_validate(payload)
            if payload is not None
            else None
        )

    def get_watermark(self, *, source_name: str, zone: str) -> dict[str, str]:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(self.ingestion_watermarks).where(
                        (self.ingestion_watermarks.c.source_name == source_name)
                        & (self.ingestion_watermarks.c.zone == zone)
                    )
                )
                .mappings()
                .first()
            )
        if row is None:
            return {
                "last_transaction_stream_id": "0-0",
                "last_label_stream_id": "0-0",
                "last_feature_stream_id": "0-0",
                "last_prediction_stream_id": "0-0",
            }
        return {
            "last_transaction_stream_id": row["last_transaction_stream_id"],
            "last_label_stream_id": row["last_label_stream_id"],
            "last_feature_stream_id": row["last_feature_stream_id"],
            "last_prediction_stream_id": row["last_prediction_stream_id"],
        }

    def set_watermark(
        self,
        *,
        source_name: str,
        zone: str,
        expected: Mapping[str, str],
        last_transaction_stream_id: str,
        last_label_stream_id: str,
        last_feature_stream_id: str,
        last_prediction_stream_id: str,
        connection: Connection,
    ) -> bool:
        """Claim a four-stream range in the same transaction as all outputs.

        A concurrent writer can win initialization, so use a conflict-safe insert
        followed by a conditional UPDATE. The row stays locked through commit.
        """
        prior = dict(expected)
        following = {
            "last_transaction_stream_id": last_transaction_stream_id,
            "last_label_stream_id": last_label_stream_id,
            "last_feature_stream_id": last_feature_stream_id,
            "last_prediction_stream_id": last_prediction_stream_id,
        }
        validate_watermark(prior)
        validate_watermark(following)
        if any(
            stream_position(value) < stream_position(prior[key])
            for key, value in following.items()
        ):
            raise ValueError("stream watermark cannot regress")
        table = self.ingestion_watermarks
        identity = {"source_name": source_name, "zone": zone}
        initial = self._insert_once(table, connection)
        connection.execute(
            initial.values(
                **identity, updated_timestamp=self._utcnow_naive()
            ).on_conflict_do_nothing(index_elements=["source_name", "zone"])
        )
        claimed = connection.execute(
            update(table)
            .where(
                *(table.c[key] == value for key, value in {**identity, **prior}.items())
            )
            .values(**following, updated_timestamp=self._utcnow_naive())
        )
        return claimed.rowcount == 1

    def table_dataframe(self, table_name: str) -> pl.DataFrame:
        table = self.metadata.tables.get(
            f"{self.metadata.schema}.{table_name}"
            if self.metadata.schema
            else table_name
        )
        if table is None:
            raise KeyError(f"unknown table: {table_name}")
        with self.engine.connect() as connection:
            rows = connection.execute(select(table)).mappings().all()
        return pl.DataFrame([dict(row) for row in rows]) if rows else pl.DataFrame()
