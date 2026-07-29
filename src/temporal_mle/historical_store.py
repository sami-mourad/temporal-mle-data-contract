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
    create_engine,
    delete,
    insert,
    select,
)
from sqlalchemy.engine import Engine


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
        owns_connection = connection is None
        context = self.engine.begin() if owns_connection else None
        conn = context.__enter__() if context is not None else connection
        try:
            for record in records:
                predicate = None
                for column in conflict_columns:
                    condition = table.c[column] == record[column]
                    predicate = (
                        condition if predicate is None else predicate & condition
                    )
                conn.execute(delete(table).where(predicate))
            conn.execute(insert(table), records)
            if context is not None:
                context.__exit__(None, None, None)
            return len(records)
        except Exception as error:
            if context is not None:
                context.__exit__(type(error), error, error.__traceback__)
            raise

    def write_transaction_events(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        zone: str,
        connection: Any | None = None,
    ) -> int:
        now = self._utcnow_naive()
        rows = []
        for raw in records:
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
        return self._replace_rows(
            self.transaction_events,
            rows,
            conflict_columns=["transaction_event_id"],
            connection=connection,
        )

    def write_label_events(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        connection: Any | None = None,
    ) -> int:
        rows = []
        for raw in records:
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
        return self._replace_rows(
            self.label_events,
            rows,
            conflict_columns=["label_event_id"],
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
            for raw in records
        ]
        return self._replace_rows(
            self.feature_snapshots,
            rows,
            conflict_columns=["sample_id"],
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
            for raw in records
        ]
        return self._replace_rows(
            self.prediction_events,
            rows,
            conflict_columns=["prediction_id"],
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
        row = dict(manifest)
        row["payload"] = self._canonical_payload(manifest)
        return self._replace_rows(
            self.batch_manifests,
            [row],
            conflict_columns=["batch_id"],
            connection=connection,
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
        last_transaction_stream_id: str,
        last_label_stream_id: str,
        last_feature_stream_id: str = "0-0",
        last_prediction_stream_id: str = "0-0",
        connection: Any | None = None,
    ) -> None:
        self._replace_rows(
            self.ingestion_watermarks,
            [
                {
                    "source_name": source_name,
                    "zone": zone,
                    "last_transaction_stream_id": last_transaction_stream_id,
                    "last_label_stream_id": last_label_stream_id,
                    "last_feature_stream_id": last_feature_stream_id,
                    "last_prediction_stream_id": last_prediction_stream_id,
                    "updated_timestamp": self._utcnow_naive(),
                }
            ],
            conflict_columns=["source_name", "zone"],
            connection=connection,
        )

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
