"""Redis-backed low-latency state for replay and real-time inference.

Redis is not the authoritative historical training store.  It holds bounded,
operationally useful state:

* append-only ingestion streams for short-lived replay/compaction;
* recent pseudonymous transaction events in per-entity sorted sets;
* latest feature snapshots for low-latency serving;
* latest prediction metadata;
* pending/observed supervision status without exposing unavailable labels;
* deterministic entity-zone membership.

Raw PII should not appear in keys or payloads.  The caller is expected to supply
pseudonymous entity identifiers and a channel vocabulary already approved for
feature computation.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from hashlib import blake2b, sha256
from typing import Any, Protocol

from .contracts import (
    FeatureSnapshotContract,
    LabelEventContract,
    PredictionEventContract,
    RealtimeEntityStateContract,
    TransactionEventContract,
)


class RedisClientProtocol(Protocol):
    def pipeline(self, transaction: bool = True): ...
    def xread(
        self,
        streams: Mapping[str, str],
        count: int | None = None,
        block: int | None = None,
    ): ...
    def hgetall(self, name: str): ...
    def zrangebyscore(self, name: str, min: float, max: float): ...
    def get(self, name: str): ...
    def set(self, name: str, value: Any): ...


class RedisRealtimeStateStore:
    """Namespaced Redis state with deterministic entity zoning."""

    def __init__(
        self,
        client: RedisClientProtocol,
        *,
        namespace: str = "temporal_mle",
        zone_count: int = 16,
        recent_event_retention_seconds: int = 14 * 86_400,
        feature_ttl_seconds: int = 2 * 86_400,
    ) -> None:
        if zone_count < 1:
            raise ValueError("zone_count must be positive")
        self.client = client
        self.namespace = namespace
        self.zone_count = int(zone_count)
        self.recent_event_retention_seconds = int(recent_event_retention_seconds)
        self.feature_ttl_seconds = int(feature_ttl_seconds)

    @staticmethod
    def _decode(value: Any) -> str:
        return value.decode() if isinstance(value, (bytes, bytearray)) else str(value)

    @staticmethod
    def _json_default(value: Any) -> Any:
        if isinstance(value, datetime):
            return value.isoformat()
        if hasattr(value, "item"):
            return value.item()
        raise TypeError(f"not JSON serializable: {type(value).__name__}")

    def zone_for_entity(self, entity_id: int | str) -> str:
        digest = blake2b(str(entity_id).encode(), digest_size=8).digest()
        index = int.from_bytes(digest, "big") % self.zone_count
        return f"zone-{index:02d}"

    def _key(self, zone: str, suffix: str) -> str:
        return f"{self.namespace}:{zone}:{suffix}"

    def _entity_key(self, entity_id: int | str, suffix: str) -> str:
        zone = self.zone_for_entity(entity_id)
        return self._key(zone, f"entity:{entity_id}:{suffix}")

    def transaction_stream_key(self, zone: str) -> str:
        return self._key(zone, "stream:transactions")

    def label_stream_key(self, zone: str) -> str:
        return self._key(zone, "stream:labels")

    def feature_stream_key(self, zone: str) -> str:
        return self._key(zone, "stream:features")

    def prediction_stream_key(self, zone: str) -> str:
        return self._key(zone, "stream:predictions")

    def append_transaction_events(
        self,
        events: Sequence[TransactionEventContract | Mapping[str, Any]],
    ) -> list[str]:
        """Append events to zone streams and bounded per-entity sorted sets."""
        stream_ids: list[str] = []
        for value in events:
            event = (
                value
                if isinstance(value, TransactionEventContract)
                else TransactionEventContract.model_validate(value)
            )
            zone = self.zone_for_entity(event.entity_id)
            payload = event.model_dump(mode="json")
            payload["zone"] = zone
            serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            event_member = (
                event.transaction_id or sha256(serialized.encode()).hexdigest()
            )
            score = event.transaction_timestamp.timestamp()
            state_key = self._entity_key(event.entity_id, "state")
            existing_state = {
                self._decode(key): self._decode(item)
                for key, item in self.client.hgetall(state_key).items()
            }
            existing_watermark = (
                datetime.fromisoformat(existing_state["event_time_watermark"])
                if existing_state.get("event_time_watermark")
                else None
            )
            event_time_watermark = (
                max(existing_watermark, event.transaction_timestamp)
                if existing_watermark is not None
                else event.transaction_timestamp
            )
            pipeline = self.client.pipeline(transaction=True)
            pipeline.xadd(
                self.transaction_stream_key(zone),
                {"payload": serialized},
            )
            pipeline.zadd(
                self._entity_key(event.entity_id, "recent_events"),
                {f"{event_member}|{serialized}": score},
            )
            pipeline.zremrangebyscore(
                self._entity_key(event.entity_id, "recent_events"),
                "-inf",
                score - self.recent_event_retention_seconds,
            )
            pipeline.expire(
                self._entity_key(event.entity_id, "recent_events"),
                self.recent_event_retention_seconds,
            )
            pipeline.sadd(self._key(zone, "entities"), str(event.entity_id))
            pipeline.hset(
                state_key,
                mapping={
                    "entity_id": str(event.entity_id),
                    "zone": zone,
                    "event_time_watermark": event_time_watermark.isoformat(),
                },
            )
            results = pipeline.execute()
            stream_ids.append(self._decode(results[0]))
        return stream_ids

    def append_label_events(
        self,
        events: Sequence[LabelEventContract | Mapping[str, Any]],
    ) -> list[str]:
        stream_ids: list[str] = []
        for value in events:
            event = (
                value
                if isinstance(value, LabelEventContract)
                else LabelEventContract.model_validate(value)
            )
            zone = self.zone_for_entity(event.entity_id)
            serialized = event.model_dump_json()
            pipeline = self.client.pipeline(transaction=True)
            pipeline.xadd(self.label_stream_key(zone), {"payload": serialized})
            pipeline.hset(
                self._entity_key(event.entity_id, "state"),
                mapping={
                    "supervision_state": "observed",
                    "label_available_timestamp": event.label_available_timestamp.isoformat(),
                    "label_event_reference": sha256(serialized.encode()).hexdigest()[
                        :24
                    ],
                },
            )
            results = pipeline.execute()
            stream_ids.append(self._decode(results[0]))
        return stream_ids

    def read_recent_transactions(
        self,
        *,
        entity_id: int | str,
        start_timestamp: datetime,
        end_timestamp: datetime,
        channel: str | None = None,
    ) -> list[dict[str, Any]]:
        entries = self.client.zrangebyscore(
            self._entity_key(entity_id, "recent_events"),
            start_timestamp.timestamp(),
            end_timestamp.timestamp(),
        )
        output: list[dict[str, Any]] = []
        for item in entries:
            text = self._decode(item)
            _, serialized = text.split("|", 1)
            payload = json.loads(serialized)
            if channel is None or payload["channel"] == channel:
                output.append(payload)
        return output

    def write_feature_snapshot(
        self,
        snapshot: FeatureSnapshotContract | Mapping[str, Any],
        *,
        allow_stale_write: bool = False,
    ) -> str:
        value = (
            snapshot
            if isinstance(snapshot, FeatureSnapshotContract)
            else FeatureSnapshotContract.model_validate(snapshot)
        )
        zone = self.zone_for_entity(value.entity_id)
        key = self._entity_key(
            value.entity_id, f"features:{value.feature_service_name}"
        )
        existing = {
            self._decode(name): self._decode(item)
            for name, item in self.client.hgetall(key).items()
        }
        if existing.get("evaluation_timestamp") and not allow_stale_write:
            existing_timestamp = datetime.fromisoformat(
                existing["evaluation_timestamp"]
            )
            if value.evaluation_timestamp < existing_timestamp:
                raise ValueError(
                    "stale feature snapshot cannot replace newer online state"
                )
        pipeline = self.client.pipeline(transaction=True)
        serialized_snapshot = value.model_dump_json()
        pipeline.xadd(
            self.feature_stream_key(zone),
            {"payload": serialized_snapshot},
        )
        pipeline.hset(
            key,
            mapping={
                "sample_id": value.sample_id,
                "entity_id": str(value.entity_id),
                "evaluation_timestamp": value.evaluation_timestamp.isoformat(),
                "event_anchor_timestamp": (
                    value.event_anchor_timestamp.isoformat()
                    if value.event_anchor_timestamp
                    else ""
                ),
                "feature_schema_version": value.feature_schema_version,
                "features": json.dumps(value.features, sort_keys=True),
            },
        )
        pipeline.expire(key, self.feature_ttl_seconds)
        pipeline.hset(
            self._entity_key(value.entity_id, "state"),
            mapping={
                "latest_feature_evaluation_timestamp": value.evaluation_timestamp.isoformat(),
                "zone": zone,
            },
        )
        results = pipeline.execute()
        return self._decode(results[0])

    def read_feature_snapshot(
        self,
        *,
        entity_id: int | str,
        feature_service_name: str,
    ) -> dict[str, Any] | None:
        raw = self.client.hgetall(
            self._entity_key(entity_id, f"features:{feature_service_name}")
        )
        if not raw:
            return None
        decoded = {self._decode(key): self._decode(value) for key, value in raw.items()}
        decoded["features"] = json.loads(decoded["features"])
        return decoded

    def write_prediction_event(
        self,
        prediction: PredictionEventContract | Mapping[str, Any],
        *,
        allow_stale_write: bool = False,
    ) -> str:
        value = (
            prediction
            if isinstance(prediction, PredictionEventContract)
            else PredictionEventContract.model_validate(prediction)
        )
        zone = self.zone_for_entity(value.entity_id)
        latest_key = self._entity_key(value.entity_id, "latest_prediction")
        existing = {
            self._decode(name): self._decode(item)
            for name, item in self.client.hgetall(latest_key).items()
        }
        if existing.get("prediction_timestamp") and not allow_stale_write:
            existing_timestamp = datetime.fromisoformat(
                json.loads(existing["prediction_timestamp"])
            )
            if value.prediction_timestamp < existing_timestamp:
                raise ValueError("stale prediction cannot replace newer online state")
        serialized_prediction = value.model_dump_json()
        pipeline = self.client.pipeline(transaction=True)
        pipeline.xadd(
            self.prediction_stream_key(zone),
            {"payload": serialized_prediction},
        )
        pipeline.hset(
            latest_key,
            mapping={
                key: json.dumps(item, default=self._json_default)
                for key, item in value.model_dump().items()
            },
        )
        pipeline.expire(
            latest_key,
            self.feature_ttl_seconds,
        )
        pipeline.hset(
            self._entity_key(value.entity_id, "state"),
            mapping={
                "latest_prediction_timestamp": value.prediction_timestamp.isoformat()
            },
        )
        results = pipeline.execute()
        return self._decode(results[0])

    def read_entity_state(self, entity_id: int | str) -> RealtimeEntityStateContract:
        raw = self.client.hgetall(self._entity_key(entity_id, "state"))
        decoded = {self._decode(key): self._decode(value) for key, value in raw.items()}
        return RealtimeEntityStateContract(
            entity_id=entity_id,
            zone=decoded.get("zone", self.zone_for_entity(entity_id)),
            event_time_watermark=(
                datetime.fromisoformat(decoded["event_time_watermark"])
                if decoded.get("event_time_watermark")
                else None
            ),
            latest_feature_evaluation_timestamp=(
                datetime.fromisoformat(decoded["latest_feature_evaluation_timestamp"])
                if decoded.get("latest_feature_evaluation_timestamp")
                else None
            ),
            latest_prediction_timestamp=(
                datetime.fromisoformat(decoded["latest_prediction_timestamp"])
                if decoded.get("latest_prediction_timestamp")
                else None
            ),
            supervision_state=decoded.get("supervision_state", "pending"),
            label_available_timestamp=(
                datetime.fromisoformat(decoded["label_available_timestamp"])
                if decoded.get("label_available_timestamp")
                else None
            ),
        )

    def read_stream_since(
        self,
        *,
        stream_key: str,
        last_id: str,
        count: int = 10_000,
    ) -> list[tuple[str, dict[str, Any]]]:
        response = self.client.xread({stream_key: last_id}, count=count)
        output: list[tuple[str, dict[str, Any]]] = []
        for _, entries in response:
            for stream_id, fields in entries:
                decoded_fields = {
                    self._decode(key): self._decode(value)
                    for key, value in fields.items()
                }
                payload = json.loads(decoded_fields["payload"])
                output.append((self._decode(stream_id), payload))
        return output
