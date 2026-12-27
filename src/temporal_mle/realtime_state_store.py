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
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from hashlib import blake2b, sha256
from typing import Any, Protocol

from .contracts import (
    FeatureSnapshotContract,
    LabelEventContract,
    PredictionEventContract,
    RealtimeEntityStateContract,
    SupervisionState,
    TransactionEventContract,
    utc_naive,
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
        if any(
            type(x) is not int or x < 1
            for x in (zone_count, recent_event_retention_seconds, feature_ttl_seconds)
        ):
            raise ValueError(
                "zone_count and retention periods must be positive integers"
            )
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

    @staticmethod
    def _score(instant: datetime) -> float:
        return utc_naive(instant).replace(tzinfo=timezone.utc).timestamp()

    def _atomic_append(
        self,
        entity_id: int | str,
        enqueue: Callable[[Any, str, dict[str, str]], None],
        *extra_keys: str,
    ) -> str:
        """Watch every read used to advance a maximum, including the TTL cache."""
        from redis.exceptions import WatchError

        state_key = self._entity_key(entity_id, "state")
        for _ in range(8):
            with self.client.pipeline(transaction=True) as pipe:
                try:
                    pipe.watch(state_key, *extra_keys)
                    state = {
                        self._decode(key): self._decode(item)
                        for key, item in pipe.hgetall(state_key).items()
                    }
                    enqueue(pipe, state_key, state)
                    return self._decode(pipe.execute()[0])
                except WatchError:
                    continue
        raise RuntimeError("Redis state changed during eight consecutive attempts")

    @staticmethod
    def _clock(record: Mapping[str, str], key: str) -> datetime:
        if not record.get(key):
            return utc_naive(datetime.min.replace(tzinfo=timezone.utc))
        return utc_naive(datetime.fromisoformat(record[key]))

    def append_transaction_events(
        self,
        events: Sequence[TransactionEventContract | Mapping[str, Any]],
    ) -> list[str]:
        """Append events to zone streams and bounded per-entity sorted sets."""
        return [
            self._append_transaction(TransactionEventContract.model_validate(value))
            for value in events
        ]

    def _append_transaction(self, event: TransactionEventContract) -> str:
        zone = self.zone_for_entity(event.entity_id)
        payload = event.model_dump(mode="json")
        payload["zone"] = zone
        serialized = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        event_member = event.transaction_id or sha256(serialized.encode()).hexdigest()
        recent_key = self._entity_key(event.entity_id, "recent_events")

        def enqueue(pipe: Any, state_key: str, state: dict[str, str]) -> None:
            watermark = max(
                self._clock(state, "event_time_watermark"), event.transaction_timestamp
            )
            pipe.multi()
            pipe.xadd(self.transaction_stream_key(zone), {"payload": serialized})
            pipe.zadd(
                recent_key,
                {
                    f"{event_member}|{serialized}": self._score(
                        event.transaction_timestamp
                    )
                },
            )
            pipe.zremrangebyscore(
                recent_key,
                "-inf",
                self._score(watermark) - self.recent_event_retention_seconds,
            )
            pipe.expire(recent_key, self.recent_event_retention_seconds)
            pipe.sadd(self._key(zone, "entities"), str(event.entity_id))
            pipe.hset(
                state_key,
                mapping={
                    "entity_id": str(event.entity_id),
                    "zone": zone,
                    "event_time_watermark": watermark.isoformat(),
                },
            )

        return self._atomic_append(event.entity_id, enqueue)

    def append_label_events(
        self,
        events: Sequence[LabelEventContract | Mapping[str, Any]],
    ) -> list[str]:
        return [
            self._append_label(LabelEventContract.model_validate(value))
            for value in events
        ]

    def _append_label(self, event: LabelEventContract) -> str:
        zone = self.zone_for_entity(event.entity_id)
        serialized = event.model_dump_json()
        reference = sha256(serialized.encode()).hexdigest()[:24]

        def enqueue(pipe: Any, state_key: str, state: dict[str, str]) -> None:
            prior = self._clock(state, "label_available_timestamp")
            if (
                prior == event.label_available_timestamp
                and state.get("label_event_reference", reference) != reference
            ):
                raise ValueError("conflicting labels at equal availability time")
            pipe.multi()
            pipe.xadd(self.label_stream_key(zone), {"payload": serialized})
            if event.label_available_timestamp >= prior:
                pipe.hset(
                    state_key,
                    mapping={
                        "supervision_state": "observed",
                        "label_available_timestamp": event.label_available_timestamp.isoformat(),
                        "label_event_reference": reference,
                    },
                )

        return self._atomic_append(event.entity_id, enqueue)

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
            self._score(start_timestamp),
            self._score(end_timestamp),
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
        value = FeatureSnapshotContract.model_validate(snapshot)
        return self._publish_latest(
            value,
            online_key=self._entity_key(
                value.entity_id, f"features:{value.feature_service_name}"
            ),
            stream_key=self.feature_stream_key(self.zone_for_entity(value.entity_id)),
            clock_field="evaluation_timestamp",
            instant=value.evaluation_timestamp,
            aggregate="latest_feature_evaluation_timestamp",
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
                "features": json.dumps(value.features, sort_keys=True, allow_nan=False),
            },
            allow_stale_write=allow_stale_write,
        )

    def _publish_latest(
        self,
        value: FeatureSnapshotContract | PredictionEventContract,
        *,
        online_key: str,
        stream_key: str,
        clock_field: str,
        instant: datetime,
        aggregate: str,
        mapping: dict[str, str],
        allow_stale_write: bool,
    ) -> str:
        """A stale backfill may enter history but never replace the serving value."""
        serialized = json.dumps(
            value.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        digest = sha256(serialized.encode()).hexdigest()
        maximum = f"max:{online_key}"
        digest_key = f"digest:{online_key}"

        def enqueue(pipe: Any, state_key: str, state: dict[str, str]) -> None:
            # Retain the per-service high-water mark after the cache expires.
            # Check the existing value as well for keys from older writers.
            raw = pipe.hget(online_key, clock_field)
            previous = self._clock(state, maximum)
            if raw:
                text = self._decode(raw)
                stamp = json.loads(text) if text.startswith('"') else text
                previous = max(previous, utc_naive(datetime.fromisoformat(stamp)))
            if clock_field == "prediction_timestamp":
                previous = max(previous, self._clock(state, aggregate))
            if instant == previous and state.get(digest_key, digest) != digest:
                raise ValueError("conflicting online payload at equal timestamp")
            if instant < previous and not allow_stale_write:
                raise ValueError("stale write cannot replace newer online state")
            pipe.multi()
            pipe.xadd(stream_key, {"payload": serialized})
            if instant >= previous:
                pipe.hset(online_key, mapping=mapping)
                pipe.expire(online_key, self.feature_ttl_seconds)
                pipe.hset(
                    state_key,
                    mapping={
                        maximum: instant.isoformat(),
                        digest_key: digest,
                        aggregate: max(
                            instant, self._clock(state, aggregate)
                        ).isoformat(),
                        "zone": self.zone_for_entity(value.entity_id),
                    },
                )

        return self._atomic_append(value.entity_id, enqueue, online_key)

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
        if decoded.get("entity_id") != str(entity_id):
            raise ValueError("feature entity ID does not match key")
        # Revalidate serialized cache fields while retaining the public return
        # format (timestamps as strings, absent anchor as the empty string).
        FeatureSnapshotContract.model_validate(
            {
                **decoded,
                "feature_service_name": feature_service_name,
                "event_anchor_timestamp": decoded.get("event_anchor_timestamp") or None,
            }
        )
        return decoded

    def write_prediction_event(
        self,
        prediction: PredictionEventContract | Mapping[str, Any],
        *,
        allow_stale_write: bool = False,
    ) -> str:
        value = PredictionEventContract.model_validate(prediction)
        return self._publish_latest(
            value,
            online_key=self._entity_key(value.entity_id, "latest_prediction"),
            stream_key=self.prediction_stream_key(
                self.zone_for_entity(value.entity_id)
            ),
            clock_field="prediction_timestamp",
            instant=value.prediction_timestamp,
            aggregate="latest_prediction_timestamp",
            mapping={
                key: json.dumps(item, default=self._json_default, allow_nan=False)
                for key, item in value.model_dump().items()
            },
            allow_stale_write=allow_stale_write,
        )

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
            supervision_state=SupervisionState(
                decoded.get("supervision_state", "pending")
            ),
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
        def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            obj = dict(pairs)
            if len(pairs) != len(obj):
                raise ValueError("duplicate JSON key in stream payload")
            return obj

        response = self.client.xread({stream_key: last_id}, count=count)
        output: list[tuple[str, dict[str, Any]]] = []
        for _, entries in response:
            for stream_id, fields in entries:
                decoded_fields = {
                    self._decode(key): self._decode(value)
                    for key, value in fields.items()
                }
                payload = json.loads(
                    decoded_fields["payload"], object_pairs_hook=unique_object
                )
                if not isinstance(payload, dict) or "entity_id" not in payload:
                    raise ValueError("expected stream object with entity_id")
                output.append((self._decode(stream_id), payload))
        return output
