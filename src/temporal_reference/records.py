"""Validate the small binary-alert input format before doing any aggregation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

Record = dict[str, Any]
SCHEMA = "binary-alert/v1"
MAX_RECORDS = 100_000
FIELDS = {
    "header": {"schema", "history_start", "train_cutoff", "evaluation_cutoff"},
    "event": {
        "event_id",
        "entity",
        "revision",
        "observed_time",
        "event_time",
        "signal",
        "cancelled",
    },
    "case": {"case_id", "entity", "prediction_time"},
    "label": {"case_id", "revision", "label", "label_time"},
}
INSTANT = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def digest(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def normalize(row: Record) -> Record:
    """An attempt is delivery metadata. Logical equality ignores that field."""
    kind = row.get("kind")
    if type(kind) is not str or kind not in FIELDS:
        raise ValueError("unknown record kind")
    difference = FIELDS[kind] ^ (row.keys() - {"kind", "attempt"})
    if difference:
        raise ValueError(f"{kind} missing or unexpected fields {sorted(difference)}")
    result = dict(row)
    for key, value in row.items():
        if key.endswith(("_time", "_cutoff")) or key == "history_start":
            if not isinstance(value, str) or not INSTANT.fullmatch(value):
                raise ValueError(f"{key} requires an offset and whole seconds")
            try:
                result[key] = utc(datetime.fromisoformat(value))
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"invalid {key}") from exc
        elif key in {"label", "signal"}:
            if type(value) is not int or value not in (0, 1):
                raise ValueError(f"{key} must be a binary integer")
        elif key == "revision":
            if type(value) is not int or value < 1:
                raise ValueError("revision must be a positive integer")
        elif key == "cancelled":
            if type(value) is not bool:
                raise ValueError("cancelled must be boolean")
        elif not isinstance(value, str) or not value.strip() or len(value) > 256:
            raise ValueError(f"invalid {key}")
    result.pop("attempt", None)
    if kind == "event" and result["event_time"] > result["observed_time"]:
        raise ValueError("event_time exceeds observed_time")
    if kind == "header":
        if result["schema"] != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA}")
        if (
            not result["history_start"]
            < result["train_cutoff"]
            < result["evaluation_cutoff"]
        ):
            raise ValueError("cutoffs must increase from history_start")
    return result


def reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number {value}")


def unique_keys(items: list[tuple[str, Any]]) -> Record:
    record = dict(items)
    if len(record) != len(items):
        raise ValueError("duplicate JSON key")
    return record


def read_records(lines: Iterable[str]) -> Iterator[Record]:
    """Stream one JSON object per line. Set limits for this local reference."""
    for number, line in enumerate(lines, 1):
        try:
            if number > MAX_RECORDS or len(line) > 16384:
                raise ValueError("reference size limit exceeded")
            row = json.loads(
                line, parse_constant=reject_constant, object_pairs_hook=unique_keys
            )
            if not isinstance(row, dict):
                raise TypeError("expected one JSON object")
            yield row
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"line {number} is invalid: {exc}") from exc


def demo_records() -> Iterator[Record]:
    """A deliberately separable toy, with a pre-event signal and delayed feedback."""
    start = datetime(2026, 1, 1, 0, 7, tzinfo=UTC)
    yield {
        "kind": "header",
        "schema": SCHEMA,
        "history_start": utc(start),
        "train_cutoff": utc(start + timedelta(hours=32, minutes=30)),
        "evaluation_cutoff": utc(start + timedelta(hours=48, minutes=30)),
    }
    for i in range(48):
        case_id, entity = f"alert-{i:02}", f"entity-{i % 5}"
        instant = start + timedelta(hours=i + 1)
        yield {
            "kind": "case",
            "case_id": case_id,
            "entity": entity,
            "prediction_time": utc(instant),
        }
        for j in range(1 + i % 3):
            event = instant - timedelta(minutes=10 + 10 * j)
            yield {
                "kind": "event",
                "event_id": f"reading-{i}-{j}",
                "revision": 1,
                "entity": entity,
                "event_time": utc(event),
                "observed_time": utc(event + timedelta(minutes=1)),
                "signal": i % 2,
                "cancelled": False,
            }
        yield {
            "kind": "label",
            "case_id": case_id,
            "revision": 1,
            "label": i % 2,
            "label_time": utc(
                instant + timedelta(minutes=20, hours=0 if i < 44 else 4)
            ),
        }
