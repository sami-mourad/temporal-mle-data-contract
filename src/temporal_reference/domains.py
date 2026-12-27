"""Task-specific data contracts and a session-level, pre-event ranking reference."""

from __future__ import annotations

from dataclasses import dataclass

from .records import SCHEMA, Record, digest


@dataclass(frozen=True)
class DomainContract:
    schema: str
    unit: str
    clock: str
    task: str
    labels: tuple[int, ...] = ()

    def check_label(self, value: int) -> None:
        if type(value) is not int or value not in self.labels:
            raise ValueError(f"unsupported {self.schema} label")

    def require(self, actual: DomainContract) -> None:
        if actual != self:
            raise ValueError(f"expected {self.schema}, received {actual.schema}")


ALERT = DomainContract(SCHEMA, "alert", "prediction_time", "binary", (0, 1))
SIGN = DomainContract("signed-edge/v1", "pair", "event", "binary", (0, 1))
GAS = DomainContract(
    "gas-drift/v1", "measurement", "batch", "multiclass", tuple(range(1, 7))
)
SESSION = DomainContract("session/v1", "prefix", "timestamp_ms", "ranking")
ACTIONS = ("clicks", "carts", "orders")


def split_session(row: Record, cutoff_ms: int) -> tuple[Record, dict[str, set[int]]]:
    """Keep all events tied at cutoff on the future side. Split before building candidates."""
    if (
        type(cutoff_ms) is not int
        or cutoff_ms < 0
        or type(row.get("session")) is not int
    ):
        raise ValueError("invalid session or cutoff")
    events = row.get("events")
    if not isinstance(events, list) or len(events) > 100_000:
        raise ValueError("expected bounded session events")
    prefix = []
    targets: dict[str, set[int]] = {name: set() for name in ACTIONS}
    for event in events:
        if not isinstance(event, dict) or any(
            type(event.get(k)) is not int or event[k] < 0 for k in ("aid", "ts")
        ):
            raise ValueError("invalid item or clock")
        if event.get("type") not in ACTIONS:
            raise ValueError("invalid action")
        if event["ts"] < cutoff_ms:
            prefix.append((event["ts"], event["aid"], event["type"]))
        else:
            targets[event["type"]].add(event["aid"])
    if not prefix:
        raise ValueError("empty prefix")
    return {
        "schema": SESSION.schema,
        "session": row["session"],
        "cutoff": cutoff_ms,
        "events": sorted(prefix),
    }, targets


@dataclass(frozen=True)
class Catalog:
    items: frozenset[int]
    as_of_ms: int
    vocabulary: str
    embeddings: str
    backbone: str
    index: str

    def __post_init__(self) -> None:
        if not self.items or any(type(i) is not int or i < 0 for i in self.items):
            raise ValueError("empty or invalid candidate universe")
        if type(self.as_of_ms) is not int or self.as_of_ms < 0:
            raise ValueError("invalid catalog clock")
        if not all(
            isinstance(x, str) and x.strip()
            for x in (self.vocabulary, self.embeddings, self.backbone, self.index)
        ):
            raise ValueError("missing version binding")

    def _check(self, prefix: Record, k: int) -> None:
        if prefix["schema"] != SESSION.schema or self.as_of_ms >= prefix["cutoff"]:
            raise ValueError("catalog unavailable at cutoff")
        if type(k) is not int or k < 1:
            raise ValueError("expected positive k")

    def negatives(
        self, prefix: Record, positives: set[int], k: int, *, split: str
    ) -> list[int]:
        self._check(prefix, k)
        if split != "train":
            raise ValueError("negative sampling is training-only")
        return sorted(
            self.items - positives,
            key=lambda item: digest([prefix["session"], prefix["cutoff"], item]),
        )[:k]

    def score(
        self,
        prefix: Record,
        targets: dict[str, set[int]],
        ranking: list[int],
        k: int,
        *,
        observed: Catalog,
    ) -> Record:
        self._check(prefix, k)
        if (
            observed != self
            or len(set(ranking)) != len(ranking)
            or any(type(i) is not int or i not in self.items for i in ranking)
        ):
            raise ValueError("incompatible index or candidate set")
        top = set(ranking[:k])
        return {
            action: {
                "targets": len(truth),
                "cold": len(truth - self.items),
                "recall": len(top & truth) / len(truth) if truth else None,
            }
            for action, truth in targets.items()
        }
