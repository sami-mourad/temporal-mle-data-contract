"""Bounded public OTTO sessions, immutable first-minute prefixes and delayed horizons."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import tempfile
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

from .domains import ACTIONS
from .records import Record

DOI = "10.34740/KAGGLE/DSV/4991874"
TRAIN_CATALOG_END = 1661119200000
TEST_START = 1661724000000
TEST_END = 1662328800000
PREFIX = 60_000
HORIZONS = {"clicks": 3_600_000, "carts": 86_400_000, "orders": 259_200_000}
PROTOCOL = "otto-first-minute/v1"


class Part(NamedTuple):
    sessions: int
    bytes: int
    sha256: str
    compressed: int
    compressed_sha256: str


PARTS = {
    "train": Part(
        15975,
        47456032,
        "aaa7b6e5cad685b63a1312208e6a8097b7174c45eca9647debff09d8e49cc91f",
        8388608,
        "74cb57f29271ee5e597b29e024d71e7ef03053cc56818039ec3dde1201b09d4e",
    ),
    "test": Part(
        3072,
        1993977,
        "c427a645d60d146de5f0549688bdfe320658b83beb55462994936d5ef1c4e4ff",
        1048576,
        "f70f103564b9adc6132c038b5e059235513fc5c813bc59b31ca8c3bfbc6edd11",
    ),
}


def _check(data: bytes, part: Part) -> None:
    if len(data) != part.bytes or hashlib.sha256(data).hexdigest() != part.sha256:
        raise ValueError("unexpected OTTO source bytes")


def decode(raw: bytes, part: Part) -> bytes:
    """Read the pinned deflated member prefix. No archive filenames are extracted."""
    if (
        len(raw) != part.compressed
        or hashlib.sha256(raw).hexdigest() != part.compressed_sha256
    ):
        raise ValueError("unexpected compressed OTTO range")
    if not raw.startswith(b"PK\x03\x04") or raw[8:10] != b"\x08\x00":
        raise ValueError("expected raw DEFLATE member")
    start = 30 + sum(struct.unpack_from("<HH", raw, 26))
    data = zlib.decompressobj(-15).decompress(raw[start:], part.bytes)
    _check(data, part)
    return data


def fetch(directory: Path) -> None:
    """Optional public download. Never use credentials or replace existing files."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for split, part in PARTS.items():
        path = directory / (split + ".jsonl")
        if path.exists():
            with path.open("rb") as f:
                _check(f.read(part.bytes + 1), part)
            continue
        url = (
            "https://api.kaggle.com/v1/datasets/download/otto/recsys-dataset/"
            f"otto-recsys-{split}.jsonl?datasetVersionNumber=1"
        )
        request = Request(url, headers={"Range": f"bytes=0-{part.compressed - 1}"})
        with urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise ValueError("range unavailable")
            data = decode(response.read(part.compressed + 1), part)
        with tempfile.NamedTemporaryFile(dir=directory) as temp:
            temp.write(data)
            temp.flush()
            path.hardlink_to(temp.name)


class Event(NamedTuple):
    ms: int
    aid: int
    action: str


@dataclass(frozen=True)
class Session:
    key: int
    events: tuple[Event, ...]


@dataclass(frozen=True)
class Prefix:
    key: int
    cutoff: int
    events: tuple[Event, ...]

    def __post_init__(self) -> None:
        if (
            not self.events
            or self.events[0].ms + PREFIX != self.cutoff
            or any(not self.cutoff - PREFIX <= e.ms < self.cutoff for e in self.events)
        ):
            raise ValueError("invalid first-minute prefix")


type Truth = dict[str, set[int]]


def parse(row: Record, split: str) -> Session:
    if (
        split not in PARTS
        or not isinstance(row, dict)
        or set(row) != {"session", "events"}
        or type(row["session"]) is not int
        or row["session"] < 0
        or not isinstance(row["events"], list)
        or not 2 <= len(row["events"]) <= 500
    ):
        raise ValueError("invalid OTTO session")
    lower, upper = (0, TEST_START) if split == "train" else (TEST_START, TEST_END)
    events = []
    for event in row["events"]:
        if (
            not isinstance(event, dict)
            or set(event) != {"ts", "aid", "type"}
            or type(event["ts"]) is not int
            or not lower <= event["ts"] < upper
            or type(event["aid"]) is not int
            or event["aid"] < 0
            or event["type"] not in ACTIONS
        ):
            raise ValueError("invalid OTTO event or partition")
        events.append(Event(event["ts"], event["aid"], event["type"]))
        lower = event["ts"]
    return Session(row["session"], tuple(events))


def sessions(directory: Path, split: str) -> Iterator[Session]:
    part = PARTS[split]
    seen = set()
    with (directory / (split + ".jsonl")).open("rb") as f:
        data = f.read(part.bytes + 1)
    _check(data, part)
    with io.BytesIO(data) as checked:
        for line in checked:
            s = parse(json.loads(line), split)
            if s.key in seen:
                raise ValueError("duplicate session")
            seen.add(s.key)
            yield s
    if len(seen) != part.sessions:
        raise ValueError("session count mismatch")


def question(session: Session, split: str) -> tuple[Prefix, Truth] | None:
    """Re-anchor in the fit or evaluation week. Include only fully observable horizons."""
    start, end = {
        "train": (TRAIN_CATALOG_END, TEST_START),
        "test": (TEST_START, TEST_END),
    }[split]
    events = tuple(e for e in session.events if start <= e.ms < end)
    if not events:
        return None
    cutoff = events[0].ms + PREFIX
    if cutoff + max(HORIZONS.values()) > end:
        return None
    prefix = Prefix(session.key, cutoff, tuple(e for e in events if e.ms < cutoff))
    truth: Truth = {k: set() for k in ACTIONS}
    first_click = None
    for e in events:
        if not cutoff <= e.ms < cutoff + HORIZONS[e.action]:
            continue
        if e.action == "clicks":
            first_click = e.ms if first_click is None else first_click
            if e.ms != first_click:
                continue
        truth[e.action].add(e.aid)
    return prefix, truth


def audit(directory: Path) -> Record:
    result: Record = {}
    ids: set[int] = set()
    for split, part in PARTS.items():
        n = queries = count = 0
        targets = {k: 0 for k in ACTIONS}
        for s in sessions(directory, split):
            if s.key in ids:
                raise ValueError("session spans train and test")
            ids.add(s.key)
            n += 1
            count += len(s.events)
            pair = question(s, split)
            if pair:
                queries += 1
                for k in ACTIONS:
                    targets[k] += len(pair[1][k])
        result[split] = {
            "sessions": n,
            "events": count,
            "queries": queries,
            "targets": targets,
            "sha256": part.sha256,
        }
    return {"doi": DOI, "protocol": PROTOCOL, "splits": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "audit"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.directory)
    print(json.dumps(audit(args.directory), indent=2, sort_keys=True))
