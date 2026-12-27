"""Predict a negative rating at disclosure of an ordered pair, before its sign."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from itertools import groupby, pairwise
from pathlib import Path
from typing import NamedTuple

from .domains import SIGN
from .records import MAX_RECORDS, Record, digest, utc
from .snapshot import input_digest, unit

SOURCE = "https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html"
CSV_SHA256 = "1b2a970f327d0ceba0c57bd5919670257cbe4cc0704e2ddac09abc4b08e2ca4d"
# End of the 60%, 70%, 80%, 90% and 100% timestamp groups in the pinned CSV.
CUTS = (1376971200, 1391144400, 1405828800, 1422162000, 1453438800)
FEATURES = (
    "global_negative_rate",
    "source_negative_rate",
    "target_negative_rate",
    "source_log_support",
    "target_log_support",
    "reverse_known",
    "reverse_negative",
)
DAY = 86_400


def _instant(epoch: int) -> str:
    return utc(datetime.fromtimestamp(epoch, UTC))


class Edge(NamedTuple):
    event: int
    source: int
    target: int
    rating: int

    @property
    def case_id(self) -> str:
        return f"{self.source}/{self.target}"

    @property
    def label(self) -> int:
        return int(self.rating < 0)

    @property
    def available(self) -> int:
        days = 1 + int(7 * unit("edge-delay-v1", self.case_id))
        return self.event + days * DAY


def read_edges(lines: Iterable[str]) -> Iterator[Edge]:
    """Parse one bounded edge at a time, preserving the input delivery order."""
    for n, line in enumerate(lines, 1):
        if n > MAX_RECORDS or len(line) > 256:
            raise ValueError("reference size limit exceeded")
        source, target, rating, when = map(int, line.split(","))
        if (
            min(source, target) < 1
            or not -10 <= rating <= 10
            or not 0 <= when <= 253402300799 - 7 * DAY
        ):
            raise ValueError("invalid edge")
        yield Edge(when, source, target, rating)


def _pairs(lines: Iterable[str], cutoff: int) -> list[Edge]:
    pairs: dict[tuple[int, int], Edge] = {}
    for current in read_edges(lines):
        key = (current.source, current.target)
        if current.event <= cutoff and pairs.setdefault(key, current) != current:
            raise ValueError("conflicting pair")
    return sorted(pairs.values())


class _Counts:
    def __init__(self) -> None:
        self.total = 0
        self.negative = 0

    def observe(self, label: int) -> None:
        self.total += 1
        self.negative += label

    def rate(self, prior: float) -> float:
        return (self.negative + 4 * prior) / (self.total + 4)


def _vectors(edges: list[Edge]) -> Iterator[tuple[Edge, list[float]]]:
    """Advance the feedback clock once per timestamp. All ties share that state."""
    global_counts = _Counts()
    outgoing: dict[int, _Counts] = defaultdict(_Counts)
    incoming: dict[int, _Counts] = defaultdict(_Counts)
    signs: dict[tuple[int, int], int] = {}
    feedback = iter(sorted(edges, key=lambda e: e.available))
    next_edge = next(feedback, None)
    for instant, group in groupby(edges, key=lambda e: e.event):
        while next_edge is not None and next_edge.available <= instant:
            known = next_edge
            global_counts.observe(known.label)
            outgoing[known.source].observe(known.label)
            incoming[known.target].observe(known.label)
            signs[known.source, known.target] = known.label
            next_edge = next(feedback, None)
        prior = (global_counts.negative + 1) / (global_counts.total + 2)
        for edge in group:
            src = outgoing[edge.source]
            dst = incoming[edge.target]
            reverse = signs.get((edge.target, edge.source))
            yield (
                edge,
                [
                    prior,
                    src.rate(prior),
                    dst.rate(prior),
                    math.log1p(src.total),
                    math.log1p(dst.total),
                    float(reverse is not None),
                    float(reverse or 0),
                ],
            )


def _profile(train: list[Record], cutoff: int) -> Record:
    times = sorted({datetime.fromisoformat(row["prediction_time"]) for row in train})
    vectors = [row["vector"] for row in train]
    return {
        "version": "edge-profile/v1",
        "cutoff": _instant(cutoff),
        "grain": "directed_pair",
        "schema": SIGN.schema,
        "rows": len(train),
        "clock_resolution_seconds": 1,
        "observed_groups": len(times),
        "history_seconds": cutoff - int(times[0].timestamp()),
        "max_group_gap_seconds": max(
            (int((b - a).total_seconds()) for a, b in pairwise(times)), default=None
        ),
        "fields": {
            name: {
                "unit": field_unit,
                "missing": 0,
                "zeros": sum(v[i] == 0 for v in vectors),
                "distinct": len({v[i] for v in vectors}),
            }
            for i, (name, field_unit) in enumerate(
                zip(
                    FEATURES,
                    ("probability",) * 3 + ("log1p_count",) * 2 + ("binary",) * 2,
                    strict=True,
                )
            )
        },
        "estimated_vector_bytes": len(vectors) * len(FEATURES) * 8,
        "allowed_transforms": ["entropy_bits(target_negative_rate)"],
    }


def build_edges(
    lines: Iterable[str],
    *,
    train_cutoff: int = CUTS[2],
    evaluation_cutoff: int = CUTS[-1],
) -> Record:
    """Build a bounded, simulated as-known view from a local four-column iterable."""
    if (
        type(train_cutoff) is not int
        or type(evaluation_cutoff) is not int
        or not 0 <= train_cutoff < evaluation_cutoff <= 253402300799
    ):
        raise ValueError("expected increasing UTC seconds")
    edges = _pairs(lines, evaluation_cutoff)
    train: list[Record] = []
    evaluation: list[Record] = []
    outcomes: list[Record] = []
    pending_train = 0
    for edge, vector in _vectors(edges):
        is_train = edge.event <= train_cutoff
        known = edge.available <= (train_cutoff if is_train else evaluation_cutoff)
        if not known and is_train:
            pending_train += 1
            continue
        if not known:
            outcomes.append(
                {
                    "case_id": edge.case_id,
                    "label_time": _instant(edge.available),
                    "label": edge.label,
                    "revision": 1,
                }
            )
        (train if is_train else evaluation).append(
            {
                "case_id": edge.case_id,
                "prediction_time": _instant(edge.event),
                "vector": vector,
                "label": edge.label if known else None,
                "label_time": _instant(edge.available) if known else None,
                "label_revision": int(known),
            }
        )
    if not train or not evaluation:
        raise ValueError("require eligible training and evaluation pairs")
    # Bind visible source content only. The file checksum also sees future labels.
    source = [
        (e.event, e.case_id, e.rating if e.available <= evaluation_cutoff else None)
        for e in edges
    ]
    result: Record = {
        "schema": SIGN.schema,
        "source_digest": digest(source),
        "protocol": "directed-sign/edge-delay-v1",
        "feature_names": list(FEATURES),
        "train_cutoff": _instant(train_cutoff),
        "evaluation_cutoff": _instant(evaluation_cutoff),
        "audit": {
            "cases": len(edges),
            "pending_train": pending_train,
            "eligible_train": len(train),
            "evaluation": len(evaluation),
            "pending_evaluation": len(outcomes),
        },
        "profile": _profile(train, train_cutoff),
        "train": train,
        "evaluation": evaluation,
        "outcomes": sorted(outcomes, key=lambda r: (r["label_time"], r["case_id"])),
    }
    result["input_digest"] = input_digest(result)
    return result


def pinned_csv(path: str | Path) -> str:
    """Read a bounded CSV once and verify its original uncompressed bytes."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as raw:
        data = raw.read(2_000_000)
    if hashlib.sha256(data).hexdigest() != CSV_SHA256:
        raise ValueError("unexpected Bitcoin Alpha CSV digest")
    return data.decode("ascii")


def load_edges(
    path: str | Path,
    *,
    train_cutoff: int = CUTS[2],
    evaluation_cutoff: int = CUTS[-1],
) -> Record:
    """Read the pinned SNAP CSV, compressed or plain. Use build_edges for fixtures."""
    return build_edges(
        pinned_csv(path).splitlines(),
        train_cutoff=train_cutoff,
        evaluation_cutoff=evaluation_cutoff,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    try:
        snapshot = load_edges(parser.parse_args().path)
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))
    receipt = {
        k: v
        for k, v in snapshot.items()
        if k not in {"train", "evaluation", "outcomes"}
    }
    print(
        json.dumps(
            {"source": SOURCE, "csv_sha256": CSV_SHA256, **receipt},
            indent=2,
            sort_keys=True,
        )
    )
