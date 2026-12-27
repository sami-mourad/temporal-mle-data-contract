"""Retrospective signed-edge audit with stable entity holdout and training-only sampling."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from .domains import SIGN
from .records import MAX_RECORDS, Record, digest
from .snapshot import unit


def audit_sign(lines: Iterable[str]) -> Record:
    seen: dict[str, tuple[int, int]] = {}
    for index, line in enumerate(lines, 1):
        if index > MAX_RECORDS:
            raise ValueError("reference size limit exceeded")
        source, target, rating, when = map(int, line.split(","))
        if (
            source < 1
            or target < 1
            or not -10 <= rating <= 10
            or not 0 <= when <= 253402300799
        ):
            raise ValueError("invalid edge")
        if seen.setdefault(f"{source}/{target}", (rating, when)) != (rating, when):
            raise ValueError("conflicting pair")
    if not seen:
        raise ValueError("empty signed graph")
    counts: Counter[str] = Counter()
    retained = []
    for key, (rating, when) in sorted(seen.items()):
        source_id, target_id = key.split("/")
        token = unit("entity-v1", source_id)
        split = "train" if token < 0.8 else "validation" if token < 0.9 else "test"
        counts[split] += 1
        p = 0.25 if split == "train" and rating >= 0 else 1.0
        if unit("sample-v1", key) < p:
            retained.append(
                {
                    "id": key,
                    "entity": source_id,
                    "target": target_id,
                    "event": when,
                    "observed": when,
                    "label_time": when,
                    "label": int(rating < 0),
                    "segment": datetime.fromtimestamp(when, UTC).year,
                    "split": split,
                    "weight": 1 / p,
                }
            )
    return {
        "schema": SIGN.schema,
        "assumption": "observation and label times equal event time",
        "pairs": len(seen),
        "negative": sum(r < 0 for r, _ in seen.values()),
        "eligible": dict(counts),
        "retained": dict(Counter(r["split"] for r in retained)),
        "sample_digest": digest(retained),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check a local SNAP Bitcoin Alpha CSV or CSV.gz."
    )
    parser.add_argument("path", type=Path)
    path = parser.parse_args().path
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="ascii") as data:
            print(json.dumps(audit_sign(data), sort_keys=True, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
