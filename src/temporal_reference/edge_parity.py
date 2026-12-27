"""Independent prefix sums and ordered lookups for the signed-pair contract."""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_right
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from itertools import accumulate
from pathlib import Path

from .edges import CUTS, build_edges, pinned_csv
from .records import Record, digest


def _clock(t: int) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def observations(csv: str, end: int) -> list[Record]:
    """Recompute availability from the wire format, without the production iterator."""
    unique: dict[tuple[int, int], tuple[int, int]] = {}
    for line in csv.splitlines():
        a, b, rating, t = map(int, line.split(","))
        if min(a, b) <= 0 or t < 0 or not -10 <= rating <= 10:
            raise ValueError("invalid source row")
        if t <= end and unique.setdefault((a, b), (rating, t)) != (rating, t):
            raise ValueError("conflicting pair")
    rows = []
    for (a, b), (rating, t) in unique.items():
        key = f"{a}/{b}"
        seed = sha256(f"edge-delay-v1|{key}".encode()).digest()
        delay = 1 + int((int.from_bytes(seed[:8], "big") >> 11) * 7 / 2**53)
        rows.append(
            {
                "id": key,
                "entity": str(a),
                "target": str(b),
                "event": t,
                "observed": t,
                "label_time": t + delay * 86400,
                "label": int(rating < 0),
                "segment": _clock(t)[:4],
            }
        )
    return rows


class History:
    def __init__(self, arrivals: list[tuple[int, int]]) -> None:
        ordered = sorted(arrivals)
        self.times = [t for t, _ in ordered]
        self.negative = list(accumulate((value for _, value in ordered), initial=0))

    def known(self, t: int) -> tuple[int, int]:
        count = bisect_right(self.times, t)
        return count, self.negative[count]


def oracle(csv: str, fit: int, end: int) -> dict[str, list[Record]]:
    rows = observations(csv, end)
    by_key = {row["id"]: row for row in rows}
    released: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        for key in ("all", "s" + row["entity"], "t" + row["target"]):
            released[key].append((row["label_time"], row["label"]))
    history = {k: History(v) for k, v in released.items()}
    result: dict[str, list[Record]] = {"train": [], "evaluation": [], "outcomes": []}
    for row in rows:
        t = row["event"]
        training = t <= fit
        known = row["label_time"] <= (fit if training else end)
        if not known and training:
            continue
        n, neg = history["all"].known(t)
        prior = (neg + 1) / (n + 2)
        s, x = history["s" + row["entity"]].known(t)
        d, y = history["t" + row["target"]].known(t)
        other = by_key.get(row["target"] + "/" + row["entity"])
        reverse = other is not None and other["label_time"] <= t
        vector = [
            prior,
            (x + 4 * prior) / (4 + s),
            (y + 4 * prior) / (4 + d),
            math.log1p(s),
            math.log1p(d),
            float(reverse),
            float(other["label"] if other and reverse else 0),
        ]
        result["train" if training else "evaluation"].append(
            {
                "case_id": row["id"],
                "prediction_time": _clock(t),
                "vector": vector,
                "label": row["label"] if known else None,
                "label_time": _clock(row["label_time"]) if known else None,
                "label_revision": int(known),
            }
        )
        if not known:
            result["outcomes"].append(
                {
                    "case_id": row["id"],
                    "label_time": _clock(row["label_time"]),
                    "label": row["label"],
                    "revision": 1,
                }
            )
    return result


def compare(actual: Record, expected: dict[str, list[Record]]) -> Record:
    report: Record = {}
    for split in ("train", "evaluation", "outcomes"):
        observed = sorted(actual[split], key=lambda row: row["case_id"])
        reference = sorted(expected[split], key=lambda row: row["case_id"])
        if digest(observed) != digest(reference):
            raise ValueError(f"case, vector, clock or null mismatch in {split}")
        summary: Record = {"rows": len(observed), "digest": digest(observed)}
        if split != "outcomes":
            # A fixed diagnostic rule on the directed target's smoothed rate.
            actual_actions = [r["vector"][2] >= 0.1 for r in observed]
            expected_actions = [r["vector"][2] >= 0.1 for r in reference]
            if actual_actions != expected_actions:
                raise ValueError("decision mismatch")
            summary.update(
                referred=sum(actual_actions),
                actions=digest(actual_actions),
                pending=sum(r["label"] is None for r in observed),
            )
        report[split] = summary
    return report


def check(path: Path) -> Record:
    csv = pinned_csv(path)
    folds = []
    for fit, end in ((CUTS[0], CUTS[2]), (CUTS[2], CUTS[-1])):
        actual = build_edges(
            reversed(csv.splitlines()), train_cutoff=fit, evaluation_cutoff=end
        )
        folds.append(
            dict(
                fit=_clock(fit),
                end=_clock(end),
                input_digest=actual["input_digest"],
                **compare(actual, oracle(csv, fit, end)),
            )
        )
    return {"diagnostic": "target_negative_rate >= 0.1", "folds": folds}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    print(json.dumps(check(cli.parse_args().source), indent=2))
