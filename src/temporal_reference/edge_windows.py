"""Compile one closed signed-edge proposal and audit every window before fitting."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from itertools import accumulate
from pathlib import Path

from .edge_ideation import SCALES, check_recipe, context, verify
from .edges import CSV_SHA256, DAY, Edge, pinned_csv, read_edges
from .records import Record, digest

type Counts = tuple[int, int]
type Release = tuple[int, int]


def _direct(
    history: list[Release], at: int, short: int, long: int
) -> tuple[Counts, Counts]:
    """Independent row scan. The long interval partitions into recent and older."""
    new = old = new_negative = old_negative = 0
    for released, label in history:
        if at - short < released <= at:
            new += 1
            new_negative += label
        elif at - long < released <= at - short:
            old += 1
            old_negative += label
    return (new, new_negative), (new + old, new_negative + old_negative)


def windows(
    edges: Iterable[Edge], recipe: Record
) -> tuple[dict[str, list[float]], Record]:
    check_recipe(recipe)
    days = SCALES[recipe["scales"]]
    short, long = (day * DAY for day in days)
    grouped: dict[int, list[Edge]] = defaultdict(list)
    for edge in edges:
        endpoint = edge.source if recipe["endpoint"] == "source" else edge.target
        grouped[endpoint].append(edge)
    if not grouped or sum(len(group) ** 2 for group in grouped.values()) > 3_000_000:
        raise ValueError("empty input or direct audit budget exceeded")
    extra: dict[str, list[float]] = {}
    empty = [0, 0]
    counts = [0, 0]
    for group in grouped.values():
        history = sorted((edge.available, edge.label) for edge in group)
        clock = [t for t, _ in history]
        prefix = list(accumulate((label for _, label in history), initial=0))
        for edge in group:
            at = edge.event
            hi = bisect_right(clock, at)
            observed: list[Counts] = []
            vector: list[float] = []
            for i, width in enumerate((short, long)):
                lo = bisect_right(clock, at - width)
                n, k = hi - lo, prefix[hi] - prefix[lo]
                if not 0 <= k <= n:
                    raise ValueError("invalid window counts")
                observed.append((n, k))
                empty[i] += int(n == 0)
                counts[i] += n
                if recipe["measure"] == "negative_rate":
                    # Beta(1,1) prior and explicit cold-start indicator.
                    vector.extend([(k + 1) / (n + 2), float(n == 0)])
                else:
                    vector.append(math.log1p(n))
            if tuple(observed) != _direct(history, at, short, long):
                raise ValueError("window partition or release alignment mismatch")
            if edge.case_id in extra or not all(map(math.isfinite, vector)):
                raise ValueError("duplicate pair or invalid feature")
            extra[edge.case_id] = vector
    audit = {
        "version": "release-windows/v1",
        "clock": "label_release",
        "days": list(days),
        "rows": len(extra),
        "checked_windows": 2 * len(extra),
        "cold": empty,
        "support_with_multiplicity": counts,
        "width": len(vector),
        "vectors": digest(extra),
        "recipe": digest(recipe),
    }
    return extra, audit


def audited(path: Path, proposal: Record) -> tuple[dict[str, list[float]], Record]:
    inputs = context(path)
    verify(inputs, proposal)
    edges = read_edges(pinned_csv(path).splitlines())
    features, audit = windows(edges, proposal["recipe"])
    audit.update(csv=CSV_SHA256, proposal=digest(proposal))
    return features, audit
