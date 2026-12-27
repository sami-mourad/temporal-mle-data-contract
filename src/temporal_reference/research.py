"""Local, extractive feature suggestions. No generated expression is ever evaluated."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import pairwise

from .records import Record, digest

WINDOW_SECONDS = 3600
MAX_EVENTS = 10_000
FORMULA = "entropy_bits(signal)"
NOTE = "Estimate binary signal entropy over prior events using entropy_bits(signal)."


def profile_training(windows: list[list[Record]], header: Record) -> Record:
    """Aggregate eligible training windows only. Repeated events count per window."""
    support = [len(w) for w in windows]
    positives = sum(event["signal"] for window in windows for event in window)
    gaps = (
        int(
            (
                datetime.fromisoformat(b["event_time"])
                - datetime.fromisoformat(a["event_time"])
            ).total_seconds()
        )
        for window in windows
        for a, b in pairwise(window)
    )
    cutoff = datetime.fromisoformat(header["train_cutoff"])
    start = datetime.fromisoformat(header["history_start"])
    return {
        "version": "training-profile/v1",
        "cutoff": header["train_cutoff"],
        "grain": "alert",
        "rows": len(windows),
        "window_seconds": WINDOW_SECONDS,
        "clock_resolution_seconds": 1,
        "history_seconds": int((cutoff - start).total_seconds()),
        "max_within_window_gap_seconds": max(gaps, default=None),
        "min_events": min(support),
        "max_events": max(support),
        "fields": {
            "signal": {
                "unit": "binary",
                "missing": 0,
                "zeros": sum(support) - positives,
                "ones": positives,
            }
        },
        "estimated_vector_bytes": len(windows) * 2 * 8,
        "allowed_transforms": [FORMULA],
    }


@dataclass(frozen=True)
class Document:
    name: str
    revision: int
    license: str
    text: str


@dataclass(frozen=True)
class Citation:
    document: str
    revision: int
    document_digest: str
    start: int
    stop: int


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


class EvidenceIndex:
    """Build a read-only corpus version. Offsets are Python Unicode character indices."""

    def __init__(self, documents: Iterable[Document]):
        versions: dict[tuple[str, int], Document] = {}
        for doc in documents:
            if doc.license not in {"Apache-2.0", "CC0-1.0", "CC-BY-4.0", "MIT"}:
                raise ValueError("license outside local allowlist")
            if (
                not doc.name.strip()
                or not doc.text.strip()
                or type(doc.revision) is not int
                or doc.revision < 1
            ):
                raise ValueError("missing document or invalid revision")
            if versions.setdefault((doc.name, doc.revision), doc) != doc:
                raise ValueError("conflicting document revision")
        if not versions:
            raise ValueError("empty corpus")
        self._latest = {name: versions[name, rev] for name, rev in sorted(versions)}
        self._chunks: dict[Citation, set[str]] = {}
        frequencies: Counter[str] = Counter()
        for doc in self._latest.values():
            fingerprint = digest(asdict(doc))
            for match in re.finditer(r"[^\r\n]+", doc.text):
                terms = _terms(match.group())
                if terms:
                    ref = Citation(doc.name, doc.revision, fingerprint, *match.span())
                    self._chunks[ref] = terms
                    frequencies.update(terms)
        n = len(self._chunks)
        self._weights = {
            t: 1 + math.log((1 + n) / (1 + count)) for t, count in frequencies.items()
        }

    @property
    def manifest(self) -> Record:
        return {
            "version": "line-idf/v1",
            "documents": {
                name: digest(asdict(doc)) for name, doc in self._latest.items()
            },
        }

    def quote(self, ref: Citation) -> str:
        if ref not in self._chunks:
            raise ValueError("citation unavailable in this index")
        return self._latest[ref.document].text[ref.start : ref.stop]

    def search(
        self, query: str, *, k: int = 3, keyword: bool = False
    ) -> list[Citation]:
        if type(k) is not int or not 1 <= k <= 100:
            raise ValueError("invalid retrieval limit")
        query_terms = _terms(query)
        ranked = []
        for ref, terms in self._chunks.items():
            overlap = terms & query_terms
            if overlap:
                score = (
                    len(overlap)
                    if keyword
                    else math.fsum(self._weights[t] for t in sorted(overlap))
                )
                ranked.append((score, ref))
        ranked.sort(key=lambda entry: -entry[0])
        return [ref for _, ref in ranked[:k]]


LOCAL_NOTES = EvidenceIndex(
    [
        Document(
            "binary-signal-notes", 1, "Apache-2.0", "Use only observed events.\n" + NOTE
        ),
        Document(
            "cadence-notes",
            1,
            "Apache-2.0",
            "Preserve the prediction anchor when changing cadence.",
        ),
    ]
)


@dataclass(frozen=True)
class Proposal:
    source: Citation
    required_fields: tuple[str, ...] = ("signal",)
    window_seconds: int = WINDOW_SECONDS
    horizon_seconds: int = 0
    formula: str = FORMULA
    assumptions: str = (
        "Binary readings known strictly before the alert. Empty windows abstain."
    )
    event_budget: int = MAX_EVENTS


def validate_proposal(
    proposal: Proposal, profile: Record, index: EvidenceIndex
) -> None:
    """Admit one named transform and one reviewed source statement."""
    if proposal.required_fields != ("signal",) or proposal.formula != FORMULA:
        raise ValueError("unsupported field or expression")
    if (
        proposal.window_seconds != WINDOW_SECONDS
        or type(proposal.horizon_seconds) is not int
        or proposal.horizon_seconds != 0
    ):
        raise ValueError("temporal mismatch")
    if (
        type(proposal.event_budget) is not int
        or not 1 <= proposal.event_budget <= MAX_EVENTS
    ):
        raise ValueError("unsafe event budget")
    if (
        index.quote(proposal.source) != NOTE
        or proposal.assumptions != Proposal.assumptions
    ):
        raise ValueError("unsupported citation or assumption")
    if (
        profile["version"] != "training-profile/v1"
        or FORMULA not in profile["allowed_transforms"]
    ):
        raise ValueError("transform unavailable")
    signal = profile["fields"].get("signal")
    if not signal or signal["unit"] != "binary" or signal["missing"] != 0:
        raise ValueError("missing field or unit mismatch")
    if any(
        type(value) is not int or value < 0
        for value in (
            profile["window_seconds"],
            profile["history_seconds"],
            profile["rows"],
            profile["min_events"],
            profile["max_events"],
            signal["zeros"],
            signal["ones"],
            signal["missing"],
        )
    ):
        raise ValueError("invalid profile counts")
    if (
        profile["window_seconds"] != WINDOW_SECONDS
        or profile["history_seconds"] < WINDOW_SECONDS
    ):
        raise ValueError("inadequate history")
    if (
        profile["rows"] < 2
        or profile["min_events"] < 1
        or min(signal["zeros"], signal["ones"]) < 2
    ):
        raise ValueError("inadequate support")
    if profile["max_events"] > proposal.event_budget:
        raise ValueError("event budget exceeded")


def suggest(profile: Record, index: EvidenceIndex = LOCAL_NOTES) -> Record:
    """Abstain on unsupported sources or sparse training data. Never use outcomes."""
    result = {"index": index.manifest}
    for ref in index.search("binary signal entropy prior events"):
        if index.quote(ref) == NOTE:
            proposal = Proposal(ref)
            try:
                validate_proposal(proposal, profile, index)
            except ValueError as exc:
                return {**result, "status": "abstain", "reason": str(exc)}
            return {
                **result,
                "status": "shadow_only",
                **asdict(proposal),
                "required_fields": list(proposal.required_fields),
            }
    return {**result, "status": "abstain", "reason": "no reviewed statement"}


def entropy_bits(
    signals: Iterable[int], *, event_budget: int = MAX_EVENTS
) -> float | None:
    """Bounded, hand-written implementation for an already resolved, pre-event window."""
    if type(event_budget) is not int or not 1 <= event_budget <= MAX_EVENTS:
        raise ValueError("unsafe event budget")
    count = ones = 0
    for value in signals:
        if type(value) is not int or value not in (0, 1):
            raise ValueError("expected binary signal")
        count += 1
        if count > event_budget:
            raise ValueError("event budget exceeded")
        ones += value
    if count == 0:
        return None
    return rate_entropy(ones / count)


def rate_entropy(p: float) -> float:
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("invalid signal rate")
    return -sum(x * math.log2(x) for x in (p, 1 - p) if x)
