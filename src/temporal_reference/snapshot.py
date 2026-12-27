"""A small, row-wise oracle for as-known training and out-of-time evaluation."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta
from pathlib import Path

from .records import (
    MAX_RECORDS,
    Record,
    demo_records,
    digest,
    normalize,
    read_records,
    utc,
)
from .research import WINDOW_SECONDS, profile_training, rate_entropy, suggest


def input_digest(snapshot: Record) -> str:
    """Future feedback is transported separately and never part of the fit input."""
    return digest(
        {k: v for k, v in snapshot.items() if k not in {"input_digest", "outcomes"}}
    )


def _index(
    records: Iterable[Record],
) -> tuple[Record, dict[str, Record], list[Record], list[Record]]:
    iterator = iter(records)
    header = normalize(next(iterator, {}))
    if header["kind"] != "header":
        raise ValueError("first record must be a header")
    cases: dict[str, Record] = {}
    events: dict[tuple[str, int], Record] = {}
    labels: dict[tuple[str, int], Record] = {}
    entities: dict[str, str] = {}
    for number, raw in enumerate(iterator, 2):
        if number > MAX_RECORDS:
            raise ValueError("reference size limit exceeded")
        row = normalize(raw)
        kind = row["kind"]
        if kind == "event":
            key = row["event_id"]
            if entities.setdefault(key, row["entity"]) != row["entity"]:
                raise ValueError("event changed entity")
            previous = events.setdefault((key, row["revision"]), row)
        elif kind == "case":
            if row["prediction_time"] > header["evaluation_cutoff"]:
                raise ValueError("prediction_time outside fixed cohort")
            previous = cases.setdefault(row["case_id"], row)
        elif kind == "label":
            previous = labels.setdefault((row["case_id"], row["revision"]), row)
        else:
            raise ValueError("duplicate header")
        if previous != row:
            raise ValueError(
                f"conflicting {kind} payload for the same key and revision"
            )
    if set(entities.values()) - {c["entity"] for c in cases.values()}:
        raise ValueError("orphan event entity")
    for label in labels.values():
        case = cases.get(label["case_id"])
        if not case:
            raise ValueError("orphan label case_id")
        if label["label_time"] < case["prediction_time"]:
            raise ValueError("label_time precedes prediction_time")
    return (
        header,
        cases,
        [events[k] for k in sorted(events)],
        [labels[k] for k in sorted(labels)],
    )


def pre_event_window(
    events: Iterable[Record], prediction_time: str, history_start: str
) -> list[Record]:
    """First resolve observed revisions, including those that move out of the window."""
    try:
        left = utc(
            datetime.fromisoformat(prediction_time) - timedelta(seconds=WINDOW_SECONDS)
        )
    except OverflowError as exc:
        raise ValueError("insufficient history") from exc
    if history_start > left:
        raise ValueError("insufficient history for complete window")
    latest: dict[str, Record] = {}
    for row in events:
        if row["observed_time"] <= prediction_time:
            key = row["event_id"]
            if key not in latest or row["revision"] > latest[key]["revision"]:
                latest[key] = row
    return sorted(
        (
            row
            for row in latest.values()
            if not row["cancelled"] and left <= row["event_time"] < prediction_time
        ),
        key=lambda row: (row["event_time"], row["event_id"]),
    )


def build_snapshot(records: Iterable[Record]) -> Record:
    """Process a bounded partition. Reject incomplete windows and retain pending evaluation rows."""
    header, cases, events, labels = _index(records)
    history: dict[str, list[Record]] = defaultdict(list)
    feedback: dict[str, list[Record]] = defaultdict(list)
    for event in events:
        history[event["entity"]].append(event)
    for label in labels:
        feedback[label["case_id"]].append(label)
    train, evaluation, outcomes = [], [], []
    known_labels, training_windows = [], []
    pending_train = 0
    remaining_comparisons = 2_000_000
    ordered = sorted(
        cases.values(), key=lambda row: (row["prediction_time"], row["case_id"])
    )
    for case in ordered:
        key, instant = case["case_id"], case["prediction_time"]
        training = instant <= header["train_cutoff"]
        cutoff = header["train_cutoff" if training else "evaluation_cutoff"]
        seen = [r for r in feedback[key] if r["label_time"] <= cutoff]
        known_labels.extend(seen)
        latest = max(seen, key=lambda r: r["revision"], default={})
        if training and not latest:
            pending_train += 1
            continue
        remaining_comparisons -= len(history[case["entity"]])
        if remaining_comparisons < 0:
            raise ValueError("reference comparison budget exceeded")
        window = pre_event_window(
            history[case["entity"]], instant, header["history_start"]
        )
        if not window:
            raise ValueError(f"empty window at {key}")
        row = {
            "case_id": key,
            "prediction_time": instant,
            "vector": [
                sum(x["signal"] for x in window) / len(window),
                float(len(window)),
            ],
            "label": latest.get("label"),
            "label_time": latest.get("label_time"),
            "label_revision": latest.get("revision", 0),
        }
        if training:
            train.append(row)
            training_windows.append(window)
        else:
            evaluation.append(row)
            revision = latest.get("revision", 0)
            previous_time = cutoff
            for label in sorted(
                feedback[key], key=lambda r: (r["label_time"], r["revision"])
            ):
                if label["label_time"] <= cutoff:
                    continue
                if (
                    label["revision"] != revision + 1
                    or label["label_time"] <= previous_time
                ):
                    raise ValueError(f"ambiguous late label sequence for {key}")
                outcomes.append({k: v for k, v in label.items() if k != "kind"})
                revision, previous_time = label["revision"], label["label_time"]
    if not train or not evaluation:
        raise ValueError("require non-empty training and evaluation cohorts")
    profile = profile_training(training_windows, header)
    source = [
        header,
        *ordered,
        *(e for e in events if e["observed_time"] <= ordered[-1]["prediction_time"]),
        *known_labels,
    ]
    result = {
        "schema": header["schema"],
        "source_digest": digest(source),
        "feature_names": ["signal_rate", "event_count"],
        "train_cutoff": header["train_cutoff"],
        "evaluation_cutoff": header["evaluation_cutoff"],
        "audit": {
            "cases": len(cases),
            "pending_train": pending_train,
            "eligible_train": len(train),
            "evaluation": len(evaluation),
            "pending_evaluation": sum(r["label"] is None for r in evaluation),
        },
        "train": train,
        "evaluation": evaluation,
        "profile": profile,
        "proposal": suggest(profile),
        "outcomes": sorted(
            outcomes, key=lambda r: (r["label_time"], r["case_id"], r["revision"])
        ),
    }
    result["input_digest"] = input_digest(result)
    return result


def demo_snapshot() -> Record:
    return build_snapshot(demo_records())


def load_snapshot(path: str | Path) -> Record:
    with Path(path).open(encoding="utf-8") as stream:
        return build_snapshot(read_records(stream))


def unit(salt: str, key: str) -> float:
    raw = hashlib.sha256(f"{salt}|{key}".encode()).digest()
    return (int.from_bytes(raw[:8], "big") >> 11) / (1 << 53)


def sampled_rows(snapshot: Record, *, keep: float = 1.0) -> Iterator[Record]:
    """Deterministically subsample training negatives after the full audit."""
    if (
        type(keep) not in (int, float)
        or not 0 < keep <= 1
        or not math.isfinite(1 / keep)
    ):
        raise ValueError("invalid retention rate or weight")
    for split in ("train", "evaluation"):
        for row in snapshot[split]:
            p = keep if split == "train" and row["label"] == 0 else 1.0
            if unit("sample-v1", row["case_id"]) < p:
                yield {**row, "split": split, "weight": 1.0 / p}


def shadow_evaluation(snapshot: Record) -> Record:
    """Compare one fixed, smoothed estimator per arm on the same resolved cases."""
    if input_digest(snapshot) != snapshot.get("input_digest"):
        raise ValueError("stale snapshot")
    proposal = suggest(snapshot["profile"])
    if digest(proposal) != digest(snapshot["proposal"]):
        raise ValueError("unverified source or transform")
    if proposal["status"] != "shadow_only":
        return {"status": "abstain", "reason": proposal["reason"]}
    if snapshot["feature_names"] != ["signal_rate", "event_count"]:
        raise ValueError("unsupported feature schema")
    rows = snapshot["evaluation"]
    resolved = [row for row in rows if row["label"] is not None]
    if not resolved:
        return {"status": "abstain", "reason": "no resolved evaluation cases"}
    if any(row["vector"][1] > proposal["event_budget"] for row in rows):
        return {"status": "abstain", "reason": "event budget exceeded"}

    def group(row: Record, arm: str) -> tuple[bool, bool]:
        rate, count = row["vector"]
        base = rate >= 0.5
        if arm == "profile_guided":
            # Binary event counts are sufficient statistics for the cited transform.
            return base, rate_entropy(rate) > 0.0
        return base, arm == "schema_only" and count >= 2

    metrics = {}
    for arm in ("baseline", "schema_only", "profile_guided"):
        counts: dict[tuple[bool, bool], list[int]] = defaultdict(lambda: [1, 1])
        for row in snapshot["train"]:
            counts[group(row, arm)][row["label"]] += 1
        loss = brier = correct = 0.0
        for row in resolved:
            negative, positive = counts[group(row, arm)]
            prob = positive / (negative + positive)
            label = row["label"]
            loss -= math.log(prob if label else 1 - prob)
            brier += (prob - label) ** 2
            correct += (prob >= 0.5) == label
        n = len(resolved)
        metrics[arm] = {
            "log_loss": loss / n,
            "brier": brier / n,
            "accuracy": correct / n,
        }
    return {
        "status": "shadow_only",
        "resolved": len(resolved),
        "pending": len(rows) - len(resolved),
        "trials_per_arm": 1,
        "metrics": metrics,
    }
