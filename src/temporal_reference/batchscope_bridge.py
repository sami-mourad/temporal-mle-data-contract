"""Adapt reviewed BatchScope code to a chronological signed-edge population."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .edge_parity import observations
from .edges import _instant
from .records import MAX_RECORDS, Record, digest
from .snapshot import input_digest

CONTRACT = "batchscope-binary/v1"
BATCHSCOPE_SHA256 = "2a0c036dba18fde4773ca379f7fd59b2dfbdfaa348b2dc01946fa44aa7dd81dc"
LEGACY_SHA256 = "462f43430eb6523c18deba6adeccccebe0166d6bc52caa9b83208e45f4987ec6"
_DRIVER = """
import json, sys
sys.path.insert(0,sys.argv[1])
import batchscope
request = json.load(sys.stdin)
if getattr(batchscope,"CONTRACT","legacy") != request["contract"]:
    raise ValueError("BatchScope version mismatch")
events, cutoff = request["events"], request["cutoff"]
for size in (1,257):
    result = batchscope.audit(events if size==1 else reversed(events),cutoff,keep=1,size=size)
    ids = []
    for row in result:
        if "report" in row:
            json.dump([row, sorted(ids)], sys.stdout, allow_nan=False)
            print()
        else:
            ids.append(row["id"])
"""


def _source(source: Path) -> tuple[bytes, str]:
    if not source.is_file():
        raise ValueError("BatchScope must be a reviewed file")
    with source.open("rb") as stream:
        code = stream.read(8192)
    pin = sha256(code).hexdigest()
    if len(code) >= 8192 or pin not in (BATCHSCOPE_SHA256, LEGACY_SHA256):
        raise ValueError("unreviewed BatchScope source")
    return code, pin


def source_identity(source: Path) -> str:
    """Report the reviewed digest without executing the script."""
    return _source(source)[1]


def _profile(
    source: Path, events: list[Record], cutoff: int, expected: list[str]
) -> tuple[Record, str]:
    code, pin = _source(source)
    request = {
        "contract": CONTRACT if pin == BATCHSCOPE_SHA256 else "legacy",
        "events": events,
        "cutoff": cutoff,
    }
    with TemporaryDirectory() as folder:
        # Execute the exact bytes verified above, never neighbors or the host's import cache.
        (Path(folder) / "batchscope.py").write_bytes(code)
        process = subprocess.run(
            [sys.executable, "-ISB", "-c", _DRIVER, folder],
            input=json.dumps(request, allow_nan=False),
            text=True,
            capture_output=True,
            cwd=folder,
            env={},
            timeout=45,
            check=True,
        )
    one, many = map(json.loads, process.stdout.splitlines())
    if one != many or one[1] != sorted(expected):
        raise ValueError("BatchScope eligibility or chunk mismatch")
    return dict(one[0]), pin


def _projection(
    csv: str, snapshot: Record, cutoff: int
) -> tuple[list[Record], list[str]]:
    """Require the same cases, disclosure clocks and signs before sending any rows."""
    if type(cutoff) is not int or not 0 <= cutoff <= 253402300799:
        raise ValueError("expected whole UTC seconds")
    if (
        snapshot.get("schema") != "signed-edge/v1"
        or snapshot.get("protocol") != "directed-sign/edge-delay-v1"
        or snapshot.get("train_cutoff") != _instant(cutoff)
        or snapshot["profile"].get("cutoff") != snapshot["train_cutoff"]
        or snapshot.get("input_digest") != input_digest(snapshot)
    ):
        raise ValueError("signed-edge snapshot mismatch")
    if len(csv) > 2_000_000 or len(csv.splitlines()) > MAX_RECORDS:
        raise ValueError("reference size limit exceeded")
    events = observations(csv, cutoff)
    known = {}
    for event in events:
        event.pop("target")
        if event["label_time"] > cutoff:
            event.update(label=None, label_time=None)
        else:
            known[event["id"]] = (
                _instant(event["event"]),
                _instant(event["label_time"]),
                event["label"],
            )
    train = snapshot["train"]
    ids = [row["case_id"] for row in train]
    if (
        len(ids) != len(known)
        or len(set(ids)) != len(ids)
        or snapshot["profile"]["rows"] != len(ids)
        or snapshot["audit"]["pending_train"] != len(events) - len(ids)
    ):
        raise ValueError("chronological population mismatch")
    for row in train:
        if (
            type(row["label"]) is not int
            or type(row["label_revision"]) is not int
            or row["label_revision"] != 1
            or known.get(row["case_id"])
            != (row["prediction_time"], row["label_time"], row["label"])
        ):
            raise ValueError("signed-edge clocks or sign mismatch")
    return events, ids


def training_profile(source: Path, csv: str, snapshot: Record, cutoff: int) -> Record:
    events, fit_ids = _projection(csv, snapshot, cutoff)
    support = Counter(
        event["segment"] for event in events if event["label"] is not None
    )
    result, pin = _profile(source, events, cutoff, fit_ids)
    report = result["report"]
    counters = result["counters"]
    if (
        report["n"] != len(fit_ids)
        or set(report["entropy"]) != set(support)
        or any(
            not math.isfinite(v) or not 0 <= v <= 1 for v in report["entropy"].values()
        )
        or counters.get("pending", 0) != len(events) - len(fit_ids)
        or sum(
            counters.get(k + "_eligible", 0) for k in ("train", "validation", "test")
        )
        != len(fit_ids)
        or sum(counters.values()) != len(events)
    ):
        raise ValueError("BatchScope population mismatch")
    if sum(n >= 50 for n in support.values()) < 2:
        raise ValueError("fewer than two years have at least 50 mature signs")
    profile: Record = snapshot["profile"].copy()
    profile["batchscope"] = {
        "version": "batchscope-sign/v1",
        "sha256": pin,
        "contract": CONTRACT if pin == BATCHSCOPE_SHA256 else "legacy",
        "projection_digest": digest(
            [cutoff, sorted(events, key=lambda row: row["id"])]
        ),
        "grain": "calendar_year_utc",
        "fit_rows": report["n"],
        "category_support": dict(sorted(support.items())),
        "occupied_years": len(support),
        "normalized_sign_entropy": report["entropy"],
        "pending": counters.get("pending", 0),
        "source_clocks": "event = observation, feedback delayed 1-7 days",
        "chunk_sizes": [1, 257],
        "partition": "all entity buckets retained within fit interval",
        "audit_digest": digest(result),
    }
    return profile


def check(source: Path, archive: Path | None = None) -> Record:
    """Exercise the bridge with synthetic data, or the pinned local SNAP archive."""
    from .edges import CUTS, DAY, build_edges, pinned_csv

    if archive is None:
        cutoff = 400 * DAY
        end = cutoff + DAY
        # Two full years of support, a pending case and a future observation.
        rows = [
            f"{i},999,{1 if i % 4 else -1},{(i // 61) * 365 * DAY}"
            for i in range(1, 121)
        ]
        csv = "\n".join([*rows, f"121,999,1,{cutoff}", f"122,999,-1,{end}"])
        domain = "synthetic"
    else:
        from .edge_study import FIT_END

        cutoff, end = FIT_END, CUTS[0]
        csv = pinned_csv(archive)
        domain = "bitcoin-alpha"
    snapshot = build_edges(csv.splitlines(), train_cutoff=cutoff, evaluation_cutoff=end)
    profile = training_profile(source, csv, snapshot, cutoff)
    return {
        "source": domain,
        "cutoff": snapshot["train_cutoff"],
        "batchscope": profile["batchscope"],
    }


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Trusted copy of batchscope.py")
    cli.add_argument(
        "--archive", type=Path, help="Optional Bitcoin Alpha CSV or CSV.gz"
    )
    args = cli.parse_args()
    try:
        print(
            json.dumps(
                check(args.source, args.archive),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    except (ValueError, OSError, EOFError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))
