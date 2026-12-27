"""Measure complete SynthAML partitions with the released Polars trajectory engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from temporal_mle import PolarsDetectionTrajectoryFeatureEngine as Engine
from temporal_mle import PolarsTemporalDatasetPreparer as Preparer
from temporal_mle import PolarsTrajectoryFeatureIntegrityAuditor as Auditor
from temporal_mle import (
    TemporalDatasetSplitter,
    TemporalLabelAvailabilitySimulator,
)


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def peak_rss_kib() -> int:
    # VmHWM starts with the executable's address space. ru_maxrss can inherit
    # the much larger high-water RSS of the parent during fork and exec.
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:") and line.endswith(" kB"):
            return int(line.split()[1])
    raise RuntimeError("process peak RSS not available")


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def partition(alerts: Path, folder: Path, index: int) -> dict[str, Any]:
    start = perf_counter()
    keys = ["AlertID", "Channel"]
    frame = pl.scan_parquet(folder / f"part={index}/*.parquet", hive_partitioning=False)
    source = Preparer.from_synthaml_csv(
        str(alerts), str(alerts.parent / "synthetic_transactions.csv")
    )
    outcomes = source.source_alert_outcomes.filter(
        (pl.col("AlertID") - 1) % 4 == index
    ).collect()
    check(
        outcomes.height == outcomes["AlertID"].n_unique() > 0,
        "missing or duplicate alerts",
    )
    check(
        outcomes["final_outcome"]
        .is_in(["Reported", "Dismissed"])
        .fill_null(False)
        .all(),
        "unknown outcome",
    )
    totals = {"rows": 0, "bins": 0, "groups": 0, "chunks": 0}
    ends = []
    # Subdivide only by entity. No clipping of an entity's time history.
    for sub in (
        frame.select(((pl.col("AlertID") - 1) // 1000).unique().sort())
        .collect()
        .to_series()
    ):
        rows = frame.filter((pl.col("AlertID") - 1) // 1000 == sub).collect(
            engine="streaming"
        )
        check(
            not any(rows.null_count().row(0)) and rows["Size"].is_finite().all(),
            "invalid source fields",
        )
        anchors = rows.group_by("AlertID").agg(
            pl.col("Timestamp").max().alias("event_anchor_timestamp")
        )
        ends.append(anchors)
        bins = (
            Engine(rows.lazy(), anchors.lazy(), base_interval="5m")
            .bin_table()
            .collect()
        )
        audit = Auditor.bin_mass_reconciliation(rows.lazy(), bins.lazy())
        check(
            audit.height > 0
            and audit["passes_mass_conservation"].fill_null(False).all(),
            "count or flow mismatch",
        )
        check(
            bins["base_interval_transaction_count"].sum() == len(rows),
            "transaction loss",
        )
        check(
            audit.select(keys).unique().height == audit.height,
            "duplicate reconciliation",
        )
        totals["rows"] += len(rows)
        totals["bins"] += len(bins)
        totals["groups"] += len(audit)
        totals["chunks"] += 1
    anchors = pl.concat(ends)
    check(
        anchors.height == len(outcomes)
        and anchors["AlertID"].n_unique() == len(outcomes),
        "invalid population",
    )
    joined = anchors.join(outcomes, on="AlertID", how="inner", validate="1:1")
    check(len(joined) == len(outcomes), "unmatched outcomes")
    labels = (
        TemporalLabelAvailabilitySimulator().build_label_events(joined.lazy()).collect()
    )
    dataset = anchors.join(labels, on="AlertID", validate="1:1")
    check(
        (dataset["event_anchor_timestamp"] <= dataset["label_available_timestamp"])
        .fill_null(False)
        .all(),
        "supervision predates prediction",
    )
    split = date(2021, 7, 1)
    training = (
        TemporalDatasetSplitter()
        .split(dataset.lazy(), training_end=split, validation_end=date(2021, 10, 1))[
            "training"
        ]
        .collect()
    )
    early = dataset.filter(pl.col("event_anchor_timestamp") < split)
    independent = {
        r["AlertID"]
        for r in early.iter_rows(named=True)
        if r["label_available_timestamp"]
        <= datetime.combine(split, datetime.min.time())
    }
    check(
        set(training["AlertID"]) == independent,
        "training visibility differs from calendar oracle",
    )
    seconds = perf_counter() - start
    return dict(
        part=index,
        **totals,
        entities=len(anchors),
        eligible=len(training),
        pending_before_cutoff=len(early) - len(training),
        future=len(dataset) - len(early),
        seconds=round(seconds, 5),
        rows_per_second=round(totals["rows"] / seconds, 2),
        process_peak_rss_kib=peak_rss_kib(),
    )


def profile(
    source: Path, *, launch: Callable[..., Any] = subprocess.run
) -> dict[str, Any]:
    check(sys.platform == "linux", "RSS measurement requires Linux or WSL")
    alerts, transactions = (
        source / f"synthetic_{n}.csv" for n in ("alerts", "transactions")
    )
    fingerprints = {p.name: file_sha(p) for p in (alerts, transactions)}
    start = perf_counter()
    frame = (
        Preparer.from_synthaml_csv(str(alerts), str(transactions))
        .normalized_transactions()
        .select("AlertID", "Channel", "Timestamp", "Size")
    )
    counts = frame.select(
        pl.len(), pl.col("AlertID").null_count().alias("invalid")
    ).collect(engine="streaming")
    check(counts["invalid"].item() == 0, "missing identity")
    with tempfile.TemporaryDirectory(prefix="synthaml-") as tmp:
        folder = Path(tmp)
        frame.with_columns(((pl.col("AlertID") - 1) % 4).alias("part")).sink_parquet(
            pl.PartitionBy(folder, key="part", include_key=False), row_group_size=32768
        )
        check(len(list(folder.glob("part=*"))) == 4, "expected four partitions")
        staging = perf_counter() - start
        results = []
        for k in range(4):
            child = launch(
                [
                    sys.executable,
                    "-B",
                    __file__,
                    str(source),
                    "--partition",
                    str(k),
                    "--scratch",
                    tmp,
                ],
                capture_output=True,
                text=True,
            )
            if child.returncode:
                raise RuntimeError(
                    child.stderr[-1800:] or f"worker exited {child.returncode}"
                )
            results.append(json.loads(child.stdout))
            print(
                "completed partition",
                k,
                results[-1]["rows"],
                file=sys.stderr,
                flush=True,
            )
    duration = perf_counter() - start
    check(
        fingerprints == {p.name: file_sha(p) for p in (alerts, transactions)},
        "source changed",
    )
    sums = {
        field: sum(p[field] for p in results)
        for field in (
            "rows",
            "bins",
            "groups",
            "entities",
            "eligible",
            "pending_before_cutoff",
            "future",
        )
    }
    check(sums["rows"] == counts["len"].item(), "staging lost rows")
    check(
        sums["entities"]
        == sums["eligible"] + sums["future"] + sums["pending_before_cutoff"],
        "split lost entities",
    )
    return dict(
        study="synthaml-partitions/v1",
        inputs=fingerprints,
        polars=pl.__version__,
        python=platform.python_version(),
        threads=pl.thread_pool_size(),
        scope="Full input, entity-partitioned 5-minute bins and flow reconciliation. Fresh serial workers. RSS includes imports. Wall time excludes input hashes and includes staging, child startup and cleanup. No model or downstream wide features.",
        cutoff="2021-07-01T00:00:00Z",
        simulated_label_delay=True,
        staging_seconds=round(staging, 4),
        total_seconds=round(duration, 4),
        parent_peak_rss_kib=peak_rss_kib(),
        partitions=results,
        totals=sums,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--partition", type=int, choices=range(4), help=argparse.SUPPRESS
    )
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    result = (
        profile(opts.source)
        if opts.partition is None
        else partition(
            opts.source / "synthetic_alerts.csv", opts.scratch, opts.partition
        )
    )
    print(json.dumps(result, allow_nan=False, indent=2))
