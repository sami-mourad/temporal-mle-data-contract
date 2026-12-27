"""Compare timestamp-preserving historical grids on released signed ratings."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from bisect import bisect_right
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from statistics import fmean

from .edges import CUTS, DAY, _instant, _pairs, build_edges, pinned_csv
from .records import Record

LOOKBACK = 8 * DAY + 3600
COUNT = "standardized_deviation__week__transaction_count"
FLOW = "standardized_deviation__week__transaction_amount_flow"
MASS = "historical_reference__week__weighted_support_mass__transaction_count"
RAW = "historical_reference__week__raw_state_count"


def _utc(t: int) -> datetime:
    return datetime.fromtimestamp(t, UTC).replace(tzinfo=None)


def _window(
    anchors: tuple[int, ...],
    releases: list[tuple[int, int]],
    times: list[int],
) -> list[tuple[int, datetime, float, str]]:
    """Per-anchor history of releases within (t - 8 days - 1 hour, t]."""
    return [
        (t, _utc(when), float(label), "sign")
        for t in anchors
        for when, label in releases[
            bisect_right(times, t - LOOKBACK) : bisect_right(times, t)
        ]
    ]


def _features(
    anchors: tuple[int, ...],
    events: list[tuple[int, datetime, float, str]],
    *,
    cadence: str,
    mode: str,
) -> list[Record]:
    import polars as pl
    from polars.testing import assert_frame_equal

    from temporal_mle import PolarsDetectionTrajectoryFeatureEngine

    rows = pl.DataFrame(
        events, orient="row", schema=["AlertID", "Timestamp", "Size", "Channel"]
    )
    cuts = pl.DataFrame(
        {"AlertID": anchors, "event_anchor_timestamp": [_utc(t) for t in anchors]}
    )
    engine = PolarsDetectionTrajectoryFeatureEngine(
        rows.lazy(), cuts.lazy(), base_interval="1h"
    )

    def plan(kernel: str) -> pl.DataFrame:
        return (
            engine.historical_features(
                metric_windows=("24h",),
                detection_horizon="1h",
                history_windows={"week": "7d"},
                historical_evaluation_interval=cadence,
                kernel_mode=kernel,
                include_momentum_features=False,
            )
            .sort("AlertID")
            .collect()
        )

    result = plan("precomputed" if mode == "parity" else mode)
    if mode == "parity":
        oracle = plan("expanded")
        assert_frame_equal(
            oracle, result, check_exact=False, abs_tol=1e-9, rel_tol=1e-9
        )
        if (result[COUNT] > 0.5).to_list() != (oracle[COUNT] > 0.5).to_list():
            raise ValueError("cadence decision mismatch")
    if result["AlertID"].to_list() != list(anchors):
        raise ValueError("missing or duplicate anchor")
    return result.select(
        "AlertID", COUNT, FLOW, MASS, RAW, "observed_base_interval_count"
    ).to_dicts()


def _score(view: Record, states: dict[str, Record]) -> Record:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train = [r for r in view["train"] if r["prediction_time"] in states]
    test = [r for r in view["evaluation"] if r["label"] is not None]
    summary: Record = {
        "eligible_train": len(train),
        "scored": len(test),
        "pending": view["audit"]["pending_evaluation"],
        "coverage": sum(
            all(states[r["prediction_time"]][k] is not None for k in (COUNT, FLOW))
            for r in view["evaluation"]
        )
        / len(view["evaluation"]),
    }

    def vector(row: Record, augmented: bool) -> list[float]:
        original: list[float] = row["vector"]
        if not augmented:
            return original
        state = states[row["prediction_time"]]
        extra = [
            v for k in (COUNT, FLOW) for v in (state[k] or 0.0, float(state[k] is None))
        ]
        return original + extra

    for key, augmented in (("baseline_log_loss", False), ("augmented_log_loss", True)):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        model.fit([vector(r, augmented) for r in train], [r["label"] for r in train])
        probs = model.predict_proba([vector(r, augmented) for r in test])
        summary[key] = float(log_loss([r["label"] for r in test], probs))
    return summary


def measure(path: Path, mode: str, cadence: str) -> Record:
    import resource

    started = time.perf_counter()
    lines = pinned_csv(path).splitlines()
    edges = _pairs(lines, CUTS[2])
    anchors = sorted({e.event for e in edges if e.event >= edges[0].event + LOOKBACK})
    releases = sorted((e.available, e.label) for e in edges if e.available <= CUTS[2])
    times = [t for t, _ in releases]
    start_features = time.perf_counter()
    features = []
    for group in batched(anchors, 128):
        events = _window(group, releases, times)
        features.extend(_features(group, events, cadence=cadence, mode=mode))
    elapsed = time.perf_counter() - start_features
    if mode == "parity":
        return {
            "anchors": len(features),
            "full_frame_atol_rtol": 1e-9,
            "decision_threshold": 0.5,
        }
    view = build_edges(lines, train_cutoff=CUTS[0], evaluation_cutoff=CUTS[2])
    metrics = _score(view, {_instant(r["AlertID"]): r for r in features})
    return {
        "input_digest": view["input_digest"],
        "mode": mode,
        "cadence": cadence,
        "anchors": len(features),
        "raw_states_per_anchor": sorted({r[RAW] for r in features}),
        "mean_weighted_count_support": fmean(r[MASS] for r in features),
        "empty_windows": sum(r["observed_base_interval_count"] == 0 for r in features),
        "partial_windows": sum(
            0 < r["observed_base_interval_count"] < 24 for r in features
        ),
        **metrics,
        "feature_seconds": round(elapsed, 3),
        "worker_seconds": round(time.perf_counter() - started, 3),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def compare(path: Path) -> Record:
    """Fork a fresh Linux worker for every RSS measurement."""

    def run(mode: str, cadence: str) -> Record:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "temporal_reference.cadence",
                str(path.resolve()),
                "--worker",
                mode,
                "--cadence",
                cadence,
            ],
            env={
                **os.environ,
                "POLARS_MAX_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        result: Record = json.loads(proc.stdout)
        return result

    parity = run("parity", "6h")
    return {
        "status": "diagnostic_only",
        "fixed_cadence_parity": parity,
        "runs": [
            run("expanded", "6h"),
            run("precomputed", "6h"),
            run("precomputed", "24h"),
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--worker",
        choices=["parity", "expanded", "precomputed"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--cadence", choices=["6h", "24h"], default="6h", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    report = (
        measure(args.path, args.worker, args.cadence)
        if args.worker
        else compare(args.path)
    )
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
