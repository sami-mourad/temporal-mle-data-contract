"""Fixed-budget signed-edge shadow comparison on four development periods."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

from .edge_methods import retrieve
from .edges import CSV_SHA256, CUTS, SOURCE, _instant, load_edges, pinned_csv
from .records import Record, digest
from .research import rate_entropy

# Boundaries are fixed before model fitting. No search over the final period.
FIT_END = 1369800000
BLOCKS = (1384059600, CUTS[1], 1398571200, CUTS[2])
SEEDS = (7, 31, 101)
POOL = (
    "source_square",
    "target_square",
    "interaction",
    "source_entropy",
    "target_entropy",
)
EPOCHS = 20
REPLICATES = 500


def _design(vector: list[float], method: str) -> list[float]:
    """Closed controls. Names from a document cannot select Python instructions."""
    _, src, dst, _, _, _, _ = vector
    if method == "rates":
        return vector[:3] + vector[5:]
    if method == "support":
        return vector
    if method == "source_square":
        extra = src**2
    elif method == "target_square":
        extra = dst**2
    elif method == "interaction":
        extra = src * dst
    elif method == "source_entropy":
        extra = rate_entropy(src)
    elif method == "target_entropy":
        extra = rate_entropy(dst)
    else:
        raise ValueError("unknown control")
    return [*vector, extra]


def _resolved(rows: list[Record], cutoff: str) -> list[Record]:
    """Reject labels from a later view even when a caller hands over a mature table."""
    return [
        row
        for row in rows
        if row["label"] is not None
        and row["label_time"] is not None
        and row["prediction_time"] < row["label_time"] <= cutoff
    ]


def _predict(
    train: list[Record],
    calibration: list[Record],
    evaluation: list[Record],
    method: str,
    seed: int,
) -> list[float]:
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def features(rows: list[Record]) -> list[list[float]]:
        return [_design(row["vector"], method) for row in rows]

    model = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="log_loss",
            max_iter=EPOCHS,
            tol=None,
            alpha=0.001,
            learning_rate="constant",
            eta0=0.01,
            average=True,
            random_state=seed,
        ),
    )
    model.fit(features(train), [r["label"] for r in train])
    scores = model.decision_function(features(calibration)).reshape(-1, 1)
    calibrator = LogisticRegression(max_iter=500).fit(
        scores, [r["label"] for r in calibration]
    )
    forecast = model.decision_function(features(evaluation)).reshape(-1, 1)
    probs = calibrator.predict_proba(forecast)[:, 1]
    if any(not math.isfinite(p) for p in probs):
        raise ValueError("invalid probability")
    return [float(p) for p in probs]


def _loss(label: int, prob: float) -> float:
    return -math.log(max(1e-15, prob if label else 1 - prob))


def _interval(rows: list[Record], differences: list[float]) -> Record:
    """Resample complete Monday-based UTC weeks, with predictions held fixed."""
    weekly: dict[str, list[float]] = defaultdict(list)
    for row, diff in zip(rows, differences, strict=True):
        key = datetime.fromisoformat(row["prediction_time"]).strftime("%G-W%V")
        weekly[key].append(diff)
    clusters = [(sum(vals), len(vals)) for vals in weekly.values()]
    rng = random.Random(701)
    estimates = []
    for _ in range(REPLICATES):
        sample = rng.choices(clusters, k=len(clusters))
        estimates.append(
            sum(total for total, _ in sample) / sum(count for _, count in sample)
        )
    estimates.sort()
    return {
        "weeks": len(clusters),
        "log_loss_delta": fmean(differences),
        "percentile_95": [estimates[int(q * REPLICATES)] for q in (0.025, 0.975)],
    }


def _score(
    evaluation: list[Record], predictions: dict[str, list[list[float]]]
) -> Record:
    mature = _resolved(evaluation, _instant(BLOCKS[-1]))
    rows = [r for r in evaluation if r["label"] is not None]
    if not rows or len(mature) != len(rows):
        raise ValueError("empty or immature scored labels")
    metrics: Record = {}
    losses: dict[str, list[float]] = {}
    for arm, trials in predictions.items():
        by_row = list(zip(*trials, strict=True))
        if len(by_row) != len(evaluation):
            raise ValueError("missing predictions")
        scored = [
            probs
            for row, probs in zip(evaluation, by_row, strict=True)
            if row["label"] is not None
        ]
        paired = list(zip(rows, scored, strict=True))
        losses[arm] = [
            fmean(_loss(row["label"], p) for p in probs) for row, probs in paired
        ]
        metrics[arm] = {
            "log_loss": fmean(losses[arm]),
            "brier": fmean(
                fmean((row["label"] - p) ** 2 for p in probs) for row, probs in paired
            ),
            "seed_log_loss": [
                fmean(_loss(row["label"], probs[i]) for row, probs in paired)
                for i in range(len(trials))
            ],
        }
    comparisons = {
        f"{arm}_minus_{base}": _interval(
            rows, [a - b for a, b in zip(losses[arm], losses[base], strict=True)]
        )
        for arm, base in (
            ("support", "rates"),
            ("profile_guided", "support"),
            ("profile_guided", "schema_only"),
            ("profile_guided", "random"),
        )
    }
    blocks = []
    previous = _instant(CUTS[0])
    for end in map(_instant, BLOCKS):
        group = [r for r in evaluation if previous < r["prediction_time"] <= end]
        ids = [i for i, r in enumerate(rows) if previous < r["prediction_time"] <= end]
        visible = [i for i in ids if rows[i]["label_time"] <= end]
        blocks.append(
            {
                "through": end,
                "predictions": len(group),
                "known_at_end": len(visible),
                "known_at_review": len(ids),
                "negatives_at_review": sum(rows[i]["label"] for i in ids),
                "as_known_log_loss": {
                    k: fmean(v[i] for i in visible) for k, v in losses.items()
                },
                "review_log_loss": {
                    k: fmean(v[i] for i in ids) for k, v in losses.items()
                },
            }
        )
        previous = end
    return {"metrics": metrics, "paired_week_bootstrap": comparisons, "blocks": blocks}


def run_study(
    path: str | Path, *, qdrant: bool = False, batchscope: str | Path | None = None
) -> Record:
    """Frozen learners, advancing feature history and a single bounded proposal."""
    started = time.perf_counter()
    first = load_edges(path, train_cutoff=FIT_END, evaluation_cutoff=CUTS[0])
    train = first["train"]
    calibration = _resolved(first["evaluation"], first["evaluation_cutoff"])
    profile = first["profile"]
    if batchscope is not None:
        from .batchscope_bridge import training_profile

        profile = training_profile(Path(batchscope), pinned_csv(path), first, FIT_END)
    proposal, retrieval = retrieve(profile, qdrant=qdrant)
    view = load_edges(path, train_cutoff=CUTS[0], evaluation_cutoff=CUTS[2])
    evaluation = view["evaluation"]
    predictions: dict[str, list[list[float]]] = defaultdict(list)
    trials: list[Record] = []
    for seed in SEEDS:
        recipes = {
            "rates": "rates",
            "support": "support",
            "schema_only": "source_entropy",
            "random": random.Random(seed).choice(POOL),
            "profile_guided": "target_entropy",
        }
        for arm, method in recipes.items():
            probs = _predict(train, calibration, evaluation, method, seed)
            predictions[arm].append(probs)
            trials.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "method": method,
                    "prediction_digest": digest(probs),
                }
            )
    return {
        "status": "shadow_only",
        "source": SOURCE,
        "csv_sha256": CSV_SHA256,
        "input_digest": view["input_digest"],
        "fit_and_calibration_digest": first["input_digest"],
        "profile": profile,
        "proposal": proposal,
        "retrieval": retrieval,
        "fit_cutoff": first["train_cutoff"],
        "train_cutoff": view["train_cutoff"],
        "evaluation_cutoff": view["evaluation_cutoff"],
        "counts": {
            "fit": len(train),
            "pending_fit": first["audit"]["pending_train"],
            "calibration": len(calibration),
            "pending_calibration": len(first["outcomes"]),
            "predicted": len(evaluation),
            "pending": view["audit"]["pending_evaluation"],
        },
        "trials_per_arm": len(SEEDS),
        "seeds": list(SEEDS),
        "trials": trials,
        "epochs": EPOCHS,
        "random_pool": list(POOL),
        "bootstrap_replicates": REPLICATES,
        "sklearn": version("scikit-learn"),
        **_score(evaluation, predictions),
        "wall_seconds": round(time.perf_counter() - started, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--qdrant", action="store_true", help="Use an ephemeral in-memory Qdrant index."
    )
    parser.add_argument(
        "--batchscope", type=Path, help="Verified local batchscope.py source"
    )
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                run_study(args.path, qdrant=args.qdrant, batchscope=args.batchscope),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
        )
    except (ValueError, ImportError, OSError, EOFError) as exc:
        parser.error(str(exc))
