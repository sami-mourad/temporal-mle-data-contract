"""A training revision is independent of profiling, holdout clocks and evaluation outcomes."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .edges import CUTS, FEATURES, load_edges
from .records import Record, digest


def training_revision(snapshot: Record, dataset: str, target: str) -> Record:
    """Project a validated Temporal snapshot onto only what this supervised learner sees."""
    names = snapshot["feature_names"]
    contract = digest(
        {
            "schema": snapshot["schema"],
            "protocol": snapshot["protocol"],
            "dataset": dataset,
            "target": target,
            "features": names,
        }
    )
    train = snapshot["train"]
    if not train or not dataset.strip() or not target.strip():
        raise ValueError("missing training population or scope")
    when = datetime.fromisoformat(snapshot["train_cutoff"])
    if when.tzinfo is None or when.microsecond:
        raise ValueError("training cutoff needs whole seconds with an offset")
    cases = {row["case_id"]: [row["vector"], row["label"]] for row in train}
    if len(cases) != len(train) or any(row["label"] is None for row in train):
        raise ValueError("duplicate or pending training case")
    return {
        "dataset": dataset,
        "epoch": int(when.timestamp()),
        "contract": contract,
        "content": digest([contract, cases]),
        "rows": len(train),
        "training": digest(
            {"features": names, "train": train, "as_of": int(when.timestamp())}
        ),
    }


def signed_revision(source: Path, cutoff: int) -> Record:
    data = load_edges(source, train_cutoff=cutoff)
    if list(FEATURES) != data["feature_names"]:
        raise ValueError("unexpected feature order")
    return training_revision(data, "bitcoin-alpha", "negative_rating")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cutoff", type=int, default=CUTS[0], help="UTC epoch seconds")
    options = parser.parse_args()
    print(json.dumps(signed_revision(options.source, options.cutoff), sort_keys=True))
