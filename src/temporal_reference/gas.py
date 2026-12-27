"""Offline UCI 270 experiment. All adaptations occur after scoring a complete batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from .domains import GAS
from .records import Record

ARCHIVE_SHA256 = "98fe3a30981a222dd4518fbcc3dddd45d5c0ce9b03ef6dc6fe5cf7a04cfbff5e"
TEMPERATURES = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)
DIMENSIONS = 128
CLASSES = len(GAS.labels)


@dataclass(frozen=True)
class Reading:
    gas: int
    features: tuple[float, ...]


def _number(token: str) -> float:
    value = float(token)
    if not math.isfinite(value) or abs(value) > 1e12:
        raise ValueError("invalid measurement")
    return value


def read_batch(lines: Iterable[str]) -> Iterator[Reading]:
    """Consume the concentration-bearing format. Never pass concentration to a model."""
    for line_no, line in enumerate(lines, 1):
        tokens = line.split()
        try:
            if len(tokens) != DIMENSIONS + 1:
                raise ValueError("expected 128 features")
            label, concentration = tokens[0].split(";")
            if (
                label not in ("1", "2", "3", "4", "5", "6")
                or _number(concentration) <= 0
            ):
                raise ValueError("invalid analyte or concentration")
            values = []
            for i, pair in enumerate(tokens[1:], 1):
                column, value = pair.split(":")
                if column != str(i):
                    raise ValueError(f"expected column {i}")
                values.append(_number(value))
            yield Reading(int(label), tuple(values))
        except ValueError as exc:
            raise ValueError(f"line {line_no}: {exc}") from exc


class Centroids:
    """Sufficient statistics for six standardized, equal-prior centroids."""

    def __init__(self) -> None:
        self.support = [0] * CLASSES
        self.sums = [[0.0] * DIMENSIONS for _ in range(CLASSES)]
        self.squares = [0.0] * DIMENSIONS

    def observe(self, readings: Iterable[Reading]) -> None:
        for row in readings:
            GAS.check_label(row.gas)
            if len(row.features) != DIMENSIONS:
                raise ValueError("expected six-class, 128-feature input")
            self.support[row.gas - 1] += 1
            sums = self.sums[row.gas - 1]
            for j, value in enumerate(row.features):
                sums[j] += value
                self.squares[j] += value * value

    def mean(self) -> list[float]:
        n = sum(self.support)
        return [sum(col) / n for col in zip(*self.sums, strict=True)]

    def variance(self) -> list[float]:
        n = sum(self.support)
        return [
            max(1e-12, s / n - m * m)
            for s, m in zip(self.squares, self.mean(), strict=True)
        ]

    def model(self) -> Model:
        if min(self.support) < 1:
            raise ValueError("initial fit needs every class")
        variance = self.variance()
        weights, biases = [], []
        for n, sums in zip(self.support, self.sums, strict=True):
            center = [s / n for s in sums]
            w = [m / (DIMENSIONS * v) for m, v in zip(center, variance, strict=True)]
            weights.append(w)
            biases.append(-0.5 * math.sumprod(center, w))
        return Model(weights, biases)


@dataclass(frozen=True)
class Model:
    weights: list[list[float]]
    biases: list[float]

    def logits(self, row: Reading) -> list[float]:
        return [
            math.sumprod(w, row.features) + b
            for w, b in zip(self.weights, self.biases, strict=True)
        ]


class Metrics:
    """Multiclass log loss in nats, summed Brier and 10-bin top-label ECE."""

    def __init__(self) -> None:
        self.n = self.correct = 0
        self.loss = self.brier = 0.0
        self.calibration = [0.0] * 10

    def add(self, label: int, scores: list[float], temperature: float = 1.0) -> None:
        winner = max(range(CLASSES), key=scores.__getitem__)
        logits = [(x - scores[winner]) / temperature for x in scores]
        weights = [math.exp(x) for x in logits]
        denominator = sum(weights)
        p = [w / denominator for w in weights]
        self.n += 1
        hit = winner == label - 1
        self.correct += hit
        self.loss += math.log(denominator) - logits[label - 1]
        self.brier += sum((prob - (i == label)) ** 2 for i, prob in enumerate(p, 1))
        self.calibration[min(9, int(p[winner] * 10))] += p[winner] - hit

    def report(self) -> Record:
        if not self.n:
            raise ValueError("empty evaluation")
        return {
            "n": self.n,
            "accuracy": self.correct / self.n,
            "log_loss": self.loss / self.n,
            "brier_sum": self.brier / self.n,
            "ece_10": sum(map(abs, self.calibration)) / self.n,
        }


def replay(batches: Iterable[list[Reading]]) -> Record:
    iterator = iter(batches)
    training: list[Reading] = []
    retained: list[Reading] = []
    for i, row in enumerate(next(iterator, [])):
        bucket = hashlib.sha256(f"retained-v1|{i}".encode()).digest()[0] % 5
        (training if bucket else retained).append(row)
    stats = Centroids()
    stats.observe(training)
    fixed = stats.model()
    first_mean, first_var = stats.mean(), stats.variance()
    grid = {t: Metrics() for t in TEMPERATURES}
    total = {method: Metrics() for method in ("unchanged", "recalibrate", "refit")}
    stages = []
    for number, batch in enumerate(iterator, 2):
        refit = stats.model()
        temperature = 1.0 if number == 2 else min(grid, key=lambda t: grid[t].loss)
        fitted_on = sum(stats.support)
        current = Centroids()
        current.observe(batch)
        if not batch:
            raise ValueError("empty batch")
        shifted = sum(
            abs(now - old) > math.sqrt(var)
            for now, old, var in zip(current.mean(), first_mean, first_var, strict=True)
        )
        evaluations = {}
        for group, readings in (("next", batch), ("retained", retained)):
            metrics = {method: Metrics() for method in total}
            for row in readings:
                initial = fixed.logits(row)
                for method, scores, temp in (
                    ("unchanged", initial, 1.0),
                    ("recalibrate", initial, temperature),
                    ("refit", refit.logits(row), 1.0),
                ):
                    metrics[method].add(row.gas, scores, temp)
                    if group == "next":
                        total[method].add(row.gas, scores, temp)
            evaluations[group] = {m: result.report() for m, result in metrics.items()}
        stages.append(
            {
                "batch": number,
                "class_counts_1_to_6": current.support,
                "fit_rows": fitted_on,
                "temperature": temperature,
                "features_over_one_sd": shifted,
                "investigate": shifted / DIMENSIONS >= 0.10,
                **evaluations,
            }
        )
        # This batch is now closed. Only subsequent predictions can use its labels.
        for row in batch:
            scores = fixed.logits(row)
            for t, accumulated in grid.items():
                accumulated.add(row.gas, scores, t)
        stats.observe(batch)
    return {
        "protocol": GAS.schema,
        "initial_fit": len(training),
        "retained": len(retained),
        "stages": stages,
        "pooled_next_batch": {m: result.report() for m, result in total.items()},
    }


def run_archive(path: Path) -> Record:
    with path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if sha != ARCHIVE_SHA256:
            raise ValueError("expected the pinned original UCI 270 ZIP")
        handle.seek(0)
        with ZipFile(handle) as archive:

            def batches() -> Iterator[list[Reading]]:
                for i in range(1, 11):
                    with archive.open(f"batch{i}.dat") as stream:
                        yield list(read_batch(line.decode("ascii") for line in stream))

            return {
                "archive_sha256": sha,
                "dataset": "https://doi.org/10.24432/C5MK6M",
                **replay(batches()),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Research replay on the original UCI 270 ZIP."
    )
    parser.add_argument("archive", type=Path)
    try:
        print(
            json.dumps(
                run_archive(parser.parse_args().archive), indent=2, allow_nan=False
            )
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
