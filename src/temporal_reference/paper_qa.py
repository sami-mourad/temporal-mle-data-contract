"""Evaluate a local extractive reader on selected passages, independently of retrieval."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

from .paper_sources import COMMIT, REPO, TOKENIZER, WEIGHTS, checked
from .records import Record, digest
from .research import Citation, EvidenceIndex

# Versioned evaluation labels only. Never pass expected strings to the reader.
GOLD = (
    (
        "0171518",
        0,
        "model",
        "What data mining technique is applied to the email header?",
        "decision tree",
    ),
    (
        "0171518",
        2,
        "formula",
        "What is the formula for the final score of rule R?",
        "Score(R)=(0.7×SpamDegree(R)+0.3×S(RuleSupport(R)))×100",
    ),
    (
        "0171518",
        3,
        "assumption",
        "How long is the sliding window assumed to be?",
        "30 days",
    ),
    ("0171518", 0, "assumption", "How many GPU devices were used?", None),
    (
        "0224194",
        0,
        "model",
        "What multistage method do the authors propose?",
        "Group Evolution Prediction (GEP)",
    ),
    (
        "0224194",
        3,
        "comparator",
        "Which classifier was ranked second?",
        "Random Forest",
    ),
    (
        "0224194",
        3,
        "test",
        "Which statistical test is used?",
        "Friedman statistical test",
    ),
    ("0224194", 3, "metric", "What F1 score did the winner achieve?", None),
    (
        "0236331",
        0,
        "software",
        "What R package contains the algorithms and data?",
        "eventstream",
    ),
    (
        "0236331",
        2,
        "dataset",
        "What three sets of data were evaluated?",
        "synthetic data, fibre optic cable data and NO2 data",
    ),
    (
        "0236331",
        3,
        "source",
        "Where did the authors obtain nitrogen dioxide data?",
        "NASA’s NEO website",
    ),
    ("0236331", 0, "assumption", "How many GPUs were used?", None),
    (
        "0265001",
        0,
        "model",
        "What graph neural network is proposed?",
        "Signed Diffusion Network (SidNet)",
    ),
    (
        "0265001",
        0,
        "transformation",
        "Which feature aggregation is proposed?",
        "random walk based feature aggregation",
    ),
    (
        "0265001",
        2,
        "dataset",
        "Which datasets are extracted from directed online trust networks?",
        "Bitcoin-Alpha and Bitcoin-OTC",
    ),
    (
        "0265001",
        4,
        "reported_lift",
        "By how much did SidNet improve AUC?",
        "3.3 ∼ 6.6%",
    ),
    ("0265001", 0, "assumption", "How long are the ratings delayed in seconds?", None),
    (
        "0311133",
        0,
        "model",
        "What classification algorithm do the authors propose?",
        "entropy-based dynamic ensemble classification algorithm (EDAC)",
    ),
    (
        "0311133",
        2,
        "metric",
        "What evaluation indexes were used?",
        "AUC, G-mean, and Recall",
    ),
    (
        "0311133",
        2,
        "comparator",
        "Which algorithm did EDAC beat on Checkerboard?",
        "DWM",
    ),
    ("0311133", 2, "reported_lift", "What was the increase on Checkerboard?", "28%"),
    ("0311133", 2, "metric", "What was the Brier score?", None),
)
MIN_SCORE = 0.15

# The blind question ID binds wording, field, article revision, document digest
# and paragraph range. Starts are absolute Unicode code-point offsets in that
# normalized document. The original lexical labels and packet stay unchanged.
OCCURRENCES = {
    # Both occurrences state the same sliding-window length.
    "27d64ffb97ebf0f1f0401f5f8be0efe60423e86e1c6066a09c1c5a246f12d0d5": [1942, 2033],
    # Checkerboard AUC vs DWM. The later percentage describes another task.
    "f2c0f8d7a854cff190d1bddc1a384c4f7f473b2bbad22d259e1cb6e44b4d6356": [2382],
}
CITATION_POLICY = digest(["plos-occurrence/v1", GOLD, OCCURRENCES])


@dataclass(frozen=True)
class Benchmark:
    """A source-checked evaluation key. No label or position enters a model request."""

    version: str
    rows: tuple[tuple[str, int, str, str, str | None], ...]
    locations: dict[str, list[int]]
    policy: str


AUTHORED = Benchmark("plos-extractive/v1", GOLD, OCCURRENCES, CITATION_POLICY)


def citation_starts(
    key: str, text: str, expected: str, base: int, *, benchmark: Benchmark = AUTHORED
) -> tuple[set[int], bool]:
    """Return supporting starts and whether text alone leaves conflicting contexts."""
    observed = {i + base for i in range(len(text)) if text.startswith(expected, i)}
    if not expected or not observed:
        raise ValueError("missing reference text")
    if key not in benchmark.locations:
        if len(observed) > 1:
            raise ValueError("repeated answer needs occurrence review")
        return observed, False
    allowed = set(benchmark.locations[key])
    if not allowed or not allowed <= observed:
        raise ValueError("stale citation positions")
    return allowed, allowed != observed


def question_id(field: str, question: str, ref: Citation) -> str:
    return digest({"field": field, "question": question, "citation": asdict(ref)})


def extract(
    model: Any, tokenizer: Any, question: str, text: str
) -> tuple[int, int, float, int]:
    import numpy as np
    from scipy.special import softmax

    enc = tokenizer.encode(question, text)
    tokens = len(enc.ids)
    if tokens > 512:
        raise ValueError("context too long")
    outputs = model.run(
        ["start_logits", "end_logits"],
        {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        },
    )
    if len(outputs) != 2 or any(
        arr.shape != (1, tokens) or not np.isfinite(arr).all() for arr in outputs
    ):
        raise ValueError("invalid reader response")
    start, end = (softmax(arr[0]) for arr in outputs)
    valid = [i for i, seq in enumerate(enc.sequence_ids) if seq == 1]
    score, i, j = max(
        (float(start[i] * end[j]), i, j)
        for i in valid
        for j in valid
        if i <= j < i + 32
    )
    return enc.offsets[i][0], enc.offsets[j][1], score, tokens


def verify(index: EvidenceIndex, ref: Citation, start: int, stop: int) -> str:
    text = index.quote(ref)
    if (
        type(start) is not int
        or type(stop) is not int
        or not 0 <= start < stop <= len(text)
    ):
        raise ValueError("unsupported span")
    return text[start:stop]


def metrics(counts: Counter[str]) -> Record:
    return {
        "positive": counts["positive"],
        "attempted": counts["attempted"],
        "exact": counts["exact"],
        "precision": counts["exact"] / counts["attempted"]
        if counts["attempted"]
        else None,
        "recall": counts["exact"] / counts["positive"] if counts["positive"] else None,
    }


def evaluate(
    index: EvidenceIndex,
    refs: list[Citation],
    qa: Path,
    *,
    benchmark: Benchmark = AUTHORED,
) -> Record:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(
        checked(qa / "model_quantized.onnx", WEIGHTS, 70_000_000),
        opts,
        providers=["CPUExecutionProvider"],
    )
    tokenizer = Tokenizer.from_str(
        checked(qa / "tokenizer.json", TOKENIZER, 1_000_000).decode()
    )
    totals: Counter[str] = Counter()
    fields: dict[str, Counter[str]] = {}
    cases: list[Record] = []
    start_time = perf_counter()
    for doi, n, field, question, expected in benchmark.rows:
        ref = [r for r in refs if r.document.endswith("." + doi)][n]
        context = index.quote(ref)
        if expected is not None and expected not in context:
            raise ValueError(f"missing gold span {doi} {field}")
        stats = fields.setdefault(field, Counter())
        case: Record = {
            "chunk": asdict(ref),
            "field": field,
            "question_digest": digest(question),
        }
        cases.append(case)
        stats["positive"] += int(expected is not None)
        try:
            start, stop, confidence, tokens = extract(
                model, tokenizer, question, context
            )
            totals["tokens"] += tokens
            case["encoded_tokens"] = tokens
            answer = verify(index, ref, start, stop)
        except ValueError:
            totals["invalid"] += 1
            case["status"] = "invalid"
            continue
        if confidence < MIN_SCORE:
            case["status"] = "abstain"
            continue
        stats["attempted"] += 1
        # A valid source interval alone does not support a claim.
        # Emit only exact benchmark matches. All other claims stay quarantined.
        if (
            answer != expected
            or start + ref.start
            not in citation_starts(
                question_id(field, question, ref),
                context,
                answer,
                ref.start,
                benchmark=benchmark,
            )[0]
        ):
            case["status"] = "unsupported" if expected is None else "inexact"
            totals[case["status"]] += 1
            continue
        stats["exact"] += 1
        case.update(
            status="exact",
            start=ref.start + start,
            stop=ref.start + stop,
            answer_digest=digest(answer),
        )
    combined = sum(fields.values(), Counter())
    return {
        "gold": benchmark.version,
        "label_digest": digest(benchmark.rows),
        "citation_policy": benchmark.policy,
        "cases": cases,
        "count": len(benchmark.rows),
        "model": REPO,
        "revision": COMMIT,
        "weights": WEIGHTS,
        "tokenizer": TOKENIZER,
        "runtime": version("onnxruntime"),
        "tokenizers": version("tokenizers"),
        "threshold": MIN_SCORE,
        "scope": "selected contexts, diagnostic only, no claims published",
        "seconds": perf_counter() - start_time,
        "encoded_tokens": totals["tokens"],
        "api_calls": 0,
        "schema_failures": totals["invalid"],
        "reader_refusals": len(benchmark.rows)
        - combined["attempted"]
        - totals["invalid"],
        "unsupported_attempts": totals["unsupported"],
        "verified_spans": combined["exact"],
        "span_metrics": metrics(combined),
        "by_field": {name: metrics(rows) for name, rows in fields.items()},
    }
