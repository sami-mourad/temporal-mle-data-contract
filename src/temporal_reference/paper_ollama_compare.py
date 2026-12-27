"""Pair two offline reader reports and reconstruct every retained citation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .paper_ollama import MODEL, PIN, prompt
from .paper_qa import (
    AUTHORED,
    Benchmark,
    citation_starts,
    metrics,
    question_id,
    verify,
)
from .paper_replay import chunks
from .paper_sources import COMMIT, REPO, load
from .records import Record, digest
from .research import EvidenceIndex


def compare(
    source: Path, onnx: Record, ollama: Record, *, benchmark: Benchmark = AUTHORED
) -> Record:
    docs, _ = load(source, 2)
    refs = chunks(docs)
    index = EvidenceIndex(docs)
    summary: Record = {
        "scope": "Paired diagnostic on selected contexts. Labels pending independent review."
        if benchmark is AUTHORED
        else "Paired diagnostic on separately adjudicated labels. Check the recorded provenance.",
        "label_digest": digest(benchmark.rows),
        "citation_policy": benchmark.policy,
        "paired": len(benchmark.rows),
    }
    matches: list[set[int]] = []
    for label, report, model, pin in (
        ("onnx", onnx, REPO, COMMIT),
        ("ollama", ollama, MODEL, PIN),
    ):
        if (
            report["label_digest"] != summary["label_digest"]
            or report["gold"] != benchmark.version
            or report["model"] != model
            or report["revision"] != pin
            or report["count"] != len(benchmark.rows)
            or report.get("citation_policy", AUTHORED.policy) != benchmark.policy
        ):
            raise ValueError("wrong inputs")
        hits: set[int] = set()
        unsupported_locations: set[int] = set()
        counts: Counter[str] = Counter()
        for i, (case, row) in enumerate(
            zip(report["cases"], benchmark.rows, strict=True)
        ):
            doi, n, field, question, expected = row
            ref = [r for r in refs if r.document.endswith("." + doi)][n]
            text = index.quote(ref)
            if (
                case["field"] != field
                or case["question_digest"] != digest(question)
                or case["chunk"] != asdict(ref)
                or (expected is not None and expected not in text)
            ):
                raise ValueError("different question or source")
            if label == "ollama" and case["prompt_digest"] != digest(
                prompt(question, text)
            ):
                raise ValueError("different prompt")
            status = case["status"]
            if status not in {
                "exact",
                "invalid",
                "abstain",
                "unsupported",
                "inexact",
                "not_in_source",
                "ambiguous",
            }:
                raise ValueError("unknown status")
            allowed, ambiguous = (
                citation_starts(
                    question_id(field, question, ref),
                    text,
                    expected,
                    ref.start,
                    benchmark=benchmark,
                )
                if expected is not None
                else (set(), False)
            )
            if status == "ambiguous" and (label != "ollama" or not ambiguous):
                raise ValueError("unexpected ambiguity")
            attempted = status not in {"invalid", "abstain"}
            counts["positive"] += int(expected is not None)
            counts["attempted"] += int(attempted)
            counts["unsupported_attempts"] += int(expected is None and attempted)
            counts[status] += 1
            if status == "exact":
                start, stop = case["start"], case["stop"]
                if type(start) is not int or type(stop) is not int:
                    raise ValueError("wrong offset type")
                span = verify(index, ref, start - ref.start, stop - ref.start)
                if span != expected or digest(span) != case["answer_digest"]:
                    raise ValueError("mismatched answer")
                if start not in allowed:
                    raise ValueError("unsupported citation location")
                if label == "ollama" and ambiguous:
                    if "citation_policy" in report:
                        raise ValueError("quote requires a supporting location")
                    # Legacy reports inferred the first location of a quote.
                    # Keep the original lexical metric but withhold citation credit.
                    unsupported_locations.add(i)
                hits.add(i)
            elif {"start", "stop", "answer_digest"}.intersection(case):
                raise ValueError("unexpected retained answer")
        if (
            metrics(counts) != report["span_metrics"]
            or counts["unsupported_attempts"] != report["unsupported_attempts"]
            or len(hits) != report["verified_spans"]
            or (
                label == "ollama"
                and "citation_policy" in report
                and report.get("ambiguous_quotes") != counts["ambiguous"]
            )
        ):
            raise ValueError("inconsistent totals")
        matches.append(hits)
        summary[label] = {
            "model": model,
            "revision": pin,
            "runtime": report["runtime"],
            "reconstructed": len(hits),
            "citation_exact": len(hits - unsupported_locations),
            "ambiguous_quotes": counts["ambiguous"] + len(unsupported_locations),
            "unsupported_attempts": counts["unsupported_attempts"],
            "metrics": metrics(counts),
        }
    a, b = matches
    summary["exact_overlap"] = {
        "both": len(a & b),
        "only_onnx": len(a - b),
        "only_ollama": len(b - a),
        "neither": len(benchmark.rows) - len(a | b),
    }
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("study", type=Path)
    cli.add_argument("reader", type=Path)
    args = cli.parse_args()
    baseline = json.loads(args.study.read_bytes())["extraction"]
    generated = json.loads(args.reader.read_bytes())
    print(
        json.dumps(compare(args.source, baseline, generated), indent=2, allow_nan=False)
    )
