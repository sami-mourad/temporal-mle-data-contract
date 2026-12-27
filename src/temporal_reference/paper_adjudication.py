"""Record a private adjudication, freeze its identity and audit paired local readers."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import paper_ollama, paper_qa
from .paper_ollama_compare import compare
from .paper_qa import AUTHORED, Benchmark, citation_starts, metrics
from .paper_replay import chunks
from .paper_reviewer import assess, packet
from .paper_sources import TOKENIZER, WEIGHTS, load
from .records import Record, digest
from .research import EvidenceIndex


def prepare(source: Path, responses: list[Record]) -> Record:
    """A private worksheet. The source and return records stay independently verifiable."""
    if not responses:
        raise ValueError("missing independent selections")
    machine = responses[0].get("study") == "passage-machine/v1"
    reviews = [assess(source, reply, machine=machine) for reply in responses]
    if len({digest(r["review"]) for r in reviews}) != len(reviews):
        raise ValueError("duplicate response, including reordered answers")
    questions = packet(source)
    decisions = []
    for i, item in enumerate(questions["questions"]):
        votes = [r["review"][i] for r in reviews]
        selections = [
            {k: vote[k] for k in ("choice", "start", "stop", "status")}
            for vote in votes
        ]
        decisions.append(
            {
                "id": item["id"],
                "field": item["field"],
                "citation": item["citation"],
                "question": item["question"],
                "selections": selections,
                "flagged": any(
                    v["status"] in ("uncertain", "disagreement") for v in votes
                )
                or len({digest(s) for s in selections}) > 1,
                "decision": None,
            }
        )
    return {
        "study": "paper-adjudication/v1",
        "packet": digest(questions),
        "parent": digest(AUTHORED.rows),
        "parent_policy": AUTHORED.policy,
        "responses": responses,
        "questions": decisions,
    }


def _label(item: Record, decision: Record) -> tuple[str | None, list[int]]:
    """Require the adjudicator to name every acceptable occurrence of a single answer."""
    if (
        not isinstance(decision, dict)
        or set(decision) != {"choice", "starts", "length", "reason"}
        or not isinstance(decision["reason"], str)
        or not decision["reason"].strip()
        or len(decision["reason"]) > 1000
    ):
        raise ValueError("incomplete decision or rationale")
    starts, length = decision["starts"], decision["length"]
    if decision["choice"] == "absent" and starts == [] and length is None:
        return None, []
    if (
        decision["choice"] != "span"
        or type(length) is not int
        or length <= 0
        or not isinstance(starts, list)
        or not starts
        or any(type(i) is not int for i in starts)
        or starts != sorted(set(starts))
    ):
        raise ValueError("invalid decision")
    base = item["citation"]["start"]
    text = item["text"]
    if starts[0] < base or starts[-1] + length > item["citation"]["stop"]:
        raise ValueError("position outside citation")
    phrase = str(text[starts[0] - base : starts[0] - base + length])
    if not phrase.strip() or any(not text.startswith(phrase, i - base) for i in starts):
        raise ValueError("different or empty source spans")
    return phrase, starts


def freeze(
    source: Path, sheet: Record, *, independent: bool = False
) -> tuple[Record, Benchmark]:
    """Recheck the original articles and response files. Never replace the authored key."""
    issued = packet(source)
    fresh = prepare(source, sheet["responses"])
    machine = fresh["responses"][0]["study"] == "passage-machine/v1"
    if independent and machine:
        raise ValueError(
            "machine selections cannot be attested as independent participants"
        )
    rows = []
    locations = {}
    changes = []
    for item, prior, original, filled in zip(
        issued["questions"],
        AUTHORED.rows,
        fresh["questions"],
        sheet["questions"],
        strict=True,
    ):
        original["decision"] = filled["decision"]
        phrase, starts = _label(item, original["decision"])
        doi, n, field, question, expected = prior
        rows.append((doi, n, field, question, phrase))
        if phrase is not None:
            locations[item["id"]] = starts
        authored = (
            citation_starts(
                item["id"], item["text"], expected, item["citation"]["start"]
            )[0]
            if expected is not None
            else set()
        )
        if phrase != expected or set(starts) != authored:
            changes.append(item["id"])
    if digest(fresh) != digest(sheet):
        raise ValueError("worksheet no longer matches responses or sources")
    version = {
        "study": "plos-reviewed/v1",
        "origin": "machine-review"
        if machine
        else ("coordinator-attested" if independent else "exercise"),
        "parent": sheet["parent"],
        "packet": sheet["packet"],
        "worksheet": digest(sheet),
        "responses": len(sheet["responses"]),
        "flagged": sum(q["flagged"] for q in sheet["questions"]),
        "revised": changes,
        "labels": digest(rows),
        "positions": digest(locations),
    }
    key = digest(version)
    return dict(**version, pin=key), Benchmark(
        "plos-reviewed/v1", tuple(rows), locations, key
    )


def audit(
    source: Path, onnx: Record, ollama: Record, *, benchmark: Benchmark = AUTHORED
) -> Record:
    """Recompute every denominator. Discarded predictions cannot be rescored under a new key."""
    paired = compare(source, onnx, ollama, benchmark=benchmark)
    if any(r.get("citation_policy") != benchmark.policy for r in (onnx, ollama)):
        raise ValueError("archived comparison lacks the exact occurrence policy")
    if (
        onnx["weights"] != WEIGHTS
        or onnx["tokenizer"] != TOKENIZER
        or onnx["threshold"] != paper_qa.MIN_SCORE
        or ollama["options"] != paper_ollama.OPTIONS
    ):
        raise ValueError("reader settings changed")
    for name, report in (("onnx", onnx), ("ollama", ollama)):
        fields: dict[str, Counter[str]] = {}
        statuses: Counter[str] = Counter()
        token_names = (
            {"prompt_eval_count": "prompt_tokens", "eval_count": "generated_tokens"}
            if name == "ollama"
            else {"encoded_tokens": "encoded_tokens"}
        )
        granular = name == "ollama" or any(
            "encoded_tokens" in c for c in report["cases"]
        )
        for case, row in zip(report["cases"], benchmark.rows, strict=True):
            status = case["status"]
            positive = row[-1] is not None
            if (
                (status == "unsupported" and positive)
                or (status in {"exact", "inexact"} and not positive)
                or (name == "onnx" and status == "not_in_source")
            ):
                raise ValueError("inconsistent attempt status")
            group = fields.setdefault(row[2], Counter())
            group["positive"] += int(positive)
            group["attempted"] += int(status not in {"invalid", "abstain"})
            group["exact"] += int(status == "exact")
            group["abstain"] += int(status == "abstain")
            group["invalid"] += int(status == "invalid")
            statuses[status] += 1
            if granular:
                for key in token_names:
                    if name == "onnx" and status == "invalid" and key not in case:
                        continue
                    value = case.get(key)
                    if type(value) is not int or value < 0:
                        raise ValueError("invalid token count")
                    group[key] += value
        totals = sum(fields.values(), Counter())
        if (
            {k: metrics(v) for k, v in fields.items()} != report["by_field"]
            or statuses["abstain"] != report["reader_refusals"]
            or statuses["invalid"] != report["schema_failures"]
            or (
                name == "ollama"
                and report["not_in_source"] != statuses["not_in_source"]
            )
        ):
            raise ValueError("inconsistent field or refusal counts")
        usage = {}
        for key, total in token_names.items():
            value = report[total]
            if (
                type(value) is not int
                or value < 0
                or (granular and totals[key] != value)
            ):
                raise ValueError("inconsistent token totals")
            usage[total] = value
        paired[name].update(
            report_digest=digest(report),
            statuses=dict(statuses),
            schema_failures=statuses["invalid"],
            refusals=statuses["abstain"],
            tokens=usage,
            per_case_tokens=granular,
            fields={
                field: dict(
                    **metrics(stats),
                    refusals=stats["abstain"],
                    schema_failures=stats["invalid"],
                    tokens={total: stats[key] for key, total in token_names.items()}
                    if granular
                    else None,
                )
                for field, stats in fields.items()
            },
        )
    return paired


def _unique(pairs: list[tuple[str, object]]) -> Record:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def read(path: Path) -> Record:
    with path.open("rb") as stream:
        data = stream.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError("oversized file")
    result = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(result, dict):
        raise TypeError("expected object")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("responses", type=Path, nargs="+")
    for name in ("freeze", "onnx", "ollama", "audit"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--worksheet", type=Path, required=name != "audit")
        cmd.add_argument("--attest-independent", action="store_true")
        if name != "freeze":
            cmd.add_argument("--pin", required=name != "audit")
        if name == "onnx":
            cmd.add_argument("qa", type=Path)
        if name == "ollama":
            cmd.add_argument("--port", type=int, default=11434)
        if name == "audit":
            cmd.add_argument("study", type=Path)
            cmd.add_argument("reader", type=Path)
    args = cli.parse_args()
    source = args.source
    result: Record
    if args.action == "prepare":
        result = prepare(source, [read(path) for path in args.responses])
    else:
        benchmark = AUTHORED
        version: Record = {"origin": "authored", "pin": AUTHORED.policy}
        if args.worksheet:
            version, benchmark = freeze(
                source, read(args.worksheet), independent=args.attest_independent
            )
            if args.action != "freeze" and args.pin != version["pin"]:
                cli.error("wrong adjudication pin")
        elif args.pin or args.attest_independent:
            cli.error("provide a worksheet")
        if args.action == "freeze":
            result = version
        elif args.action == "onnx":
            docs, _ = load(source, 2)
            result = {
                "extraction": paper_qa.evaluate(
                    EvidenceIndex(docs), chunks(docs), args.qa, benchmark=benchmark
                )
            }
        elif args.action == "ollama":
            result = paper_ollama.evaluate(source, args.port, benchmark=benchmark)
        else:
            result = audit(
                source,
                read(args.study)["extraction"],
                read(args.reader),
                benchmark=benchmark,
            )
        if args.action == "audit":
            result["benchmark"] = version
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
