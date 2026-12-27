"""Issue blind paper questions and check independently selected Unicode spans."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .paper_qa import CITATION_POLICY, GOLD, citation_starts
from .paper_replay import chunks
from .paper_sources import load
from .records import Record, digest
from .research import EvidenceIndex


def packet(folder: Path) -> Record:
    """Build from the pinned XML. Neither reader output nor expected answers leave here."""
    docs, _ = load(folder, 2)
    index = EvidenceIndex(docs)
    refs = chunks(docs)
    items = []
    for suffix, n, field, question, _ in GOLD:
        ref = [r for r in refs if r.document.endswith("." + suffix)][n]
        body = {"field": field, "question": question, "citation": asdict(ref)}
        items.append(dict(id=digest(body), **body, text=index.quote(ref)))
    if len({item["id"] for item in items}) != len(GOLD):
        raise ValueError("duplicate paper question")
    return {"study": "passage-review/v1", "questions": items}


def _read_span(item: Record, answer: Record, *, machine: bool = False) -> str | None:
    fields = {"id", "start", "stop", "choice"}
    if not machine:
        fields.add("seconds")
    if set(answer) != fields:
        raise ValueError("wrong response schema")
    elapsed = 0 if machine else answer["seconds"]
    if not machine and (
        type(elapsed) not in (int, float)
        or not 0 < elapsed <= 86400
        or not math.isfinite(elapsed)
    ):
        raise ValueError("invalid elapsed seconds")
    start, stop = answer["start"], answer["stop"]
    if answer["choice"] in ("absent", "unsure"):
        if start is not None or stop is not None:
            raise ValueError("abstention with a span")
        return None
    ref = item["citation"]
    if (
        answer["choice"] != "span"
        or type(start) is not int
        or type(stop) is not int
        or not ref["start"] <= start < stop <= ref["stop"]
    ):
        raise ValueError("invalid source interval")
    return str(item["text"][start - ref["start"] : stop - ref["start"]])


def assess(folder: Path, response: Record, *, machine: bool = False) -> Record:
    """Require original sources to reconstruct every span. Never update the gold file."""
    issued = packet(folder)
    if (
        not isinstance(response, dict)
        or set(response) != {"study", "packet", "answers"}
        or response["study"]
        != ("passage-machine/v1" if machine else "passage-response/v1")
        or response["packet"] != digest(issued)
    ):
        raise ValueError("unexpected packet")
    answers = response["answers"]
    if (
        not isinstance(answers, list)
        or len(answers) != len(GOLD)
        or any(
            not isinstance(a, dict) or not isinstance(a.get("id"), str) for a in answers
        )
    ):
        raise ValueError("incomplete responses")
    by_id = {a["id"]: a for a in answers}
    if set(by_id) != {item["id"] for item in issued["questions"]}:
        raise ValueError("stale or duplicate response")
    results = []
    for item, gold in zip(issued["questions"], GOLD, strict=True):
        answer = by_id[item["id"]]
        selected = _read_span(item, answer, machine=machine)
        if answer["choice"] == "unsure":
            status = "uncertain"
        elif selected == gold[-1]:
            status = "same_absence"
            if selected is not None:
                allowed, _ = citation_starts(
                    item["id"], item["text"], selected, item["citation"]["start"]
                )
                status = "same_text" if answer["start"] in allowed else "disagreement"
        else:
            status = "disagreement"
        results.append(
            {
                "id": item["id"],
                "field": item["field"],
                "citation": item["citation"],
                "choice": answer["choice"],
                "start": answer["start"],
                "stop": answer["stop"],
                "status": status,
                "seconds": answer.get("seconds"),
            }
        )
    return {
        "study": "passage-disagreement/v1",
        "packet": digest(issued),
        "reference": digest(GOLD),
        "citation_policy": CITATION_POLICY,
        "counts": dict(Counter(row["status"] for row in results)),
        "review": results,
        "scope": "Machine selections only. No participant or elapsed time."
        if machine
        else "Unauthenticated choices. Resolve differences independently before revising gold.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources", type=Path)
    cli.add_argument("response", type=Path)
    args = cli.parse_args()
    with args.response.open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        cli.error("response too large")
    print(json.dumps(assess(args.sources, json.loads(data)), indent=2, allow_nan=False))
