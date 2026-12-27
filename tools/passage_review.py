"""Build one standalone participant page from verified local PLOS articles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from xml.etree.ElementTree import fromstring

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from temporal_reference.paper_reviewer import packet  # noqa: E402
from temporal_reference.paper_sources import ARTICLES, checked  # noqa: E402
from temporal_reference.records import Record, digest  # noqa: E402


def credits(folder: Path) -> list[Record]:
    items = []
    for article in ARTICLES:
        xml = checked(folder / (article.suffix + ".xml"), article.sha256, 400_000)
        meta = fromstring(xml).find("front/article-meta")
        if meta is None:
            raise ValueError("missing publication metadata")
        names = meta.findall("contrib-group/contrib[@contrib-type='author']/name")
        title = meta.find("title-group/article-title")
        if not names or title is None:
            raise ValueError("incomplete publication credit")
        items.append(
            dict(
                authors=", ".join(
                    f"{n.findtext('given-names')} {n.findtext('surname')}"
                    for n in names
                ),
                year=meta.findtext("pub-date/year"),
                title="".join(title.itertext()),
                doi=article.doi,
            )
        )
    return items


def participant_data(issued: Record, sources: list[Record]) -> str:
    """Allowlist displayed fields. Never serialize the coordinator's answer key."""
    items = [
        dict(
            id=q["id"],
            prompt=q["question"],
            text=q["text"],
            doi=q["citation"]["document"],
            offset=q["citation"]["start"],
        )
        for q in issued["questions"]
    ]
    data = dict(packet=digest(issued), items=items, sources=sources)
    return json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )


def render(folder: Path, issued_file: Path | None = None) -> str:
    verified = packet(folder)
    if issued_file and digest(json.loads(issued_file.read_bytes())) != digest(verified):
        raise ValueError("issued packet differs from verified sources and questions")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("@@PACKET@@") != 1:
        raise ValueError("invalid template")
    return template.replace("@@PACKET@@", participant_data(verified, credits(folder)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--issued", type=Path, help="compare a previously issued packet"
    )
    args = parser.parse_args()
    page = render(args.sources, args.issued)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        file.write(page)
