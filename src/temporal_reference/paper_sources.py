"""Five pinned PLOS JATS articles and an optional local QA model."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree.ElementTree import fromstring

from .records import Record
from .research import Document


@dataclass(frozen=True)
class Article:
    suffix: str
    sha256: str
    paragraphs: tuple[int, ...]

    @property
    def doi(self) -> str:
        return "10.1371/journal.pone." + self.suffix

    @property
    def url(self) -> str:
        return (
            "https://journals.plos.org/plosone/article/file?id="
            + self.doi
            + "&type=manuscript"
        )


ARTICLES = (
    Article(
        "0171518",
        "3dec7ab85c5a2bbdda7aef9d5812223c74c281a8884e02257d49a36b17b89ed0",
        (8, 30, 34, 40),
    ),
    Article(
        "0224194",
        "701e3d78ca6e12b8fdfd9e6fb6bdc9a888c5a699394b0e22fd57f2230bef635e",
        (20, 27, 42),
    ),
    Article(
        "0236331",
        "2abd1398bd8d95491d3765391987b1e69437c28a58c716a0114ddd5ea3e80300",
        (6, 33, 39, 143),
    ),
    Article(
        "0265001",
        "1979f6862314cb7b8b45326a3cda27183415907b1fed8cc8b8462cc268ff34b8",
        (51, 52, 55, 59),
    ),
    Article(
        "0311133",
        "c5d802fecd1ba3747e59a9b0cd6447675bf35596da54150722a495cec3639ba7",
        (69, 73),
    ),
)

REPO = "Xenova/distilbert-base-cased-distilled-squad"
COMMIT = "bdbb0a5e9c617c3c7ea9f3cbaf2be3ad871bcd7d"
TOKENIZER = "343989712a36cd8b253efeaf8baf6a08b9d2583f78e395e83832e8ee9f8d8ee1"
WEIGHTS = "fb134f63a53c22ce070ccaedd3a299b57ed546e71ab391579e418e8d0bd69ee6"


def checked(path: Path, expected: str, limit: int) -> bytes:
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != expected:
        raise ValueError(f"source digest mismatch for {path.name}")
    return data


def load(folder: Path, revision: int) -> tuple[list[Document], list[Record]]:
    """Extract normalized Unicode text after checking the original XML bytes."""
    if revision not in (1, 2):
        raise ValueError("unsupported text revision")
    docs = []
    metadata = []
    for article in ARTICLES:
        payload = checked(folder / (article.suffix + ".xml"), article.sha256, 400_000)
        meta = fromstring(payload)
        doi = meta.findtext("front/article-meta/article-id[@pub-id-type='doi']")
        license_element = meta.find("front/article-meta/permissions/license")
        href = "{http://www.w3.org/1999/xlink}href"
        if (
            doi != article.doi
            or license_element is None
            or license_element.get(href)
            not in {
                "http://creativecommons.org/licenses/by/4.0/",
                "https://creativecommons.org/licenses/by/4.0/",
            }
        ):
            raise ValueError("wrong DOI or missing CC BY 4.0 license")
        abstract = meta.findall("front/article-meta/abstract/p")
        if len(abstract) != 1:
            raise ValueError("unexpected abstract structure")
        paragraphs = meta.findall("body//sec/p")
        pieces = [abstract[0]] + (
            [paragraphs[n] for n in article.paragraphs] if revision == 2 else []
        )
        text = "\n".join(
            " ".join("".join(chunk.itertext()).split()) for chunk in pieces
        )
        docs.append(Document(doi, revision, "CC-BY-4.0", text))
        metadata.append(
            {
                "doi": doi,
                "sha256": article.sha256,
                "license": "CC-BY-4.0",
                "body_paragraphs": list(article.paragraphs) if revision == 2 else [],
            }
        )
    return docs, metadata


def _fetch(path: Path, url: str, expected: str, limit: int) -> None:
    if path.exists():
        checked(path, expected, limit)
        return
    with urlopen(url, timeout=90) as response:
        data = response.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected download for {path.name}")
    with NamedTemporaryFile(dir=path.parent) as f:
        f.write(data)
        f.flush()
        os.link(f.name, path)


def download(folder: Path, *, with_qa: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for p in ARTICLES:
        _fetch(folder / (p.suffix + ".xml"), p.url, p.sha256, 400_000)
    load(folder, 2)
    if with_qa:
        base = f"https://huggingface.co/{REPO}/resolve/{COMMIT}/"
        _fetch(folder / "tokenizer.json", base + "tokenizer.json", TOKENIZER, 1_000_000)
        _fetch(
            folder / "model_quantized.onnx",
            base + "onnx/model_quantized.onnx",
            WEIGHTS,
            70_000_000,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Fetch checksum-verified public research data"
    )
    cli.add_argument("folder", type=Path)
    cli.add_argument("--with-qa", action="store_true")
    args = cli.parse_args()
    download(args.folder, with_qa=args.with_qa)
    print("verified", args.folder)
