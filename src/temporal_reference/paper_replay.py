"""Persistent, versioned local Qdrant retrieval on a licensed corpus."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .paper_sources import load
from .records import Record, digest
from .research import Citation, Document, EvidenceIndex

QUERIES = (
    ("sliding window for email subject drift", "0171518"),
    ("association rules for changing spam", "0171518"),
    ("social group evolution prediction", "0224194"),
    ("which classifier won the ranking", "0224194"),
    ("partial event streams", "0236331"),
    ("classification using fibre optics", "0236331"),
    ("directed graph trust ratings", "0265001"),
    ("random walk for missing signs", "0265001"),
    ("class imbalance entropy sampling", "0311133"),
    ("dynamic ensemble for concept drift", "0311133"),
)


def chunks(docs: list[Document]) -> list[Citation]:
    refs = []
    for doc in docs:
        start = 0
        fingerprint = digest(asdict(doc))
        for line in doc.text.splitlines():
            refs.append(
                Citation(doc.name, doc.revision, fingerprint, start, start + len(line))
            )
            start += len(line) + 1
    return refs


class Library:
    """One ingestion writer per directory. Queries check the active version and payload."""

    def __init__(self, folder: Path, db: Path, revision: int) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        docs, sources = load(folder, revision)
        self.refs = chunks(docs)
        self.index = EvidenceIndex(docs)
        self.encoder = TfidfVectorizer()
        self.vectors = self.encoder.fit_transform(
            [self.index.quote(r) for r in self.refs]
        ).toarray()
        self.manifest: Record = {
            "contract": "plos-jats-paragraph/v1",
            "sources": sources,
            "revision": revision,
            "chunks": [asdict(ref) for ref in self.refs],
            "encoder": "sklearn.TfidfVectorizer",
            "sklearn": version("scikit-learn"),
            "weights": digest(
                [
                    self.encoder.get_feature_names_out().tolist(),
                    self.encoder.idf_.tolist(),
                ]
            ),
            "vectors": digest(self.vectors.tolist()),
            "client": version("qdrant-client"),
            "distance": "cosine",
        }
        self.name = "papers_" + digest(self.manifest)
        self.home = db

    def connect(self) -> Any:
        from qdrant_client import QdrantClient

        return QdrantClient(path=str(self.home / "qdrant"))

    def _check(self, client: Any) -> None:
        import numpy as np

        if client.count(self.name, exact=True).count != len(self.refs):
            raise ValueError("incomplete collection")
        stored = client.retrieve(
            self.name,
            ids=list(range(len(self.refs))),
            with_payload=True,
            with_vectors=True,
        )
        if len(stored) != len(self.refs):
            raise ValueError("missing chunk")
        for point in stored:
            ref = self.refs[point.id]
            if point.payload != asdict(ref) or not np.allclose(
                point.vector, self.vectors[point.id], rtol=1e-5, atol=1e-7
            ):
                raise ValueError("stored evidence differs from the pinned source")

    def publish(self, *, rebuild: bool = True) -> None:
        from qdrant_client import models

        self.home.mkdir(exist_ok=True, parents=True)
        client = self.connect()
        try:
            if not client.collection_exists(self.name):
                if not rebuild:
                    raise ValueError("missing rollback target")
                client.create_collection(
                    self.name,
                    vectors_config=models.VectorParams(
                        size=self.vectors.shape[1], distance=models.Distance.COSINE
                    ),
                )
                client.upsert(
                    self.name,
                    points=[
                        models.PointStruct(
                            id=i, vector=self.vectors[i].tolist(), payload=asdict(ref)
                        )
                        for i, ref in enumerate(self.refs)
                    ],
                )
            self._check(client)
        finally:
            client.close()
        manifest = self.home / (self.name + ".json")
        if not manifest.exists() and rebuild:
            manifest.write_text(json.dumps(self.manifest, sort_keys=True, indent=2))
        if digest(json.loads(manifest.read_bytes())) != digest(self.manifest):
            raise ValueError("modified collection manifest")
        with NamedTemporaryFile(dir=self.home, delete=False) as f:
            f.write(self.name.encode())
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.home / "active")

    def probe(self) -> Record:
        if (self.home / "active").read_text() != self.name:
            raise ValueError("stale namespace")
        if digest(
            json.loads((self.home / (self.name + ".json")).read_bytes())
        ) != digest(self.manifest):
            raise ValueError("modified manifest")
        correct: dict[str, list[int]] = {"keyword": [], "qdrant": []}
        evidence = []
        client = self.connect()
        try:
            self._check(client)
            for query, expected in QUERIES:
                lexical = self.index.search(query, keyword=True)
                vector = self.encoder.transform([query]).toarray()[0].tolist()
                hits = client.query_points(
                    self.name, query=vector, limit=3, with_payload=True
                ).points
                refs = [Citation(**point.payload) for point in hits if point.score > 0]
                for ref in refs:
                    # Reconstruct against the exact pinned source text, never a stored answer.
                    evidence.append(digest([asdict(ref), self.index.quote(ref)]))
                for name, results in (("keyword", lexical), ("qdrant", refs)):
                    rank = next(
                        (
                            n
                            for n, ref in enumerate(results, 1)
                            if ref.document.endswith("." + expected)
                        ),
                        0,
                    )
                    correct[name].append(rank)
        finally:
            client.close()
        if (self.home / "active").read_text() != self.name:
            raise ValueError("index changed during evaluation")
        return {
            "namespace": self.name,
            "chunks": len(self.refs),
            "evidence_digest": digest(evidence),
            "exact_citations": len(evidence),
            "document_recall": {
                name: {
                    f"at_{k}": sum(0 < n <= k for n in ranks) / len(QUERIES)
                    for k in (1, 3)
                }
                for name, ranks in correct.items()
            },
        }


def run(folder: Path, db: Path, qa: Path | None = None) -> Record:
    old = Library(folder, db, 1)
    current = Library(folder, db, 2)
    old.publish()
    original = old.probe()
    current.publish()
    try:
        old.probe()
    except ValueError as e:
        if str(e) != "stale namespace":
            raise
    else:
        raise ValueError("stale index accepted")
    try:
        current.index.quote(old.refs[0])
    except ValueError:
        pass
    else:
        raise ValueError("stale citation accepted")
    result = current.probe()
    old.publish(rebuild=False)
    if old.probe() != original:
        raise ValueError("rollback did not reproduce earlier citations")
    current.publish(rebuild=False)
    if current.probe() != result:
        raise ValueError("restore did not reproduce current citations")
    report: Record = {
        "gold": "plos-document/v1",
        "query_digest": digest(QUERIES),
        "query_count": len(QUERIES),
        "prior": original,
        "active": result,
        "build": current.manifest,
        "stale_refused": True,
        "rollback_verified": True,
        "scope": "local research only",
    }
    if qa is not None:
        from .paper_qa import evaluate

        report["extraction"] = evaluate(current.index, current.refs, qa)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("index", type=Path, help="Dedicated replay directory")
    cli.add_argument("--qa", type=Path, help="Local model directory")
    args = cli.parse_args()
    print(json.dumps(run(args.source, args.index, args.qa), indent=2, allow_nan=False))
