"""Versioned local method notes, exact citations and a closed shadow proposal."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version

from .records import MAX_RECORDS, Record, digest
from .research import Citation, Document, EvidenceIndex

# Original Apache-2.0 repository notes. No external paper or claimed effect sizes.
FORMULA = "entropy_bits(target_negative_rate)"
STATEMENT = (
    "Target sign uncertainty uses entropy_bits(target_negative_rate) in bits. "
    "Use only feedback released by prediction time and smooth unsupported targets."
)
NOTES = (
    Document("incoming", 2, "Apache-2.0", STATEMENT),
    Document(
        "outgoing",
        1,
        "Apache-2.0",
        "Source behaviour uses the smoothed outgoing negative share.",
    ),
    Document(
        "support",
        1,
        "Apache-2.0",
        "Apply log1p to the count of released ratings to measure support.",
    ),
    Document(
        "feedback",
        1,
        "Apache-2.0",
        "Keep immature labels pending at each evaluation cutoff.",
    ),
    Document(
        "reciprocal",
        1,
        "Apache-2.0",
        "A reverse sign is available only after feedback on the reciprocal pair.",
    ),
    Document(
        "clock",
        1,
        "Apache-2.0",
        "Tied timestamps share one prediction state. Future ratings stay hidden.",
    ),
)
# One target per retrieval query. Separate from the query used to request a trial.
GOLD = (
    ("negative share source", "outgoing"),
    ("log1p released count", "support"),
    ("pair reverse sign", "reciprocal"),
    ("uncertainty in bits", "incoming"),
    ("future prediction timestamps", "clock"),
    ("immature evaluation", "feedback"),
    ("rating volatility", "incoming"),
    ("late decisions", "feedback"),
)
INDEX = EvidenceIndex(NOTES)
QUERY = "target sign uncertainty released feedback entropy_bits"
Search = Callable[[str], list[Citation]]


@dataclass(frozen=True)
class EdgeProposal:
    source: Citation
    formula: str = FORMULA
    required_fields: tuple[str, ...] = ("target_negative_rate", "target_log_support")
    window: str = "all_prior_pairs_with_feedback_by_prediction"
    horizon_seconds: int = 0
    max_rows: int = MAX_RECORDS
    extra_bytes_per_row: int = 8
    assumptions: str = "Known pair, unknown sign, globally smoothed cold start."


def validate(proposal: EdgeProposal, profile: Record) -> None:
    """Reconstruct from the pinned note, then check units, time, support and cost."""
    if INDEX.quote(proposal.source) != STATEMENT:
        raise ValueError("unreviewed statement")
    if digest(asdict(proposal)) != digest(asdict(EdgeProposal(proposal.source))):
        raise ValueError("unapproved feature specification")
    if (
        profile.get("version") != "edge-profile/v1"
        or profile.get("schema") != "signed-edge/v1"
        or profile.get("grain") != "directed_pair"
        or FORMULA not in profile.get("allowed_transforms", [])
    ):
        raise ValueError("unavailable transform")
    fields = profile.get("fields", {})
    rate = fields.get("target_negative_rate", {})
    support = fields.get("target_log_support", {})
    if (
        rate.get("unit") != "probability"
        or support.get("unit") != "log1p_count"
        or rate.get("missing") != 0
        or support.get("missing") != 0
    ):
        raise ValueError("missing or incompatible support and rate")
    rows = profile.get("rows")
    zeros = support.get("zeros")
    distinct = rate.get("distinct")
    if (
        type(rows) is not int
        or type(zeros) is not int
        or type(distinct) is not int
        or not 0 <= zeros <= rows // 2
        or not 2 <= distinct <= rows <= proposal.max_rows
        or profile.get("history_seconds", 0) < 7 * 86400
    ):
        raise ValueError("inadequate history, support or capacity")


def _extract(refs: list[Citation]) -> EdgeProposal | None:
    """Positive allowlist. Text can identify a method and can never supply code."""
    for ref in refs:
        if INDEX.quote(ref) == STATEMENT:
            return EdgeProposal(ref)
    return None


def _measure(search: Search) -> Record:
    first = top = 0
    for query, gold in GOLD:
        hits = [ref.document for ref in search(query)]
        first += gold in hits[:1]
        top += gold in hits[:3]
    return {
        "queries": len(GOLD),
        "recall_at_1": first / len(GOLD),
        "recall_at_3": top / len(GOLD),
    }


def _vector_hits(queries: list[str]) -> tuple[dict[str, list[Citation]], Record]:
    """Optional CPU-only, process-local Qdrant. Nothing persists or leaves the host."""
    from qdrant_client import QdrantClient, models
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([doc.text for doc in NOTES]).toarray()
    refs = [
        Citation(doc.name, doc.revision, digest(asdict(doc)), 0, len(doc.text))
        for doc in NOTES
    ]
    manifest = {
        "client": version("qdrant-client"),
        "encoder": "sklearn.TfidfVectorizer",
        "sklearn": version("scikit-learn"),
        "weights_digest": digest(
            [vectorizer.get_feature_names_out().tolist(), vectorizer.idf_.tolist()]
        ),
        "corpus": INDEX.manifest,
        "distance": "cosine",
    }
    namespace = "notes_" + digest(manifest)
    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            namespace,
            vectors_config=models.VectorParams(
                size=matrix.shape[1], distance=models.Distance.COSINE
            ),
        )
        client.upsert(
            namespace,
            points=[
                models.PointStruct(id=i, vector=row.tolist())
                for i, row in enumerate(matrix)
            ],
        )
        hits = {}
        for query in queries:
            embedding = vectorizer.transform([query]).toarray()[0]
            results = client.query_points(
                namespace, query=embedding.tolist(), limit=3
            ).points
            hits[query] = [refs[int(point.id)] for point in results if point.score > 0]
        return hits, {"namespace": namespace, **manifest}
    finally:
        client.close()


def retrieve(profile: Record, *, qdrant: bool = False) -> tuple[Record, Record]:
    """Check retrieval and independent span recognition before requesting a trial."""
    metrics: Record = {
        "gold_version": "edge-notes/v1",
        "gold_digest": digest(GOLD),
        "corpus": INDEX.manifest,
        "keyword": _measure(lambda query: INDEX.search(query, keyword=True)),
        "idf": _measure(INDEX.search),
        "engine": "idf",
        "query": QUERY,
    }
    refs = INDEX.search(QUERY)
    if qdrant:
        hits, manifest = _vector_hits([QUERY, *(query for query, _ in GOLD)])
        metrics.update(
            engine="qdrant", vector_manifest=manifest, qdrant=_measure(hits.__getitem__)
        )
        refs = hits[QUERY]

    # The extractor sees one span at a time, independent of query recall.
    recovered = set()
    for doc in NOTES:
        ref = Citation(doc.name, doc.revision, digest(asdict(doc)), 0, len(doc.text))
        if INDEX.quote(ref) != doc.text:
            raise ValueError("citation mismatch")
        if _extract([ref]) is not None:
            recovered.add(doc.name)
    expected = {"incoming"}
    metrics["recognition"] = {
        "spans": len(NOTES),
        "positives": len(expected),
        "precision": len(recovered & expected) / len(recovered) if recovered else None,
        "recall": len(recovered & expected) / len(expected),
        "refused": len(NOTES) - len(recovered),
        "external_model_calls": 0,
    }
    proposal = _extract(refs)
    if proposal is None:
        raise ValueError("no reviewed method retrieved")
    validate(proposal, profile)
    return {
        **asdict(proposal),
        "required_fields": list(proposal.required_fields),
        "status": "shadow_only",
        "profile_digest": digest(profile),
        "quote": INDEX.quote(proposal.source),
    }, metrics
