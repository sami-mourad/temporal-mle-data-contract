"""Independent SQLite oracle for a day-grain buyer and article contract."""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterable, Iterator
from datetime import date, timedelta
from io import TextIOWrapper
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from .purchase_days import ARCHIVE_SHA256, read
from .records import Record, digest

START = date(2018, 9, 20)
FEATURES = ("units", "days_since_sale", "prior_units", "cobasket", "history_size")
TARGETS = ("first_purchase_day", "all_week")


def parse(lines: Iterable[str]) -> Iterator[tuple[int, bytes, int]]:
    """Independently parse a bounded prefix into a relational multiset."""
    rows = csv.reader(lines, strict=True)
    if next(rows, None) != [
        "t_dat",
        "customer_id",
        "article_id",
        "price",
        "sales_channel_id",
    ]:
        raise ValueError("transaction schema mismatch")
    previous = -1
    for n, row in enumerate(rows, 1):
        if n > 2_000_000 or len(row) != 5:
            raise ValueError("transaction budget or shape")
        when, key, item, _, _ = row
        day = (date.fromisoformat(when) - START).days
        if day < 0 or day < previous or day > previous + 1:
            raise ValueError("invalid day sequence")
        if day == 21:
            return
        buyer = bytes.fromhex(key)
        if len(buyer) != 32 or len(key) != 64 or len(item) != 10 or not item.isdigit():
            raise ValueError("malformed purchase key")
        yield day, buyer, int(item)
        previous = day
    raise ValueError("partial final day")


def initialize(db: sqlite3.Connection, rows: Iterable[tuple[int, bytes, int]]) -> None:
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("CREATE TABLE events(day INTEGER, buyer BLOB, item INTEGER)")
    db.executemany("INSERT INTO events VALUES(?,?,?)", rows)
    db.execute("CREATE INDEX event_key ON events(buyer,day,item)")


# Build catalog state from one closed week. Future events select the conditional
# cohort and define labels only. Full baskets are counted once per item pair.
_HISTORY = """
CREATE TEMP TABLE hist AS
 SELECT buyer,day,item,COUNT(*) AS n FROM events
 WHERE day>=:start AND day<:end GROUP BY buyer,day,item
"""
_COHORT = """
CREATE TEMP TABLE cohort AS
 WITH outcomes AS (
   SELECT buyer,MIN(day) AS first FROM events
   WHERE day>=:end AND day<:end+7 GROUP BY buyer
 ), strata AS (
   SELECT *,NOT EXISTS (SELECT 1 FROM hist h WHERE h.buyer=o.buyer) AS cold FROM outcomes o
 ), numbered AS (
   SELECT *,ROW_NUMBER() OVER (PARTITION BY cold ORDER BY buyer) AS seq FROM strata
 )
 SELECT * FROM numbered WHERE seq<=:limit
"""
_BUILD = """
CREATE UNIQUE INDEX cohort_idx ON cohort(buyer);
CREATE TEMP TABLE catalog AS
 SELECT item,SUM(n) AS units,MAX(day) AS last FROM hist GROUP BY item;
CREATE UNIQUE INDEX cat_idx ON catalog(item);
CREATE TEMP TABLE personal AS
 SELECT buyer,item,SUM(n) AS count,
        ROW_NUMBER() OVER (PARTITION BY buyer ORDER BY MAX(day) DESC,item) AS recency
 FROM cohort JOIN hist USING(buyer) GROUP BY buyer,item;
CREATE UNIQUE INDEX personal_idx ON personal(buyer,item);
CREATE TEMP TABLE basket AS
 SELECT buyer,day,item FROM (
  SELECT *,ROW_NUMBER() OVER(PARTITION BY buyer,day ORDER BY item) AS pos FROM hist
 ) WHERE pos<=12;
CREATE INDEX basket_idx ON basket(buyer,day,item);
CREATE TEMP TABLE pair_counts AS
 SELECT a.item AS anchor,b.item,COUNT(*) AS n
 FROM basket a CROSS JOIN basket b USING(buyer,day)
 WHERE a.item<>b.item AND a.item IN (SELECT item FROM personal WHERE recency<=12)
 GROUP BY a.item,b.item;
CREATE INDEX anchor_idx ON pair_counts(anchor);
CREATE TEMP TABLE votes AS
 SELECT p.buyer,c.item,SUM(c.n) AS weight,
        ROW_NUMBER() OVER(PARTITION BY p.buyer ORDER BY SUM(c.n) DESC,c.item) AS rank
 FROM personal p JOIN pair_counts c ON p.item=c.anchor
 WHERE p.recency<=12 GROUP BY p.buyer,c.item;
CREATE UNIQUE INDEX vote_idx ON votes(buyer,item);
CREATE TEMP TABLE popular AS
 SELECT item,ROW_NUMBER() OVER (ORDER BY units DESC,item) AS rank FROM catalog
 ORDER BY units DESC,item LIMIT 24;
CREATE TEMP TABLE candidates AS
 SELECT buyer,item,MIN(pos) AS pos FROM (
  SELECT buyer,item,rank AS pos FROM cohort CROSS JOIN popular
  UNION ALL SELECT buyer,item,24+recency FROM personal WHERE recency<=12
  UNION ALL SELECT buyer,item,36+rank FROM votes WHERE rank<=12
 ) GROUP BY buyer,item;
"""
_VECTORS = """
SELECT c.buyer,c.item,units,:end-last,COALESCE(p.count,0),COALESCE(v.weight,0),COALESCE(h.size,0)
 FROM candidates c JOIN catalog USING(item)
 LEFT JOIN personal p USING(buyer,item)
 LEFT JOIN votes v USING(buyer,item)
 LEFT JOIN (SELECT buyer,SUM(count) AS size FROM personal GROUP BY buyer) h USING(buyer)
 ORDER BY c.buyer,c.pos
"""
_TARGETS = """
SELECT buyer,item,MIN(day)=first FROM cohort JOIN events USING(buyer)
 WHERE day>=:end AND day<:end+7 GROUP BY buyer,item
"""


def oracle(
    db: sqlite3.Connection, end: int, limit: int
) -> tuple[list[Record], dict[int, int], list[int]]:
    if end not in (7, 14) or not 1 <= limit <= 512:
        raise ValueError("unknown cutoff or cohort limit")
    opts = {"end": end, "start": end - 7, "limit": limit}
    db.execute(_HISTORY, opts)
    db.execute("CREATE INDEX hist_idx ON hist(buyer,day,item)")
    db.execute(_COHORT, opts)
    db.executescript(_BUILD)
    queries: dict[bytes, Record] = {}
    for buyer, cold in db.execute("SELECT buyer,cold FROM cohort ORDER BY cold,seq"):
        queries[buyer] = {
            "cold": bool(cold),
            "items": [],
            "vectors": [],
            "truth": {t: set() for t in TARGETS},
        }
    for buyer, item, *features in db.execute(_VECTORS, opts):
        queries[buyer]["items"].append(item)
        queries[buyer]["vectors"].append(features)
    for buyer, item, first in db.execute(_TARGETS, opts):
        truth = queries[buyer]["truth"]
        truth["all_week"].add(item)
        if first:
            truth["first_purchase_day"].add(item)
    sales = dict(db.execute("SELECT item,units FROM catalog"))
    popular = [row[0] for row in db.execute("SELECT item FROM popular ORDER BY rank")]
    for name in (
        "candidates",
        "votes",
        "popular",
        "basket",
        "pair_counts",
        "personal",
        "catalog",
        "cohort",
        "hist",
    ):
        db.execute(f"DROP TABLE temp.{name}")
    return list(queries.values()), sales, popular


def compare(queries: list[Any], expected: list[Record]) -> Record:
    if len(queries) != len(expected) or not expected:
        raise ValueError("conditional cohort mismatch")
    checks = []
    for q, row in zip(queries, expected, strict=True):
        if (q.cold, q.items, q.vectors, q.truth) != (
            row["cold"],
            row["items"],
            row["vectors"],
            row["truth"],
        ):
            raise ValueError("candidate, feature, cohort or target mismatch")
        checks.append(
            digest([q.cold, q.items, q.vectors, [sorted(q.truth[t]) for t in TARGETS]])
        )
    return {
        "queries": len(queries),
        "rows": sum(len(q.items) for q in queries),
        "query_digest": digest(checks),
        "target_counts": {t: sum(len(q.truth[t]) for q in queries) for t in TARGETS},
    }


def ranking(
    catalog: Any, queries: list[Any], expected: list[Record], api: Any
) -> Record:
    """A fixed score independently checks tie order and missed-positive denominators."""
    scores = [
        [v[2] * 10_000 + v[3] * 100 + v[0] - v[1] for v in q.vectors] for q in queries
    ]
    totals: Record = {}
    for target in TARGETS:
        measured = api.quality(catalog, queries, scores, target)
        for group in ("returning", "cold"):
            hits = total = baseline = reached = available = buyers = 0
            for row in expected:
                if row["cold"] != (group == "cold"):
                    continue
                truth = row["truth"][target]
                values = {}
                for item, (units, days, prior, together, _) in zip(
                    row["items"], row["vectors"], strict=True
                ):
                    values[item] = days - units - 100 * together - 10_000 * prior
                selected = sorted(values, key=lambda i: (values[i], i))[:12]
                hits += len(truth.intersection(selected))
                baseline += len(truth.intersection(catalog.popular[:12]))
                reached += len(truth.intersection(values))
                available += sum(i in catalog.sales for i in truth)
                buyers += 1
                total += len(truth)
            if (
                total == 0
                or measured[group]["buyers"] != buyers
                or measured[group]["absent_from_catalog"] != total - available
                or measured[group]["missed_in_catalog"] != available - reached
                or measured[group]["candidate_recall"] != reached / total
                or measured[group]["targets"] != total
                or measured[group]["hits_at_12"] != hits
                or measured[group]["recall_at_12"] != hits / total
                or measured[group]["popular_recall_at_12"] != baseline / total
            ):
                raise ValueError("ranking decision mismatch")
        totals[target] = measured
    return totals


def check(path: Path, api: Any) -> Record:
    if (
        api.FEATURES != FEATURES
        or api.TARGETS != TARGETS
        or api.DOMAIN != "hm-purchase-day/v1"
    ):
        raise ValueError("unsupported contract")
    weeks = read(path)
    db = sqlite3.connect(":memory:")
    try:
        with (
            ZipFile(path) as archive,
            archive.open("transactions_train.csv") as f,
            TextIOWrapper(f, encoding="ascii", newline="") as text,
        ):
            initialize(db, parse(text))
        counts = []
        for n, week in enumerate(weeks):
            events = db.execute(
                "SELECT buyer,day,item FROM events WHERE day BETWEEN ? AND ? ORDER BY buyer,day,item",
                (7 * n, 7 * n + 6),
            )
            original = ((k, d, i) for k in sorted(week) for d, i in sorted(week[k]))
            if any(a != b for a, b in zip(events, original, strict=True)):
                raise ValueError("transaction multiset mismatch")
            counts.append(sum(map(len, week.values())))
        folds = []
        for n, limit in enumerate((512, 256), 1):
            end = n * 7
            expected, sales, popular = oracle(db, end, limit)
            catalog = api.Catalog.build(weeks[n - 1], end)
            if sales != catalog.sales or popular != catalog.popular:
                raise ValueError("catalog mismatch")
            actual = api.queries(catalog, weeks[n - 1], weeks[n], limit)
            folds.append(
                {
                    "cutoff": (START + timedelta(days=end)).isoformat(),
                    "catalog": len(sales),
                    **compare(actual, expected),
                    "diagnostic": ranking(catalog, actual, expected, api),
                }
            )
        return {
            "source_sha256": ARCHIVE_SHA256,
            "sqlite": sqlite3.sqlite_version,
            "transactions": counts,
            "diagnostic_score": "10000*prior_units + 100*cobasket + units - days_since_sale",
            "matched": True,
            "folds": folds,
        }
    finally:
        db.close()
