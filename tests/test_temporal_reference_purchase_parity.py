"""The opt-in test binds the reference contract to the platform retriever."""

from __future__ import annotations

import json
import os
import sqlite3
import unittest
from contextlib import closing
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from temporal_reference.purchase_parity import (
    START,
    check,
    compare,
    initialize,
    oracle,
    parse,
)
from temporal_reference.records import Record


def fixture(last_item: int = 12) -> list[tuple[int, bytes, int]]:
    return [
        (5, b"a", 3),
        (6, b"a", 1),
        (6, b"a", 1),
        (6, b"a", 2),
        (6, b"b", 2),
        (7, b"a", 2),
        (7, b"a", last_item),
        (8, b"a", 3),
        (12, b"x", 8),
    ]


def query(
    events: list[tuple[int, bytes, int]],
) -> tuple[list[Record], dict[int, int], list[int]]:
    with closing(sqlite3.connect(":memory:")) as db:
        initialize(db, events)
        return oracle(db, 7, 5)


class PurchaseParity(unittest.TestCase):
    def test_candidate_features_ignore_changed_suffix(self) -> None:
        rows, sales, popular = query(fixture())
        self.assertEqual(sales, {1: 2, 2: 2, 3: 1})
        self.assertEqual(popular, [1, 2, 3])
        self.assertEqual(
            rows[0]["vectors"], [[2, 1, 2, 1, 4], [2, 1, 1, 1, 4], [1, 2, 1, 0, 4]]
        )
        self.assertEqual(
            rows[1]["vectors"], [[2, 1, 0, 0, 0], [2, 1, 0, 0, 0], [1, 2, 0, 0, 0]]
        )
        self.assertEqual(
            rows[0]["truth"], {"first_purchase_day": {2, 12}, "all_week": {2, 3, 12}}
        )
        self.assertEqual(rows[1]["truth"]["all_week"], {8})
        self.assertEqual(query(fixture()[::-1]), (rows, sales, popular))
        changed, _, _ = query(fixture(99))
        self.assertNotEqual(changed[0]["truth"], rows[0]["truth"])
        for old, new in zip(rows, changed, strict=True):
            self.assertEqual(old["vectors"], new["vectors"])
            self.assertEqual(old["items"], new["items"])

    def test_numerical_mismatch_and_wrong_label_refused(self) -> None:
        rows, _, _ = query(fixture())
        for field in ("vectors", "truth", "items", "cold"):
            actual = [SimpleNamespace(**deepcopy(r)) for r in rows]
            compare(actual, rows)
            setattr(actual[0], field, None)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                compare(actual, rows)

    def test_day_boundary_requires_next_day(self) -> None:
        header = "t_dat,customer_id,article_id,price,sales_channel_id"
        lines = [
            f"{START + timedelta(days=i)},{'a' * 64},0000000001,1.0,1"
            for i in range(22)
        ]
        self.assertEqual(len(list(parse([header, *lines]))), 21)
        for records in (lines[:-1], lines[1:], lines[::-1]):
            with self.assertRaises(ValueError):
                list(parse([header, *records]))

    @unittest.skipUnless(
        os.getenv("HM_PARITY_ZIP"), "optional local H&M archive and platform checkout"
    )
    def test_platform_against_sqlite(self) -> None:
        from mle_platform.projects.purchase_days import retrieval

        result = check(Path(os.environ["HM_PARITY_ZIP"]), retrieval)
        self.assertEqual(result["transactions"], [303872, 407900, 271819])
        self.assertEqual([r["rows"] for r in result["folds"]], [30638, 15502])
        self.assertEqual([r["queries"] for r in result["folds"]], [1024, 512])
        if report := os.getenv("HM_PARITY_REPORT"):
            with Path(report).open("x", encoding="utf-8") as f:
                json.dump(result, f, indent=2, allow_nan=False)
                f.write("\n")
