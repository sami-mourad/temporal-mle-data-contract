"""Counterexamples for the bounded OTTO session protocol."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from temporal_reference.otto import (
    HORIZONS,
    PARTS,
    PREFIX,
    TEST_END,
    TEST_START,
    TRAIN_CATALOG_END,
    Event,
    Prefix,
    Session,
    audit,
    decode,
    fetch,
    parse,
    question,
)


class OTTOTests(unittest.TestCase):
    def test_ties_and_horizons(self) -> None:
        start = TEST_START
        cut = start + PREFIX
        events = (
            Event(start, 1, "clicks"),
            Event(cut - 1, 2, "carts"),
            Event(cut, 3, "clicks"),
            Event(cut, 4, "clicks"),
            Event(cut + 1, 5, "clicks"),
            Event(cut + 1, 3, "carts"),
            Event(cut + 2, 3, "carts"),
            Event(cut + HORIZONS["carts"], 6, "carts"),
            Event(cut + HORIZONS["orders"] - 1, 7, "orders"),
            Event(cut + HORIZONS["orders"], 8, "orders"),
        )
        result = question(Session(1, events), "test")
        assert result is not None
        prefix, truth = result
        self.assertEqual(prefix.events, events[:2])
        self.assertEqual(truth, {"clicks": {3, 4}, "carts": {3}, "orders": {7}})
        with self.assertRaisesRegex(ValueError, "prefix"):
            Prefix(1, cut, events[:3])

    def test_later_records_cannot_change_features(self) -> None:
        past = Event(TEST_START, 22, "clicks")
        left = question(
            Session(4, (past, Event(TEST_START + PREFIX, 3, "carts"))), "test"
        )
        right = question(
            Session(4, (past, Event(TEST_START + PREFIX, 44, "orders"))), "test"
        )
        assert left and right
        self.assertEqual(left[0], right[0])
        self.assertNotEqual(left[1], right[1])

    def test_training_origin_and_incomplete_window(self) -> None:
        start = TRAIN_CATALOG_END
        s = Session(1, (Event(start - 1, 5, "clicks"), Event(start, 6, "carts")))
        result = question(s, "train")
        assert result
        self.assertEqual(result[0].events, s.events[1:])
        self.assertIsNone(
            question(Session(8, (Event(TEST_END - 1, 2, "orders"),)), "test")
        )

    def test_action_clock_schema_and_partition_refusals(self) -> None:
        first = {"ts": TEST_START + 1, "aid": 2, "type": "clicks"}
        for update in (
            {"ts": TEST_START},
            {"ts": TEST_END},
            {"ts": False},
            {"type": "refund"},
            {"aid": True},
            {"extra": 1},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                parse({"session": 5, "events": [first, {**first, **update}]}, "test")
        with self.assertRaises(ValueError):
            parse({"session": 5, "events": [first, first]}, "train")

    def test_bad_compressed_bytes_or_existing_file(self) -> None:
        with self.assertRaisesRegex(ValueError, "compressed"):
            decode(b"not an archive", PARTS["test"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.jsonl"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "source bytes"):
                fetch(path.parent)
            self.assertEqual(path.read_bytes(), b"bad")

    @unittest.skipUnless(os.getenv("OTTO_SOURCE"), "optional public OTTO ranges")
    def test_real_ranges(self) -> None:
        split = audit(Path(os.environ["OTTO_SOURCE"]))["splits"]
        self.assertEqual(split["train"]["queries"], 6073)
        self.assertEqual(
            split["test"]["targets"], {"clicks": 1991, "carts": 1848, "orders": 1072}
        )
        self.assertEqual(split["test"]["sessions"], split["test"]["queries"])
