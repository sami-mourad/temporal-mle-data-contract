"""Independent domain fixtures. These tests require no external dataset."""

import math
import unittest
from dataclasses import replace

from temporal_reference import demo_snapshot, input_digest, shadow_evaluation
from temporal_reference.domains import (
    ALERT,
    GAS,
    Catalog,
    DomainContract,
    split_session,
)
from temporal_reference.gas import Metrics, Reading, read_batch, replay
from temporal_reference.sign import audit_sign


class DomainTest(unittest.TestCase):
    def test_cross_domain_and_new_domain(self):
        with self.assertRaises(ValueError):
            GAS.require(ALERT)
        extra = DomainContract("temperature/v1", "day", "utc", "binary", (0, 1))
        extra.check_label(0)
        with self.assertRaises(ValueError):
            extra.check_label(2)

    def test_signed_replay_and_conflict(self):
        records = ["9,2,-1,100", "10,2,5,200"]
        self.assertEqual(audit_sign(records), audit_sign(reversed(records + records)))
        self.assertEqual(audit_sign(records)["negative"], 1)
        for bad in ("9,2,1,100", "3,5,11,250", "8,2,4,nan"):
            with self.assertRaises(ValueError):
                audit_sign([*records, bad])

    def test_session_causality_and_catalog(self):
        row = {
            "session": 1,
            "events": [
                {"aid": 1, "type": "clicks", "ts": 100},
                {"aid": 2, "type": "clicks", "ts": 200},
                {"aid": 3, "type": "orders", "ts": 200},
            ],
        }
        prefix, targets = split_session(row, 200)
        self.assertEqual(prefix["events"], [(100, 1, "clicks")])
        catalog = Catalog(frozenset({1, 2}), 90, "v1", "e1", "b1", "i1")
        result = catalog.score(prefix, targets, [2, 1], 1, observed=catalog)
        self.assertEqual(result["clicks"]["recall"], 1)
        self.assertEqual(result["orders"]["cold"], 1)
        self.assertIsNone(result["carts"]["recall"])
        self.assertEqual(
            catalog.negatives(prefix, targets["clicks"], 1, split="train"), [1]
        )
        with self.assertRaises(ValueError):
            catalog.negatives(prefix, targets["clicks"], 1, split="test")
        with self.assertRaises(ValueError):
            catalog.score(
                prefix, targets, [1], 1, observed=replace(catalog, backbone="b2")
            )
        with self.assertRaises(ValueError):
            replace(catalog, as_of_ms=200).negatives(prefix, set(), 1, split="train")

    def test_concentration_is_never_a_feature(self):
        suffix = " ".join(f"{i}:0.3" for i in range(1, 129))
        row = f"1;20 {suffix}"
        self.assertEqual(list(read_batch([row])), list(read_batch([f"1;200 {suffix}"])))
        for bad in (
            "1;20",
            f"0;20 {suffix}",
            row.replace("1:0.3", "1:nan"),
            row.replace("2:0.3", "1:0.3"),
        ):
            with self.assertRaises(ValueError):
                list(read_batch([bad]))

    def test_multiclass_conventions(self):
        metrics = Metrics()
        metrics.add(1, [0.0] * 6)
        self.assertAlmostEqual(metrics.report()["log_loss"], math.log(6))
        self.assertAlmostEqual(metrics.report()["brier_sum"], 5 / 6)
        self.assertAlmostEqual(metrics.report()["ece_10"], 5 / 6)
        with self.assertRaises(ValueError):
            Metrics().report()

    def test_label_updates_only_after_batch_closes(self):
        first = [Reading(i, (float(i),) * 128) for i in range(1, 7)] * 10
        next_batch = first[:6]
        changed = [replace(r, gas=1) for r in next_batch]
        replay_a = replay([first, next_batch, next_batch])
        replay_b = replay([first, changed, next_batch])
        self.assertEqual(
            replay_a["stages"][0]["retained"], replay_b["stages"][0]["retained"]
        )
        self.assertNotEqual(
            replay_a["stages"][1]["retained"]["refit"],
            replay_b["stages"][1]["retained"]["refit"],
        )
        with self.assertRaises(ValueError):
            replay([first, [], next_batch])
        with self.assertRaises(ValueError):
            replay([first, [replace(next_batch[0], gas=True)]])

    def test_matched_trials_no_evaluation_feedback(self):
        data = demo_snapshot()
        result = shadow_evaluation(data)
        self.assertEqual(result["resolved"], 12)
        self.assertEqual(result["pending"], 4)
        self.assertEqual(result["trials_per_arm"], 1)
        self.assertEqual(
            result["metrics"]["baseline"], result["metrics"]["profile_guided"]
        )
        data["outcomes"].clear()
        self.assertEqual(shadow_evaluation(data), result)
        data["proposal"]["formula"] = "arbitrary"
        data["input_digest"] = input_digest(data)
        with self.assertRaises(ValueError):
            shadow_evaluation(data)
