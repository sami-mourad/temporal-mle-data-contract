"""Only a change to the eligible training projection can authorize new training."""

from __future__ import annotations

import unittest

from temporal_reference.edges import build_edges
from temporal_reference.training import training_revision


class TestTraining(unittest.TestCase):
    def test_equal_projections_and_changed_target(self) -> None:
        rows = ["1,2,1,1", "2,3,-1,2", "2,4,1,1000001"]
        before = build_edges(rows, train_cutoff=900000, evaluation_cutoff=1000002)
        after = build_edges(rows, train_cutoff=900001, evaluation_cutoff=1800000)
        original = training_revision(before, "pairs", "sign")["content"]
        self.assertNotEqual(before["input_digest"], after["input_digest"])
        after["train"].reverse()
        self.assertEqual(original, training_revision(after, "pairs", "sign")["content"])
        self.assertNotEqual(
            original, training_revision(after, "pairs", "other")["content"]
        )
        after["train"][0]["label"] ^= 1
        self.assertNotEqual(
            original, training_revision(after, "pairs", "sign")["content"]
        )
        after["train"][0]["label"] = None
        with self.assertRaisesRegex(ValueError, "pending"):
            training_revision(after, "pairs", "sign")
