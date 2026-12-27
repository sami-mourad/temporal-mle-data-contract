"""Offline checks for the small feature generator and the independent count audit."""

import json
import math
import unittest
from unittest.mock import patch

from temporal_reference import edge_ideation as ideas
from temporal_reference import edge_windows
from temporal_reference.edges import DAY, Edge

CHOICE = {"endpoint": "source", "measure": "negative_rate", "scales": "weekly"}


class Ideas(unittest.TestCase):
    def test_corpus_pin(self):
        self.assertEqual(
            [hit["arxiv"] for hit in ideas.papers()], list(ideas.SEARCH.values())
        )
        with (
            patch.dict(ideas.ARXIV, {"1003.2429v1": ("p.3", "different paragraph")}),
            self.assertRaisesRegex(ValueError, "corpus"),
        ):
            ideas.papers()

    def test_proposal_bound_to_prompt(self):
        inputs = {"retrieval": {"schema": ["example"]}}
        raw = {
            "response": json.dumps(CHOICE),
            "done": True,
            "done_reason": "stop",
            "model": ideas.MODEL,
            "prompt_eval_count": 5,
            "eval_count": 7,
        }
        record = ideas.proposal(inputs, raw, "0.11.11")
        ideas.verify(inputs, record)
        with self.assertRaises(ValueError):
            ideas.verify({"retrieval": {}}, record)
        for change in (
            {"status": "approved"},
            {"model_pin": "unverified"},
            {"recipe": {**CHOICE, "endpoint": "target"}},
        ):
            with self.assertRaises(ValueError):
                ideas.verify(inputs, {**record, **change})
        for text in (
            '{"endpoint":"source","endpoint":"target"}',
            json.dumps({**CHOICE, "measure": "custom"}),
            json.dumps({**CHOICE, "code": "ignored"}),
        ):
            with self.assertRaises(ValueError):
                ideas.proposal(inputs, {**raw, "response": text}, "0.11.11")

    def test_release_boundaries_permutation_and_future_labels(self):
        anchor = 100 * DAY
        query = Edge(anchor, 1, 100, 1)

        def released(target, age):
            edge = Edge(anchor, 1, target, -1)
            return edge._replace(event=2 * anchor - edge.available - age)

        prior = [
            released(i, age) for i, age in enumerate((0, 7 * DAY, 28 * DAY, -1), 1)
        ]
        cases = [*prior, query]
        result = edge_windows.windows(cases, CHOICE)
        self.assertEqual(result, edge_windows.windows(reversed(cases), CHOICE))
        self.assertEqual(result[0][query.case_id], [2 / 3, 0.0, 3 / 4, 0.0])
        revised = [*prior[:3], prior[3]._replace(rating=1), query._replace(rating=-1)]
        self.assertEqual(
            edge_windows.windows(revised, CHOICE)[0][query.case_id],
            result[0][query.case_id],
        )
        support = edge_windows.windows(cases, {**CHOICE, "measure": "log_support"})
        self.assertEqual(support[0][query.case_id], [math.log1p(1), math.log1p(2)])
        cold = edge_windows.windows(cases, {**CHOICE, "endpoint": "target"})
        self.assertEqual(cold[0][query.case_id], [0.5, 1.0, 0.5, 1.0])
        with (
            patch.object(edge_windows, "_direct", return_value=((1, 0), (0, 0))),
            self.assertRaisesRegex(ValueError, "partition"),
        ):
            edge_windows.windows(cases, CHOICE)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            edge_windows.windows([query, query], CHOICE)
