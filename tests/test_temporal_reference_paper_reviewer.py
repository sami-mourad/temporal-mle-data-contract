"""Exercise blind passage import independently of the local ONNX runtime."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from temporal_reference import paper_reviewer as reviewer
from temporal_reference.records import digest


class PassageReviewTests(unittest.TestCase):
    def test_offsets_and_missing_controls(self):
        question = {"id": "one", "citation": {"start": 8, "stop": 11}, "text": "AπB"}
        answer = {"id": "one", "seconds": 3, "choice": "span", "start": 9, "stop": 10}
        self.assertEqual(reviewer._read_span(question, answer), "π")
        for edit in (
            {"start": 7},
            {"start": True},
            {"stop": 12},
            {"seconds": False},
            {"seconds": float("nan")},
            {"choice": "absent"},
            {"choice": "unknown"},
        ):
            with self.assertRaises(ValueError):
                reviewer._read_span(question, {**answer, **edit})

    def test_gold_is_hidden_and_ambiguity_never_becomes_an_agreement(self):
        question = {
            "id": "one",
            "field": "model",
            "citation": {"start": 8, "stop": 11},
            "text": "AπB",
        }
        answer = {"id": "one", "seconds": 3, "choice": "span", "start": 9, "stop": 10}
        packet = {"questions": [question]}
        reply = {
            "study": "passage-response/v1",
            "packet": digest(packet),
            "answers": [answer],
        }
        with (
            patch.object(reviewer, "packet", return_value=packet),
            patch.object(reviewer, "GOLD", (("x", 0, "model", "q", "π"),)),
        ):
            self.assertEqual(
                reviewer.assess(Path("."), reply)["counts"], {"same_text": 1}
            )
            answer["start"] = 8
            self.assertEqual(
                reviewer.assess(Path("."), reply)["counts"], {"disagreement": 1}
            )
            answer.update(choice="unsure", start=None, stop=None)
            self.assertEqual(
                reviewer.assess(Path("."), reply)["counts"], {"uncertain": 1}
            )
            answer["id"] = "other"
            with self.assertRaisesRegex(ValueError, "stale"):
                reviewer.assess(Path("."), reply)
            with self.assertRaisesRegex(ValueError, "packet"):
                reviewer.assess(Path("."), {**reply, "packet": "0"})

    @unittest.skipUnless(os.getenv("PLOS_HOME"), "requires pinned CC BY corpus")
    def test_full_corpus(self):
        sources = Path(os.environ["PLOS_HOME"])
        issued = reviewer.packet(sources)
        questions = issued["questions"]
        self.assertEqual(len(questions), 22)
        self.assertTrue(
            all(
                set(q) == {"id", "field", "question", "citation", "text"}
                for q in questions
            )
        )
        responses = [
            {
                "id": q["id"],
                "choice": "unsure",
                "seconds": 1,
                "start": None,
                "stop": None,
            }
            for q in questions
        ]
        response = {
            "study": "passage-response/v1",
            "packet": digest(issued),
            "answers": responses,
        }
        self.assertEqual(
            reviewer.assess(sources, response)["counts"], {"uncertain": 22}
        )
        responses[-1] = responses[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reviewer.assess(sources, response)

    def test_unreviewed_repetition_cannot_be_located(self):
        with self.assertRaisesRegex(ValueError, "occurrence review"):
            reviewer.citation_starts("new-source", "β=2 or β=2", "β=2", 88)
        self.assertEqual(
            reviewer.citation_starts("new-source", "β=2 or β=3", "β=3", 88),
            ({95}, False),
        )

    @unittest.skipUnless(os.getenv("PLOS_HOME"), "requires pinned CC BY corpus")
    def test_identical_number_different_experiment(self):
        source = Path(os.environ["PLOS_HOME"])
        issued = reviewer.packet(source)
        answers = [
            {
                "id": q["id"],
                "choice": "unsure",
                "seconds": 1,
                "start": None,
                "stop": None,
            }
            for q in issued["questions"]
        ]
        response = {
            "study": "passage-response/v1",
            "packet": digest(issued),
            "answers": answers,
        }
        for i, value, expected in [
            (20, "28%", ["same_text", "disagreement"]),
            (2, "30 days", ["same_text", "same_text"]),
        ]:
            original = issued["questions"][i]
            text = original["text"]
            offsets = [text.index(value), text.rindex(value)]
            self.assertNotEqual(*offsets)
            for offset, status in zip(offsets, expected, strict=True):
                start = offset + original["citation"]["start"]
                answers[i].update(choice="span", start=start, stop=start + len(value))
                got = reviewer.assess(source, response)
                self.assertEqual(got["review"][i]["status"], status)
