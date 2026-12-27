"""Exercise private decisions, scoring identity and changes without a model download."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from temporal_reference import paper_adjudication as study
from temporal_reference.paper_qa import AUTHORED, Benchmark, citation_starts
from temporal_reference.records import digest


class WorksheetTests(unittest.TestCase):
    def setUp(self):
        self.item = {"text": "β7xβ7", "citation": {"start": 10, "stop": 15}}
        self.span = {
            "choice": "span",
            "starts": [10, 13],
            "length": 2,
            "reason": "same evidence",
        }

    def test_unicode_occurrences(self):
        self.assertEqual(study._label(self.item, self.span), ("β7", [10, 13]))
        for bad in ([10, 11], [9], [14], [True], [10, 10], [13, 10], []):
            with self.assertRaises(ValueError):
                study._label(self.item, {**self.span, "starts": bad})
        for bad in (
            None,
            {"extra": "missing"},
            {"length": True},
            {"choice": "unsure"},
            {"choice": "absent"},
            {"reason": " "},
        ):
            with self.assertRaises(ValueError):
                study._label(self.item, None if bad is None else {**self.span, **bad})

    def test_cannot_relocate_a_reviewed_fact(self):
        review = Benchmark("fixture", (), {"q": [13]}, "policy")
        self.assertEqual(
            citation_starts("q", self.item["text"], "β7", 10, benchmark=review),
            ({13}, True),
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            citation_starts("q", "β7xβ8", "β7", 10, benchmark=review)

    def test_duplicate_key(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study._unique([("choice", "span"), ("choice", "absent")])

    def test_worksheet_must_have_responses(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            study.prepare(Path("."), [])


@unittest.skipUnless(os.getenv("PLOS_HOME"), "requires local XML")
class PinnedArticles(unittest.TestCase):
    def setUp(self):
        self.source = Path(os.environ["PLOS_HOME"])
        issued = study.packet(self.source)
        self.reply = {
            "study": "passage-response/v1",
            "packet": digest(issued),
            "answers": [
                {
                    "id": q["id"],
                    "seconds": 1,
                    "choice": "unsure",
                    "start": None,
                    "stop": None,
                }
                for q in issued["questions"]
            ],
        }
        self.private = study.prepare(self.source, [self.reply])

    def test_machine_review_never_enters_the_participant_study(self):
        reply = dict(
            self.reply,
            study="passage-machine/v1",
            answers=[
                {k: v for k, v in a.items() if k != "seconds"}
                for a in self.reply["answers"]
            ],
        )
        with self.assertRaisesRegex(ValueError, "unexpected"):
            study.assess(self.source, reply)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            study.prepare(self.source, [reply, self.reply])
        with self.assertRaisesRegex(ValueError, "schema"):
            study.prepare(self.source, [dict(reply, answers=self.reply["answers"])])
        worksheet = study.prepare(self.source, [reply])
        for q in worksheet["questions"]:
            q["decision"] = {
                "choice": "absent",
                "starts": [],
                "length": None,
                "reason": "test",
            }
        key, _ = study.freeze(self.source, worksheet)
        self.assertEqual(key["origin"], "machine-review")
        with self.assertRaisesRegex(ValueError, "cannot be attested"):
            study.freeze(self.source, worksheet, independent=True)

    def test_disagreements_preserved_and_old_responses_rechecked(self):
        reversed_reply = {**self.reply, "answers": self.reply["answers"][::-1]}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study.prepare(self.source, [self.reply, reversed_reply])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            study.freeze(self.source, self.private)
        for q in self.private["questions"]:
            q["decision"] = {
                "choice": "absent",
                "starts": [],
                "length": None,
                "reason": "fixture only",
            }
        m, key = study.freeze(self.source, self.private)
        self.assertEqual(
            (m["flagged"], m["origin"], len(m["revised"])), (22, "exercise", 17)
        )
        self.assertNotEqual(key.rows, AUTHORED.rows)
        self.assertEqual(m["parent"], digest(AUTHORED.rows))
        verified, _ = study.freeze(self.source, self.private, independent=True)
        self.assertNotEqual(m["pin"], verified["pin"])
        self.private["questions"][20]["decision"] = {
            "choice": "span",
            "starts": [2382],
            "length": 3,
            "reason": "fixture",
        }
        m2, b = study.freeze(self.source, self.private)
        self.assertNotEqual(m["pin"], m2["pin"])
        self.assertEqual(b.rows[20][-1], "28%")
        self.private["questions"][20]["flagged"] = False
        with self.assertRaisesRegex(ValueError, "worksheet"):
            study.freeze(self.source, self.private)

    @unittest.skipUnless(
        os.getenv("ONNX_STUDY") and os.getenv("OLLAMA_REPORT"),
        "optional paired model reports",
    )
    def test_reader_accounting(self):
        baseline = study.read(Path(os.environ["ONNX_STUDY"]))["extraction"]
        generated = study.read(Path(os.environ["OLLAMA_REPORT"]))
        results = study.audit(self.source, baseline, generated)
        self.assertEqual(results["onnx"]["fields"]["model"]["positive"], 4)
        self.assertEqual(
            results["ollama"]["tokens"]["prompt_tokens"], generated["prompt_tokens"]
        )
        for name in [
            "schema_failures",
            "reader_refusals",
            "generated_tokens",
            "prompt_tokens",
        ]:
            with (
                patch.dict(generated, {name: generated[name] + 1}),
                self.assertRaises(ValueError),
            ):
                study.audit(self.source, baseline, generated)
        with (
            patch.dict(generated["cases"][0], {"eval_count": False}),
            self.assertRaises(ValueError),
        ):
            study.audit(self.source, baseline, generated)
        with patch.dict(baseline, {"by_field": {}}), self.assertRaises(ValueError):
            study.audit(self.source, baseline, generated)
        with self.assertRaisesRegex(ValueError, "wrong inputs"):
            study.audit(
                self.source,
                baseline,
                generated,
                benchmark=Benchmark("fixture", AUTHORED.rows, {}, "new"),
            )
