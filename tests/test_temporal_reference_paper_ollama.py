"""Dependency-free checks for local structured extraction and matched evaluation."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from temporal_reference import paper_ollama as reader
from temporal_reference.paper_ollama_compare import compare
from temporal_reference.paper_replay import chunks
from temporal_reference.records import digest
from temporal_reference.research import Document, EvidenceIndex


class OllamaTests(unittest.TestCase):
    def setUp(self):
        docs = [Document("sample", 2, "CC0-1.0", "Intro\nβ ∼ 8%")]
        self.ref = chunks(docs)[1]
        self.index = EvidenceIndex(docs)

    def classify(self, raw, expected="∼ 8%", reason="stop"):
        return reader.classify(
            self.index, self.ref, {"response": raw, "done_reason": reason}, expected
        )

    def test_exact_unicode_and_revision(self):
        raw = '{"quote":"∼ 8%"}'
        self.assertEqual(
            self.classify(raw),
            {
                "start": 8,
                "stop": 12,
                "answer_digest": digest("∼ 8%"),
                "status": "exact",
            },
        )
        self.ref = replace(self.ref, revision=1)
        with self.assertRaises(ValueError):
            self.classify(raw)

    def test_quarantine(self):
        for raw, status in [
            ('{"quote":""}', "abstain"),
            ('{"quote":"~ 8%"}', "not_in_source"),
            ('{"quote":"β"}', "inexact"),
            ('{"quote":"∼ 8%","quote":"β"}', "invalid"),
            ('{"quote":8}', "invalid"),
            ("[]", "invalid"),
        ]:
            self.assertEqual(self.classify(raw), {"status": status})
        self.assertEqual(
            self.classify('{"quote":"β"}', None), {"status": "unsupported"}
        )
        self.assertEqual(
            self.classify('{"quote":"∼ 8%"}', reason="length"), {"status": "invalid"}
        )

    def test_question_only_and_pinned_model(self):
        body = reader.prompt("Which?", "passage")
        self.assertEqual(
            json.loads(body["prompt"]), {"question": "Which?", "passage": "passage"}
        )
        self.assertFalse(body["stream"])
        tag = {"name": reader.MODEL, "digest": reader.PIN}
        with patch.object(reader, "request") as call:
            for models in ([], [tag, tag], [dict(tag, digest="bad")]):
                call.return_value = {"models": models}
                with self.assertRaises(ValueError):
                    reader.pinned(11434)
            call.return_value = {"models": [tag]}
            reader.pinned(11434)

    def test_no_redirect_or_proxy(self):
        with patch.object(reader, "HTTPConnection") as http:
            conn = http.return_value
            conn.getresponse.return_value.status = 302
            with self.assertRaises(ValueError):
                reader.request(11434, "/api/tags")
            http.assert_called_once_with("127.0.0.1", 11434, timeout=90)
            conn.request.assert_called_once()
            conn.close.assert_called_once()

    @unittest.skipUnless(
        os.getenv("PLOS_HOME")
        and os.getenv("ONNX_STUDY")
        and os.getenv("OLLAMA_REPORT"),
        "optional local reports",
    )
    def test_pair_and_recheck_both_reports(self):
        source = Path(os.environ["PLOS_HOME"])
        baseline = json.loads(Path(os.environ["ONNX_STUDY"]).read_bytes())["extraction"]
        report = json.loads(Path(os.environ["OLLAMA_REPORT"]).read_bytes())
        checked = compare(source, baseline, report)
        self.assertEqual(sum(checked["exact_overlap"].values()), len(reader.GOLD))
        self.assertEqual(checked["ollama"]["reconstructed"], report["verified_spans"])
        exact = next(c for c in report["cases"] if c["status"] == "exact")
        with patch.dict(exact, {"start": exact["stop"]}), self.assertRaises(ValueError):
            compare(source, baseline, report)
        with (
            patch.dict(baseline["cases"][0], {"question_digest": "changed"}),
            self.assertRaises(ValueError),
        ):
            compare(source, baseline, report)

    @unittest.skipUnless(os.getenv("PLOS_HOME"), "requires pinned CC BY corpus")
    def test_quote_alone_does_not_choose_a_context(self):
        docs, _ = reader.load(Path(os.environ["PLOS_HOME"]), 2)
        ref = [r for r in chunks(docs) if r.document.endswith(".0311133")][2]
        _, _, field, question, expected = reader.GOLD[20]
        result = reader.classify(
            EvidenceIndex(docs),
            ref,
            {"response": '{"quote":"28%"}', "done_reason": "stop"},
            expected,
            key=reader.question_id(field, question, ref),
        )
        self.assertEqual(result, {"status": "ambiguous"})

    @unittest.skipUnless(
        os.getenv("PLOS_HOME")
        and os.getenv("ONNX_STUDY")
        and os.getenv("OLLAMA_REPORT"),
        "optional local reports",
    )
    def test_shift_to_same_text_is_detected(self):
        source = Path(os.environ["PLOS_HOME"])
        onnx = json.loads(Path(os.environ["ONNX_STUDY"]).read_bytes())["extraction"]
        report = json.loads(Path(os.environ["OLLAMA_REPORT"]).read_bytes())
        summary = compare(source, onnx, report)
        self.assertEqual(summary["onnx"]["citation_exact"], 9)
        self.assertEqual(summary["ollama"]["citation_exact"], 5)
        self.assertEqual(summary["ollama"]["ambiguous_quotes"], 1)
        self.assertEqual(summary["citation_policy"], reader.CITATION_POLICY)
        # Text and its checksum are unchanged at the other percentage.
        with (
            patch.dict(onnx["cases"][20], {"start": 2621, "stop": 2624}),
            self.assertRaisesRegex(ValueError, "unsupported citation location"),
        ):
            compare(source, onnx, report)
        with (
            patch.dict(report, {"citation_policy": "other"}),
            self.assertRaisesRegex(ValueError, "wrong inputs"),
        ):
            compare(source, onnx, report)
