"""Optional local integration and dependency-free evidence integrity checks."""

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from temporal_reference.paper_qa import GOLD, verify
from temporal_reference.paper_replay import Library, chunks, run
from temporal_reference.paper_sources import ARTICLES, load
from temporal_reference.research import Document, EvidenceIndex


class PaperReplayTests(unittest.TestCase):
    def test_bad_source_refused_before_parsing(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / (ARTICLES[0].suffix + ".xml")).write_text("<changed/>")
            with patch("temporal_reference.paper_sources.fromstring") as parse:
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    load(Path(folder), 1)
                parse.assert_not_called()

    def test_only_exact_upgrade_safe_offsets(self):
        docs = [Document("local", 2, "CC0-1.0", "αβγ\nTrust − 1")]
        index = EvidenceIndex(docs)
        ref = chunks(docs)[1]
        self.assertEqual(ref.start, 4)
        self.assertEqual(verify(index, ref, 6, 7), "−")
        for changed in (
            replace(ref, revision=1),
            replace(ref, start=1),
            replace(ref, document_digest="wrong"),
        ):
            with self.assertRaises(ValueError):
                verify(index, changed, 6, 7)
        for start, stop in ((-1, 1), (True, 3), (0, 10), (2, 2)):
            with self.assertRaises(ValueError):
                verify(index, ref, start, stop)

    @unittest.skipUnless(os.getenv("PLOS_HOME"), "optional licensed corpus and Qdrant")
    def test_real_qdrant_restoration_and_corrupt_manifest(self):
        source = Path(os.environ["PLOS_HOME"])
        qa = Path(os.environ["QA_HOME"]) if os.getenv("QA_HOME") else None
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder)
            report = run(source, db, qa)
            self.assertTrue(report["stale_refused"])
            self.assertTrue(report["rollback_verified"])
            self.assertEqual(report["active"]["chunks"], 22)
            self.assertEqual(report["active"]["document_recall"]["qdrant"]["at_3"], 1)
            if qa:
                result = report["extraction"]
                self.assertEqual(result["count"], len(GOLD))
                self.assertEqual(result["schema_failures"], 0)
                self.assertGreater(result["verified_spans"], 0)
                docs, _ = load(source, 2)
                by_doi = {doc.name: doc for doc in docs}
                for case, (*_, expected) in zip(result["cases"], GOLD, strict=True):
                    if case["status"] == "exact":
                        self.assertIsNotNone(expected)
                        text = by_doi[case["chunk"]["document"]].text
                        self.assertEqual(text[case["start"] : case["stop"]], expected)
                    else:
                        self.assertNotIn("answer_digest", case)
            prior = Library(source, db, 1)
            (db / (prior.name + ".json")).write_text("{}")
            with self.assertRaisesRegex(ValueError, "modified"):
                prior.publish(rebuild=False)
            self.assertEqual((db / "active").read_text(), report["active"]["namespace"])
