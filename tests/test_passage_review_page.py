"""Check the blind page and the original temporal_reference participant contract."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from temporal_reference import paper_reviewer
from temporal_reference.records import digest

TOOL = Path(__file__).parents[1] / "tools" / "passage_review.py"
spec = spec_from_file_location("passage_review", TOOL)
assert spec and spec.loader
page = module_from_spec(spec)
spec.loader.exec_module(page)


class ParticipantPageTests(unittest.TestCase):
    def test_fields_and_safe_embedded_json(self):
        fake = {
            "id": "a",
            "field": "private",
            "text": "A🟢π</script>",
            "citation": {"document": "test", "start": 15, "stop": 27},
            "question": "Which letter?",
            "expected": "hidden",
            "prediction": "excluded",
        }
        issued = {"questions": [fake]}
        encoded = page.participant_data(issued, [])
        for secret in ("private", "hidden", "excluded", "</script>"):
            self.assertNotIn(secret, encoded)
        item = json.loads(encoded)["items"][0]
        self.assertEqual(set(item), {"id", "text", "prompt", "offset", "doi"})
        self.assertEqual(item["text"], fake["text"])
        self.assertEqual(item["offset"], 15)

    @unittest.skipUnless(os.getenv("PLOS_HOME"), "needs the verified XML collection")
    def test_packet_origin_complete_and_reviewable(self):
        folder = Path(os.environ["PLOS_HOME"])
        issued = paper_reviewer.packet(folder)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "issued.json"
            source.write_text(json.dumps(issued))
            html = page.render(folder, source)
            source.write_text("{}")
            with self.assertRaisesRegex(ValueError, "issued packet"):
                page.render(folder, source)
        data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
        self.assertEqual(data["packet"], digest(issued))
        self.assertEqual(len(data["sources"]), 5)
        self.assertEqual(len(data["items"]), 22)
        self.assertEqual(
            {s["doi"] for s in data["sources"]}, {q["doi"] for q in data["items"]}
        )
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("@@PACKET@@", html)
        response = dict(
            study="passage-response/v1",
            packet=data["packet"],
            answers=[
                dict(id=q["id"], choice="unsure", start=None, stop=None, seconds=1)
                for q in data["items"]
            ],
        )
        self.assertEqual(
            paper_reviewer.assess(folder, response)["counts"], {"uncertain": 22}
        )


if __name__ == "__main__":
    unittest.main()
