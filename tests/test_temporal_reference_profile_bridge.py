"""A verified external source must observe the same training population."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from temporal_reference import input_digest
from temporal_reference.batchscope_bridge import (
    BATCHSCOPE_SHA256,
    CONTRACT,
    LEGACY_SHA256,
    _profile,
    training_profile,
)
from temporal_reference.edge_parity import compare, observations, oracle
from temporal_reference.edge_study import FIT_END
from temporal_reference.edges import CUTS, DAY, build_edges, pinned_csv


class ProfileBridgeTests(unittest.TestCase):
    def test_wrong_source_refused_before_import(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "batchscope.py"
            path.write_text("raise RuntimeError('do not run')")
            with patch("subprocess.run") as execute:
                with self.assertRaisesRegex(ValueError, "unreviewed"):
                    _profile(path, [], 0, [])
                execute.assert_not_called()

    def test_pending_labels_and_future_rows_never_sent(self):
        cutoff = 10 * DAY
        text = f"1,2,1,0\n2,3,-1,{cutoff}\n3,4,1,{cutoff + 1}"
        snapshot = build_edges(
            text.splitlines(), train_cutoff=cutoff, evaluation_cutoff=cutoff + 1
        )
        fake = {
            "report": {"n": 1, "entropy": {"1970": 0}},
            "counters": {"pending": 1, "train_eligible": 1},
        }
        with (
            patch(
                "temporal_reference.batchscope_bridge._profile",
                return_value=(fake, BATCHSCOPE_SHA256),
            ) as audit,
            self.assertRaisesRegex(ValueError, "two years"),
        ):
            training_profile(Path("dummy"), text, snapshot, cutoff)
        rows = audit.call_args.args[1]
        self.assertEqual([row["id"] for row in rows], ["1/2", "2/3"])
        self.assertIsNone(rows[1]["label"])
        self.assertIsNone(rows[1]["label_time"])
        self.assertNotIn("target", rows[1])

    def test_two_implementations_and_negative_controls(self):
        text = f"1,2,-2,0\n1,2,-2,0\n2,1,2,{11 * DAY}\n1,3,-1,{20 * DAY}"
        actual = build_edges(
            reversed(text.splitlines()),
            train_cutoff=10 * DAY,
            evaluation_cutoff=20 * DAY,
        )
        expected = oracle(text, 10 * DAY, 20 * DAY)
        self.assertEqual(compare(actual, expected)["evaluation"]["pending"], 1)
        actual["evaluation"][-1]["label"] = 0
        with self.assertRaisesRegex(ValueError, "mismatch"):
            compare(actual, expected)
        with self.assertRaisesRegex(ValueError, "conflicting pair"):
            observations(text + "\n1,2,1,0", 20 * DAY)

    @unittest.skipUnless(
        os.getenv("BATCHSCOPE_SOURCE") and os.getenv("EDGE_SNAP_GZ"),
        "optional external audit",
    )
    def test_real_script_and_pinned_snap(self):
        csv = pinned_csv(Path(os.environ["EDGE_SNAP_GZ"]))
        first = build_edges(
            csv.splitlines(), train_cutoff=FIT_END, evaluation_cutoff=CUTS[0]
        )
        result = training_profile(
            Path(os.environ["BATCHSCOPE_SOURCE"]), csv, first, FIT_END
        )
        self.assertEqual(result["batchscope"]["fit_rows"], 18135)
        self.assertEqual(result["batchscope"]["pending"], 77)

    def test_recomputed_snapshot_cannot_substitute_fit_values(self):
        cutoff = 10 * DAY
        text = f"1,2,-1,0\n2,3,1,{cutoff}\n3,4,1,{cutoff + 1}"
        for new in [
            {"label": 0},
            {"label": True},
            {"label_revision": 2},
            {"prediction_time": "1970-01-01T00:00:01Z"},
            {"label_time": None},
            {"case_id": "2/3"},
        ]:
            snap = build_edges(
                text.splitlines(), train_cutoff=cutoff, evaluation_cutoff=cutoff + 1
            )
            snap["train"][0].update(new)
            snap["input_digest"] = input_digest(snap)
            with self.subTest(new=new), patch("subprocess.run") as execute:
                with self.assertRaisesRegex(ValueError, "clocks or sign mismatch"):
                    training_profile(Path("dummy"), text, snap, cutoff)
                execute.assert_not_called()

    def test_wrong_cutoff_and_duplicate_cases(self):
        cutoff = 10 * DAY
        text = f"1,2,-1,0\n2,3,1,0\n3,4,1,{cutoff + 1}"
        snap = build_edges(
            text.splitlines(), train_cutoff=cutoff, evaluation_cutoff=cutoff + 1
        )
        with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
            training_profile(Path("dummy"), text, snap, cutoff + 1)
        snap["train"][1] = snap["train"][0]
        with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
            training_profile(Path("dummy"), text, snap, cutoff)
        snap["input_digest"] = input_digest(snap)
        with self.assertRaisesRegex(ValueError, "population mismatch"):
            training_profile(Path("dummy"), text, snap, cutoff)

    def test_wrong_pending_count_refused(self):
        cutoff = 10 * DAY
        text = f"1,2,-1,0\n2,3,1,{cutoff}\n3,4,1,{cutoff + 1}"
        snap = build_edges(
            text.splitlines(), train_cutoff=cutoff, evaluation_cutoff=cutoff + 1
        )
        fake = {
            "report": {"n": 1, "entropy": {"1970": 0}},
            "counters": {"train_eligible": 1},
        }
        with (
            patch(
                "temporal_reference.batchscope_bridge._profile",
                return_value=(fake, BATCHSCOPE_SHA256),
            ),
            self.assertRaisesRegex(ValueError, "population mismatch"),
        ):
            training_profile(Path("dummy"), text, snap, cutoff)

    @unittest.skipUnless(os.getenv("BATCHSCOPE_SOURCE"), "optional reviewed script")
    def test_relocated_copy_and_unrelated_neighbor(self):
        from temporal_reference.batchscope_bridge import check, source_identity

        source = Path(os.environ["BATCHSCOPE_SOURCE"])
        pin = source_identity(source)
        with tempfile.TemporaryDirectory(prefix="independent checkout ") as folder:
            copy = Path(folder) / "renamed.py"
            copy.write_bytes(source.read_bytes())
            (copy.parent / "batchscope.py").write_text(
                "raise RuntimeError('unexpected neighbor')"
            )
            result = check(copy)["batchscope"]
            self.assertEqual(result["sha256"], pin)
            self.assertIn(pin, (BATCHSCOPE_SHA256, LEGACY_SHA256))
            self.assertEqual(
                result["contract"], CONTRACT if pin == BATCHSCOPE_SHA256 else "legacy"
            )
            self.assertEqual(result["category_support"], {"1970": 60, "1971": 60})
            self.assertEqual(result["pending"], 1)
            copy.write_bytes(copy.read_bytes() + b"\n")
            with (
                self.assertRaisesRegex(ValueError, "unreviewed"),
                patch("subprocess.run") as run,
            ):
                check(copy)
            run.assert_not_called()
