"""Dependency-free conformance checks for the raw input to the release demo."""

import json
import random
import unittest
from hashlib import sha256
from io import StringIO

from temporal_reference import (
    build_snapshot,
    demo_records,
    demo_snapshot,
    input_digest,
    load_snapshot,
    sampled_rows,
)
from temporal_reference.snapshot import read_records


def fixture():
    return list(demo_records())


def first(rows, kind):
    return next(row for row in rows if row["kind"] == kind)


class ReferenceTest(unittest.TestCase):
    def test_full_loop_shape_and_as_known_input(self):
        result = demo_snapshot()
        self.assertEqual(result["input_digest"], input_digest(result))
        self.assertEqual(result["feature_names"], ["signal_rate", "event_count"])
        self.assertEqual(len(result["train"]), 32)
        self.assertEqual(len(result["evaluation"]), 16)
        self.assertEqual(len(result["outcomes"]), 4)
        self.assertEqual(
            [r["label"] for r in result["evaluation"]], [0, 1] * 6 + [None] * 4
        )
        for row in result["train"]:
            self.assertLessEqual(row["label_time"], result["train_cutoff"])
            self.assertEqual(row["vector"][0], row["label"])
        self.assertEqual(
            {r["case_id"] for r in result["outcomes"]},
            {r["case_id"] for r in result["evaluation"] if r["label"] is None},
        )
        result["outcomes"][0]["label"] ^= 1
        self.assertEqual(result["input_digest"], input_digest(result))
        result["train"][0]["vector"][0] += 1
        self.assertNotEqual(result["input_digest"], input_digest(result))

    def test_replay_or_conflict(self):
        rows = fixture()
        event = first(rows, "event")
        rows.append(dict(event, attempt="retry"))
        self.assertEqual(build_snapshot(rows), demo_snapshot())
        rows[-1]["signal"] ^= 1
        with self.assertRaisesRegex(ValueError, "conflict"):
            build_snapshot(rows)

    def test_clock_normalization_and_malformed_inputs(self):
        rows = fixture()
        row = first(rows, "event")
        row["observed_time"] = row["observed_time"].replace("Z", "+00:00")
        self.assertEqual(build_snapshot(rows), demo_snapshot())
        for field, bad in (
            ("event_time", float("nan")),
            ("observed_time", None),
            ("event_time", "2026-01-01T05:00:00+00:99"),
            ("observed_time", "2026-01-01 00:00:00"),
            ("revision", True),
            ("signal", float("inf")),
            ("signal", True),
            ("signal", 2),
            ("entity", ""),
        ):
            with (
                self.subTest(field=field, value=bad),
                self.assertRaisesRegex(ValueError, field),
            ):
                test = fixture()
                first(test, "event")[field] = bad
                build_snapshot(test)

    def test_labels_missing_at_train_cut_are_excluded(self):
        rows = fixture()
        first(rows, "label")["label_time"] = rows[0]["evaluation_cutoff"]
        snapshot = build_snapshot(rows)
        self.assertEqual(snapshot["audit"]["pending_train"], 1)
        self.assertEqual(len(snapshot["train"]), 31)
        self.assertEqual(snapshot["profile"]["rows"], 31)

    def test_orphan(self):
        for kind, key in (("event", "entity"), ("label", "case_id")):
            rows = fixture()
            first(rows, kind)[key] = "absent"
            with self.assertRaisesRegex(ValueError, "orphan"):
                build_snapshot(rows)

    def test_sampling_is_independent_of_iteration_order(self):
        rows = fixture()
        before = demo_snapshot()
        cases = before["train"] + before["evaluation"]
        # Independent row-by-row sampling oracle for the fixed time split.
        expected = []
        for case in cases:
            train = case["prediction_time"] <= before["train_cutoff"]
            p = 0.25 if train and case["label"] == 0 else 1.0
            key = "sample-v1|" + case["case_id"]
            if int(sha256(key.encode()).hexdigest()[:16], 16) < p * 2**64:
                expected.append(
                    dict(case, weight=1.0 / p, split="train" if train else "evaluation")
                )
        for size in (1, 7, 64):
            tail = rows[1:]
            random.Random(size).shuffle(tail)
            chunks = [tail[i : i + size] for i in range(0, len(tail), size)]
            actual = build_snapshot([rows[0], *(r for c in chunks for r in c)])
            self.assertEqual(actual, before)
            self.assertEqual(list(sampled_rows(actual, keep=0.25)), expected)
        self.assertEqual(len(list(sampled_rows(before))), len(cases))
        for bad in (0, True, 1.01, float("nan"), float("inf"), 1e-320):
            with self.assertRaises(ValueError):
                list(sampled_rows(before, keep=bad))

    def test_jsonl_round_trip(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in fixture()))
            self.assertEqual(load_snapshot(path), demo_snapshot())
        for bad in ('{"id":1,"id":2}', '{"a":NaN}', "[]", "{}\n{"):
            with self.assertRaisesRegex(ValueError, "line"):
                list(read_records(StringIO(bad)))

    def test_off_grid_boundaries_ties_and_cancellations(self):
        rows = fixture()
        event = first(rows, "event")
        anchor = first(rows, "case")["prediction_time"]
        start = rows[0]["history_start"]
        rows.extend(
            [
                dict(event, event_id="exactly-on-left", event_time=start, signal=1),
                dict(event, event_id="tied", signal=1),
                dict(
                    event,
                    event_id="exactly-on-right",
                    event_time=anchor,
                    observed_time=anchor,
                    signal=1,
                ),
            ]
        )
        self.assertEqual(build_snapshot(rows)["train"][0]["vector"], [2 / 3, 3.0])
        rows.append(dict(event, revision=2, cancelled=True))
        self.assertEqual(build_snapshot(rows)["train"][0]["vector"], [1.0, 2.0])
        rows[0]["history_start"] = event["event_time"]
        with self.assertRaisesRegex(ValueError, "insufficient history"):
            build_snapshot(rows)

    def test_revision_order_and_late_backfill(self):
        rows = fixture()
        event = first(rows, "event")
        other = dict(event, event_id="unchanged", signal=1)
        rows.append(other)
        baseline = build_snapshot(rows)
        self.assertEqual(baseline["train"][0]["vector"], [0.5, 2.0])
        # The correction moves a reading out of the window. Never resurrect v1.
        correction = dict(event, revision=2, event_time="2025-12-31T23:59:59Z")
        rows.insert(1, correction)
        corrected = build_snapshot(rows)
        self.assertEqual(corrected["train"][0]["vector"], [1.0, 1.0])
        self.assertNotEqual(corrected["input_digest"], baseline["input_digest"])
        correction["observed_time"] = "2026-01-10T00:00:00Z"
        rows.append(
            dict(correction, event_id="late-backfill", event_time=event["event_time"])
        )
        self.assertEqual(build_snapshot(rows), baseline)
        correction["observed_time"] = "2026-01-01T01:07:01Z"
        self.assertEqual(build_snapshot(rows)["train"][0]["vector"], [0.5, 2.0])

    def test_empty_window_and_unsupported_clocks(self):
        rows = fixture()
        first(rows, "event")["cancelled"] = True
        with self.assertRaisesRegex(ValueError, "empty window"):
            build_snapshot(rows)
        rows = fixture()
        first(rows, "label")["label_time"] = rows[0]["history_start"]
        with self.assertRaisesRegex(ValueError, "label_time"):
            build_snapshot(rows)
        rows = fixture()
        rows[0]["evaluation_cutoff"] = rows[0]["train_cutoff"]
        with self.assertRaisesRegex(ValueError, "cutoffs"):
            build_snapshot(rows)

    def test_tied_cases_and_later_adjudication(self):
        rows = fixture()
        case = first(rows, "case")
        label = first(rows, "label")
        rows += [
            dict(case, case_id="alert-00-b"),
            dict(label, case_id="alert-00-b"),
            dict(label, revision=2, label=1),
        ]
        snapshot = build_snapshot(rows)
        self.assertEqual(len(snapshot["train"]), 33)
        a, b = snapshot["train"][:2]
        self.assertEqual(a["prediction_time"], b["prediction_time"])
        self.assertEqual((a["label"], b["label"]), (1, 0))
        self.assertEqual(a["vector"], b["vector"])

    def test_profile_and_proposal_never_see_evaluation_rows(self):
        rows = fixture()
        reference = build_snapshot(rows)
        for row in rows:
            if row.get("event_time", "") > rows[0]["train_cutoff"]:
                row["signal"] ^= 1
            if row.get("label_time", "") > rows[0]["train_cutoff"]:
                row["label"] ^= 1
        changed = build_snapshot(rows)
        self.assertNotEqual(changed["input_digest"], reference["input_digest"])
        self.assertEqual(changed["profile"], reference["profile"])
        self.assertEqual(changed["proposal"], reference["proposal"])
        self.assertNotIn("entity-", json.dumps(changed["profile"]))

    def test_late_feedback_advances_the_known_revision_once(self):
        rows = fixture()
        future = rows[-1]
        assert future["kind"] == "label"
        rows.append(
            dict(future, revision=2, label_time="2026-01-05T00:00:00Z", label=0)
        )
        revised = build_snapshot(rows)
        self.assertEqual(revised["input_digest"], demo_snapshot()["input_digest"])
        self.assertEqual([r["revision"] for r in revised["outcomes"][-2:]], [1, 2])
        rows[-1]["revision"] = 3
        with self.assertRaisesRegex(ValueError, "ambiguous late label"):
            build_snapshot(rows)
        rows[-1].update(revision=2, label_time=future["label_time"])
        with self.assertRaisesRegex(ValueError, "ambiguous late label"):
            build_snapshot(rows)
