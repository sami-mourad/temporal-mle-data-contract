"""Slow independent checks of delayed, tied directed-edge histories."""

import hashlib
import math
import random
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from temporal_reference.edges import DAY, build_edges, load_edges
from temporal_reference.sign import audit_sign
from temporal_reference.snapshot import input_digest


def delayed(key, epoch):
    raw = hashlib.sha256(("edge-delay-v1|" + key).encode()).digest()
    fraction = (int.from_bytes(raw[:8], "big") // 2048) / 2**53
    return epoch + (1 + int(fraction * 7)) * 86400


def iso(epoch):
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def slow_vector(rows, key, t):
    source, target = key.split("/")
    history = {
        other: label
        for other, (when, label) in rows.items()
        if when < t and delayed(other, when) <= t
    }
    outgoing = [
        label for pair, label in history.items() if pair.split("/")[0] == source
    ]
    incoming = [
        label for pair, label in history.items() if pair.split("/")[1] == target
    ]
    reverse = history.get(target + "/" + source)
    prior = (1 + sum(history.values())) / (2 + len(history))
    return [
        prior,
        (4 * prior + sum(outgoing)) / (4 + len(outgoing)),
        (4 * prior + sum(incoming)) / (4 + len(incoming)),
        math.log1p(len(outgoing)),
        math.log1p(len(incoming)),
        float(reverse is not None),
        float(reverse or 0),
    ]


class EdgeTest(unittest.TestCase):
    def test_oracle_all_rows_and_replay(self):
        rng = random.Random(4891)
        edges = {
            f"{a}/{b}": (rng.randrange(31) * DAY, rng.randrange(-10, 11))
            for a in range(1, 17)
            for b in range(1, 17)
            if a != b
        }
        lines = [
            f"{key.replace('/', ',')},{rating},{t}"
            for key, (t, rating) in edges.items()
        ]
        rows = {k: (t, int(rating < 0)) for k, (t, rating) in edges.items()}
        opts = {"train_cutoff": 15 * DAY, "evaluation_cutoff": 30 * DAY}
        snapshot = build_edges(lines, **opts)
        rng.shuffle(lines)
        self.assertEqual(snapshot, build_edges(lines + lines[:5], **opts))
        self.assertEqual(snapshot["input_digest"], input_digest(snapshot))
        self.assertEqual(snapshot["audit"]["cases"], audit_sign(lines)["pairs"])
        for split, cutoff in [("train", 15 * DAY), ("evaluation", 30 * DAY)]:
            expected = []
            for key, (t, label) in rows.items():
                if (t <= 15 * DAY) != (split == "train"):
                    continue
                release = delayed(key, t)
                if release > cutoff and split == "train":
                    continue
                known = release <= cutoff
                expected.append(
                    {
                        "case_id": key,
                        "prediction_time": iso(t),
                        "label": label if known else None,
                        "label_revision": int(known),
                        "label_time": iso(release) if known else None,
                        "vector": slow_vector(rows, key, t),
                    }
                )
            self.assertCountEqual(snapshot[split], expected)
        self.assertCountEqual(
            snapshot["outcomes"],
            [
                {
                    "case_id": key,
                    "label_time": iso(delayed(key, t)),
                    "revision": 1,
                    "label": label,
                }
                for key, (t, label) in rows.items()
                if delayed(key, t) > 30 * DAY
            ],
        )

    def test_exact_release_and_same_group_cannot_borrow(self):
        t = delayed("1/2", 0)
        lines = [
            "1,2,-1,0",
            f"1,3,2,{t - 1}",
            f"2,1,5,{t}",
            f"4,1,-2,{t}",
            f"1,4,4,{t + 1}",
        ]
        view = build_edges(lines, train_cutoff=t, evaluation_cutoff=t + 1)
        self.assertEqual(view["audit"]["pending_train"], 3)
        self.assertEqual(view["train"][0]["vector"], [0.5] * 3 + [0.0] * 4)
        self.assertEqual(view["evaluation"][0]["vector"][5:], [0.0, 0.0])
        at_release = build_edges(
            ["5,6,1,0"]
            + [
                f"1,2,-1,{10 * DAY}",
                f"1,3,2,{10 * DAY + t - 1}",
                f"2,1,5,{10 * DAY + t}",
            ],
            train_cutoff=9 * DAY,
            evaluation_cutoff=21 * DAY,
        )
        self.assertEqual(at_release["evaluation"][1]["vector"][0], 1 / 3)
        self.assertEqual(at_release["evaluation"][2]["vector"][5:], [1.0, 1.0])

    def test_pending_and_suffix_do_not_change_input(self):
        lines = ["3,4,1,0", f"4,3,2,{9 * DAY}", f"4,5,-1,{20 * DAY}"]
        opts = {"train_cutoff": 8 * DAY, "evaluation_cutoff": 20 * DAY}
        view = build_edges(lines, **opts)
        altered = build_edges(
            [*lines[:2], f"4,5,2,{20 * DAY}", f"5,4,3,{21 * DAY}"], **opts
        )
        self.assertNotEqual(view.pop("outcomes"), altered.pop("outcomes"))
        self.assertEqual(view, altered)
        changed = build_edges([lines[0], f"4,3,-3,{9 * DAY}", lines[2]], **opts)
        self.assertEqual(view["train"], changed["train"])
        self.assertEqual(view["profile"], changed["profile"])
        self.assertEqual(
            view["evaluation"][0]["vector"], changed["evaluation"][0]["vector"]
        )
        self.assertNotEqual(
            view["evaluation"][1]["vector"], changed["evaluation"][1]["vector"]
        )

    def test_reject_unpinned_raw_data_bad_clocks_and_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            path.write_text("1,2,1,0")
            with self.assertRaisesRegex(ValueError, "CSV digest"):
                load_edges(path)
        for bad in [
            "1,2,-1,0",
            "1,2,1,1",
            "0,2,1,0",
            "1,2,11,0",
            "1,2,0,-5",
            "1,2,0,0,3",
        ]:
            with self.assertRaises(ValueError):
                build_edges(
                    ["1,2,1,0", bad, f"2,3,-1,{9 * DAY}"],
                    train_cutoff=8 * DAY,
                    evaluation_cutoff=10 * DAY,
                )
        for bad_clock in [None, True, -2, 10 * DAY]:
            with self.assertRaisesRegex(ValueError, "seconds"):
                build_edges([], train_cutoff=bad_clock, evaluation_cutoff=10 * DAY)
