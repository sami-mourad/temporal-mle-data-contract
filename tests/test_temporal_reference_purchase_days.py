from __future__ import annotations

import unittest
from datetime import timedelta

from temporal_reference.purchase_days import HEADER, START, weeks


def example(day: int) -> bytes:
    return f"{START + timedelta(days=day)},{'0' * 64},0000000001,0,1\n".encode()


class Days(unittest.TestCase):
    def test_complete_ties_and_boundary(self) -> None:
        rows = [example(i) for i in range(22) for _ in range(2)]
        parts = weeks(iter([HEADER, *rows]))
        for i, week in enumerate(parts):
            events = week[bytes(32)]
            self.assertEqual(len(events), 14)
            self.assertEqual([e[0] for e in events[:2]], [7 * i] * 2)
            self.assertEqual(events[-1][0], 7 * i + 6)

    def test_gap_partial_and_backwards(self) -> None:
        for days in ([0, 2], [0, 1, 0], range(21)):
            with self.assertRaises(ValueError):
                weeks(iter([HEADER, *(example(i) for i in days)]))
