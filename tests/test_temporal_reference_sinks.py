import unittest
from dataclasses import replace

from temporal_reference.domains import GAS, SESSION, SIGN, DomainContract
from temporal_reference.sinks import Observation, stream


class StreamTest(unittest.TestCase):
    def test_register_local_stream_with_immediate_duplicate_safe_delivery(self):
        domain = DomainContract("local/v1", "case", "batch", "multiclass", (2, 3, 4))
        first = Observation(domain, "a", 1, (2.5,), 3)
        second = replace(first, case_id="b")
        output = []

        def source():
            yield first
            self.assertEqual(output, [first])
            yield first
            yield second

        summary = stream(domain, source(), {domain: output.append}, cardinality_cap=2)
        self.assertEqual(output, [first, second])
        self.assertEqual(summary["duplicates"], 1)
        self.assertEqual(summary["emitted"], 2)

    def test_cardinality_conflicts_and_sink_errors_stop_stream(self):
        row = Observation(GAS, "a", 1, (3.0,), 5)
        for candidate, message in [
            (replace(row, case_id="b"), "cardinality"),
            (replace(row, label=4), "conflict"),
            (replace(row, clock=2), "conflict"),
            (replace(row, raw_values=(float("nan"),)), "invalid"),
            (replace(row, case_id=""), "invalid"),
        ]:
            stage = []
            with self.assertRaisesRegex(ValueError, message):
                stream(GAS, [row, candidate], {GAS: stage.append}, cardinality_cap=1)
            self.assertEqual(stage, [row])

        def fail(row):
            raise OSError("disk full")

        with self.assertRaisesRegex(OSError, "disk full"):
            stream(GAS, [row], {GAS: fail})

    def test_cross_domain_and_ranking_routes_fail_closed(self):
        output = []
        row = Observation(SIGN, "a", 1, (3.0,), 1)
        with self.assertRaisesRegex(ValueError, "expected"):
            stream(GAS, [row], {GAS: output.append})
        with self.assertRaisesRegex(ValueError, "unsupported"):
            stream(SIGN, [replace(row, label=2)], {SIGN: output.append})
        with self.assertRaisesRegex(ValueError, "adapter review"):
            stream(SESSION, [], {SESSION: output.append})
        with self.assertRaisesRegex(ValueError, "adapter review"):
            stream(SIGN, [row], {GAS: output.append})
        self.assertFalse(output)
