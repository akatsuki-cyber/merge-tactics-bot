"""Unit tests for Lot F: TransportBackend contract and AsyncDecisionRunner."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.async_runner import AsyncDecisionRunner
from core.transport import MockTransport, TransportBackend


class TransportAndAsyncTests(unittest.TestCase):
    def test_mock_transport_satisfies_protocol(self):
        t = MockTransport(frames=["f1", "f2"])
        self.assertIsInstance(t, TransportBackend)
        self.assertTrue(t.connect())
        self.assertEqual(t.screenshot(), "f1")
        self.assertEqual(t.screenshot(), "f2")
        t.tap(100, 200)
        t.swipe(10, 20, 30, 40, duration_ms=280)
        self.assertEqual(len(t.actions), 2)

    def test_async_runner_overlaps_action_and_compute(self):
        def slow_action():
            time.sleep(0.08)
            return "acted"

        def slow_think():
            time.sleep(0.08)
            return "thought"

        with AsyncDecisionRunner() as runner:
            t0 = time.perf_counter()
            act, thk = runner.run_overlapped(slow_action, slow_think)
            elapsed = time.perf_counter() - t0
            self.assertEqual((act, thk), ("acted", "thought"))
            # Overlapped runtime should be ~0.08s, strictly below serial ~0.16s!
            self.assertLess(elapsed, 0.14, f"Not overlapped: {elapsed:.3f}s")
            self.assertGreater(runner.last_compute_ms, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
