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

    def test_scrcpy_controller_satisfies_protocol_and_serves_cached_frames(self):
        import numpy as np
        from core.scrcpy_controller import ScrcpyController

        sc = ScrcpyController("adb", serial="fake_serial", start_stream=False, persistent_shell=False)
        try:
            self.assertIsInstance(sc, TransportBackend)
            self.assertFalse(sc.stream_active)
            # Simulate an active H.264 stream frame in memory
            fake_frame = np.zeros((1600, 900, 3), dtype=np.uint8)
            fake_frame[10, 10] = (12, 34, 56)
            sc._stream_alive = True
            sc._latest_frame = fake_frame
            sc._latest_ts = time.monotonic()
            self.assertTrue(sc.stream_active)
            shot = sc.screenshot()
            self.assertEqual(shot.shape, (1600, 900, 3))
            self.assertEqual(tuple(shot[10, 10]), (12, 34, 56))
            # Returned copy must not mutate internal frame buffer
            shot[10, 10] = (0, 0, 0)
            self.assertEqual(tuple(sc._latest_frame[10, 10]), (12, 34, 56))
        finally:
            sc.close()

    def test_scrcpy_controller_falls_back_to_adb_when_stream_inactive(self):
        from unittest.mock import patch
        from core.adb_controller import ADBController
        from core.scrcpy_controller import ScrcpyController

        sc = ScrcpyController("adb", serial="fake_serial", start_stream=False, persistent_shell=False)
        try:
            with patch.object(ADBController, "screenshot", return_value="adb_fallback_frame") as m:
                self.assertEqual(sc.screenshot(), "adb_fallback_frame")
                m.assert_called_once()
        finally:
            sc.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
