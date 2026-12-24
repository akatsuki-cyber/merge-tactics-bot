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

    def test_adb_controller_satisfies_protocol_and_passes_timeouts(self):
        from unittest.mock import MagicMock, patch
        from core.adb_controller import ADBController

        adb = ADBController("adb", serial="fake_serial")
        self.assertIsInstance(adb, TransportBackend)
        with patch.object(adb, "_detect_serial", return_value="fake_serial"):
            self.assertTrue(adb.connect())

        fake_res = MagicMock(returncode=0, stdout=b"", stderr=b"")
        with patch("core.adb_controller.subprocess.run", return_value=fake_res) as m_run:
            adb.tap(100, 200)
            adb.swipe(10, 20, 30, 40, duration_ms=300)
            adb.tap_many([(10, 20), (30, 40)], delay_s=0.05)
            self.assertEqual(m_run.call_count, 3)
            for call in m_run.call_args_list:
                self.assertIn("timeout", call.kwargs)
                self.assertGreater(call.kwargs["timeout"], 0)

    def test_scrcpy_partial_tap_many_fallback_and_stale_thread_isolation(self):
        import socket
        from core.scrcpy_controller import ScrcpyController

        # 1. Partial tap_many failure (WinError 10038 / closed socket mid-batch) only retries remaining points
        sc = ScrcpyController("adb", serial="fake_serial", start_stream=False, persistent_shell=False)
        try:
            sc._control_alive = True
            sc._ctrl_sock = object()
            sent = []

            def _fake_ctrl_tap(x, y, hold_s=0.024):
                if (x, y) == (10, 10):
                    sent.append((x, y))
                    return True
                sc._control_alive = False
                sc._ctrl_sock = None
                return False

            shell_cmds = []
            sc._ctrl_tap = _fake_ctrl_tap
            sc._run_shell_fast = lambda cmd, timeout_s=4.0: (shell_cmds.append(cmd) or True)

            sc.tap_many([(10, 10), (20, 20), (30, 30)], delay_s=0.0)
            self.assertEqual(sent, [(10, 10)])
            self.assertEqual(shell_cmds, ["input tap 20 20 && input tap 30 30"])

            # 2. Stale _ctrl_drain_loop exiting on an OLD socket must NOT clear a NEW control socket's flag
            old_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            new_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                old_sock.close()
                sc._ctrl_sock = new_sock
                sc._control_alive = True
                sc._ctrl_drain_loop(old_sock)
                self.assertTrue(sc._control_alive)
                self.assertIs(sc._ctrl_sock, new_sock)
            finally:
                new_sock.close()
        finally:
            sc.close()

    def test_scrcpy_wait_until_stream_drop_falls_back_to_adb_and_clamps_min_wait(self):
        import threading
        import numpy as np
        from unittest.mock import patch
        from core.adb_controller import ADBController
        from core.scrcpy_controller import ScrcpyController

        sc = ScrcpyController("adb", serial="fake_serial", start_stream=False, persistent_shell=False)
        try:
            sc._stream_alive = True
            sc._latest_frame = np.zeros((10, 10, 3), dtype=np.uint8)
            sc._latest_ts = time.monotonic()
            sc._latest_seq = 1

            def _drop_stream():
                time.sleep(0.03)
                with sc._cond:
                    sc._stream_alive = False
                    sc._cond.notify_all()

            fallback_img = np.full((10, 10, 3), 222, dtype=np.uint8)
            th = threading.Thread(target=_drop_stream, daemon=True)
            th.start()
            t0 = time.monotonic()
            with patch.object(ADBController, "screenshot", return_value=fallback_img) as m_fb:
                # min_wait_s > timeout_s must be clamped to timeout_s
                f, hit = sc.wait_until(
                    lambda img: int(img[0, 0, 0]) == 222,
                    timeout_s=0.15,
                    poll_s=0.02,
                    min_wait_s=5.0,
                )
            elapsed = time.monotonic() - t0
            th.join(timeout=1.0)
            self.assertTrue(hit)
            self.assertEqual(int(f[0, 0, 0]), 222)
            self.assertGreaterEqual(m_fb.call_count, 1)
            self.assertLess(elapsed, 0.8)
        finally:
            sc.close()

    def test_async_runner_clears_pending_when_action_raises(self):
        with AsyncDecisionRunner() as runner:
            def _boom():
                raise RuntimeError("adb disconnected")

            with self.assertRaises(RuntimeError):
                runner.run_overlapped(_boom, lambda: "stale_thought")
            self.assertIsNone(runner.collect_think())

    def test_run_tablet_enables_and_restores_stayon_and_wm_size_with_timeouts(self):
        import numpy as np
        from unittest.mock import MagicMock, patch
        import run_tablet

        calls = []

        def _fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if "get" in cmd and "stay_on_while_plugged_in" in cmd:
                return MagicMock(returncode=0, stdout="0\n", stderr="")
            return MagicMock(returncode=0, stdout="", stderr="")

        fake_adb = MagicMock()
        fake_adb.serial = "tablet123"
        fake_adb._adb_cmd.side_effect = lambda *args: ["adb", "-s", "tablet123", *args]
        fake_adb.screenshot.return_value = np.zeros((1600, 900, 3), dtype=np.uint8)

        with (
            patch.object(run_tablet, "ADBController", return_value=fake_adb),
            patch.object(run_tablet.subprocess, "run", side_effect=_fake_run),
            patch.object(run_tablet.time, "sleep", lambda _s: None),
            patch.object(run_tablet.bot, "main", lambda: None),
            patch.object(run_tablet.atexit, "register", lambda _fn: None),
        ):
            run_tablet.main()

        joined = [" ".join(c[0]) for c in calls]
        self.assertTrue(any("svc power stayon usb" in s for s in joined))
        self.assertTrue(any("wm size 900x1600" in s for s in joined))
        self.assertTrue(any("wm size reset" in s for s in joined))
        self.assertTrue(any("settings put global stay_on_while_plugged_in 0" in s for s in joined))
        for _, kwargs in calls:
            self.assertIn("timeout", kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
