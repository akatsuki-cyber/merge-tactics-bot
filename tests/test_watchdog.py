"""Unit tests for core.watchdog runtime resilience."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.watchdog import BotWatchdog, frame_signature


class WatchdogTests(unittest.TestCase):
    def test_frame_signature_distinguishes_changed_frames(self):
        f1 = np.zeros((160, 90, 3), dtype=np.uint8)
        f2 = np.full((160, 90, 3), 255, dtype=np.uint8)
        self.assertIsNone(frame_signature(None))
        self.assertNotEqual(frame_signature(f1), frame_signature(f2))
        self.assertEqual(frame_signature(f1), frame_signature(f1.copy()))

    def test_error_streak_triggers_reconnect_then_stop(self):
        wd = BotWatchdog(reconnect_error_streak=2, max_error_streak=4)
        self.assertEqual(wd.record_error().action, "ok")
        self.assertEqual(wd.record_error().action, "reconnect")
        self.assertEqual(wd.record_error().action, "reconnect")
        self.assertEqual(wd.record_error().action, "stop")
        # Healthy frame resets the error streak
        f = np.zeros((160, 90, 3), dtype=np.uint8)
        self.assertEqual(wd.record_frame(f, phase="deploy", round_num=1, now=1.0).action, "ok")
        self.assertEqual(wd.record_error().action, "ok")

    def test_frozen_frame_triggers_reconnect(self):
        wd = BotWatchdog(frozen_frame_limit=3)
        f = np.ones((160, 90, 3), dtype=np.uint8)
        self.assertEqual(wd.record_frame(f, phase="deploy", round_num=1, now=0.0).action, "ok")
        self.assertEqual(wd.record_frame(f, phase="deploy", round_num=1, now=1.0).action, "ok")
        self.assertEqual(wd.record_frame(f, phase="deploy", round_num=1, now=2.0).action, "ok")
        st = wd.record_frame(f, phase="deploy", round_num=1, now=3.0)
        self.assertEqual(st.action, "reconnect")
        self.assertIn("frozen_frame", st.reason)
        # Counter resets after triggering reconnect so next frame does not spam reconnect
        self.assertEqual(wd.record_frame(f, phase="deploy", round_num=1, now=4.0).action, "ok")
        self.assertEqual(wd.record_frame(f, phase="deploy", round_num=1, now=5.0).action, "ok")
        st2 = wd.record_frame(f, phase="deploy", round_num=1, now=6.0)
        self.assertEqual(st2.action, "reconnect")

    def test_reset_clears_state_between_matches(self):
        wd = BotWatchdog(stale_round_seconds=60.0, frozen_frame_limit=3)
        f = np.ones((160, 90, 3), dtype=np.uint8)
        wd.record_error("err")
        wd.record_frame(f, phase="deploy", round_num=4, now=10.0)
        wd.record_frame(f, phase="deploy", round_num=4, now=11.0)
        wd.reset(now=200.0)
        self.assertEqual(wd._last_progress_ts, 200.0)
        self.assertIsNone(wd._last_sig)
        self.assertEqual(wd._frozen_count, 0)
        self.assertEqual(wd._error_streak, 0)
        self.assertIsNone(wd._last_phase)
        self.assertIsNone(wd._last_round)
        self.assertEqual(wd.record_frame(f, phase="deploy", round_num=1, now=201.0).action, "ok")

    def test_stale_round_trips_only_inside_active_match(self):
        wd = BotWatchdog(stale_round_seconds=60.0, frozen_frame_limit=100)
        f1 = np.zeros((160, 90, 3), dtype=np.uint8)
        f2 = np.full((160, 90, 3), 120, dtype=np.uint8)
        # Lobby phase never trips stale-round watchdog
        wd.record_frame(f1, phase=None, round_num=1, now=0.0)
        self.assertEqual(wd.record_frame(f2, phase=None, round_num=1, now=120.0).action, "ok")
        # Active deploy phase with no transition past limit trips stop
        wd.record_frame(f1, phase="deploy", round_num=2, now=121.0)
        st = wd.record_frame(f2, phase="deploy", round_num=2, now=200.0)
        self.assertEqual(st.action, "stop")
        self.assertIn("stale_round", st.reason)
        # Round transition resets timer
        self.assertEqual(wd.record_frame(f1, phase="deploy", round_num=3, now=201.0).action, "ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
