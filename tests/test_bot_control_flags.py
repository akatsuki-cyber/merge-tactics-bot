"""Unit tests for dashboard control flags (logs/.pause, logs/.stop) and [PROGRESS] emission."""

import os
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import bot as bot_mod
from core.strategy import RunState


def _make_stub_bot():
    b = bot_mod.MergeTacticsBot.__new__(bot_mod.MergeTacticsBot)
    b.adb = MagicMock()
    b.adb.screenshot.return_value = MagicMock()
    b.game_logic = MagicMock()
    b.game_logic.run_state = RunState(round_num=3, current_hp=8)
    b.game_logic.phase.return_value = "lobby"
    b.game_logic.reader.reward_panel_open.return_value = False
    b.watchdog = MagicMock()
    b.watchdog.record_frame.return_value = MagicMock(action="ok", reason="")
    b.handle_disconnect_popup = MagicMock(return_value=False)
    b.handle_end_screen = MagicMock(return_value=None)
    b.search_match = MagicMock(return_value=False)
    b._idle_non_match_since = None
    b._last_dismiss_tap_ts = 0.0
    return b


class TestBotControlFlags(unittest.TestCase):
    def test_stop_flag_exits_run_loop_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            pause_p = os.path.join(tmp, ".pause")
            stop_p = os.path.join(tmp, ".stop")
            b = _make_stub_bot()

            def _trigger_stop():
                time.sleep(0.15)
                with open(stop_p, "w", encoding="utf-8") as f:
                    f.write("stop")

            with patch.object(bot_mod, "PAUSE_FLAG_PATH", pause_p), patch.object(
                bot_mod, "STOP_FLAG_PATH", stop_p
            ):
                t = threading.Thread(target=_trigger_stop, daemon=True)
                t.start()
                b.run(auto_search=False, duration=5.0, max_matches=3)
                t.join(timeout=2.0)
                self.assertFalse(os.path.exists(stop_p), "Stop flag should be removed on clean exit")

    def test_pause_flag_suspends_screenshots_until_resumed_or_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            pause_p = os.path.join(tmp, ".pause")
            stop_p = os.path.join(tmp, ".stop")
            with open(pause_p, "w", encoding="utf-8") as f:
                f.write("paused")
            b = _make_stub_bot()

            def _stop_while_paused():
                time.sleep(0.25)
                with open(stop_p, "w", encoding="utf-8") as f:
                    f.write("stop")

            with patch.object(bot_mod, "PAUSE_FLAG_PATH", pause_p), patch.object(
                bot_mod, "STOP_FLAG_PATH", stop_p
            ):
                t = threading.Thread(target=_stop_while_paused, daemon=True)
                t.start()
                b.run(auto_search=False, duration=5.0, max_matches=5)
                t.join(timeout=2.0)
                # Screenshots must NEVER have been polled while paused!
                self.assertEqual(b.adb.screenshot.call_count, 0)

    def test_emit_progress_deduplicates_identical_state(self):
        b = _make_stub_bot()
        with patch.object(bot_mod.logger, "info") as mock_info:
            b._emit_progress(1, 5, "deploy")
            b._emit_progress(1, 5, "deploy")
            b._emit_progress(1, 5, "battle")
            self.assertEqual(mock_info.call_count, 2)
            first_msg = mock_info.call_args_list[0][0][0]
            self.assertIn("[PROGRESS] match=2/5 round=3 phase=deploy hp=8", first_msg)


if __name__ == "__main__":
    unittest.main()
