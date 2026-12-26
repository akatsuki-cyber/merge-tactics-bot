"""Comprehensive regression tests for Stockfish P1 (Vision 0-Tap, Transactional Exec, Observe & Audit-Video)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot import MergeTacticsBot
from config.board_layout import SHOP_CENTERS, SHOP_TILES
from core.board_manager import BoardManager
from core.board_state import BoardReader, DetectedUnit, ShopCard
from core.scrcpy_controller import ScrcpyController
from core.strategy import RunState
from core.yolo_vision import CANONICAL_CLASSES, ShopCardClassifier, UnitCropClassifier
from utils.audit_video import audit_video


class TestStockfishP1(unittest.TestCase):
    # ------------------------------------------------------------------
    # P1.1: ShopCardClassifier ONNX fast-path + cost cross-check + SIFT fallback
    # ------------------------------------------------------------------
    def test_shop_card_classifier_fast_path_and_cost_mismatch_fallback(self):
        fake_clf = MagicMock()
        fake_clf.ready = True
        fake_clf.min_conf = 0.86
        fake_clf.min_margin = 0.20
        fake_clf.empty_skip_conf = 0.96
        # Slot 0: confident knight (cost 2 matches) -> ONNX fast path, 0 SIFT!
        # Slot 1: confident _empty (0.99) + cost None -> skipped immediately, 0 SIFT!
        # Slot 2: ONNX guesses pekka (cost 3) but cost badge reads 5 -> MUST fall back to SIFT!
        fake_clf.classify_tiles.return_value = [
            ("knight", 0.97, 0.92),
            ("_empty", 0.99, 0.98),
            ("pekka", 0.94, 0.85),
        ]

        mock_sift = MagicMock()
        mock_sift.identify.return_value = ("archer_queen", 24)
        reader = BoardReader(MagicMock(), identifier=mock_sift, shop_classifier=fake_clf)
        reader._read_cost = lambda _scr, idx: {0: 2, 1: None, 2: 5}[idx]
        reader._has_merge_arrow = lambda _scr, idx: idx == 0

        screen = np.zeros((1600, 900, 3), dtype=np.uint8)
        cards = reader.shop_cards(screen)

        self.assertEqual([c.name for c in cards], ["knight", "archer_queen"])
        self.assertTrue(cards[0].is_merge)
        self.assertEqual(cards[0].cost, 2)
        self.assertEqual(cards[1].cost, 5)
        # SIFT should ONLY have been called for Slot 2 (cost mismatch), never Slots 0 or 1!
        self.assertEqual(mock_sift.identify.call_count, 1)

    def test_unit_crop_classifier_rejects_ood_background_class(self):
        clf = UnitCropClassifier(model_path=None, classes_path=None)
        clf.classes = tuple(CANONICAL_CLASSES) + ("_background",)
        bg_idx = len(CANONICAL_CLASSES)
        logits = np.full((1, len(clf.classes)), -5.0, dtype=np.float32)
        logits[0, bg_idx] = 8.0  # confident _background
        clf.runner = MagicMock(ready=True)
        clf.runner.run.return_value = logits

        screen = np.zeros((1600, 900, 3), dtype=np.uint8)
        u = DetectedUnit(x=368, y=958, star=1, bar_x=348, bar_y=830, row=0, col=1)
        out = clf.classify_units(screen, [u], zone="board")
        self.assertEqual(out, [], "OOD _background class must be cleanly rejected!")

    # ------------------------------------------------------------------
    # P1.2: Scrcpy fast_sell swipe profile & rate-limited auto-reconnect
    # ------------------------------------------------------------------
    def test_scrcpy_fast_sell_profile_and_auto_reconnect(self):
        ctrl = ScrcpyController("adb", serial="fake123", start_stream=False, persistent_shell=False)
        ctrl._ctrl_swipe = MagicMock(return_value=True)
        ctrl.swipe(214, 1275, 450, 1460, duration_ms=300, profile="fast_sell")
        ctrl._ctrl_swipe.assert_called_once_with(
            214, 1275, 450, 1460, duration_ms=210, hold_start_s=0.035, hold_end_s=0.025
        )

        # Auto-reconnect triggers once when stream drops and respects cooldown
        ctrl._auto_reconnect = True
        ctrl._stream_alive = False
        ctrl._last_reconnect_ts = 0.0
        ctrl.start_scrcpy = MagicMock(return_value=False)
        ctrl._maybe_reconnect_scrcpy()
        self.assertEqual(ctrl.start_scrcpy.call_count, 1)
        # Immediate second call must be rate-limited (cooldown 15s)
        ctrl._maybe_reconnect_scrcpy()
        self.assertEqual(ctrl.start_scrcpy.call_count, 1)

    # ------------------------------------------------------------------
    # P1.3: Transactional _verified_drag + adaptive BoardManager budget
    # ------------------------------------------------------------------
    def test_verified_drag_detects_bounce_retries_and_confirms_pixel_change(self):
        pre = np.zeros((1600, 900, 3), dtype=np.uint8)
        unchanged = pre.copy()
        changed = pre.copy()
        changed[920:1000, 330:410] = 220  # bright sprite landed at destination (368, 958)

        frames = [unchanged, changed]
        idx = [0]

        class _FastAdb:
            stream_active = True
            control_active = True

            def __init__(self):
                self.swipes = []

            def swipe(self, x1, y1, x2, y2, duration_ms=220):
                self.swipes.append(duration_ms)

            def screenshot(self, **_kw):
                i = min(idx[0], len(frames) - 1)
                idx[0] += 1
                return frames[i]

            def wait_until(self, predicate, **_kw):
                f = self.screenshot()
                return f, predicate(f)

        adb = _FastAdb()
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        bm = BoardManager(reader, adb)
        bm._drag = lambda x1, y1, x2, y2, duration_ms=220: adb.swipe(x1, y1, x2, y2, duration_ms=duration_ms)

        # 1st drag sees unchanged frame -> retries slowly -> 2nd check sees changed frame -> confirmed!
        ok, post = bm._verified_drag(214, 1270, 368, 958, pre_screen=pre)
        self.assertTrue(ok)
        self.assertEqual(len(adb.swipes), 2)
        self.assertGreater(adb.swipes[1], adb.swipes[0])

        # When both attempts stay unchanged -> returns False so caller won't corrupt board_map!
        frames[:] = [unchanged, unchanged, unchanged]
        idx[0] = 0
        adb.swipes.clear()
        ok2, _ = bm._verified_drag(214, 1270, 368, 958, pre_screen=pre)
        self.assertFalse(ok2)

    # ------------------------------------------------------------------
    # P1.4: Read-only --observe shadow mode sends ZERO taps/swipes
    # ------------------------------------------------------------------
    def test_observe_mode_never_sends_taps_or_swipes(self):
        bot = MergeTacticsBot.__new__(MergeTacticsBot)
        adb = MagicMock()
        adb.connect.return_value = True
        adb.screenshot.return_value = np.zeros((1600, 900, 3), dtype=np.uint8)
        bot.adb = adb
        bot._last_phase = None
        bot._stop_requested = lambda: False

        ip = MagicMock()
        ip.read_elixir.return_value = 8
        bot.image_processor = ip

        reader = MagicMock()
        reader.player_hp.return_value = 9
        reader.shop_cards.return_value = [
            ShopCard(name="knight", cost=2, center=SHOP_CENTERS[0], is_merge=True)
        ]
        reader.board_units.return_value = []
        reader.bench_units_detected.return_value = []
        reader.perception = SimpleNamespace(enabled=False)

        planner = MagicMock()
        planner.choose_action.return_value = (
            ShopCard(name="knight", cost=2, center=SHOP_CENTERS[0], is_merge=True),
            "merge",
        )
        bot.game_logic = SimpleNamespace(
            reader=reader,
            planner=planner,
            run_state=RunState(round_num=2, pivoted=True),
            phase=lambda _s: "deploy",
            on_new_round=MagicMock(),
        )

        bot.observe(duration=0.15, poll_s=0.05)
        adb.tap.assert_not_called()
        adb.swipe.assert_not_called()
        adb.tap_many.assert_not_called()
        planner.choose_action.assert_called()

    # ------------------------------------------------------------------
    # P1.5: Offline audit-video replays MP4 cleanly into structured report
    # ------------------------------------------------------------------
    def test_audit_video_replays_mp4_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            vp = os.path.join(tmp, "mini.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(vp, fourcc, 4.0, (450, 800))
            blank = np.zeros((800, 450, 3), dtype=np.uint8)
            for _ in range(8):
                vw.write(blank)
            vw.release()

            rep = audit_video(vp, stride=2, max_frames=4, use_shop_onnx=False)
            self.assertEqual(rep["sampled_frames"], 4)
            self.assertIn("onnx_coverage", rep)
            self.assertIn("shop", rep)
            self.assertIn("planner", rep)


if __name__ == "__main__":
    unittest.main(verbosity=2)
