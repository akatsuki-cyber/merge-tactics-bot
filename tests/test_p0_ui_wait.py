"""Unit tests for P0 event-driven `scrcpy` UI synchronization & orb flight dedup."""

import os
import threading
import time
import unittest

import cv2
import numpy as np

from bot import MergeTacticsBot
from config.quest_rewards import score_any
from core.board_manager import BoardManager
from core.board_state import DetectedUnit, ShopCard
from core.scrcpy_controller import ScrcpyController
from core.strategy import DeployPlanner, RunState
from core.ui_wait import is_fast_transport, wait_for_frame


class _ScriptedScrcpyADB:
    """Simulated active `scrcpy` controller serving scripted frames in sequence."""

    def __init__(self, frames_by_action=None, default_frame="idle"):
        self.stream_active = True
        self.frames_by_action = list(frames_by_action or [])
        self.default_frame = default_frame
        self.taps = []
        self.swipes = []
        self._cursor = 0

    def _next_frame(self):
        if self._cursor < len(self.frames_by_action):
            f = self.frames_by_action[self._cursor]
            self._cursor += 1
            return f
        return self.default_frame

    def screenshot(self):
        return self._next_frame()

    def tap(self, x, y):
        self.taps.append((x, y))

    def tap_many(self, points, delay_s=0.04):
        for p in points:
            self.taps.append(p)

    def swipe(self, x1, y1, x2, y2, duration_ms=220):
        self.swipes.append((x1, y1, x2, y2, duration_ms))

    def wait_until(
        self,
        predicate,
        timeout_s=0.65,
        poll_s=0.04,
        min_wait_s=0.0,
        after_ts=None,
        fallback_sleep_s=None,
        max_adb_polls=2,
    ):
        last_f = None
        last_r = None
        for _ in range(8):
            last_f = self._next_frame()
            last_r = predicate(last_f)
            if last_r:
                return last_f, last_r
        return last_f, last_r


class TestP0EventDrivenSync(unittest.TestCase):
    def test_scrcpy_wait_until_wakes_immediately_on_matching_frame(self):
        ctrl = ScrcpyController("adb", serial="fake", start_stream=False, persistent_shell=False)
        ctrl._stream_alive = True
        ctrl._latest_frame = np.zeros((20, 20, 3), dtype=np.uint8)
        ctrl._latest_ts = time.monotonic()
        ctrl._latest_seq = 1

        def _producer():
            time.sleep(0.06)
            bright = np.full((20, 20, 3), 200, dtype=np.uint8)
            with ctrl._cond:
                ctrl._latest_frame = bright
                ctrl._latest_ts = time.monotonic()
                ctrl._latest_seq += 2
                ctrl._cond.notify_all()

        t0 = time.monotonic()
        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        frame, hit = ctrl.wait_until(
            lambda f: int(f[0, 0, 0]) >= 150,
            timeout_s=1.0,
            poll_s=0.02,
            min_wait_s=0.01,
        )
        elapsed = time.monotonic() - t0
        th.join(timeout=1.0)
        ctrl.close()

        self.assertTrue(hit)
        self.assertGreaterEqual(int(frame[0, 0, 0]), 150)
        self.assertLess(elapsed, 0.45, f"Expected reactive wakeup <0.45s, got {elapsed:.3f}s")

    def test_wait_for_frame_mock_adb_zero_sleep(self):
        class _MiniMock:
            def screenshot(self):
                return "mock_frame"

        t0 = time.monotonic()
        f, res = wait_for_frame(_MiniMock(), lambda x: x == "mock_frame", timeout_s=2.0)
        self.assertEqual(f, "mock_frame")
        self.assertTrue(res)
        self.assertLess(time.monotonic() - t0, 0.2)
        self.assertFalse(is_fast_transport(_MiniMock()))

    def test_fast_swipe_waits_for_bench_landing_and_elixir_update(self):
        # Frame timeline under scrcpy:
        # 1. initial buy wait: pre_deduct (still 8) -> post_deduct (6, bench empty)
        # 2. bench landing wait: post_deduct (bench empty) -> landed (bench slot 0 occupied!)
        # 3. fast-swipe wait: landed (6) -> swiped_ok (8!)
        # 4. next loop iteration: done_save (8, nothing affordable -> stops cleanly)
        adb = _ScriptedScrcpyADB(
            frames_by_action=[
                "buy_anim_1",
                "buy_deducted_no_bench",
                "bench_landed",
                "swipe_anim_1",
                "swipe_sold_8",
                "done_no_cards",
                "done_no_cards",
                "done_no_cards",
            ],
            default_frame="done_no_cards",
        )

        class _IP:
            def read_elixir(self, screen, rect, force=True):
                mapping = {
                    "init": 8,
                    "buy_anim_1": 8,
                    "buy_deducted_no_bench": 6,
                    "bench_landed": 6,
                    "swipe_anim_1": 6,
                    "swipe_sold_8": 8,
                    "done_no_cards": 8,
                }
                return mapping.get(screen, 8)

            def find_template(self, *args, **kwargs):
                return None

        class _Reader:
            def __init__(self):
                self.image_processor = _IP()

            def phase(self, screen):
                return "deploy"

            def player_hp(self, screen):
                return 8

            def own_units(self, screen):
                return 2

            def deploy_time_ratio(self, screen):
                return 0.75

            def board_units(self, screen):
                return []

            def bench_units_detected(self, screen):
                return []

            def occupied_bench_slots(self, screen):
                if screen in ("bench_landed", "swipe_anim_1"):
                    return [0]
                return []

            def shop_cards(self, screen):
                if screen == "init":
                    return [ShopCard("spear_goblin", 2, (255, 1460), is_merge=False)]
                if screen == "bench_landed":
                    # No second spear -> triggers immediate spear_cycle fast-swipe cash-out!
                    return [ShopCard("knight", 2, (255, 1460), is_merge=False)]
                return []

        planner = DeployPlanner(_Reader(), adb)
        planner.board_manager = None
        st = RunState(round_num=3, pivoted=True)
        # Fill 6 active kinds so spear_goblin is picked as `spear_cycle`
        st.copies = {
            "knight": 2,
            "valkyrie": 2,
            "musketeer": 2,
            "giant": 2,
            "archer_queen": 1,
            "skeleton_king": 1,
        }
        summary = planner.play("init", st, max_buys=2)
        self.assertEqual(summary["bought"], ["spear_goblin"])
        self.assertEqual(summary["sold"], ["spear_goblin"])
        self.assertEqual(len(adb.swipes), 1)
        self.assertNotIn("spear_goblin", st.copies)

    def test_sell_bench_waits_for_unit_panel_fade_in(self):
        # Under scrcpy, frame 1 after tap has panel still opening (None), frame 2 shows unit!
        adb = _ScriptedScrcpyADB(
            frames_by_action=[
                "panel_opening",
                "panel_open_bomber",
                "sell_anim",
                "sell_done_10",
            ],
            default_frame="sell_done_10",
        )

        class _IP:
            def read_elixir(self, screen, rect, force=True):
                return 10 if screen == "sell_done_10" else 8

            def find_template(self, screen, tpl, thr):
                return (450, 420) if screen == "panel_open_bomber" else None

        class _Reader:
            def __init__(self):
                self.image_processor = _IP()

            def phase(self, screen):
                return "deploy"

            def occupied_bench_slots(self, screen):
                return [0]

            def bench_units_detected(self, screen):
                return []

            def identify_unit(self, screen):
                return "bomber" if screen == "panel_open_bomber" else None

        planner = DeployPlanner(_Reader(), adb)
        st = RunState(round_num=3, pivoted=True)
        st.copies = {"bomber": 1}
        st.pending_sell.add("bomber")
        sold = planner._sell_bench_unit("init", st)
        self.assertEqual(sold, "bomber")
        self.assertNotIn("bomber", st.copies)

    def test_3star_verify_waits_for_gold_merge_animation(self):
        # After buying 4th knight, frame 1 still shows 2*, frame 2 shows 3* -> NO false clamp!
        adb = _ScriptedScrcpyADB(
            frames_by_action=[
                "bought_still_2star",  # buy wait sees elixir drop
                "merging_2star",       # 3* verify frame 1
                "merged_3star_gold",   # 3* verify frame 2 -> gold 3* visible!
                "done_no_cards",
                "done_no_cards",
                "done_no_cards",
            ],
            default_frame="done_no_cards",
        )

        class _IP:
            def read_elixir(self, screen, rect, force=True):
                return 10 if screen == "init" else 8

        class _Reader:
            def __init__(self):
                self.image_processor = _IP()

            def phase(self, screen):
                return "deploy"

            def player_hp(self, screen):
                return 10

            def own_units(self, screen):
                return 3

            def deploy_time_ratio(self, screen):
                return 0.70

            def occupied_bench_slots(self, screen):
                return []

            def board_units(self, screen):
                if screen == "merged_3star_gold":
                    return [DetectedUnit(272, 958, 3, 240, 868, row=0, col=0)]
                return [DetectedUnit(272, 958, 2, 240, 868, row=0, col=0)]

            def bench_units_detected(self, screen):
                return []

            def shop_cards(self, screen):
                if screen == "init":
                    return [ShopCard("knight", 2, (255, 1460), is_merge=True)]
                return []

        planner = DeployPlanner(_Reader(), adb)
        planner.board_manager = None
        st = RunState(round_num=4, pivoted=True)
        st.copies = {"knight": 3}
        planner.play("init", st, max_buys=2)
        self.assertEqual(st.copies["knight"], 4)
        self.assertNotIn("knight", st.clamped_3star_once)

    def test_scout_waits_for_enemy_board_and_panel_fade_in(self):
        adb = _ScriptedScrcpyADB(
            frames_by_action=[
                "transition_empty",
                "opp_board_ready",
                "panel_opening",
                "panel_giant",
                "panel_closed",
                "own_board_ready",
            ],
            default_frame="own_board_ready",
        )

        class _Reader:
            def deploy_time_ratio(self, screen):
                return 0.85

            def top_bar_matchup(self, screen):
                return {
                    "self_slot": 0,
                    "self_center": (110, 70),
                    "opp_slot": 1,
                    "opp_center": (335, 70),
                    "dead_slots": [],
                }

            def board_units(self, screen):
                if screen in ("init", "own_board_ready"):
                    return [DetectedUnit(272, 958, 2, 240, 868, row=0, col=0)]
                return []

            def enemy_units_detected(self, screen):
                if screen == "opp_board_ready":
                    return [DetectedUnit(360, 720, 2, 330, 630, row=0, col=2)]
                return []

            def identify_unit(self, screen):
                return "royal_giant" if screen == "panel_giant" else None

        bm = BoardManager(_Reader(), adb)
        st = RunState(round_num=4, pivoted=True)
        intel = bm.scout_next_opponent("init", st)
        self.assertIsNotNone(intel)
        self.assertEqual(len(intel["enemy_units"]), 1)
        self.assertEqual(intel["enemy_units"][0]["name"], "royal_giant")

    def test_orb_flight_corridor_dedup(self):
        # Orb tapped at (300, 900) flies toward elixir bar (740, 1517):
        # midpoint (460, 1124) 0.25s later is a mid-flight echo -> skipped!
        # distinct new orb at (210, 700) -> NOT skipped!
        self.assertTrue(
            MergeTacticsBot._is_flying_orb_echo(460, 1124, 300, 900, age_s=0.25)
        )
        self.assertFalse(
            MergeTacticsBot._is_flying_orb_echo(210, 700, 300, 900, age_s=0.25)
        )
        # Same point after flight cooldown expired -> allowed again
        self.assertFalse(
            MergeTacticsBot._is_flying_orb_echo(460, 1124, 300, 900, age_s=1.20)
        )

    def test_legendary_equipment_lance_template_and_scoring(self):
        tpl_path = os.path.join("templates", "rewards", "legendary_equipment_lance.png")
        self.assertTrue(os.path.isfile(tpl_path))
        img = cv2.imread(tpl_path)
        self.assertIsNotNone(img)
        self.assertEqual(score_any("legendary_equipment_lance", tier=3), 40)


if __name__ == "__main__":
    unittest.main()
