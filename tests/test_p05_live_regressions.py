"""Regression tests for the 5 real live bugs uncovered in the P0+P1+P2 5-match run."""

import os
import time
import unittest

import cv2
import numpy as np

from bot import MergeTacticsBot
from config.board_layout import MODIFIER_TM_THRESHOLD, SHOP_TILES
from core.board_state import BoardReader, DetectedUnit, ShopCard
from core.image_processing import ImageProcessor
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner


class _TaggedFrameADB:
    """Fast-transport ADB serving a scripted list of frames (ndarray or tag)."""

    def __init__(self, frames):
        self.stream_active = True
        self._frames = list(frames)
        self._idx = 0
        self.taps = []
        self.swipes = []

    def _next(self):
        if self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
            return f
        return self._frames[-1]

    def screenshot(self):
        return self._next()

    def tap(self, x, y):
        self.taps.append((x, y))

    def tap_many(self, pts, delay_s=0.04):
        self.taps.extend(pts)

    def swipe(self, x1, y1, x2, y2, duration_ms=220):
        self.swipes.append((x1, y1, x2, y2, duration_ms))

    def wait_until(self, predicate, **kwargs):
        last_f, last_r = None, None
        for _ in range(10):
            last_f = self._next()
            last_r = predicate(last_f)
            if last_r:
                return last_f, last_r
        return last_f, last_r


def _make_shop_frame(fill_val, marker_val):
    """Create a minimal 1600x900 BGR frame with distinct shop tile pixel colors + marker."""
    img = np.zeros((1600, 900, 3), dtype=np.uint8)
    for y0, y1, x0, x1 in SHOP_TILES:
        img[y0:y1, x0:x1] = fill_val
    img[0, 0, 0] = marker_val
    return img


class TestP05LiveBugRegressions(unittest.TestCase):
    def test_buy_settled_waits_for_shop_tile_flip_not_just_elixir_drop(self):
        # Frame 0 (init): elixir=14, shop tiles=40, offers golden_knight(5)
        # Frame 1 (stale after tap!): elixir=9 (dropped!), shop tiles STILL=40 (NOT flipped!)
        # Frame 2 (flipped!): elixir=9, shop tiles=180 (visually changed!), offers new shop
        # Frame 3 (stable!): elixir=9, shop tiles=180 (MAD=0 -> flip finished!)
        f_init = _make_shop_frame(40, 1)
        f_stale_elixir_dropped = _make_shop_frame(40, 2)
        f_flipped = _make_shop_frame(180, 3)
        f_stable = _make_shop_frame(180, 4)

        adb = _TaggedFrameADB([f_stale_elixir_dropped, f_flipped, f_stable, f_stable])

        class _IP:
            def read_elixir(self, screen, rect, force=True):
                m = int(screen[0, 0, 0])
                return 14 if m == 1 else 9

        class _Reader:
            def __init__(self):
                self.image_processor = _IP()

            def phase(self, screen):
                return "deploy"

            def player_hp(self, screen):
                return 10

            def next_opponent_ruler(self, screen):
                return None

            def own_units(self, screen):
                return 3

            def deploy_time_ratio(self, screen):
                return 0.8

            def occupied_bench_slots(self, screen):
                return []

            def board_units(self, screen):
                return []

            def bench_units_detected(self, screen):
                return []

            def shop_cards(self, screen):
                m = int(screen[0, 0, 0])
                if m in (1, 2):
                    # Both init and stale-elixir-dropped still show golden_knight!
                    return [ShopCard("golden_knight", 5, (405, 1460), is_merge=False)]
                return []  # Flipped shop has nothing else to buy

        planner = DeployPlanner(_Reader(), adb)
        planner.board_manager = None
        st = RunState(round_num=3, pivoted=True)
        summary = planner.play(f_init, st, max_buys=4)

        # Must buy golden_knight EXACTLY ONCE (never phantom double-buy on f_stale!)
        self.assertEqual(summary["bought"], ["golden_knight"])
        self.assertEqual(st.copies["golden_knight"], 1)
        self.assertEqual(len(adb.taps), 1)

    def test_stale_shop_guard_skips_phantom_buy_when_elixir_and_bench_unchanged(self):
        # Simulate a swallowed tap on a stale shop: elixir stays 9, bench stays [0],
        # and the card vanished because the previous tap's refresh just finished!
        adb = _TaggedFrameADB(["after_vanished", "after_vanished", "after_vanished"])

        class _IP:
            def read_elixir(self, screen, rect, force=True):
                return 9

        class _Reader:
            def __init__(self):
                self.image_processor = _IP()

            def phase(self, screen):
                return "deploy"

            def player_hp(self, screen):
                return 10

            def next_opponent_ruler(self, screen):
                return None

            def own_units(self, screen):
                return 3

            def deploy_time_ratio(self, screen):
                return 0.8

            def occupied_bench_slots(self, screen):
                return [0]

            def board_units(self, screen):
                return []

            def bench_units_detected(self, screen):
                return []

            def shop_cards(self, screen):
                if screen == "init":
                    return [ShopCard("golden_knight", 5, (405, 1460), is_merge=False)]
                return []

        planner = DeployPlanner(_Reader(), adb)
        planner.board_manager = None
        st = RunState(round_num=3, pivoted=True)
        summary = planner.play("init", st, max_buys=2)
        self.assertEqual(summary["bought"], [])
        self.assertNotIn("golden_knight", st.copies)

    def test_take_reward_never_double_credits_stuck_or_duplicate_panel(self):
        bot = object.__new__(MergeTacticsBot)
        bot._last_reward_claimed_ts = 0.0
        bot._last_reward_sig = None

        class _FakeState:
            def __init__(self):
                self.round_num = 4
                self.plan = ["musketeer"]
                self.copies = {"pekka": 2}
                self.rewards_taken = ["unlock_1"]
                self.current_hp = 4
                self.has_extra_team_size = False

            def star(self, name):
                c = self.copies.get(name, 0)
                return 4 if c >= 8 else (3 if c >= 4 else (2 if c >= 2 else 1))

        state = _FakeState()

        class _Reader:
            def __init__(self, closes):
                self.closes = closes

            def reward_options(self, screen):
                return ["trait_dummy", "troop_copy:pekka"]

            def reward_panel_open(self, screen):
                if self.closes and screen == "closed":
                    return False
                return True

        class _GL:
            def __init__(self, closes):
                self.reader = _Reader(closes)
                self.run_state = state

        # Case A: panel NEVER closes -> must NOT credit reward or pekka copies!
        bot.adb = _TaggedFrameADB(["still_open"] * 20)
        bot.adb.stream_active = False  # skip 0.14s sleep
        bot.game_logic = _GL(closes=False)
        res_stuck = bot.take_reward("open_panel")
        self.assertIsNone(res_stuck)
        self.assertEqual(len(state.rewards_taken), 1)
        self.assertEqual(state.copies["pekka"], 2)

        # Case B: panel closes -> credits ONCE (+2 -> 4 copies), immediate duplicate panel ignored!
        bot.adb = _TaggedFrameADB(["closed", "closed", "closed", "closed"])
        bot.adb.stream_active = False
        bot.game_logic = _GL(closes=True)
        res_ok = bot.take_reward("open_panel")
        self.assertEqual(res_ok, "troop_copy:pekka")
        self.assertEqual(len(state.rewards_taken), 2)
        self.assertEqual(state.copies["pekka"], 4)

        # Duplicate panel seen 0.1s later on same round -> closed without double-credit!
        res_dup = bot.take_reward("open_panel")
        self.assertIsNone(res_dup)
        self.assertEqual(len(state.rewards_taken), 2)
        self.assertEqual(state.copies["pekka"], 4)

    def test_spear_merge_board_sell_and_copy_cap(self):
        # 1. Copies >= 4 must NEVER trigger spear_merge again (no x6 Spear Goblin!)
        st_cap = RunState(round_num=5, pivoted=True)
        st_cap.copies = {"spear_goblin": 4, "knight": 2}
        cards = [ShopCard("spear_goblin", 2, (255, 1460), is_merge=True)]
        for cls in (DeployPlanner, TurnSearchPlanner):
            p = cls(None, None, ruler_id="royale_king")
            _, tag = p.choose_action(cards, 10, st_cap)
            self.assertNotEqual(tag, "spear_merge")

        # 2. _sell_board_pending verifies troop name via SIFT before selling on board
        adb = _TaggedFrameADB(["panel_spear", "sold_frame"])

        class _IP:
            def read_elixir(self, screen, rect, force=True):
                return 12 if screen == "sold_frame" else 7

            def find_template(self, screen, tpl, thr):
                return (450, 420) if screen == "panel_spear" else None

        class _Reader:
            def __init__(self):
                self.image_processor = _IP()

            def phase(self, screen):
                return "deploy"

            def board_units(self, screen):
                return [
                    DetectedUnit(272, 958, 2, 240, 830, row=0, col=0),
                    DetectedUnit(368, 958, 2, 336, 830, row=0, col=1),
                ]

            def identify_unit(self, screen):
                return "spear_goblin" if screen == "panel_spear" else None

        planner = DeployPlanner(_Reader(), adb)
        st = RunState(round_num=4, pivoted=True)
        st.copies = {"spear_goblin": 2, "knight": 2}
        st.board_map = {(0, 0): "knight", (0, 1): "spear_goblin"}
        sold = planner._sell_board_pending("init", st, {"spear_goblin"})
        self.assertEqual(sold, "spear_goblin")
        self.assertNotIn("spear_goblin", st.copies)
        self.assertNotIn((0, 1), st.board_map)
        self.assertIn((0, 0), st.board_map)

    def test_invita_la_casa_self_check_clears_modifier_if_full_cost_charged(self):
        # Buy #1 on invita_la_casa unexpectedly drops elixir 5 -> 2 (cost 3 charged!)
        # -> modifier is cleared immediately so subsequent rounds don't misplay!
        f_init = _make_shop_frame(40, 1)
        f_charged = _make_shop_frame(180, 2)
        f_stable = _make_shop_frame(180, 3)
        adb = _TaggedFrameADB([f_charged, f_stable, f_stable])

        class _IP:
            def read_elixir(self, screen, rect, force=True):
                return 5 if int(screen[0, 0, 0]) == 1 else 2

        class _Reader:
            def __init__(self):
                self.image_processor = _IP()

            def phase(self, screen):
                return "deploy"

            def player_hp(self, screen):
                return 10

            def next_opponent_ruler(self, screen):
                return None

            def own_units(self, screen):
                return 1

            def deploy_time_ratio(self, screen):
                return 0.8

            def occupied_bench_slots(self, screen):
                return []

            def board_units(self, screen):
                return []

            def bench_units_detected(self, screen):
                return []

            def shop_cards(self, screen):
                if int(screen[0, 0, 0]) == 1:
                    return [ShopCard("musketeer", 3, (255, 1460), is_merge=False)]
                return []

        planner = DeployPlanner(_Reader(), adb)
        planner.board_manager = None
        st = RunState(round_num=1, pivoted=False, modifier="invita_la_casa")
        planner.play(f_init, st, max_buys=2)
        self.assertIsNone(st.modifier)
        self.assertEqual(st.round_spent_elixir, 3)

    def test_static_combat_glow_blacklisted_after_second_persistence(self):
        bot = object.__new__(MergeTacticsBot)
        bot._orb_taps = []
        bot._orb_spot_hits = []
        bot._orb_static_blacklist = []
        bot.adb = _TaggedFrameADB(["f"])

        class _Reader:
            def __init__(self):
                self.pts = [(477, 1045)]

            def orbs(self, screen):
                return list(self.pts)

        class _GL:
            def __init__(self):
                self.reader = _Reader()
                self.run_state = RunState()

        bot.game_logic = _GL()

        # First detection -> tapped once
        self.assertEqual(bot.collect_orbs("f"), 1)
        # Simulate cooldown expiry while static glow STILL sits at (477, 1046)
        bot._orb_taps = []
        # Second persistence at same pixel -> blacklisted and skipped!
        self.assertEqual(bot.collect_orbs("f"), 0)
        self.assertEqual(len(bot._orb_static_blacklist), 1)
        # Brand new real orb elsewhere is STILL collected!
        bot.game_logic.reader.pts = [(477, 1045), (250, 800)]
        self.assertEqual(bot.collect_orbs("f"), 1)

    def test_border_free_modifier_templates_zero_cross_match(self):
        br = BoardReader(ImageProcessor())
        names = sorted(br._modifier_icons.keys())
        self.assertGreaterEqual(len(names), 5)
        for n1 in names:
            t1 = br._modifier_icons[n1]
            for n2 in names:
                if n1 == n2:
                    continue
                t2 = br._modifier_icons[n2]
                sc = float(cv2.matchTemplate(t1, t2, cv2.TM_CCOEFF_NORMED)[0, 0])
                self.assertLess(
                    sc,
                    MODIFIER_TM_THRESHOLD - 0.25,
                    f"Templates {n1} and {n2} too similar ({sc:.2f})",
                )


if __name__ == "__main__":
    unittest.main()
