"""Regression tests for the 5 real live bugs uncovered in the P0+P1+P2 5-match run."""

import os
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import bot as bot_mod
from bot import MergeTacticsBot, _is_valid_chained_options, _reward_exclusive_tier
from config.board_layout import MODIFIER_TM_THRESHOLD, SHOP_TILES
from core.board_state import BoardReader, DetectedUnit, ShopCard
from core.image_processing import ImageProcessor
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner
from core.watchdog import BotWatchdog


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
                # 0.15 margin below MODIFIER_TM_THRESHOLD (0.82): invita_la_casa & mystery_shop
                # share the same Supercell cream-card + blue-quadrant sprite (~0.63).
                self.assertLess(
                    sc,
                    MODIFIER_TM_THRESHOLD - 0.15,
                    f"Templates {n1} and {n2} too similar ({sc:.2f})",
                )

    def test_chained_reward_guards_reject_fading_t1_and_preserve_real_chained_panels(self):
        # Tier-exclusive classification sanity
        self.assertEqual(_reward_exclusive_tier("extra_elixir"), 1)
        self.assertEqual(_reward_exclusive_tier("equipment_axe"), 1)
        self.assertEqual(_reward_exclusive_tier("trait_dummy"), 2)
        self.assertEqual(_reward_exclusive_tier("trait_emblem_warrior"), 2)
        self.assertEqual(_reward_exclusive_tier("team_size"), 3)
        self.assertEqual(_reward_exclusive_tier("legendary_equipment_dagger"), 3)
        self.assertIsNone(_reward_exclusive_tier("unlock_1"))
        self.assertIsNone(_reward_exclusive_tier("troop_copy:knight"))

        # M5 R2 fading partial panel: (None, 'equipment_wings') is NOT a chained T2 panel
        self.assertFalse(
            _is_valid_chained_options((None, "equipment_wings"), ("extra_elixir", "equipment_wings"), 1)
        )
        # M2 R2 fading misread panel: ('extra_elixir', 'equipment_axe') has T1-exclusive icons -> NOT T2!
        self.assertFalse(
            _is_valid_chained_options(("extra_elixir", "equipment_axe"), ("steady_income", "equipment_axe"), 1)
        )
        # T3 can never chain into a nonexistent T4
        self.assertFalse(_is_valid_chained_options(("team_size", "unlock_1"), ("unlock_1", "troop_copy:knight"), 3))
        # Real T1 -> T2 and T2 -> T3 transitions ARE accepted
        self.assertTrue(
            _is_valid_chained_options(("merge_elixir", "trait_dummy"), ("steady_income", "equipment_axe"), 1)
        )
        self.assertTrue(
            _is_valid_chained_options(("team_size", "unlock_1"), ("unlock_1", None), 2)
        )

        # End-to-end M2 R2 regression: fading T1 frame ('extra_elixir', 'equipment_axe')
        # must NOT falsely chain, and re-entering take_reward with fading T1 within 4s must NOT credit T2!
        bot = object.__new__(MergeTacticsBot)
        bot._last_reward_claimed_ts = 0.0
        bot._last_reward_sig = None
        bot.save_unknown_rewards = lambda s, opts: None
        st = RunState(round_num=2, current_hp=6)

        class _FadeReader:
            def reward_panel_open(self, f):
                return f != "closed"

            def reward_options(self, f):
                if f == "t1_open":
                    return ["steady_income", "equipment_axe"]
                if f == "t1_fading_glitch":
                    return ["extra_elixir", "equipment_axe"]
                if f == "t2_chained":
                    return ["trait_dummy", "merge_elixir"]
                if f == "unknown_open":
                    return [None, None]
                return [None, None]

        class _GL:
            def __init__(self, r):
                self.reader = r
                self.run_state = st

        bot.game_logic = _GL(_FadeReader())
        bot.adb = _TaggedFrameADB(["t1_fading_glitch", "closed", "closed"])
        bot.adb.stream_active = True
        with patch.object(bot_mod.time, "sleep", lambda _t: None):
            res1 = bot.take_reward("t1_open")
        self.assertEqual(res1, "steady_income")
        self.assertEqual(st.rewards_taken, ["steady_income"])

        # Simulate fading T1 glitch frame slipping back into take_reward immediately after T1 claim
        bot.adb = _TaggedFrameADB(["closed", "closed"])
        bot.adb.stream_active = True
        res_ghost = bot.take_reward("t1_fading_glitch")
        self.assertIsNone(res_ghost)
        self.assertEqual(st.rewards_taken, ["steady_income"])  # No phantom T2!

        # Fading panel that closes during _icons_settled must abort without crediting "unknown"
        bot.adb = _TaggedFrameADB(["closed", "closed"])
        bot.adb.stream_active = True
        res_closed_settle = bot.take_reward("unknown_open")
        self.assertIsNone(res_closed_settle)
        self.assertEqual(st.rewards_taken, ["steady_income"])

        # Real T2 panel claiming trait_dummy increments state.num_dummies
        bot.adb = _TaggedFrameADB(["closed", "closed"])
        bot.adb.stream_active = False
        res2 = bot.take_reward("t2_chained")
        self.assertEqual(res2, "trait_dummy")
        self.assertEqual(st.num_dummies, 1)
        self.assertEqual(st.rewards_taken, ["steady_income", "trait_dummy"])

        # Genuine unknown reward (panel stays open while settling, then closes on tap) returns "unknown"
        bot.adb = _TaggedFrameADB(["unknown_open"] * 10 + ["closed"])
        bot.adb.stream_active = False
        res3 = bot.take_reward("unknown_open")
        self.assertEqual(res3, "unknown")
        self.assertEqual(len(st.rewards_taken), 3)

    def test_post_reconnect_no_elixir_skips_play_and_handles_end_screen(self):
        bot = object.__new__(MergeTacticsBot)
        bot.watchdog = BotWatchdog()
        bot.watchdog._frozen_count = 25
        bot.watchdog._last_progress_ts = 0.0
        bot._deploy_played = True
        bot._deploy_done_elixir = 4
        bot._last_phase = "battle"
        bot._last_deploy_ts = time.time()
        bot._last_quest_ts = 0.0
        bot._last_reward_claimed_ts = 0.0
        bot._last_reward_sig = None
        bot._idle_non_match_since = 123.0
        bot._last_dismiss_tap_ts = 0.0
        bot._summary_logged = False
        bot._pending_round_record = {"round": 4, "elixir_end": 2}
        bot._modifier_captured_match = None
        bot._orb_taps = [(100, 100, time.time())]
        bot._orb_spot_hits = [[100, 100, 1]]
        bot._orb_static_blacklist = [(100, 100)]
        bot._retry_popup_times = []

        # Create synthetic retry template & frame matching it at (200, 860)
        tpl = np.full((20, 40, 3), 50, dtype=np.uint8)
        tpl[4:16, 6:34] = (20, 180, 240)
        bot._retry_tpl = tpl
        popup_frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        popup_frame[860:880, 200:240] = tpl
        reconnecting_frame = np.zeros((1600, 900, 3), dtype=np.uint8)

        play_calls = []
        end_calls = []

        class _IP:
            def read_elixir(self, s, rect, force=True):
                return None  # Reconnecting / eliminated overlay: elixir HUD absent!

        class _Reader:
            def reward_panel_open(self, s):
                return False

            def player_hp(self, s):
                return 3

            def quest_icon(self, s):
                return None

            def all_players_hp(self, s):
                return None, None

        class _GL:
            def __init__(self):
                self.reader = _Reader()
                self.run_state = RunState(round_num=4, current_hp=3)
                self.planner = type(
                    "P", (), {"ruler": type("Ru", (), {"id": "royale_king"})(), "board_manager": None}
                )()

            def phase(self, s):
                return "deploy"

            def deploy_phase(self, s, orb_collector=None):
                play_calls.append(s)
                return {"elixir": None, "reason": "no_elixir"}

        bot.image_processor = _IP()
        bot.game_logic = _GL()
        bot.adb = _TaggedFrameADB([reconnecting_frame, reconnecting_frame])
        bot.adb.stream_active = False

        # 1. handle_disconnect_popup must reset watchdog properly (not nonexistent _last_transition_ts!)
        self.assertTrue(bot.handle_disconnect_popup(popup_frame))
        self.assertEqual(bot.watchdog._frozen_count, 0)
        self.assertGreater(bot.watchdog._last_progress_ts, 0.0)
        self.assertEqual(bot._orb_static_blacklist, [])

        # 2. handle_deploy_phase with reason="no_elixir" must NOT clobber _pending_round_record
        orig_rec = bot._pending_round_record
        bot.handle_deploy_phase(reconnecting_frame)
        self.assertIs(bot._pending_round_record, orig_rec)

        # 3. run() must skip handle_deploy_phase when elixir is None and call handle_end_screen
        play_calls.clear()
        bot.adb = _TaggedFrameADB([reconnecting_frame])
        bot.collect_orbs = lambda s, is_battle=None: 0
        bot.handle_deploy_phase = lambda s: (play_calls.append(s) or {"elixir": None, "reason": "no_elixir"})

        def _fake_end(s, stop_on_rematch=False):
            end_calls.append(stop_on_rematch)
            return "finished"

        bot.handle_end_screen = _fake_end
        with patch.object(bot_mod.time, "sleep", lambda _t: None):
            bot.run(auto_search=False, max_matches=1)

        self.assertEqual(play_calls, [])
        self.assertEqual(end_calls, [True])

    def test_rematch_resets_last_deploy_ts_and_watchdog_preserving_r1_modifier(self):
        bot = object.__new__(MergeTacticsBot)
        bot.watchdog = BotWatchdog()
        bot.watchdog._frozen_count = 12
        bot._deploy_played = True
        bot._deploy_done_elixir = 5
        bot._last_phase = "battle"
        bot._last_deploy_ts = time.time() - 120.0  # >90s ago from Match 1!
        bot._last_quest_ts = time.time()
        bot._last_reward_claimed_ts = time.time()
        bot._last_reward_sig = (4, ("team_size", "unlock_1"))
        bot._summary_logged = True
        bot._pending_round_record = {"round": 4}
        bot._orb_taps = [(10, 10, time.time())]
        bot._orb_spot_hits = [[10, 10, 2]]
        bot._orb_static_blacklist = [(10, 10)]
        bot.adb = _TaggedFrameADB(["rematch_screen"])
        bot.adb.stream_active = False

        class _IP:
            def find_template(self, s, tpl, thr):
                return (286, 1477) if "rematch" in tpl else None

        class _Reader:
            def results_placement(self, s):
                return 2

        start_runs = []

        class _GL:
            def __init__(self):
                self.reader = _Reader()
                self.run_state = RunState(round_num=4)
                self.planner = type("P", (), {"ruler": type("Ru", (), {"label": "Royale King", "id": "royale_king"})()})()
                self.planner_mode = "expectimax"

            def start_run(self):
                start_runs.append(1)
                self.run_state = RunState(round_num=1)

            def deploy_phase(self, s, orb_collector=None):
                return {"elixir": 5, "reason": "done"}

        bot.image_processor = _IP()
        bot.game_logic = _GL()

        with patch.object(bot_mod.time, "sleep", lambda _t: None):
            res = bot.handle_end_screen("rematch_screen", stop_on_rematch=False)
        self.assertEqual(res, "rematch")
        self.assertEqual(bot._last_deploy_ts, 0.0)
        self.assertEqual(bot._last_quest_ts, 0.0)
        self.assertEqual(bot._orb_taps, [])
        self.assertEqual(bot._orb_static_blacklist, [])
        self.assertEqual(bot.watchdog._frozen_count, 0)
        self.assertEqual(len(start_runs), 1)

        # Match 2 R1 detects modifier BEFORE handle_deploy_phase; must NOT be wiped by >90s gap!
        bot.game_logic.run_state.modifier = "negocios_fructiferos"
        bot.handle_deploy_phase("r1_screen")
        self.assertEqual(len(start_runs), 1)
        self.assertEqual(bot.game_logic.run_state.modifier, "negocios_fructiferos")


if __name__ == "__main__":
    unittest.main()
