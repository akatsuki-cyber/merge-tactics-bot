"""Regression tests for Hotfix P4.3 (30-match overnight forensic fixes)."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from config.quest_rewards import score_any
from core.board_manager import BoardManager, DRAG_DURATION_MS
from core.board_state import DetectedUnit, ShopCard
from core.strategy import DeployPlanner, RunState


class _StubIP:
    def find_template(self, shot, tpl, thr):
        return (500, 1200)

    def read_elixir(self, screen, rect, force=True):
        return 12


class _StubADB:
    def __init__(self, control_active=False):
        self.control_active = control_active
        self.stream_active = False
        self.taps = []
        self.swipes = []

    def tap(self, x, y):
        self.taps.append((x, y))

    def swipe(self, x1, y1, x2, y2, duration_ms=520):
        self.swipes.append((x1, y1, x2, y2, duration_ms))

    def screenshot(self):
        return "frame"


class _StubBenchReader:
    def __init__(self, bench_names, bench_stars):
        self.image_processor = _StubIP()
        self._bench_names = bench_names
        self._bench_stars = bench_stars
        self._cursor = 0

    def phase(self, screen):
        return "deploy"

    def occupied_bench_slots(self, screen):
        return sorted(self._bench_names.keys())

    def bench_units_detected(self, screen):
        return [
            DetectedUnit(x=100 + 80 * i, y=1260, star=self._bench_stars[i], bar_x=85 + 80 * i, bar_y=1200, slot_idx=i)
            for i in sorted(self._bench_names.keys())
        ]

    def identify_unit(self, screen):
        if self._cursor < len(self._bench_names):
            idx = sorted(self._bench_names.keys())[self._cursor]
            self._cursor += 1
            return self._bench_names[idx]
        return next(iter(self._bench_names.values()))


class TestP43OvernightFixes(unittest.TestCase):
    def test_can_sell_as_1star_copy_invariant(self):
        st = RunState()
        st.copies = {
            "goblin_machine": 2,  # single 2* (0 x 1* exist!) -> NEVER sell even if vis_star==1
            "musketeer": 3,       # 2* on board + 1* on bench -> safe to sell 1* on bench
            "valkyrie": 3,        # 2* + 1* but NOT in board_map -> protect (could be occluded 2*)
            "archer": 4,          # 3* on board -> any 1* on bench is excess duplicate!
            "bomber": 1,          # single 1* -> safe to sell
        }
        st.board_map = {(3, 1): "musketeer", (3, 0): "archer"}

        self.assertFalse(DeployPlanner._can_sell_as_1star("goblin_machine", 1, st))
        self.assertTrue(DeployPlanner._can_sell_as_1star("musketeer", 1, st))
        self.assertFalse(DeployPlanner._can_sell_as_1star("valkyrie", 1, st))
        self.assertTrue(DeployPlanner._can_sell_as_1star("archer", 1, st))
        self.assertTrue(DeployPlanner._can_sell_as_1star("bomber", 1, st))
        self.assertFalse(DeployPlanner._can_sell_as_1star("musketeer", 2, st))

    def test_sell_excess_1star_of_3star_keeps_3star_copies(self):
        st = RunState()
        st.copies = {"archer": 4, "knight": 4}
        st.board_map = {(3, 0): "archer", (0, 2): "knight"}
        reader = _StubBenchReader({0: "archer"}, {0: 1})
        planner = DeployPlanner(reader, _StubADB())

        sold = planner._sell_bench_unit("frame", st, allow_any_1star=True)
        self.assertEqual(sold, "archer")
        self.assertEqual(st.copies.get("archer"), 4)

    def test_sell_2star_overflow_unblocks_r9_full_bench(self):
        st = RunState()
        st.round_num = 9
        st.copies = {"archer": 4, "knight": 4, "pekka": 2}
        st.board_map = {(3, 0): "archer", (0, 2): "knight"}
        reader = _StubBenchReader({0: "pekka"}, {0: 2})
        planner = DeployPlanner(reader, _StubADB())

        # Without overflow flag: protected 2* is NOT sold
        self.assertIsNone(
            planner._sell_bench_unit("frame", st, allow_any_1star=True, allow_2star_overflow=False)
        )
        # With late-game overflow (R5+, elixir >= 10): off-board 2* IS sold so 34 elixir isn't wasted!
        reader._cursor = 0
        sold = planner._sell_bench_unit(
            "frame", st, allow_any_1star=True, allow_2star_overflow=True
        )
        self.assertEqual(sold, "pekka")

    def test_board_manager_deploys_into_open_slot_despite_orb_shadow_hexes(self):
        """Regression for Match #5 R7 (4v6) & Match #20 R9 (5v6): non-green empty hexes must not block deploy!"""
        board_5 = [
            DetectedUnit(x=240, y=890, star=3, bar_x=220, bar_y=820, row=0, col=1),
            DetectedUnit(x=440, y=890, star=3, bar_x=420, bar_y=820, row=0, col=2),
            DetectedUnit(x=240, y=1188, star=3, bar_x=220, bar_y=1110, row=3, col=0),
            DetectedUnit(x=340, y=1188, star=3, bar_x=320, bar_y=1110, row=3, col=1),
            DetectedUnit(x=640, y=1188, star=2, bar_x=620, bar_y=1110, row=3, col=4),
        ]
        bench_1 = [DetectedUnit(x=250, y=1280, star=2, bar_x=230, bar_y=1200, slot_idx=1)]

        class _OrbShadowReader:
            def phase(self, s):
                return "deploy"

            def board_units(self, s):
                return list(board_5)

            def bench_units_detected(self, s):
                return list(bench_1)

            def is_hex_empty(self, s, r, c):
                # Simulate 2 empty hexes covered by orbs/shadows -> len(occupied_hexes) == 7 > team_cap(6)!
                if (r, c) in {(0, 1), (0, 2), (3, 0), (3, 1), (3, 4), (1, 2), (2, 2)}:
                    return False
                return True

            def identify_unit(self, s):
                return "musketeer"

        adb = _StubADB()
        bm = BoardManager(_OrbShadowReader(), adb)
        st = RunState()
        st.round_num = 9
        st.pivoted = True
        st.copies = {"musketeer": 2, "knight": 4, "archer": 4, "bomber": 4, "firecracker": 4, "valkyrie": 2}
        actions = bm.optimize("frame", st, allow_deploy=True, budget=4.0)
        self.assertEqual(actions["deploys"], 1)
        self.assertGreaterEqual(len(adb.swipes), 1)
        # First swipe must originate from bench[1] and land on a clean green hex (not orb/shadow hexes)
        self.assertEqual(adb.swipes[0][0], 250)
        self.assertIn("musketeer", st.board_map.values())

    def test_board_manager_ground_truth_clamps_phantom_3star(self):
        board_no_3 = [
            DetectedUnit(x=240, y=890, star=2, bar_x=220, bar_y=820, row=0, col=1),
            DetectedUnit(x=440, y=890, star=2, bar_x=420, bar_y=820, row=0, col=2),
            DetectedUnit(x=340, y=1188, star=2, bar_x=320, bar_y=1110, row=3, col=1),
        ]

        class _No3Reader:
            def phase(self, s):
                return "deploy"

            def board_units(self, s):
                return list(board_no_3)

            def bench_units_detected(self, s):
                return []

            def is_hex_empty(self, s, r, c):
                return (r, c) not in {(0, 1), (0, 2), (3, 1)}

            def identify_unit(self, s):
                return None

        bm = BoardManager(_No3Reader(), _StubADB())
        st = RunState()
        st.round_num = 5
        st.copies = {"knight": 4, "archer": 5, "bomber": 2}
        bm.optimize("frame", st, allow_deploy=True, budget=2.0)
        self.assertEqual(st.copies["knight"], 3)
        self.assertEqual(st.copies["archer"], 3)
        self.assertEqual(st.copies["bomber"], 2)

    def test_drag_preserves_explicit_slow_retry_duration_on_binary_control(self):
        adb = _StubADB(control_active=True)
        bm = BoardManager(None, adb)
        bm._drag(100, 1200, 400, 1000, duration_ms=DRAG_DURATION_MS)
        bm._drag(100, 1200, 400, 1000, duration_ms=580)
        self.assertEqual(adb.swipes[0][4], 360)
        self.assertEqual(adb.swipes[1][4], 580)

    def test_late_game_rich_cycle_cap_and_5cost_unblock(self):
        planner = DeployPlanner(None, None)
        st = RunState()
        st.round_num = 6
        st.pivoted = True
        st.current_hp = 8
        st.copies = {
            "archer": 4, "knight": 4, "musketeer": 2,
            "valkyrie": 2, "firecracker": 2, "dart_goblin": 2,
        }
        st.round_cycle_buys = planner.weights.max_cycle_buys  # hit base cap
        cards_cheap = [
            ShopCard(name="bomber", cost=2, center=(260, 1450)),
            ShopCard(name="dark_prince", cost=3, center=(450, 1450)),
        ]
        card, tag = planner.choose_action(cards_cheap, elixir=9, state=st)
        self.assertEqual(tag, "cycle")
        self.assertEqual(card.name, "bomber")

        cards_5cost = [
            ShopCard(name="skeleton_king", cost=5, center=(260, 1450)),
            ShopCard(name="boss_bandit", cost=5, center=(450, 1450)),
        ]
        card2, tag2 = planner.choose_action(cards_5cost, elixir=9, state=st)
        self.assertEqual(tag2, "cycle")
        self.assertIsNotNone(card2)

    def test_new_reward_templates_present_and_scored(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for fn in (
            "equipment_wings.png",
            "trait_emblem_assassin.png",
            "trait_emblem_superstar.png",
            "trait_emblem_undead.png",
        ):
            p = os.path.join(root, "templates", "rewards", fn)
            self.assertTrue(os.path.exists(p), f"Missing template {p}")
        self.assertEqual(score_any("equipment_wings", tier=1), 30)
        self.assertEqual(score_any("trait_emblem_assassin", tier=2), 20)
        self.assertEqual(score_any("trait_emblem_superstar", tier=2), 20)
        self.assertEqual(score_any("trait_emblem_undead", tier=2), 20)


if __name__ == "__main__":
    unittest.main()
