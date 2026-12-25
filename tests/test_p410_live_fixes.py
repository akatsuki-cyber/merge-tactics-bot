"""Regression tests for Hotfix P4.10 (Lot 1 live autopsy fixes):

1. Stale `board_map` ghost hexes (>=2 consecutive scans without a health bar)
   must be pruned so they never inflate `confirmed_board_hexes` and block
   `open_slots` (M5 R5-R6 5v6), while a single missed scan still protects a
   transiently occluded troop.
2. `3* verify` must compare against `expected_3stars` (`copies >= 4`), not just
   `any(3*)`, so phantom 3* copies are clamped even when >=1 real 3* is already
   on board.
3. `surrogate_strong_hold` must NOT freeze 11 elixir at 5 HP (lethal 1-loss
   range in R4-R5, M4 R4 #3/4).
"""

import unittest
from unittest.mock import patch

from config.board_layout import BENCH_CELLS, PLAYER_HEX_ROWS, SHOP_CENTERS
from core.board_manager import BoardManager
from core.board_state import DetectedUnit, ShopCard
from core.expectimax_planner import ExpectimaxPlanner
from core.strategy import DeployPlanner, RunState


class _GhostBoardReader:
    """Simulates M5 R5-R6: 5 real board units + 1 stale non-green hex in board_map."""

    def __init__(self, board_units, bench_units, non_empty_hexes):
        self._board = list(board_units)
        self._bench = list(bench_units)
        self._non_empty = set(non_empty_hexes)
        self.perception = None

    def phase(self, _screen):
        return "deploy"

    def board_units(self, _screen):
        return list(self._board)

    def bench_units_detected(self, _screen):
        return list(self._bench)

    def is_hex_empty(self, _screen, r, c):
        return (r, c) not in self._non_empty

    def occupied_bench_slots(self, _screen):
        return [u.slot_idx for u in self._bench]

    def identify_unit(self, _screen):
        return "magic_archer"


class _DummyAdb:
    def __init__(self):
        self.drags = []
        self.taps = []

    def screenshot(self):
        return "frame"

    def swipe(self, x1, y1, x2, y2, duration_ms=420):
        self.drags.append((x1, y1, x2, y2, duration_ms))

    def tap(self, x, y):
        self.taps.append((x, y))

    def tap_and_screenshot(self, x, y, wait_s=0.2):
        self.taps.append((x, y))
        return "frame_after"


class TestP410LiveFixes(unittest.TestCase):
    def test_stale_board_map_ghost_pruned_after_2_scans_and_6th_unit_deployed(self):
        """M5 R5-R6: 5 real board units + 1 stale ghost hex (3,2) in board_map
        is tolerated on scan #1 (transient occlusion guard), then pruned on scan #2
        so the 6th unit deploys from bench."""
        board_hexes = [(0, 1), (2, 0), (2, 1), (3, 4), (3, 1)]
        board_units = [
            DetectedUnit(
                x=PLAYER_HEX_ROWS[r][c][0],
                y=PLAYER_HEX_ROWS[r][c][1],
                star=3 if (r, c) == (3, 4) else 2,
                bar_x=PLAYER_HEX_ROWS[r][c][0],
                bar_y=PLAYER_HEX_ROWS[r][c][1] - 40,
                row=r,
                col=c,
            )
            for (r, c) in board_hexes
        ]
        bx, by = BENCH_CELLS[0]
        bench_units = [DetectedUnit(x=bx, y=by, star=2, bar_x=bx, bar_y=by - 40, slot_idx=0)]
        reader = _GhostBoardReader(
            board_units=board_units,
            bench_units=bench_units,
            non_empty_hexes=set(board_hexes) | {(3, 2)},
        )
        adb = _DummyAdb()
        bm = BoardManager(reader, adb)

        state = RunState(round_num=5, pivoted=True)
        state.copies = {
            "knight": 2,
            "firecracker": 2,
            "giant_skeleton": 2,
            "musketeer": 4,
            "bomber": 2,
            "magic_archer": 2,
        }
        state.board_map = {
            (0, 1): "knight",
            (2, 0): "firecracker",
            (2, 1): "giant_skeleton",
            (3, 4): "musketeer",
            (3, 1): "bomber",
            (3, 2): "magic_archer",  # stale ghost hex!
        }

        with patch("core.board_manager.time.sleep", return_value=None):
            acts1 = bm.optimize("frame", state, allow_deploy=True, budget=5.0)
            self.assertEqual(acts1["deploys"], 0)  # scan #1 still protects transient occlusion
            self.assertIn((3, 2), state.board_map)

            acts2 = bm.optimize("frame", state, allow_deploy=True, budget=5.0)
            self.assertNotIn((3, 2), state.board_map)
            self.assertEqual(acts2["deploys"], 1)
            self.assertGreaterEqual(len(adb.drags), 1)

    def test_trait_dummy_never_pruned_as_ghost(self):
        """Invariant 4: trait_dummy must NOT be pruned even after 2 scans."""
        board_units = [
            DetectedUnit(PLAYER_HEX_ROWS[0][1][0], PLAYER_HEX_ROWS[0][1][1], 2, 0, 0, row=0, col=1),
            DetectedUnit(PLAYER_HEX_ROWS[3][4][0], PLAYER_HEX_ROWS[3][4][1], 2, 0, 0, row=3, col=4),
        ]
        bx, by = BENCH_CELLS[0]
        bench_units = [DetectedUnit(bx, by, 1, bx, by - 40, slot_idx=0)]
        reader = _GhostBoardReader(
            board_units=board_units,
            bench_units=bench_units,
            non_empty_hexes={(0, 1), (3, 4), (0, 2)},
        )
        adb = _DummyAdb()
        bm = BoardManager(reader, adb)

        state = RunState(round_num=1, pivoted=True)
        state.num_dummies = 1
        state.copies = {"knight": 2, "musketeer": 2, "goblin": 1}
        state.board_map = {
            (0, 1): "knight",
            (3, 4): "musketeer",
            (0, 2): "trait_dummy",
        }

        with patch("core.board_manager.time.sleep", return_value=None):
            bm.optimize("frame", state, allow_deploy=True, budget=5.0)
            acts2 = bm.optimize("frame", state, allow_deploy=True, budget=5.0)

        self.assertEqual(state.board_map.get((0, 2)), "trait_dummy")
        self.assertEqual(acts2["deploys"], 0)

    def test_3star_verify_clamps_phantom_when_another_3star_already_exists(self):
        """M5 R4: if musketeer 3* is already on board (1 visual 3*), buying a 4th
        firecracker that leaves visual 3* count at 1 (< expected 2) must clamp 4->3."""

        class _Reader3Star:
            def __init__(self):
                self.elixirs = [10, 8, 8]
                self.calls = 0
                self.image_processor = self
                self.perception = None

            def read_elixir(self, _s, _rect=None, force=False):
                return self.elixir(_s)

            def phase(self, _s):
                return "deploy"

            def elixir(self, _s):
                idx = min(self.calls, len(self.elixirs) - 1)
                self.calls += 1
                return self.elixirs[idx]

            def shop_cards(self, _s):
                if self.calls <= 1:
                    return [ShopCard("firecracker", 2, SHOP_CENTERS[0], is_merge=True)]
                return []

            def board_units(self, _s):
                # Always 1 visual 3* (musketeer), never increases to 2!
                return [
                    DetectedUnit(PLAYER_HEX_ROWS[3][4][0], PLAYER_HEX_ROWS[3][4][1], 3, 0, 0, row=3, col=4),
                    DetectedUnit(PLAYER_HEX_ROWS[0][1][0], PLAYER_HEX_ROWS[0][1][1], 2, 0, 0, row=0, col=1),
                ]

            def bench_units_detected(self, _s):
                return []

            def occupied_bench_slots(self, _s):
                return []

            def deploy_time_ratio(self, _s):
                return 0.8

            def own_units(self, _s):
                return 2

            def unit_count(self, _s):
                return 2

            def player_hp(self, _s):
                return 8

            def all_players_hp(self, _s):
                return [8, 8, 8, 8]

        adb = _DummyAdb()
        reader = _Reader3Star()
        planner = DeployPlanner(reader, adb, ruler_id="royale_king", tap_delay=0.0)
        state = RunState(round_num=4, pivoted=True)
        state.copies = {"musketeer": 4, "firecracker": 3, "knight": 2}

        with patch("core.strategy.wait_for_frame", return_value=("frame_post", False)):
            planner.play("frame_before", state, max_buys=2, dry_run=False)

        self.assertEqual(state.copies["firecracker"], 3)
        self.assertIn("firecracker", state.clamped_3star_once)
        self.assertEqual(state.copies["musketeer"], 4)

    def test_surrogate_strong_hold_blocked_at_5_hp(self):
        """M4 R4: at 5 HP (1-loss lethal range), Expectimax must NOT hold 11 elixir
        with surrogate_strong_hold even if surrogate p=0.98."""
        planner = ExpectimaxPlanner(reader=None, adb=None, ruler_id="royale_king")
        state = RunState(round_num=4, pivoted=True)
        state.current_hp = 5
        state.copies = {
            "giant": 2,
            "musketeer": 2,
            "pekka": 2,
            "spear_goblin": 3,
            "dart_goblin": 3,
            "magic_archer": 1,
        }
        cards = [
            ShopCard("witch", 4, SHOP_CENTERS[0]),
            ShopCard("royal_ghost", 3, SHOP_CENTERS[1]),
            ShopCard("valkyrie", 3, SHOP_CENTERS[2]),
        ]
        action, reason = planner.choose_action(cards, elixir=11, state=state)
        self.assertNotIn("surrogate_strong_hold", reason)
        self.assertIsNotNone(action)


if __name__ == "__main__":
    unittest.main()
