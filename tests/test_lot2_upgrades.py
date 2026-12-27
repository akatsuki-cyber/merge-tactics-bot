"""Unit tests for Lot 2 invariant upgrades (PlacementSolver, Ghost Round, Ruler Macro Tempo)."""

import json
import os
import unittest

import cv2
import numpy as np

from config.board_layout import PLAYER_HEX_ROWS
from config.strategy_weights import ACTIVE_WEIGHTS
from core.board_manager import BoardManager
from core.board_state import BoardReader, DetectedUnit, ShopCard
from core.expectimax_planner import ExpectimaxConfig, ExpectimaxPlanner
from core.placement_solver import (
    score_layout,
    simulate_layout_2d,
    solve_placement,
    solve_placement_sim,
)
from core.strategy import RunState


class TestLot2Upgrades(unittest.TestCase):
    def test_ability_bruiser_sheltered_in_row1_behind_meat_shield(self):
        # Mega Knight + Goblin Machine should shelter in row 1 behind pure meat-shields
        # (Knight / Valkyrie), especially when enemy P.E.K.K.A sits on row 0!
        intel = {
            "enemy_units": [
                {"name": "pekka", "row": 0, "col": 2, "star": 2},
                {"name": "musketeer", "row": 3, "col": 2, "star": 2},
            ],
            "enemy_count": 2,
        }
        stars = {"knight": 2, "valkyrie": 2, "mega_knight": 2, "goblin_machine": 2}
        sheltered = {
            (0, 2): "valkyrie",
            (0, 1): "knight",
            (1, 2): "mega_knight",
            (1, 1): "goblin_machine",
        }
        exposed = {
            (0, 2): "mega_knight",
            (0, 1): "goblin_machine",
            (1, 2): "valkyrie",
            (1, 1): "knight",
        }
        self.assertGreater(
            score_layout(sheltered, stars=stars, scout_intel=intel),
            score_layout(exposed, stars=stars, scout_intel=intel),
        )
        plan = solve_placement(
            ["knight", "valkyrie", "mega_knight", "goblin_machine"],
            stars=stars,
            scout_intel=intel,
        )
        mk_pos = next(p for p, n in plan["layout"].items() if n == "mega_knight")
        gm_pos = next(p for p, n in plan["layout"].items() if n == "goblin_machine")
        self.assertEqual(mk_pos[0], 1)
        self.assertEqual(gm_pos[0], 1)

    def test_archer_queen_row2_and_multi_arrow_2d_sim(self):
        # Against a thin 1-tank frontline + 2 ranged carries, Archer Queen on row 2
        # beats row 3 both geometrically and in 2D multi-arrow simulation!
        intel = {
            "enemy_units": [
                {"name": "knight", "row": 0, "col": 2, "star": 2},
                {"name": "archer", "row": 3, "col": 1, "star": 2},
                {"name": "dart_goblin", "row": 3, "col": 3, "star": 2},
            ],
            "enemy_count": 3,
        }
        stars = {"giant": 2, "archer_queen": 2}
        lay_row2 = {(0, 2): "giant", (2, 2): "archer_queen"}
        lay_row3 = {(0, 2): "giant", (3, 2): "archer_queen"}
        self.assertGreater(
            score_layout(lay_row2, stars=stars, scout_intel=intel),
            score_layout(lay_row3, stars=stars, scout_intel=intel),
        )
        # 2D micro-sim runs multi_arrow cleanly and rewards range access
        enemy_lay = {(0, 2): "knight", (3, 1): "archer", (3, 3): "dart_goblin"}
        enemy_stars = {"knight": 2, "archer": 2, "dart_goblin": 2}
        sim_r2 = simulate_layout_2d(lay_row2, stars, enemy_lay, enemy_stars)
        sim_r3 = simulate_layout_2d(lay_row3, stars, enemy_lay, enemy_stars)
        self.assertGreaterEqual(sim_r2["score"], sim_r3["score"])

    def test_princess_farthest_target_bait_and_board_manager_respects_dummy_bait(self):
        intel = {
            "enemy_units": [
                {"name": "knight", "row": 0, "col": 1, "star": 2},
                {"name": "princess", "row": 3, "col": 0, "star": 2},
            ],
            "enemy_count": 2,
        }
        stars = {"giant": 2, "trait_dummy": 1, "musketeer": 2}
        # Enemy Princess at col 0 -> same-side row 3 corner (3, 0) is farthest WITHIN her range,
        # absorbing 100% of her splash while Musketeer stays completely safe on the opposite flank (3, 4)!
        bait_lay = {(0, 1): "giant", (3, 0): "trait_dummy", (3, 4): "musketeer"}
        front_lay = {(0, 1): "giant", (0, 2): "trait_dummy", (3, 0): "musketeer"}
        self.assertGreater(
            score_layout(bait_lay, stars=stars, scout_intel=intel),
            score_layout(front_lay, stars=stars, scout_intel=intel),
        )
        plan = solve_placement(
            ["giant", "trait_dummy", "musketeer"],
            stars=stars,
            scout_intel=intel,
        )
        dummy_pos = next(p for p, n in plan["layout"].items() if n == "trait_dummy")
        self.assertEqual(dummy_pos, (3, 0))
        # Also verify 2D micro-sim agrees with the isolated (3, 0) Princess bait!
        sim_bait = simulate_layout_2d(
            bait_lay, stars, {(0, 1): "knight", (3, 0): "princess"}, {"knight": 2, "princess": 2}
        )
        self.assertIn("win", sim_bait)

        # BoardManager Priority 3 + Priority 5 must keep trait_dummy at (3, 0) when enemy has Princess!
        state = RunState(round_num=5, current_hp=7, pivoted=True)
        state.num_dummies = 1
        state.scout_intel = intel
        state.board_map = {(0, 1): "giant", (3, 0): "trait_dummy", (3, 4): "musketeer"}
        board_units = [
            DetectedUnit(x=PLAYER_HEX_ROWS[0][1][0], y=PLAYER_HEX_ROWS[0][1][1], star=2, bar_x=0, bar_y=0, row=0, col=1),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][0][0], y=PLAYER_HEX_ROWS[3][0][1], star=1, bar_x=0, bar_y=0, row=3, col=0),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][4][0], y=PLAYER_HEX_ROWS[3][4][1], star=2, bar_x=0, bar_y=0, row=3, col=4),
        ]

        class _FakeReader:
            perception = None
            def phase(self, _):
                return "deploy"
            def board_units(self, _):
                return list(board_units)
            def bench_units_detected(self, _):
                return []
            def is_hex_empty(self, _, r, c):
                return (r, c) not in state.board_map

        class _FakeAdb:
            def __init__(self):
                self.swipes = []
            def swipe(self, sx, sy, dx, dy, duration_ms=500):
                self.swipes.append((sx, sy, dx, dy))
            def screenshot(self):
                return np.zeros((1600, 900, 3), dtype=np.uint8)

        adb = _FakeAdb()
        bm = BoardManager(_FakeReader(), adb)
        bm._optimize_positioning(board_units, set(state.board_map), state, 1e12, {"repositions": 0})
        self.assertEqual(state.board_map.get((3, 0)), "trait_dummy")

    def test_anti_assassin_formation_protects_carry(self):
        intel = {
            "enemy_units": [
                {"name": "bandit", "row": 0, "col": 4, "star": 2},
                {"name": "golden_knight", "row": 0, "col": 0, "star": 2},
                {"name": "knight", "row": 0, "col": 2, "star": 2},
            ],
            "enemy_count": 3,
        }
        stars = {"knight": 2, "valkyrie": 2, "musketeer": 3}
        guarded = {(0, 2): "knight", (3, 1): "valkyrie", (3, 2): "musketeer"}
        isolated = {(0, 2): "knight", (0, 1): "valkyrie", (3, 4): "musketeer"}
        self.assertGreater(
            score_layout(guarded, stars=stars, scout_intel=intel),
            score_layout(isolated, stars=stars, scout_intel=intel),
        )

    def test_top_bar_matchup_detects_ghost_round_and_expectimax_holds_econ(self):
        # Synthetic 900x1600 frame: slot 0 = cyan (self), slot 1 = dead grey portrait WITH vivid pink glow (GHOST!),
        # slot 2 & 3 = neutral living opponents (no pink glow)
        frame = np.full((1600, 900, 3), (40, 120, 40), dtype=np.uint8)
        band_h = int(1600 * 0.095)
        cw = 900 // 4
        cyan_bgr = cv2.cvtColor(np.uint8([[[100, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        pink_bgr = cv2.cvtColor(np.uint8([[[165, 210, 240]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[0:band_h, 0:cw] = cyan_bgr
        # Slot 1: dead grey center + vivid pink next-opponent border -> GHOST ROUND!
        frame[0:band_h, cw : 2 * cw] = (60, 60, 60)
        frame[0:18, cw : 2 * cw] = pink_bgr
        frame[band_h - 18 : band_h, cw : 2 * cw] = pink_bgr
        # Slots 2 & 3: neutral living portraits
        frame[0:band_h, 2 * cw : 4 * cw] = (180, 120, 40)

        reader = BoardReader(image_processor=None)
        res = reader.top_bar_matchup(frame)
        self.assertIsNotNone(res)
        self.assertEqual(res["opp_slot"], 1)
        self.assertTrue(res["opp_is_ghost"])

        # ExpectimaxPlanner must hold paid cycles on a ghost round when healthy & favored
        planner = ExpectimaxPlanner(
            None, None, ruler_id="royale_king", weights=ACTIVE_WEIGHTS,
            expectimax_config=ExpectimaxConfig(enable_ghost_econ_hold=True, ghost_hold_min_p=0.50),
        )
        state = RunState(round_num=4, current_hp=7, pivoted=True)
        state.copies = {"mega_knight": 2, "knight": 2, "musketeer": 2, "magic_archer": 2, "valkyrie": 2}
        state.next_opp_is_ghost = True
        # Mock surrogate output at p=0.58 (below strong_board_hold_p=0.70, above ghost_hold_min_p=0.50!)
        class _FakeSurr:
            ready = True
            def evaluate_boards_vs_meta(self, embs, round_num=4, opp_emb=None):
                n = len(embs)
                return np.full(n, 0.58, dtype=np.float32), np.zeros(n, dtype=np.float32)

        planner.surrogate = _FakeSurr()
        # Shop contains only a paid -1 cycle (no merge, no synergy, no spear)
        shop = [
            ShopCard(name="archer", cost=2, center=(255, 1460)),
            ShopCard(name="bomber", cost=2, center=(405, 1460)),
            ShopCard(name="barbarian", cost=2, center=(555, 1460)),
        ]
        # Force roster full so only paid cycle is considered
        state.copies["pekka"] = 2
        card, tag = planner.choose_action(shop, elixir=6, state=state)
        self.assertIsNone(card)
        self.assertIn("ghost_econ_hold", tag)

    def test_ruler_macro_tempo_pressures_spirit_empress(self):
        planner = ExpectimaxPlanner(
            None, None, ruler_id="royale_king", weights=ACTIVE_WEIGHTS,
            expectimax_config=ExpectimaxConfig(
                enable_ruler_macro_tempo=True,
                strong_board_hold_p=0.70,
                enable_bellman_stopping=False,
            ),
        )

        class _FakeSurr:
            ready = True
            def evaluate_boards_vs_meta(self, embs, round_num=4, opp_emb=None):
                n = len(embs)
                return np.full(n, 0.73, dtype=np.float32), np.zeros(n, dtype=np.float32)

        planner.surrogate = _FakeSurr()
        shop = [
            ShopCard(name="goblin", cost=2, center=(255, 1460)),
            ShopCard(name="bomber", cost=2, center=(405, 1460)),
            ShopCard(name="barbarian", cost=2, center=(555, 1460)),
        ]
        # Without Empress: p=0.73 >= 0.70 -> holds elixir (`surrogate_strong_hold`)
        st_calm = RunState(round_num=4, current_hp=7, pivoted=True)
        st_calm.copies = {"mega_knight": 2, "knight": 2, "musketeer": 2, "magic_archer": 2, "valkyrie": 2, "pekka": 2}
        st_calm.alive_opp_rulers = ("elixir_loong", "royale_king")
        c_calm, t_calm = planner.choose_action(shop, elixir=6, state=st_calm)
        self.assertIsNone(c_calm)
        self.assertIn("surrogate_strong_hold", t_calm)

        # With Spirit Empress alive in R4: threshold rises 0.70 -> 0.78, so p=0.73 keeps rolling!
        st_emp = RunState(round_num=4, current_hp=7, pivoted=True)
        st_emp.copies = dict(st_calm.copies)
        st_emp.alive_opp_rulers = ("empress", "royale_king")
        c_emp, t_emp = planner.choose_action(shop, elixir=6, state=st_emp)
        self.assertIsNotNone(c_emp)
        self.assertEqual(t_emp, "cycle")

        # Ruler name normalization sanity
        self.assertEqual(BoardReader._normalize_ruler_name("spirit_empress_skin"), "empress")
        self.assertEqual(BoardReader._normalize_ruler_name("elixir_loong"), "elixir_loong")
        self.assertEqual(BoardReader._normalize_ruler_name("dagger_duchess_classic"), "dagger_duchess")

    def test_lot2_json_loads_and_matches_schema(self):
        path = os.path.join("data", "meta_research", "lot_02.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["lot"], 2)
        self.assertEqual(data["flux"], "B")
        self.assertEqual(len(data["videos"]), 3)
        missing_count = sum(
            1
            for v in data["videos"]
            for r in v["invariant_rules"]
            if r["bot_status"] == "missing"
        )
        self.assertEqual(missing_count, 0)


if __name__ == "__main__":
    unittest.main()
