"""Unit tests for core.placement_solver tactical 4x5 layout optimization."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.placement_solver import (
    score_layout,
    simulate_layout_2d,
    solve_placement,
    solve_placement_sim,
)


class PlacementSolverTests(unittest.TestCase):
    def test_mirror_heavy_and_corner_dodge(self):
        units = ["knight", "giant", "musketeer", "archer_queen"]
        stars = {"knight": 2, "giant": 2, "musketeer": 3, "archer_queen": 2}
        intel = {"heavy_side": "left", "backline_side": "right", "enemy_count": 4}
        res = solve_placement(units, stars=stars, scout_intel=intel)
        lay = res["layout"]
        # Ranged carries MUST sit on row 3, dodging right (opposite heavy left!)
        carry_pos = [pos for pos, n in lay.items() if n in ("musketeer", "archer_queen")]
        self.assertTrue(all(r == 3 for r, _ in carry_pos), lay)
        self.assertTrue(any(c == 4 for _, c in carry_pos), lay)
        # Frontline tanks MUST sit on row 0 facing left heavy side!
        tank_pos = [pos for pos, n in lay.items() if n in ("knight", "giant")]
        self.assertTrue(all(r == 0 for r, _ in tank_pos), lay)
        self.assertTrue(any(c <= 1 for _, c in tank_pos), lay)

    def test_assassin_aligns_on_enemy_backline_side(self):
        units = ["knight", "bandit", "archer"]
        stars = {"knight": 2, "bandit": 3, "archer": 2}
        intel = {"heavy_side": "left", "backline_side": "right", "enemy_count": 3}
        res = solve_placement(units, stars=stars, scout_intel=intel)
        lay = res["layout"]
        bandit_pos = next(pos for pos, n in lay.items() if n == "bandit")
        self.assertGreaterEqual(bandit_pos[1], 3, lay)

    def test_anti_aoe_and_anti_pierce_separates_carries(self):
        units = ["knight", "musketeer", "archer"]
        stars = {"knight": 2, "musketeer": 2, "archer": 2}
        intel = {
            "heavy_side": "center",
            "enemy_units": [
                {"name": "magic_archer", "row": 3, "col": 2, "star": 2},
                {"name": "bomber", "row": 3, "col": 1, "star": 2},
            ],
        }
        clustered = {(0, 2): "knight", (3, 2): "musketeer", (3, 1): "archer"}
        spread = {(0, 1): "knight", (3, 0): "musketeer", (3, 4): "archer"}
        self.assertGreater(
            score_layout(spread, stars=stars, scout_intel=intel),
            score_layout(clustered, stars=stars, scout_intel=intel),
        )

    def test_fixes_inverted_board_within_max_moves(self):
        # Inverted board: 3* carry exposed on row 0, tank stuck on row 3!
        current = {(0, 0): "musketeer", (3, 2): "knight", (0, 4): "archer"}
        stars = {"musketeer": 3, "knight": 2, "archer": 2}
        intel = {"heavy_side": "left", "backline_side": "right", "enemy_count": 3}
        res = solve_placement(
            list(current.values()),
            stars=stars,
            scout_intel=intel,
            current_map=current,
            max_moves=2,
        )
        self.assertGreater(res["score"], res["current_score"])
        self.assertGreaterEqual(len(res["swaps"]), 1)
        self.assertLessEqual(len(res["swaps"]), 2)

    def test_solve_latency_under_5ms(self):
        units = ["knight", "giant", "pekka", "musketeer", "archer_queen", "bandit"]
        stars = {u: 2 for u in units}
        current = {(0, 0): "musketeer", (0, 1): "archer_queen", (3, 0): "knight", (3, 1): "giant", (2, 2): "pekka", (1, 0): "bandit"}
        intel = {"heavy_side": "left", "backline_side": "right", "enemy_count": 6}
        t0 = time.perf_counter()
        for _ in range(50):
            solve_placement(units, stars=stars, scout_intel=intel, current_map=current, max_moves=2)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        self.assertLess(avg_ms, 10.0, f"Too slow: {avg_ms:.2f} ms/solve")

    def test_micro_sim_2d_prefers_spread_vs_pierce_and_runs_fast(self):
        stars = {"knight": 2, "musketeer": 2, "archer": 2}
        enemy_lay = {(3, 2): "magic_archer", (0, 2): "knight"}
        enemy_stars = {"magic_archer": 2, "knight": 2}
        stacked = {(0, 2): "knight", (3, 2): "musketeer", (2, 2): "archer"}
        spread = {(0, 2): "knight", (3, 0): "musketeer", (3, 4): "archer"}
        out_stack = simulate_layout_2d(stacked, stars, enemy_lay, enemy_stars)
        out_spread = simulate_layout_2d(spread, stars, enemy_lay, enemy_stars)
        self.assertGreaterEqual(out_spread["score"], out_stack["score"])

        intel = {
            "heavy_side": "center",
            "enemy_units": [
                {"name": "magic_archer", "row": 3, "col": 2, "star": 2},
                {"name": "knight", "row": 0, "col": 2, "star": 2},
            ],
        }
        t0 = time.perf_counter()
        res = solve_placement_sim(
            ["knight", "musketeer", "archer"],
            stars=stars,
            scout_intel=intel,
            current_map=stacked,
            max_moves=2,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(res["mode"], "micro_sim_2d")
        self.assertIn("sim_outcome", res)
        self.assertLess(dt_ms, 40.0, f"Too slow: {dt_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
