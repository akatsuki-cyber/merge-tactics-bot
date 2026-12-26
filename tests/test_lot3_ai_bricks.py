"""Unit tests for Lot 3 — Shop Lookahead, Unconditional 3*/4*, Human Row Priors, Last Look & Belief."""

from dataclasses import replace
import os
import unittest

from core.bellman_search import simulate_shop_lookahead_py
from core.board_state import ShopCard
from core.expectimax_planner import DEFAULT_EXPECTIMAX_CONFIG, ExpectimaxPlanner
from core.placement_solver import (
    HUMAN_ROW_ROAMERS,
    is_human_usual_row,
    last_look_optimize,
    score_layout,
)
from core.pool_tracker import PoolTracker
from core.strategy import RunState
from sim.fastfight_bridge import FastFightEngine


class TestLot3AIBricks(unittest.TestCase):
    def test_shop_lookahead_prefers_3star_completion(self):
        req = {
            "copies": {"musketeer": 3, "knight": 2},
            "pool": {"musketeer": 3, "knight": 4, "archer": 6, "bomber": 6},
            "candidates": [
                {"troop": "archer", "cost": 2, "tag": "buy"},
                {"troop": "musketeer", "cost": 3, "tag": "merge"},
            ],
            "elixir": 5,
            "team_cap": 4,
            "ruler": "royale_king",
            "samples": 24,
            "max_steps": 4,
            "seed": 42,
        }
        resp = simulate_shop_lookahead_py(req)
        self.assertEqual(resp["best_index"], 1)
        self.assertGreater(resp["option_values"][1], resp["option_values"][0])

        # Bridge transparent fallback
        eng = FastFightEngine(prefer_rust=False)
        resp2 = eng.shop_lookahead(req)
        self.assertEqual(resp, resp2)

    def test_unconditional_3star_flag_takes_even_tier_d_3star(self):
        # Royal Ghost is Tier D in season_tier.json; baseline skips, flag takes 3*!
        st = RunState(round_num=4, pivoted=True)
        st.copies = {"royal_ghost": 3, "knight": 2, "musketeer": 2}
        cards = [
            ShopCard("royal_ghost", 3, (255, 1460), is_merge=True),
            ShopCard("bomber", 2, (405, 1460), is_merge=False),
            ShopCard("goblin", 2, (555, 1460), is_merge=False),
        ]
        cfg_on = replace(DEFAULT_EXPECTIMAX_CONFIG, enable_unconditional_3star=True)
        pl_on = ExpectimaxPlanner(None, None, ruler_id="royale_king", expectimax_config=cfg_on)
        choice, tag = pl_on.choose_action(cards, 6, st)
        self.assertIsNotNone(choice)
        self.assertEqual(choice.name, "royal_ghost")
        self.assertEqual(tag, "merge")

    def test_human_row_priors_and_roamers(self):
        self.assertTrue(is_human_usual_row("musketeer", 3))
        self.assertTrue(is_human_usual_row("musketeer", 2))
        self.assertFalse(is_human_usual_row("musketeer", 0))
        self.assertFalse(is_human_usual_row("bomber", 0))
        self.assertTrue(is_human_usual_row("knight", 0))
        self.assertTrue(is_human_usual_row("knight", 1))
        self.assertFalse(is_human_usual_row("knight", 3))
        for roamer in HUMAN_ROW_ROAMERS:
            for r in range(4):
                self.assertTrue(is_human_usual_row(roamer, r))

        # Flag penalizes fragile ranged carry on row 0
        prev = os.environ.get("MT_HUMAN_ROW_PRIORS")
        try:
            os.environ["MT_HUMAN_ROW_PRIORS"] = "1"
            sc_good = score_layout({(0, 2): "knight", (3, 0): "bomber"}, stars={"knight": 2, "bomber": 3})
            sc_bad = score_layout({(0, 2): "bomber", (3, 0): "knight"}, stars={"knight": 2, "bomber": 3})
            self.assertGreater(sc_good, sc_bad + 100.0)
        finally:
            if prev is None:
                os.environ.pop("MT_HUMAN_ROW_PRIORS", None)
            else:
                os.environ["MT_HUMAN_ROW_PRIORS"] = prev

    def test_last_look_multi_ruler_and_respects_locked_hexes(self):
        team = {
            "units": [
                {"name": "knight", "star": 2, "row": 0, "col": 2},
                {"name": "musketeer", "star": 3, "row": 3, "col": 0},
            ],
            "items": [["pekka_sword", 0]],  # suboptimal on Knight 2* vs Musketeer 3*
            "ruler": "royale_king",
        }
        opp = {
            "units": [
                {"name": "giant", "star": 2, "row": 0, "col": 2},
                {"name": "archer", "star": 2, "row": 3, "col": 4},
            ],
            "ruler": "barbarian_king",
        }
        opt = last_look_optimize(team, opp, seed=77, quick_seeds=2, verify_seeds=4, max_moves=1)
        self.assertEqual(len(opt["units"]), 2)
        # Every unit must remain in its human-usual row
        for u in opt["units"]:
            self.assertTrue(is_human_usual_row(u["name"], u["row"]))

        # Locked hexes = "all" must leave unit coordinates untouched
        locked = last_look_optimize(
            team, opp, seed=77, locked_hexes="all", quick_seeds=2, verify_seeds=4, max_moves=1
        )
        self.assertEqual(
            [(u["row"], u["col"]) for u in locked["units"]],
            [(0, 2), (3, 0)],
        )

    def test_pool_tracker_1v1_denial_uniform_shop_and_mystery_ev(self):
        pt = PoolTracker()
        pt.update_own({"knight": 1, "musketeer": 1})
        pt.eliminate_opponent("seat_1")
        pt.eliminate_opponent("seat_2")
        pt.update_opponent("seat_3", {"mega_knight": 3, "pekka": 2}, round_num=6)

        sig_base = pt.evaluate_denial("mega_knight", enable_1v1_boost=False)
        sig_1v1 = pt.evaluate_denial("mega_knight", is_1v1=True, round_num=6, enable_1v1_boost=True)
        self.assertTrue(sig_1v1.denies_3star)
        self.assertGreater(sig_1v1.score, sig_base.score * 1.5)

        p_unif = pt.uniform_shop_draw_prob("musketeer")
        self.assertTrue(0.05 < p_unif < 0.30)

        ev = pt.mystery_shop_ev(slot_cost=3)
        self.assertGreater(ev.expected_cost, 2.0)
        self.assertGreater(ev.merge_hit_prob, 0.0)
        self.assertGreater(ev.synergy_hit_prob, 0.0)

    def test_shop_lookahead_rust_python_parity(self):
        eng = FastFightEngine(prefer_rust=True)
        if eng.backend != "rust":
            self.skipTest("Rust v2 fastfight binary not built")
        try:
            req = {
                "copies": {"musketeer": 3, "knight": 2},
                "pool": {"musketeer": 3, "knight": 4, "archer": 6, "bomber": 6, "valkyrie": 4},
                "candidates": [
                    {"troop": "archer", "cost": 2, "tag": "buy"},
                    {"troop": "musketeer", "cost": 3, "tag": "merge"},
                ],
                "elixir": 4,
                "team_cap": 4,
                "ruler": "royale_king",
                "samples": 32,
                "max_steps": 5,
                "seed": 20261224,
            }
            py_resp = simulate_shop_lookahead_py(req)
            rs_resp = eng.shop_lookahead(req)
            self.assertEqual(rs_resp["best_index"], py_resp["best_index"])
            self.assertEqual(rs_resp["stop_value"], py_resp["stop_value"])
            self.assertEqual(rs_resp["option_values"], py_resp["option_values"])
        finally:
            eng.close()

    def test_board_manager_live_last_look_wiring_and_locked_hexes(self):
        from unittest.mock import patch
        from core.board_manager import BoardManager
        from core.board_state import DetectedUnit

        class _FakeReader:
            pass

        class _FakeADB:
            control_active = False

            def screenshot(self):
                return None

            def swipe(self, *args, **kwargs):
                pass

        bm = BoardManager(_FakeReader(), _FakeADB())
        st = RunState(round_num=5)
        st.copies = {"knight": 2, "musketeer": 4}
        st.board_map = {(0, 2): "knight", (3, 0): "musketeer"}
        st.scout_intel = {
            "enemy_units": [
                {"name": "giant", "star": 2, "row": 0, "col": 2},
                {"name": "princess", "star": 2, "row": 3, "col": 4},
            ]
        }
        st.manual_locked_hexes = {(0, 2)}
        board_units = [
            DetectedUnit(x=450, y=960, star=2, bar_x=420, bar_y=920, row=0, col=2),
            DetectedUnit(x=200, y=1180, star=3, bar_x=170, bar_y=1140, row=3, col=0),
        ]
        actions = {"repositions": 0}
        called = {}

        def _fake_last_look(our_spec, opp_spec, **kwargs):
            called["locked"] = set(kwargs.get("locked_hexes") or ())
            new_u = [dict(u) for u in our_spec["units"]]
            for u in new_u:
                if u["name"] == "musketeer":
                    u["row"], u["col"] = 3, 4
            return dict(our_spec, units=new_u)

        class _FakeRustEng:
            backend = "rust"

        with (
            patch("sim.fastfight_bridge.get_default_engine", return_value=_FakeRustEng()),
            patch("core.board_manager.last_look_enabled", return_value=True),
            patch("core.board_manager.last_look_optimize", side_effect=_fake_last_look),
            patch(
                "core.board_manager.solve_placement_sim",
                return_value={"score": 10.0, "current_score": 10.0, "swaps": [], "strategy": "keep", "mode": "micro_sim_2d"},
            ),
            patch.object(bm, "_verified_drag", return_value=(True, None)),
        ):
            bm._optimize_positioning(
                board_units,
                {(0, 2), (3, 0)},
                st,
                9_999_999_999.0,
                actions,
            )

        self.assertEqual(called.get("locked"), {(0, 2)})
        self.assertEqual(st.board_map.get((3, 4)), "musketeer")
        self.assertEqual(actions["repositions"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
