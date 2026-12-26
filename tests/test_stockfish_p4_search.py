"""Comprehensive regression tests for Stockfish P4 (Markovian ICM, Bayesian Pool, Bellman Expectimax, Nash 1v1)."""

import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.bellman_search import BellmanExpectimaxEngine
from core.combat_surrogate import NeuralCombatSurrogate
from core.icm import (
    _evaluate_post_round_state,
    analyze_icm_markov,
    markov_icm_ev_from_dmg_dist,
)
from core.placement_solver import solve_placement_nash_1v1, solve_zero_sum_nash
from core.pool_tracker import PoolTracker
from core.spatial_surrogate import DEFAULT_SPATIAL_MODEL
from core.board_state import ShopCard
from core.strategy import RunState
from core.tournament_value_net import DEFAULT_VALUE_NET_PATH, TournamentValueNet


class TestStockfishP4Search(unittest.TestCase):
    def test_markov_icm_negative_hp_overflow_tiebreak(self):
        """Simultaneous KOs must rank by less-negative HP (-1 beats -3: +15 vs -10)."""
        was_alive = [True, True, True, False]
        strengths = [1.0, 1.0, 1.0, 1.0]
        # Seat 1 survives (+5); Seat 0 dies at -1 HP, Seat 2 dies at -3 HP -> Seat 0 gets #2 (+15)!
        ev_better = _evaluate_post_round_state([-1, 5, -3, 0], was_alive, strengths, self_idx=0)
        ev_worse = _evaluate_post_round_state([-3, 5, -1, 0], was_alive, strengths, self_idx=0)
        ev_tied = _evaluate_post_round_state([-2, 5, -2, 0], was_alive, strengths, self_idx=0)
        self.assertAlmostEqual(ev_better, 15.0, places=5)
        self.assertAlmostEqual(ev_worse, -10.0, places=5)
        self.assertAlmostEqual(ev_tied, 2.5, places=5)

    def test_markov_icm_ghost_round_asymmetry_and_15bin_pmf(self):
        """Ghost Round wins deal 0 HP to live opponents, lowering healthy swing while keeping low-HP danger."""
        hps = [8, 6, 5, 0]
        live = analyze_icm_markov(hps, self_idx=0, round_num=5, next_opp_is_ghost=False)
        ghost = analyze_icm_markov(hps, self_idx=0, round_num=5, next_opp_is_ghost=True)
        # Winning vs ghost hurts no opponent -> strictly lower equity_if_win & smaller offensive swing
        self.assertLess(ghost.equity_if_win, live.equity_if_win)
        self.assertLess(ghost.marginal_swing, live.marginal_swing)

        # Low HP on bubble still triggers bubble_survival even against ghost
        bubble_ghost = analyze_icm_markov([2, 6, 3, 0], self_idx=0, round_num=5, next_opp_is_ghost=True)
        self.assertTrue(bubble_ghost.bubble_survival)
        self.assertGreater(bubble_ghost.ko_risk, 0.70)

        # 15-bin damage PMF: winning (+5 -> bin 12) >> small loss (-1 -> bin 6) > big loss (-5 -> bin 2)
        pmf_win = [0.0] * 15
        pmf_win[12] = 1.0
        pmf_small_loss = [0.0] * 15
        pmf_small_loss[6] = 1.0  # -1 HP
        pmf_big_loss = [0.0] * 15
        pmf_big_loss[2] = 1.0    # -5 HP (overflow KO at HP=2 -> -3 HP)
        ev_w = markov_icm_ev_from_dmg_dist([2, 6, 2, 0], self_idx=0, dmg_probs_15=pmf_win, round_num=5)
        ev_sl = markov_icm_ev_from_dmg_dist([2, 6, 2, 0], self_idx=0, dmg_probs_15=pmf_small_loss, round_num=5)
        ev_bl = markov_icm_ev_from_dmg_dist([2, 6, 2, 0], self_idx=0, dmg_probs_15=pmf_big_loss, round_num=5)
        self.assertGreater(ev_w, ev_sl + 10.0)
        self.assertGreater(ev_sl, ev_bl + 5.0)

    def test_bayesian_pool_and_exact_telescoping_buckets(self):
        """Bayesian remaining shrinks only for unscouted opponents; grouped buckets sum identically to 1.0."""
        pt = PoolTracker()
        own = {"musketeer": 3, "knight": 1, "archer": 2}
        pt.update_own(own)
        pt.update_shop(["goblin", "barbarian", "bomber"])

        # All 3 opponents unscouted -> Bayesian remaining strictly below raw observed remaining
        raw_rem = pt.remaining("musketeer", include_shop=True)
        bayes_unscouted = pt.bayesian_remaining("musketeer", round_num=4, alive_opponents=3)
        self.assertLess(bayes_unscouted, float(raw_rem))
        self.assertGreater(bayes_unscouted, 0.0)

        # Scout all 3 opponents -> unscouted == 0 -> exact match with integer remaining()
        pt.update_opponent(1, {"pekka": 2}, round_num=4)
        pt.update_opponent(2, {"valkyrie": 2}, round_num=4)
        pt.update_opponent(3, {"giant": 2}, round_num=4)
        bayes_scouted = pt.bayesian_remaining("musketeer", round_num=4, alive_opponents=3)
        self.assertAlmostEqual(bayes_scouted, float(raw_rem), places=6)

        # Exact telescoping probability partition sums to 1.0
        buckets = pt.grouped_chance_buckets(own, elixir=8, round_num=4, alive_opponents=3)
        self.assertAlmostEqual(sum(b["prob"] for b in buckets), 1.0, places=9)
        self.assertTrue(all(b["prob"] >= 0.0 for b in buckets))
        self.assertTrue(any(b["kind"] == "instant_3s" and b["troop"] == "musketeer" for b in buckets))

    def test_bellman_optimal_stopping_distinguishes_pair_rich_vs_clean_board(self):
        """Pair-heavy board (1 away from 3*) must produce strictly higher Bellman roll_ev than a 0-pair board."""
        if not os.path.isfile(DEFAULT_VALUE_NET_PATH):
            self.skipTest("models/tournament_value_net.npz not trained yet")
        vnet = TournamentValueNet.load(DEFAULT_VALUE_NET_PATH)
        surr = NeuralCombatSurrogate()
        eng = BellmanExpectimaxEngine(value_net=vnet, surrogate=surr)
        self.assertTrue(eng.ready)

        pt = PoolTracker()
        # Scenario A: Pair-rich board (2x 3-copy 1-away from 3*, + 2x 1-copy pairs)
        st_pairs = RunState()
        st_pairs.round_num = 4
        st_pairs.current_hp = 6
        st_pairs._all_hps = [6, 7, 6, 5]
        st_pairs._self_slot = 0
        st_pairs.copies = {"musketeer": 3, "knight": 3, "valkyrie": 1, "archer": 1, "pekka": 2}
        pt.update_own(st_pairs.copies)
        pt.update_shop(["goblin", "bomber", "barbarian"])

        t0 = time.perf_counter()
        res_pairs = eng.evaluate_stop_vs_roll(
            st_pairs.copies, elixir=8, state=st_pairs, tracker=pt, team_cap=5, depth=2
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0

        # Scenario B: Clean 2* board with ZERO pairs (no immediate 2* or 3* hits!)
        st_clean = RunState()
        st_clean.round_num = 4
        st_clean.current_hp = 6
        st_clean._all_hps = [6, 7, 6, 5]
        st_clean._self_slot = 0
        st_clean.copies = {"musketeer": 2, "knight": 2, "valkyrie": 2, "archer": 2, "pekka": 2}
        pt.update_own(st_clean.copies)

        res_clean = eng.evaluate_stop_vs_roll(
            st_clean.copies, elixir=8, state=st_clean, tracker=pt, team_cap=5, depth=2
        )

        self.assertLess(lat_ms, 25.0)
        self.assertGreater(res_pairs["instant_merge_prob"], res_clean["instant_merge_prob"] + 0.25)
        self.assertGreater(res_pairs["roll_ev"], res_clean["roll_ev"] + 0.30)

        # Depleted-pool sanity check: when opponents hold all remaining copies, Bellman must HOLD (roll_ev <= 0)
        pt_empty = PoolTracker()
        pt_empty.update_own(st_clean.copies)
        pt_empty.update_opponent(1, {k: 8 for k in st_clean.copies}, round_num=4)
        pt_empty.update_opponent(2, {"mega_knight": 4, "spear_goblin": 8, "archer_queen": 4}, round_num=4)
        res_empty = eng.evaluate_stop_vs_roll(
            st_clean.copies, elixir=8, state=st_clean, tracker=pt_empty, team_cap=5, depth=2
        )
        self.assertGreater(res_clean["roll_ev"], res_empty["roll_ev"] + 0.20)

        # Shop candidate ranking: instant 3* musketeer strictly beats weak 1* bomber cycle
        cands = [
            (ShopCard("musketeer", 3, (255, 1460), is_merge=True), "merge"),
            (ShopCard("bomber", 2, (405, 1460), is_merge=False), "cycle"),
        ]
        pt.update_own(st_pairs.copies)
        ranked = eng.rank_shop_candidates(
            cands, st_pairs.copies, elixir=8, state=st_pairs, tracker=pt, team_cap=5
        )
        self.assertEqual(ranked[0]["card"].name, "musketeer")
        self.assertGreater(ranked[0]["q_val"], ranked[1]["q_val"] + 2.0)

    def test_zero_sum_nash_solver_rps_and_dominance(self):
        """Regret-Matching+ must recover exact (1/3,1/3,1/3) on RPS and pure dominance cleanly."""
        rps = [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]
        p, q, val, gap = solve_zero_sum_nash(rps, iters=300)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
        self.assertAlmostEqual(float(q.sum()), 1.0, places=6)
        self.assertLess(abs(val), 0.02)
        self.assertLess(gap, 0.02)
        for pi in p:
            self.assertAlmostEqual(float(pi), 1.0 / 3.0, delta=0.05)

        dom = [[10.0, 9.0], [2.0, 1.0], [-5.0, 0.0]]
        p2, _, val2, gap2 = solve_zero_sum_nash(dom, iters=200)
        self.assertGreater(float(p2[0]), 0.98)
        self.assertAlmostEqual(val2, 9.0, delta=0.05)
        self.assertLess(gap2, 0.05)

    def test_nash_1v1_spatial_counter_placement_end_to_end(self):
        """1v1 Nash placement must run with SpatialCombatSurrogate ONNX and tight duality gap."""
        if not os.path.isfile(DEFAULT_SPATIAL_MODEL):
            self.skipTest("models/spatial_surrogate.onnx not trained yet")
        our_map = {(0, 1): "knight", (0, 3): "valkyrie", (3, 0): "musketeer", (3, 4): "princess"}
        stars = {"knight": 3, "valkyrie": 2, "musketeer": 3, "princess": 2}
        intel = {
            "enemy_units": [
                {"name": "pekka", "star": 3, "row": 0, "col": 1},
                {"name": "bandit", "star": 2, "row": 0, "col": 4},
                {"name": "archer_queen", "star": 2, "row": 3, "col": 1},
                {"name": "magic_archer", "star": 2, "row": 3, "col": 3},
            ]
        }
        res_ff = solve_placement_nash_1v1(
            list(our_map.values()),
            stars=stars,
            scout_intel=intel,
            current_map=our_map,
            lobby_hps=[4, 5, 0, 0],
            self_idx=0,
            round_num=6,
            opp_static_weight=0.0,  # pure zero-sum Nash check
            evaluator="fastfight",
            fastfight_seeds=(17, 53),
            rng_seed=77,
        )
        self.assertEqual(res_ff["mode"], "nash_1v1_fastfight")
        self.assertLess(res_ff["duality_gap"], 0.05)
        self.assertAlmostEqual(sum(res_ff["nash_probs"].values()), 1.0, places=3)
        self.assertEqual(len(res_ff["layout"]), 4)

        res = solve_placement_nash_1v1(
            list(our_map.values()),
            stars=stars,
            scout_intel=intel,
            current_map=our_map,
            lobby_hps=[4, 5, 0, 0],
            self_idx=0,
            round_num=6,
            opp_static_weight=0.0,  # pure zero-sum Nash check
            evaluator="spatial",
            rng_seed=77,
        )
        self.assertEqual(res["mode"], "nash_1v1_spatial")
        self.assertLess(res["duality_gap"], 0.05)
        self.assertAlmostEqual(sum(res["nash_probs"].values()), 1.0, places=3)
        self.assertEqual(len(res["layout"]), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
