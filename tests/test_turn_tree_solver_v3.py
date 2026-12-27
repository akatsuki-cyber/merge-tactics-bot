"""Unit tests for Stockfish v3 Royale King TurnTreeSolver and 67-dim V_phi v3."""

import time
import unittest

import numpy as np

from config.strategy_weights import CHAMPION_WEIGHTS
from core.board_state import ShopCard
from core.expectimax_planner import DEFAULT_EXPECTIMAX_CONFIG, ExpectimaxPlanner
from core.pool_tracker import PoolTracker
from core.strategy import RunState
from core.tournament_value_net import (
    LEGACY_VALUE_FEAT_DIM,
    VALUE_FEAT_DIM,
    TournamentValueNet,
    encode_tournament_state,
)
from core.turn_tree_solver import DEFAULT_TURN_TREE_CONFIG, TurnTreeSolver


def _card(name, cost, is_merge=False, idx=0):
    return ShopCard(name=name, cost=cost, is_merge=is_merge, center=(255 + idx * 150, 1460))


class TestStockfishV3RoyaleKing(unittest.TestCase):
    def test_turn_tree_active_only_for_royale_king(self):
        rk = ExpectimaxPlanner(None, None, ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        self.assertIsInstance(rk.turn_tree, TurnTreeSolver)

        for other in ("barbarian_king", "spirit_empress", "elixir_loong", "goblin_queen"):
            p = ExpectimaxPlanner(None, None, ruler_id=other, weights=CHAMPION_WEIGHTS)
            self.assertIsNone(p.turn_tree, f"{other} should preserve legacy ExpectimaxPlanner path")

    def test_royale_king_macro_opening_controlled_loss_and_adaptive_r2(self):
        rk = ExpectimaxPlanner(None, None, ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        # R1 healthy -> controlled 0-buy loss
        st_r1 = RunState(round_num=1, current_hp=10, pivoted=False)
        self.assertTrue(rk.is_controlled_loss_phase(st_r1, elixir=5))
        self.assertEqual(rk._loss_phase_buy_cap(st_r1), 0)

        # R2 after losing R1 (hp=7, loss_bonuses=1) -> immediately pivots!
        st_r2_lost = RunState(round_num=2, current_hp=7, loss_bonuses=1, pivoted=False)
        self.assertFalse(rk.is_controlled_loss_phase(st_r2_lost, elixir=12))
        self.assertTrue(st_r2_lost.pivoted)

        # R2 after accidentally winning R1 (hp=10, loss_bonuses=0, low elixir) -> adaptive R2 loss
        st_r2_won = RunState(round_num=2, current_hp=10, loss_bonuses=0, pivoted=False)
        self.assertTrue(rk.is_controlled_loss_phase(st_r2_won, elixir=8))

        # Vs Dagger Duchess R1 -> immediate pivot (no free loss!)
        st_dd = RunState(round_num=1, current_hp=10, pivoted=False)
        st_dd.vs_dagger_duchess_r1 = True
        self.assertFalse(rk.is_controlled_loss_phase(st_dd, elixir=5))
        self.assertTrue(st_dd.pivoted)

    def test_sell_to_fund_protects_3star_4star_and_3copy_pairs(self):
        rk = ExpectimaxPlanner(None, None, ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        st = RunState(round_num=5, current_hp=5, pivoted=True)
        st.copies = {
            "musketeer": 3,   # wanted 3* (cost 3)
            "knight": 4,      # 3* core -> MUST NEVER be sold!
            "valkyrie": 3,    # 3-copy pair -> MUST NEVER be sold!
            "archer": 8,      # 4* core -> MUST NEVER be sold!
            "bomber": 1,      # spare 1* bench -> legal victim!
        }
        cards = [_card("musketeer", 3, is_merge=True, idx=0), _card("goblin", 2, False, 1)]
        victims, refund = rk.turn_tree._plan_sell_victims(
            cards[0], cards, elixir=2, state=st, base_field_names={"knight", "valkyrie", "archer", "musketeer"}
        )
        self.assertIsNotNone(victims)
        victim_names = [v[0] for v in victims]
        self.assertEqual(victim_names, ["bomber"])
        self.assertGreaterEqual(refund, 1)

        # Remove bomber -> NO legal victim left (must NEVER touch knight 3*, archer 4*, or valkyrie 3-copy!)
        del st.copies["bomber"]
        victims2, _ = rk.turn_tree._plan_sell_victims(
            cards[0], cards, elixir=2, state=st, base_field_names={"knight", "valkyrie", "archer", "musketeer"}
        )
        self.assertIsNone(victims2)

    def test_spear_goblin_atm_and_spear_merge_profit(self):
        rk = ExpectimaxPlanner(None, None, ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        st = RunState(round_num=3, current_hp=7, pivoted=True)
        st.copies = {"spear_goblin": 1, "knight": 2, "valkyrie": 2}
        cards = [_card("spear_goblin", 2, is_merge=True, idx=0), _card("bomber", 2, False, 1)]
        pick, tag = rk.choose_action(cards, elixir=4, state=st)
        self.assertIsNotNone(pick)
        self.assertEqual(pick.name, "spear_goblin")
        self.assertEqual(tag, "spear_merge")

    def test_4trait_emblem_quest_boost_completes_4_of_4_strong_trait(self):
        rk = ExpectimaxPlanner(None, None, ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        st = RunState(round_num=4, current_hp=6, pivoted=True)
        # 3 Tanks on board: knight, giant, mega_knight -> trait_emblem_tank completes 4/4 Tank!
        st.copies = {"knight": 2, "giant": 2, "mega_knight": 2, "musketeer": 2, "valkyrie": 2}
        best = rk.choose_quest_reward(["trait_dummy", "trait_emblem_tank"], st, tier=2)
        self.assertEqual(best, "trait_emblem_tank")

        # Without 3/4 Tank (only 1 Tank) -> normal REWARD_TIERS wins (`trait_dummy` > `trait_emblem_tank`)!
        st2 = RunState(round_num=4, current_hp=6, pivoted=True)
        st2.copies = {"knight": 2, "musketeer": 2, "archer": 2, "valkyrie": 2}
        best2 = rk.choose_quest_reward(["trait_dummy", "trait_emblem_tank"], st2, tier=2)
        self.assertEqual(best2, "trait_dummy")

    def test_anti_bench_lock_never_cycles_owned_2cost_or_3cost(self):
        rk = ExpectimaxPlanner(None, None, ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        st = RunState(round_num=6, current_hp=5, pivoted=True)
        st.copies = {
            "knight": 4, "archer": 4, "musketeer": 4,
            "valkyrie": 2, "dark_prince": 2, "bomber": 4,
        }
        cards = [
            _card("knight", 2, False, 0),
            _card("archer", 2, False, 1),
            _card("goblin", 2, False, 2),
        ]
        pick, tag = rk.choose_action(cards, elixir=6, state=st)
        if pick is not None and tag == "cycle":
            # Must cycle unowned `goblin`, NEVER owned 4-copy `knight`/`archer`!
            self.assertEqual(pick.name, "goblin")

    def test_vphi_v3_67dim_loaded_and_causally_monotonic(self):
        vnet = TournamentValueNet.load()
        self.assertTrue(vnet.ready)
        self.assertEqual(VALUE_FEAT_DIM, 67)
        self.assertEqual(vnet.mean.shape[0], 67)

        # Causal Check 1: 3* upgrade (3 -> 4 copies) > 3 copies
        base = dict(
            round_num=5, team_cap=6, hp=5, lobby_hps=[5, 6, 4, 0], elixir=6,
            copies={"knight": 3, "archer": 2, "valkyrie": 2, "musketeer": 2, "dark_prince": 2, "pekka": 2},
            ruler_id="royale_king", board_win_prob=0.60, avg_opp_power_ratio=1.0, is_post_deploy=True,
        )
        s3 = encode_tournament_state(**base)
        s4 = encode_tournament_state(**dict(
            base, elixir=5,
            copies={**base["copies"], "knight": 4},
            board_win_prob=0.72, avg_opp_power_ratio=1.25,
        ))
        self.assertEqual(s3.shape, (67,))
        self.assertGreater(vnet.evaluate(s4)["expected_trophies"], vnet.evaluate(s3)["expected_trophies"] + 2.0)

        # Causal Check 2: 2* archer upgrade (1 -> 2, Tier C!) > staying at 1* archer + 1 elixir
        b3 = dict(
            round_num=3, team_cap=4, hp=7, lobby_hps=[7, 8, 6, 5], elixir=4,
            copies={"knight": 2, "archer": 1, "valkyrie": 1},
            ruler_id="royale_king", board_win_prob=0.55, avg_opp_power_ratio=1.0, is_post_deploy=True,
        )
        sa1 = encode_tournament_state(**b3)
        sa2 = encode_tournament_state(**dict(
            b3, elixir=3, copies={"knight": 2, "archer": 2, "valkyrie": 1}, board_win_prob=0.67,
        ))
        self.assertGreater(vnet.evaluate(sa2)["expected_trophies"], vnet.evaluate(sa1)["expected_trophies"])

        # Backward compat: 59-dim input vector cleanly pads to 67 dims without raising
        _, ev_pad, _ = vnet.predict_batch(s3[:LEGACY_VALUE_FEAT_DIM][None, :])
        self.assertEqual(ev_pad.shape, (1,))
        self.assertTrue(np.isfinite(ev_pad[0]))

    def test_turn_tree_decision_latency_under_20ms(self):
        rk = ExpectimaxPlanner(None, None, ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        st = RunState(round_num=5, current_hp=5, pivoted=True)
        st.copies = {"knight": 3, "musketeer": 2, "valkyrie": 2, "archer": 2, "dark_prince": 2, "bomber": 1}
        st._all_hps = [5, 7, 4, 3]
        st._self_slot = 0
        tracker = PoolTracker()
        tracker.update_own(st.copies)
        cards = [_card("knight", 2, True, 0), _card("giant", 3, False, 1), _card("firecracker", 2, False, 2)]

        # Warmup
        rk.choose_action(cards, elixir=7, state=st, pool_tracker=tracker)
        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            rk.choose_action(cards, elixir=7, state=st, pool_tracker=tracker)
            times.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = sum(times) / len(times)
        self.assertLess(mean_ms, 20.0, f"TurnTreeSolver mean latency {mean_ms:.2f} ms exceeded 20 ms budget")

    def test_instant_3star_always_beats_cycle_even_at_high_board_pwin(self):
        """Live P0 regression (Match 2 R5): affordable instant 3* (dark_prince x3->x4) MUST NEVER
        be skipped for a paid cycle (knight) even when board already has 3x 3* and high p_win."""
        rk = ExpectimaxPlanner(None, None, ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        st = RunState(round_num=5, current_hp=4, pivoted=True)
        st.copies = {
            "executioner": 4, "goblin": 4, "spear_goblin": 4,
            "dark_prince": 3, "pekka": 3, "giant_skeleton": 2, "archer_queen": 2,
        }
        st.board_map = {
            (0, 1): "giant_skeleton", (0, 2): "dark_prince", (1, 0): "goblin",
            (3, 1): "archer_queen", (3, 2): "spear_goblin", (3, 3): "executioner",
        }
        cards = [
            _card("goblin", 2, False, 0),
            _card("dark_prince", 3, True, 1),
            _card("knight", 2, False, 2),
        ]
        pick, tag = rk.choose_action(cards, elixir=5, state=st)
        self.assertIsNotNone(pick)
        self.assertEqual(pick.name, "dark_prince")
        self.assertEqual(tag, "merge")

    def test_live_sell_to_fund_never_counts_board_only_1star_or_stalls_affordable_buy(self):
        """Live P0 regression (Match 3 R5): when bench is empty and only a board-deployed 1* exists,
        TurnTreeSolver must NOT return `sell_to_fund:princess` and leave 3 elixir unspent."""
        from unittest.mock import MagicMock

        rk = ExpectimaxPlanner(reader=MagicMock(), adb=MagicMock(), ruler_id="royale_king", weights=CHAMPION_WEIGHTS)
        st = RunState(round_num=5, current_hp=6, pivoted=True)
        st.copies = {
            "knight": 4, "boss_bandit": 2, "firecracker": 2,
            "goblin": 3, "mega_knight": 2, "royal_ghost": 1,
        }
        st.board_map = {
            (0, 1): "knight", (0, 2): "boss_bandit", (0, 3): "mega_knight",
            (1, 0): "goblin", (3, 2): "firecracker", (3, 4): "royal_ghost",
        }
        cards = [
            _card("archer_queen", 5, False, 0),
            _card("pekka", 3, False, 1),
            _card("princess", 4, False, 2),
        ]
        pick, tag = rk.choose_action(cards, elixir=3, state=st)
        self.assertFalse(str(tag).startswith("sell_to_fund:"), f"Stalled live deploy with {tag}")
        self.assertIsNotNone(pick)
        self.assertEqual(pick.name, "pekka")


if __name__ == "__main__":
    unittest.main()
