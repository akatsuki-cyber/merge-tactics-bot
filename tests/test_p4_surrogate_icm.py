"""Unit tests for P4 Stockfish Brain: ICM equity, Neural Combat Surrogate, and ExpectimaxPlanner."""

import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.board_state import BoardReader, ShopCard
from core.combat_surrogate import (
    DEFAULT_SURROGATE_PATH,
    MATCHUP_FEAT_DIM,
    TEAM_FEAT_DIM,
    NeuralCombatSurrogate,
    encode_team,
)
from core.expectimax_planner import (
    DEFAULT_EXPECTIMAX_CONFIG,
    ExpectimaxConfig,
    ExpectimaxPlanner,
    get_shared_surrogate,
    select_optimal_field,
)
from core.game_logic import DEFAULT_PLANNER_MODE, PLANNER_MODES, GameLogic
from core.icm import analyze_icm
from core.image_processing import ImageProcessor
from core.strategy import RunState
from core.turn_search import TurnSearchPlanner


def _card(name, cost, is_merge=False):
    return ShopCard(name=name, cost=cost, center=(255, 1460), is_merge=is_merge)


class TestP4ICM(unittest.TestCase):
    def test_equal_hps_exact_symmetry(self):
        res = analyze_icm([10, 10, 10, 10], self_idx=0, round_num=1)
        self.assertEqual(res.alive_count, 4)
        # Mean of (+30, +15, -10, -25) = +2.5
        self.assertAlmostEqual(res.equity_now, 2.5, places=3)
        self.assertFalse(res.bubble_survival)
        self.assertGreater(res.equity_if_win, res.equity_if_loss)

    def test_bubble_survival_raises_urgency(self):
        bubble = analyze_icm([3, 9, 3, 8], self_idx=0, round_num=5)
        safe = analyze_icm([10, 2, 2, 0], self_idx=0, round_num=5)
        self.assertTrue(bubble.bubble_survival)
        self.assertFalse(safe.bubble_survival)
        self.assertGreater(bubble.urgency, safe.urgency)
        self.assertGreater(bubble.ko_risk, 0.5)
        self.assertGreater(safe.equity_now, 20.0)

    def test_1v1_final_equity_bounds(self):
        final = analyze_icm([7, 0, 5, 0], self_idx=0, round_num=7)
        self.assertEqual(final.alive_count, 2)
        # Guaranteed Top 2 (+15..+30), slight lead over 5 HP
        self.assertGreater(final.equity_now, 22.5)
        self.assertLessEqual(final.equity_now, 30.0)


class TestP4NeuralSurrogate(unittest.TestCase):
    def test_trained_weights_loaded_and_dimensions_match(self):
        self.assertTrue(os.path.isfile(DEFAULT_SURROGATE_PATH))
        surr = get_shared_surrogate()
        self.assertTrue(surr.ready)
        self.assertEqual(surr.W1.shape[0], MATCHUP_FEAT_DIM)
        self.assertGreaterEqual(len(surr.meta_bank), 6)

    def test_exact_symmetry_zero_side_a_bias(self):
        surr = get_shared_surrogate()
        emb_a = encode_team([("valkyrie", 2), ("knight", 2), ("musketeer", 2), ("archer_queen", 2)])
        emb_b = encode_team([("giant", 2), ("mini_pekka", 2), ("dart_goblin", 2), ("barbarian", 1)])
        self.assertEqual(emb_a.shape, (TEAM_FEAT_DIM,))
        p_ab, m_ab = surr.predict_duel(emb_a, emb_b)
        p_ba, m_ba = surr.predict_duel(emb_b, emb_a)
        self.assertAlmostEqual(p_ab + p_ba, 1.0, places=5)
        self.assertAlmostEqual(m_ab + m_ba, 0.0, places=5)

    def test_monotonic_strength_and_sub_millisecond_latency(self):
        surr = get_shared_surrogate()
        strong = encode_team([
            ("valkyrie", 3),
            ("archer_queen", 3),
            ("barbarian", 2),
            ("archer", 2),
            ("knight", 2),
            ("musketeer", 2),
        ])
        weak = encode_team([("bomber", 1), ("spear_goblin", 1), ("goblin", 1)])
        p_win, margin = surr.predict_duel(strong, weak)
        self.assertGreater(p_win, 0.90)
        self.assertGreater(margin, 2.0)

        # Warmup + measure single duel latency (< 0.5 ms target)
        for _ in range(20):
            surr.predict_duel(strong, weak)
        t0 = time.perf_counter()
        for _ in range(200):
            surr.predict_duel(strong, weak)
        ms_per_duel = (time.perf_counter() - t0) * 1000.0 / 200.0
        self.assertLess(ms_per_duel, 0.5)

    def test_lobby_opponent_2d_bank_evaluation(self):
        surr = get_shared_surrogate()
        board = encode_team([("valkyrie", 2), ("knight", 2), ("musketeer", 2)])
        opp1 = encode_team([("giant", 2), ("archer", 2), ("barbarian", 1)])
        opp2 = encode_team([("mega_knight", 2), ("dart_goblin", 2), ("goblin", 2)])
        bank = np.stack([opp1, opp2], axis=0)
        p_bank, _ = surr.evaluate_boards_vs_meta(board[None, :], round_num=4, opp_emb=bank)
        p1, _ = surr.predict_duel(board, opp1)
        p2, _ = surr.predict_duel(board, opp2)
        self.assertAlmostEqual(float(p_bank[0]), 0.5 * (p1 + p2), places=5)


class TestP4ExpectimaxPlanner(unittest.TestCase):
    def test_game_logic_defaults_to_expectimax(self):
        self.assertIn("expectimax", PLANNER_MODES)
        self.assertEqual(DEFAULT_PLANNER_MODE, "expectimax")
        gl = GameLogic(None, ImageProcessor(), planner_mode="expectimax")
        self.assertIsInstance(gl.planner, ExpectimaxPlanner)
        self.assertIsInstance(gl.planner, TurnSearchPlanner)

    def test_select_optimal_field_handles_excess_duplicates_and_exact_subsets(self):
        surr = get_shared_surrogate()
        st = RunState(round_num=5)
        # Fewer distinct troops than team_cap -> excess duplicate fills open slot
        field_small = select_optimal_field({"valkyrie": 3, "knight": 2}, st, 3, surr, round_num=3)
        self.assertEqual(len(field_small), 3)
        # 8 distinct troops -> exact C(8,6)=28 search returns 6 unique units
        units = {
            "valkyrie": 2,
            "knight": 2,
            "archer_queen": 2,
            "barbarian": 2,
            "archer": 1,
            "musketeer": 2,
            "bomber": 1,
            "spear_goblin": 1,
        }
        field = select_optimal_field(units, st, 6, surr, round_num=5)
        self.assertEqual(len(field), 6)
        self.assertEqual(len({n for n, _ in field}), 6)
        # Weak 1* spear_goblin / bomber should not displace 2* carries
        names = {n for n, _ in field}
        self.assertIn("valkyrie", names)
        self.assertIn("archer_queen", names)

    def test_instant_3star_and_spear_merge_invariants(self):
        p = ExpectimaxPlanner(None, None, ruler_id="royale_king")
        st = RunState(round_num=4, pivoted=True, copies={"musketeer": 3, "knight": 1})
        cards = [_card("knight", 2, True), _card("musketeer", 3, True), _card("bomber", 2)]
        pick, tag = p.choose_action(cards, 6, st)
        self.assertEqual(pick.name, "musketeer")
        self.assertEqual(tag, "merge")

        st2 = RunState(round_num=3, pivoted=True, copies={"spear_goblin": 1, "knight": 1})
        pick2, tag2 = p.choose_action([_card("knight", 2, True), _card("spear_goblin", 2, True)], 4, st2)
        self.assertEqual(pick2.name, "spear_goblin")
        self.assertEqual(tag2, "spear_merge")

    def test_strong_board_holds_elixir_instead_of_paid_cycle(self):
        p = ExpectimaxPlanner(None, None, ruler_id="royale_king")
        st = RunState(
            round_num=3,
            pivoted=True,
            current_hp=9,
            copies={
                "valkyrie": 4,
                "archer_queen": 4,
                "barbarian": 2,
                "archer": 2,
                "knight": 2,
                "musketeer": 2,
            },
        )
        st._all_hps = [9, 6, 5, 4]
        st._self_slot = 0
        # No merges / no synergies / no spear -> paid cycle candidate
        cards = [_card("bomber", 2), _card("goblin", 2), _card("firecracker", 2)]
        pick, tag = p.choose_action(cards, 7, st)
        self.assertIsNone(pick)
        self.assertIn("surrogate_strong_hold", tag)

    def test_bench_liquidation_sells_unused_deadwood_only(self):
        p = ExpectimaxPlanner(None, None, ruler_id="royale_king")
        st = RunState(
            round_num=5,
            pivoted=True,
            current_hp=5,
            copies={
                "valkyrie": 2,
                "archer_queen": 2,
                "barbarian": 2,
                "archer": 2,
                "knight": 2,
                "musketeer": 2,
                "bomber": 1,  # strictly unused bench deadwood!
            },
        )
        cards = [_card("princess", 4), _card("mega_knight", 5), _card("giant", 3)]
        liq = p.choose_bench_liquidation(st.copies, st, cards, elixir=1, team_cap=6)
        self.assertEqual(liq, "bomber")
        # Never liquidate if that troop is currently in the shop
        cards_with_bomber = [_card("bomber", 2), _card("mega_knight", 5), _card("giant", 3)]
        self.assertIsNone(p.choose_bench_liquidation(st.copies, st, cards_with_bomber, elixir=1, team_cap=6))

    def test_choose_sell_victim_protects_board_strength(self):
        p = ExpectimaxPlanner(None, None, ruler_id="royale_king")
        st = RunState(
            round_num=5,
            pivoted=True,
            copies={
                "valkyrie": 2,
                "archer_queen": 2,
                "barbarian": 2,
                "archer": 2,
                "knight": 2,
                "musketeer": 2,
                "bomber": 1,
            },
        )
        victim = p.choose_sell_victim(["valkyrie", "bomber"], st.copies, st, team_cap=6)
        self.assertEqual(victim, "bomber")

    def test_live_scout_opp_emb_ignores_stale_pool_copies(self):
        p = ExpectimaxPlanner(None, None, ruler_id="royale_king")
        p.pool_tracker.update_opponent(1, {"knight": 2, "musketeer": 2, "valkyrie": 2}, round_num=4)
        st = RunState(round_num=5)
        # Without live current-round scout_intel, _live_scout_opp_emb must return None (use calibrated meta_bank)
        self.assertIsNone(p._live_scout_opp_emb(st))
        # With >= 3 live scouted enemy units, returns valid 1D team embedding
        st.scout_intel = {
            "enemy_units": [
                {"name": "giant", "star": 2},
                {"name": "pekka", "star": 2},
                {"name": "musketeer", "star": 3},
            ]
        }
        emb = p._live_scout_opp_emb(st)
        self.assertIsNotNone(emb)
        self.assertEqual(emb.ndim, 1)


class TestP4TopBarAllPlayersHP(unittest.TestCase):
    def test_all_players_hp_reads_cyan_red_and_dead_slots(self):
        reader = BoardReader(ImageProcessor())
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        # Slot 0: Self (bright cyan HP bar, full width -> 10 HP)
        frame[128:138, 20:190] = (255, 220, 0)  # BGR cyan (H~99)
        frame[30:115, 50:175] = (180, 120, 60)  # colorful alive portrait
        # Slot 1: Alive enemy (red HP bar, ~70% width)
        frame[128:138, 245:365] = (30, 30, 230)  # BGR red
        frame[30:115, 275:400] = (60, 160, 180)
        # Slot 2: Alive enemy (red HP bar, ~40% width)
        frame[128:138, 470:540] = (30, 30, 230)
        frame[30:115, 500:625] = (160, 80, 180)
        # Slot 3: Eliminated enemy (grey desaturated card, no HP bar)
        frame[30:115, 725:850] = (80, 80, 80)

        hps, self_slot = reader.all_players_hp(frame)
        self.assertIsNotNone(hps)
        self.assertEqual(len(hps), 4)
        self.assertEqual(self_slot, 0)
        self.assertGreaterEqual(hps[0], 8)
        self.assertGreater(hps[1], hps[2])
        self.assertGreater(hps[2], 0)
        self.assertEqual(hps[3], 0)


if __name__ == "__main__":
    unittest.main()
