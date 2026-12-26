"""Comprehensive regression tests for Stockfish P5 (Symmetric Self-Play, 5 Rulers, PolicyNet, PSRO League)."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.rulers import get_ruler
from config.strategy_weights import CHAMPION_WEIGHTS
from core.board_state import ShopCard
from core.combat_surrogate import NeuralCombatSurrogate
from core.policy_net import (
    ACTION_FEAT_DIM,
    DEFAULT_POLICY_NET_PATH,
    POLICY_FEAT_DIM,
    PolicyNet,
    encode_action_features,
)
from core.tournament_value_net import VALUE_FEAT_DIM, encode_tournament_state
from sim.psro_league import (
    ALL_5_RULERS,
    default_multi_ruler_league,
    evaluate_psro_meta_game,
    make_expectimax_spec,
)
from sim.tournament_lab import play_symmetric_4player_lobby


class TestStockfishP5SelfPlay(unittest.TestCase):
    def test_all_five_season12_rulers_supported_in_symmetric_lobby(self):
        """All 5 Season 12 rulers (including Goblin Queen) must run cleanly in fair symmetric lobbies."""
        for rid in ("royale_king", "barbarian_king", "spirit_empress", "elixir_loong", "goblin_queen"):
            prof = get_ruler(rid)
            self.assertEqual(prof.id, rid)

        surr = NeuralCombatSurrogate()
        specs = [
            make_expectimax_spec("s0_rk", "royale_king", CHAMPION_WEIGHTS, surrogate=surr),
            make_expectimax_spec("s1_bk", "barbarian_king", CHAMPION_WEIGHTS, surrogate=surr),
            make_expectimax_spec("s2_emp", "empress", CHAMPION_WEIGHTS, surrogate=surr),
            make_expectimax_spec("s3_gq", "goblin_queen", CHAMPION_WEIGHTS, surrogate=surr),
        ]
        res = play_symmetric_4player_lobby(
            12345, specs, match_modifier="bebida_monstruosa", use_fastfight=True
        )
        self.assertIn(res["place"], (1, 2, 3, 4))
        self.assertEqual(sorted(res["seat_places"].values()), [1, 2, 3, 4])
        self.assertEqual(sum(res["seat_trophies"].values()), 10)

    def test_fair_symmetric_scouting_eliminates_seat0_omniscience(self):
        """In `fair_symmetric` mode, Seat 0 sees at most 1 newly paired opponent at R2 (not all 3) and all 4 seats know modifier."""
        surr = NeuralCombatSurrogate()
        specs = [
            make_expectimax_spec(f"s{i}", r, CHAMPION_WEIGHTS, surrogate=surr)
            for i, r in enumerate(("royale_king", "barbarian_king", "empress", "elixir_loong"))
        ]
        seen_mods = set()
        max_r2_scouted = [0]

        def _check_round(rnd, players, match_mod):
            for pl in players:
                if pl.alive:
                    seen_mods.add(pl.state.modifier)
            if rnd == 2:
                pt0 = getattr(players[0].planner, "pool_tracker", None)
                if pt0 is not None:
                    max_r2_scouted[0] = max(max_r2_scouted[0], len(pt0.opponent_copies))

        play_symmetric_4player_lobby(
            54321, specs, match_modifier="invita_la_casa", round_callback=_check_round
        )
        self.assertEqual(seen_mods, {"invita_la_casa"})
        # At R2 (first scouting round), Seat 0 can only have scouted its 1 paired opponent!
        self.assertLessEqual(max_r2_scouted[0], 1)

    def test_policy_net_encoder_and_trained_preferences(self):
        """PolicyNet encoder must output exact 84 dims, and trained model must prefer instant 3* merge over junk."""
        self.assertEqual(POLICY_FEAT_DIM, VALUE_FEAT_DIM + ACTION_FEAT_DIM)
        s_vec = encode_tournament_state(
            round_num=4,
            team_cap=5,
            hp=6,
            lobby_hps=[6, 7, 6, 5],
            elixir=8,
            copies={"musketeer": 3, "knight": 2, "archer": 2, "valkyrie": 2},
            ruler_id="royale_king",
            is_post_deploy=False,
        )
        a_3star = encode_action_features(
            card=ShopCard("musketeer", 3, (255, 1460), is_merge=True),
            tag="merge",
            copies={"musketeer": 3, "knight": 2, "archer": 2, "valkyrie": 2},
            elixir=8,
        )
        a_cycle = encode_action_features(
            card=ShopCard("bomber", 2, (405, 1460), is_merge=False),
            tag="cycle",
            copies={"musketeer": 3, "knight": 2, "archer": 2, "valkyrie": 2},
            elixir=8,
        )
        a_stop = encode_action_features(card=None, tag="stop")
        self.assertEqual(a_3star.shape, (ACTION_FEAT_DIM,))
        self.assertEqual(a_3star[9 + 7], 1.0)  # instant 3* flag
        self.assertEqual(a_stop[8], 1.0)       # stop action one-hot

        if not os.path.isfile(DEFAULT_POLICY_NET_PATH):
            self.skipTest("models/policy_net.npz not trained yet")
        pnet = PolicyNet.load(DEFAULT_POLICY_NET_PATH)
        self.assertTrue(pnet.ready)
        probs, logits = pnet.action_distribution(s_vec, [a_3star, a_cycle, a_stop])
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        # Trained AWR policy must rank instant 3* musketeer strictly above paid bomber cycle and STOP!
        self.assertGreater(float(logits[0]), float(logits[1]))
        self.assertGreater(float(logits[0]), float(logits[2]))

    def test_psro_meta_game_converges_to_valid_meta_nash(self):
        """PSRO league evaluation must produce a valid symmetric Meta-Nash distribution with tiny duality gap."""
        surr = NeuralCombatSurrogate()
        specs = default_multi_ruler_league(surrogate=surr)[:3]
        rep = evaluate_psro_meta_game(specs, matches_per_pair=4, base_seed=99000)
        self.assertEqual(len(rep["names"]), 3)
        self.assertAlmostEqual(sum(rep["meta_nash"].values()), 1.0, places=3)
        self.assertLess(rep["duality_gap"], 0.05)
        self.assertGreaterEqual(rep["nash_exploitability"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
