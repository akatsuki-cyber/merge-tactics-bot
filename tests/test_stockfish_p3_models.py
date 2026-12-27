"""Comprehensive regression tests for Stockfish P3 (Spatial 2D Set-Transformer & Tournament Value Net V_phi)."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.spatial_surrogate import (
    DEFAULT_SPATIAL_MODEL,
    GLOBAL_FEAT_DIM,
    MAX_UNITS,
    NUM_DMG_BINS,
    SpatialCombatSurrogate,
    UNIT_FEAT_DIM,
    encode_matchup_spatial,
    signed_damage_to_bin,
)
from core.tournament_value_net import (
    DEFAULT_VALUE_NET_PATH,
    TROPHY_VEC,
    TournamentValueNet,
    VALUE_FEAT_DIM,
    encode_tournament_state,
)


class TestStockfishP3Models(unittest.TestCase):
    def test_spatial_encoder_binds_items_and_2d_coords_precisely(self):
        team_a = {
            "units": [
                {"name": "knight", "star": 2, "row": 0, "col": 1},
                {"name": "musketeer", "star": 3, "row": 3, "col": 4},
            ],
            "items": [["equipment_sword", 1], ["equipment_shield", 0]],
            "ruler": "barbarian_king",
            "rounds_lost": 2,
        }
        team_b = {
            "units": [{"name": "goblin", "star": 1, "row": 0, "col": 2}],
            "ruler": "elixir_loong",
        }
        ta, ma, tb, mb, g = encode_matchup_spatial(team_a, team_b, match_modifier="ultimo_esfuerzo")
        self.assertEqual(ta.shape, (MAX_UNITS, UNIT_FEAT_DIM))
        self.assertEqual(ma.shape, (MAX_UNITS,))
        self.assertEqual(g.shape, (GLOBAL_FEAT_DIM,))
        self.assertEqual(float(ma.sum()), 2.0)
        self.assertEqual(float(mb.sum()), 1.0)
        # Unit 0 (knight): row 0 -> is_front_row=1.0, maidens_shield (idx 1 -> col 39) = 1.0
        self.assertEqual(ta[0, 36], 1.0)
        self.assertEqual(ta[0, 39], 1.0)
        self.assertEqual(ta[0, 38], 0.0)
        # Unit 1 (musketeer): row 3 col 4 -> is_back_corner=1.0, pekka_sword (idx 0 -> col 38) = 1.0
        self.assertEqual(ta[1, 37], 1.0)
        self.assertEqual(ta[1, 38], 1.0)
        self.assertEqual(ta[1, 32], 1.0)  # 3*+ flag
        # Global ruler + modifier slots
        self.assertEqual(g[1], 1.0)   # barbarian_king for Team A
        self.assertEqual(g[8], 1.0)   # elixir_loong for Team B (5 + 3)
        self.assertEqual(g[16], 1.0)  # ultimo_esfuerzo (14 + 2)

    def test_spatial_encoder_encodes_all_7_v2_combat_modifiers(self):
        self.assertEqual(GLOBAL_FEAT_DIM, 28)
        team = {"units": [{"name": "knight", "star": 2, "row": 0, "col": 2}]}
        expected_slots = {
            "none": 14,
            "bebida_monstruosa": 15,
            "ultimo_esfuerzo": 16,
            "cursed_tile": 17,
            "invisibility_tile": 18,
            "trait_dummy": 19,
            "tile_training": 20,
        }
        for mod, idx in expected_slots.items():
            _, _, _, _, g = encode_matchup_spatial(team, team, match_modifier=mod)
            self.assertEqual(g[idx], 1.0, f"Modifier {mod} must activate slot {idx}")
            self.assertEqual(float(g[14:21].sum()), 1.0)

    def test_signed_damage_bin_mapping(self):
        self.assertEqual(signed_damage_to_bin(0, 0), 7)
        self.assertEqual(signed_damage_to_bin(0, 5), 12)
        self.assertEqual(signed_damage_to_bin(4, 0), 3)
        self.assertEqual(signed_damage_to_bin(12, 0), 0)
        self.assertEqual(signed_damage_to_bin(0, 12), 14)

    def test_tournament_value_encoder_captures_pairs_and_wealth(self):
        v1 = encode_tournament_state(
            round_num=4,
            team_cap=5,
            hp=6,
            lobby_hps=[6, 8, 7, 4],
            elixir=14,
            copies={"musketeer": 3, "knight": 3, "archer": 2, "valkyrie": 2},
            ruler_id="royale_king",
            loss_bonuses=1,
            quest_tier=1,
            board_win_prob=0.72,
        )
        v2 = encode_tournament_state(
            round_num=4,
            team_cap=5,
            hp=6,
            lobby_hps=[6, 8, 7, 4],
            elixir=1,
            copies={"goblin": 1, "bomber": 1},
            ruler_id="royale_king",
            loss_bonuses=1,
            quest_tier=1,
            board_win_prob=0.25,
        )
        self.assertEqual(v1.shape, (VALUE_FEAT_DIM,))
        self.assertGreater(v1[31], v2[31])  # one-away-from-3* count strictly higher
        self.assertGreater(v1[18], v2[18])  # net liquid wealth strictly higher

    def test_trained_spatial_surrogate_onnx_predicts_distribution_and_geometry(self):
        if not os.path.isfile(DEFAULT_SPATIAL_MODEL):
            self.skipTest("models/spatial_surrogate.onnx not trained yet")
        surr = SpatialCombatSurrogate(DEFAULT_SPATIAL_MODEL)
        self.assertTrue(surr.ready)

        strong_a = {
            "units": [
                {"name": "knight", "star": 3, "row": 0, "col": 1},
                {"name": "valkyrie", "star": 3, "row": 0, "col": 3},
                {"name": "musketeer", "star": 3, "row": 3, "col": 0},
                {"name": "archer_queen", "star": 3, "row": 3, "col": 4},
            ],
            "items": [["pekka_sword", 2], ["maidens_shield", 0]],
        }
        weak_b = {
            "units": [
                {"name": "goblin", "star": 1, "row": 0, "col": 1},
                {"name": "bomber", "star": 1, "row": 3, "col": 2},
            ],
        }
        out_ab = surr.predict_one(strong_a, weak_b)
        out_ba = surr.predict_one(weak_b, strong_a)
        self.assertGreater(out_ab["win_prob"], 0.85)
        self.assertLess(out_ba["win_prob"], 0.15)
        self.assertEqual(len(out_ab["dmg_probs"]), NUM_DMG_BINS)
        self.assertAlmostEqual(sum(out_ab["dmg_probs"]), 1.0, places=4)
        self.assertGreater(out_ab["expected_dmg_to_b"], out_ab["expected_dmg_to_a"])

        # Geometry sensitivity check: identical 2* troops, optimal layout vs inverted (carries frontline)
        opt_a = {
            "units": [
                {"name": "knight", "star": 2, "row": 0, "col": 1},
                {"name": "valkyrie", "star": 2, "row": 0, "col": 3},
                {"name": "musketeer", "star": 2, "row": 3, "col": 0},
                {"name": "princess", "star": 2, "row": 3, "col": 4},
            ]
        }
        inv_a = {
            "units": [
                {"name": "musketeer", "star": 2, "row": 0, "col": 1},
                {"name": "princess", "star": 2, "row": 0, "col": 3},
                {"name": "knight", "star": 2, "row": 3, "col": 0},
                {"name": "valkyrie", "star": 2, "row": 3, "col": 4},
            ]
        }
        opp_std = {
            "units": [
                {"name": "barbarian", "star": 2, "row": 0, "col": 1},
                {"name": "pekka", "star": 2, "row": 0, "col": 3},
                {"name": "archer", "star": 2, "row": 3, "col": 1},
                {"name": "wizard", "star": 2, "row": 3, "col": 3},
            ]
        }
        p_opt_mirror = surr.predict_one(opt_a, opt_a)["win_prob"]
        p_inv_mirror = surr.predict_one(inv_a, opt_a)["win_prob"]
        self.assertGreater(p_opt_mirror, p_inv_mirror + 0.15)
        p_opt = surr.predict_one(opt_a, opp_std)["win_prob"]
        p_inv = surr.predict_one(inv_a, opp_std)["win_prob"]
        self.assertGreater(p_opt, p_inv + 0.05)

    def test_trained_tournament_value_net_ranks_strong_over_weak_at_equal_hp(self):
        if not os.path.isfile(DEFAULT_VALUE_NET_PATH):
            self.skipTest("models/tournament_value_net.npz not trained yet")
        net = TournamentValueNet.load(DEFAULT_VALUE_NET_PATH)
        self.assertTrue(net.ready)

        s_strong = encode_tournament_state(
            round_num=5,
            team_cap=6,
            hp=5,
            lobby_hps=[5, 7, 6, 4],
            elixir=12,
            copies={"musketeer": 4, "knight": 4, "archer": 3, "valkyrie": 2, "pekka": 2, "archer_queen": 2},
            ruler_id="royale_king",
            loss_bonuses=2,
            quest_tier=2,
            num_equipments=1,
            board_win_prob=0.80,
            avg_opp_power_ratio=1.4,
        )
        s_weak = encode_tournament_state(
            round_num=5,
            team_cap=6,
            hp=5,
            lobby_hps=[5, 7, 6, 4],
            elixir=0,
            copies={"goblin": 1, "barbarian": 1, "bomber": 1, "knight": 1},
            ruler_id="royale_king",
            loss_bonuses=2,
            quest_tier=0,
            num_equipments=0,
            board_win_prob=0.18,
            avg_opp_power_ratio=0.5,
        )
        r_strong = net.evaluate(s_strong)
        r_weak = net.evaluate(s_weak)
        self.assertAlmostEqual(sum(r_strong["p_place"]), 1.0, places=4)
        self.assertGreater(r_strong["expected_trophies"], r_weak["expected_trophies"] + 8.0)
        self.assertGreater(r_strong["p_top2"], r_weak["p_top2"] + 0.15)

    def test_value_net_ood_rare_feature_and_elixir_stability(self):
        """Rare Tier-D troops (royal_ghost) must never trigger z-score explosion, and pre-deploy elixir adds value."""
        if not os.path.isfile(DEFAULT_VALUE_NET_PATH):
            self.skipTest("models/tournament_value_net.npz not trained yet")
        net = TournamentValueNet.load(DEFAULT_VALUE_NET_PATH)
        self.assertTrue(net.ready)

        s_scaling = encode_tournament_state(
            round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 7, 5], elixir=12,
            copies={"musketeer": 3, "knight": 3, "archer": 2, "valkyrie": 2, "pekka": 2},
            ruler_id="royale_king", loss_bonuses=1, quest_tier=1, board_win_prob=0.68,
            is_post_deploy=False,
        )
        s_weak_ood = encode_tournament_state(
            round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 7, 5], elixir=1,
            copies={"goblin": 1, "barbarian": 1, "bomber": 1, "spear_goblin": 1, "royal_ghost": 1},
            ruler_id="royale_king", loss_bonuses=1, quest_tier=1, board_win_prob=0.28,
            is_post_deploy=False,
        )
        r_sc = net.evaluate(s_scaling)
        r_wk = net.evaluate(s_weak_ood)
        self.assertGreater(r_sc["expected_trophies"], r_wk["expected_trophies"] + 4.0)

        # Pure elixir monotonicity at pre-deploy (identical board & HP, 14 elx vs 2 elx)
        s_rich = encode_tournament_state(
            round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 7, 5], elixir=14,
            copies={"musketeer": 2, "knight": 2, "archer": 2, "valkyrie": 1},
            ruler_id="royale_king", loss_bonuses=1, quest_tier=1, board_win_prob=0.50,
            is_post_deploy=False,
        )
        s_broke = encode_tournament_state(
            round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 7, 5], elixir=2,
            copies={"musketeer": 2, "knight": 2, "archer": 2, "valkyrie": 1},
            ruler_id="royale_king", loss_bonuses=1, quest_tier=1, board_win_prob=0.50,
            is_post_deploy=False,
        )
        self.assertGreater(
            net.evaluate(s_rich)["expected_trophies"],
            net.evaluate(s_broke)["expected_trophies"] + 2.0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
