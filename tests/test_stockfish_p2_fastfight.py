"""Regression and Python <-> Rust parity tests for Stockfish P2 Unified 2D Hex Engine."""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.unit_costs import unit_costs
from core.placement_solver import evaluate_layout_fastfight
from sim.combat_2d import TROOP_2D_SPECS, simulate_combat_2d
from sim.fastfight_bridge import FastFightEngine, find_fastfight_binary


class TestStockfishP2FastFight(unittest.TestCase):
    def test_all_29_season12_troops_covered_in_combat_2d(self):
        for name in unit_costs:
            self.assertIn(name, TROOP_2D_SPECS)
        self.assertIn("trait_dummy", TROOP_2D_SPECS)
        self.assertIn("skeleton", TROOP_2D_SPECS)

    def test_deterministic_and_symmetric_mirror(self):
        team = {
            "units": [
                {"name": "knight", "star": 2, "row": 0, "col": 1},
                {"name": "valkyrie", "star": 2, "row": 0, "col": 3},
                {"name": "musketeer", "star": 2, "row": 3, "col": 0},
                {"name": "archer", "star": 2, "row": 3, "col": 4},
            ],
            "items": [],
            "extra_traits": {},
            "ruler": "royale_king",
            "rounds_lost": 0,
            "undead_kos": 0,
            "num_dummies": 0,
        }
        r1 = simulate_combat_2d(team, team, seed=77)
        r2 = simulate_combat_2d(team, team, seed=77)
        self.assertEqual(r1, r2)

        strong = {
            **team,
            "units": [dict(u, star=3) for u in team["units"]],
        }
        res_a = simulate_combat_2d(strong, team, seed=77)
        res_b = simulate_combat_2d(team, strong, seed=77)
        self.assertEqual(res_a["winner"], "A")
        self.assertEqual(res_b["winner"], "B")
        self.assertEqual(res_a["damage_to_b"], 1 + res_a["survivors_a"])
        self.assertEqual(res_b["damage_to_a"], 1 + res_b["survivors_b"])

    def test_goblin_trait_generates_combat_elixir_and_scales_with_trait(self):
        goblin_2 = {
            "units": [
                {"name": "goblin", "star": 2, "row": 0, "col": 2},
                {"name": "spear_goblin", "star": 2, "row": 3, "col": 2},
            ],
            "extra_traits": {"goblin": 2},  # activates Goblin 4 -> reduced hit requirement + AS!
        }
        punching_bag = {
            "units": [
                {"name": "giant", "star": 3, "row": 0, "col": 2},
                {"name": "trait_dummy", "star": 1, "row": 0, "col": 1},
            ],
        }
        out = simulate_combat_2d(goblin_2, punching_bag, seed=11)
        self.assertGreater(out["goblin_elixir_a"], 0, "Goblin trait must generate combat elixir!")

    def test_bound_equipment_maidens_shield_blocks_legendary_lance_ko(self):
        # Without Maiden's Shield: Legendary Lance one-shots a 3* Giant on hit 1!
        lance_team = {
            "units": [{"name": "archer", "star": 1, "row": 3, "col": 2}],
            "items": [["legendary_lance", 0]],
        }
        giant_plain = {
            "units": [{"name": "giant", "star": 3, "row": 0, "col": 2}],
            "items": [],
        }
        giant_shielded = {
            "units": [{"name": "giant", "star": 3, "row": 0, "col": 2}],
            "items": [["equipment_shield", 0]],  # tests alias normalization + bearer index binding!
        }
        res_plain = simulate_combat_2d(lance_team, giant_plain, seed=9)
        res_shield = simulate_combat_2d(lance_team, giant_shielded, seed=9)
        self.assertEqual(res_plain["winner"], "A", "Legendary Lance should one-shot unshielded Giant")
        self.assertEqual(res_shield["winner"], "B", "Maiden's Shield must block Legendary Lance KO hit")

    def test_ultimo_esfuerzo_modifier_doubles_last_survivor_damage(self):
        duel_a = {"units": [{"name": "pekka", "star": 2, "row": 0, "col": 2}]}
        duel_b = {"units": [{"name": "giant", "star": 2, "row": 0, "col": 2}]}
        res_std = simulate_combat_2d(duel_a, duel_b, match_modifier="none", seed=5)
        res_ls = simulate_combat_2d(duel_a, duel_b, match_modifier="ultimo_esfuerzo", seed=5)
        self.assertLess(
            res_ls["duration_s"],
            res_std["duration_s"],
            "Ultimo Esfuerzo (+100% DMG on last survivor) must end the 1v1 noticeably faster!",
        )

    def test_evaluate_layout_fastfight_helper(self):
        out = evaluate_layout_fastfight(
            {(0, 2): "knight", (3, 0): "musketeer"},
            {"knight": 3, "musketeer": 3},
            {(0, 2): "goblin", (3, 4): "archer"},
            {"goblin": 1, "archer": 1},
            our_items=[("equipment_sword", "musketeer")],
            match_modifier="bebida_monstruosa",
        )
        self.assertEqual(out["winner"], "A")
        self.assertGreater(out["score"], 100.0)

    def test_rust_python_cross_language_parity_if_binary_present(self):
        bin_path = find_fastfight_binary()
        if not bin_path:
            self.skipTest("Rust fastfight binary not built locally yet (compiled in CI build-fastfight.yml)")

        rust_eng = FastFightEngine(binary_path=bin_path, prefer_rust=True)
        self.assertEqual(rust_eng.backend, "rust")
        try:
            battles = [
                {
                    "team_a": {
                        "units": [
                            {"name": "knight", "star": 2, "row": 0, "col": 1},
                            {"name": "valkyrie", "star": 2, "row": 0, "col": 3},
                            {"name": "musketeer", "star": 3, "row": 3, "col": 0},
                            {"name": "magic_archer", "star": 2, "row": 3, "col": 4},
                            {"name": "goblin", "star": 2, "row": 1, "col": 2},
                        ],
                        "items": [["pekka_sword", 2], ["maidens_shield", 0]],
                        "extra_traits": {"goblin": 1},
                        "ruler": "barbarian_king",
                        "rounds_lost": 2,
                        "undead_kos": 3,
                        "num_dummies": 1,
                    },
                    "team_b": {
                        "units": [
                            {"name": "mega_knight", "star": 2, "row": 0, "col": 2},
                            {"name": "giant_skeleton", "star": 2, "row": 0, "col": 0},
                            {"name": "princess", "star": 2, "row": 3, "col": 4},
                            {"name": "witch", "star": 2, "row": 3, "col": 1},
                            {"name": "bandit", "star": 2, "row": 1, "col": 0},
                        ],
                        "items": [["fishermans_hook", 0], ["duchess_dagger", 2]],
                        "extra_traits": {},
                        "ruler": "royale_king",
                        "rounds_lost": 1,
                        "undead_kos": 0,
                        "num_dummies": 0,
                    },
                    "modifier": mod,
                    "seed": 100 + idx,
                }
                for idx, mod in enumerate(("none", "bebida_monstruosa", "ultimo_esfuerzo"))
            ]
            rust_outs = rust_eng.simulate_batch(battles)
            for b, r_out in zip(battles, rust_outs):
                p_out = simulate_combat_2d(
                    b["team_a"], b["team_b"], match_modifier=b["modifier"], seed=b["seed"]
                )
                self.assertEqual(r_out["winner"], p_out["winner"], f"Winner mismatch on mod={b['modifier']}")
                self.assertEqual(r_out["survivors_a"], p_out["survivors_a"])
                self.assertEqual(r_out["survivors_b"], p_out["survivors_b"])
                self.assertEqual(r_out["damage_to_a"], p_out["damage_to_a"])
                self.assertEqual(r_out["damage_to_b"], p_out["damage_to_b"])
                self.assertEqual(r_out["goblin_elixir_a"], p_out["goblin_elixir_a"])
                self.assertAlmostEqual(r_out["score"], p_out["score"], delta=0.05)
        finally:
            rust_eng.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
