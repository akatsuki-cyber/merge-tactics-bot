"""Unit tests for Lot 1 — Season 12 Combat Fidelity, 20 Modifiers, Buildings, Tiles & Card Levels."""

import os
import unittest

from config.modifiers import MODIFIERS, SEASON_12_MODIFIERS, get_modifier, normalize_modifier_id
from config.unit_costs import unit_costs
from sim.combat_2d import (
    ABILITY_CAST_TIME,
    BUILDING_IDS,
    ENGINE_VERSION,
    card_level_scale,
    load_s12_troop_reference,
    normalize_tile_id,
    simulate_combat_2d,
)
from sim.fastfight_bridge import FastFightEngine, find_fastfight_binary


class TestLot1S12Fidelity(unittest.TestCase):
    def test_all_20_s12_modifiers_registered_and_aliases_normalized(self):
        self.assertGreaterEqual(len(SEASON_12_MODIFIERS), 20)
        for mod_id in (
            "negocios_fructiferos",
            "invita_la_casa",
            "bebida_monstruosa",
            "orbes_por_doquier",
            "el_banco_de_pandora",
            "ultimo_esfuerzo",
            "echo_bench",
            "mystery_shop",
            "trait_training",
            "youre_mine",
            "trait_gift",
            "merge_training",
            "trade_training",
            "equipment_training",
            "tile_training",
            "building_training",
            "trait_dummy",
            "first_choice",
            "cursed_tile",
            "invisibility_tile",
        ):
            self.assertIn(mod_id, MODIFIERS)
        self.assertEqual(normalize_modifier_id("monster_drink"), "bebida_monstruosa")
        self.assertEqual(normalize_modifier_id("last_stand"), "ultimo_esfuerzo")
        self.assertEqual(normalize_modifier_id("smart_trade"), "negocios_fructiferos")
        self.assertEqual(normalize_modifier_id("first_free"), "invita_la_casa")
        self.assertEqual(normalize_modifier_id("pandoras_bench"), "el_banco_de_pandora")
        self.assertEqual(normalize_modifier_id("jump_tile"), "tile_training")
        self.assertEqual(normalize_modifier_id("damage_tile"), "cursed_tile")
        self.assertEqual(get_modifier("monster_drink").id, "bebida_monstruosa")

    def test_reference_s12_troop_stats_cover_all_29_troops(self):
        ref = load_s12_troop_reference()
        self.assertEqual(set(ref.keys()), set(unit_costs.keys()))
        for tid, row in ref.items():
            self.assertEqual(len(row["hp"]), 4, f"{tid} hp table must have 4 star entries")
            self.assertEqual(len(row["damage"]), 4, f"{tid} dmg table must have 4 star entries")

    def test_ability_cast_time_extends_fight_duration(self):
        team_a = {
            "units": [
                {"name": "mega_knight", "star": 2, "row": 0, "col": 2},
                {"name": "witch", "star": 2, "row": 3, "col": 1},
                {"name": "giant", "star": 2, "row": 0, "col": 3},
            ]
        }
        team_b = {
            "units": [
                {"name": "pekka", "star": 2, "row": 0, "col": 2},
                {"name": "musketeer", "star": 2, "row": 3, "col": 3},
                {"name": "royal_giant", "star": 2, "row": 0, "col": 1},
            ]
        }
        fast = simulate_combat_2d(team_a, team_b, seed=19, ability_time_scale=0.0)
        tempo = simulate_combat_2d(team_a, team_b, seed=19, ability_time_scale=1.0)
        self.assertGreater(tempo["duration_s"], fast["duration_s"])
        self.assertIn("mega_knight", ABILITY_CAST_TIME)
        self.assertEqual(ABILITY_CAST_TIME["royal_ghost"], 0.0)

    def test_s12_buildings_combat_and_elixir_collector(self):
        # Elixir Collector generates combat elixir while immobile
        team_col = {
            "units": [
                {"name": "giant", "star": 3, "row": 0, "col": 2},
                {"name": "elixir_collector", "star": 4, "row": 3, "col": 0},
            ]
        }
        team_opp = {
            "units": [
                {"name": "giant", "star": 3, "row": 0, "col": 2},
            ]
        }
        res_col = simulate_combat_2d(team_col, team_opp, seed=5)
        self.assertGreaterEqual(res_col["goblin_elixir_a"], 1)

        # X-Bow helps kill opposing knight but does NOT inflate troop survivor damage
        team_xbow = {
            "units": [
                {"name": "knight", "star": 2, "row": 0, "col": 2},
                {"name": "x_bow", "star": 2, "row": 3, "col": 2},
            ]
        }
        team_k = {"units": [{"name": "knight", "star": 2, "row": 0, "col": 2}]}
        res_xb = simulate_combat_2d(team_xbow, team_k, seed=5)
        self.assertEqual(res_xb["winner"], "A")
        self.assertEqual(res_xb["survivors_a"], 1)  # only Knight counts, not X-Bow building

        # Inferno Tower ramps damage vs high-HP tank
        team_inf = {
            "units": [
                {"name": "giant", "star": 2, "row": 0, "col": 2},
                {"name": "inferno_tower", "star": 2, "row": 1, "col": 2},
            ]
        }
        team_tank = {"units": [{"name": "giant", "star": 3, "row": 0, "col": 2}]}
        res_inf = simulate_combat_2d(team_inf, team_tank, seed=7)
        self.assertEqual(res_inf["winner"], "A")
        self.assertEqual(len(BUILDING_IDS), 8)

    def test_special_tiles_and_tile_modifiers(self):
        self.assertEqual(normalize_tile_id("jump_tile"), "jump")
        self.assertEqual(normalize_tile_id("invis_tile"), "invisibility")
        self.assertEqual(normalize_tile_id("damage_tile"), "cursed")

        # Invisibility tile lets ranged carry start untargetable for 5s and win mirror!
        a_invis = {
            "units": [
                {"name": "knight", "star": 2, "row": 0, "col": 2},
                {"name": "musketeer", "star": 2, "row": 3, "col": 2, "tile": "invisibility"},
            ]
        }
        b_plain = {
            "units": [
                {"name": "knight", "star": 2, "row": 0, "col": 2},
                {"name": "musketeer", "star": 2, "row": 3, "col": 2},
            ]
        }
        res_inv = simulate_combat_2d(a_invis, b_plain, seed=11)
        self.assertEqual(res_inv["winner"], "A")

        # Cursed tile & tile_training & trait_dummy modifiers run cleanly
        for mod in ("cursed_tile", "invisibility_tile", "tile_training", "trait_dummy"):
            out = simulate_combat_2d(b_plain, b_plain, match_modifier=mod, seed=13)
            self.assertIn(out["winner"], ("A", "B", "draw"))

    def test_card_level_scaling(self):
        self.assertEqual(card_level_scale(16), 1.0)
        self.assertEqual(card_level_scale(None), 1.0)
        self.assertAlmostEqual(card_level_scale(12), 1.02 ** -4, places=6)

        lvl16 = {"units": [{"name": "knight", "star": 2, "row": 0, "col": 2}], "card_level": 16}
        lvl10 = {"units": [{"name": "knight", "star": 2, "row": 0, "col": 2}], "card_level": 10}
        res = simulate_combat_2d(lvl16, lvl10, seed=3)
        self.assertEqual(res["winner"], "A")

    def test_s12_ref_stats_mode(self):
        team_a = {"units": [{"name": "pekka", "star": 2, "row": 0, "col": 2}, {"name": "archer", "star": 2, "row": 3, "col": 0}]}
        team_b = {"units": [{"name": "knight", "star": 2, "row": 0, "col": 2}, {"name": "stab_goblin", "star": 2, "row": 1, "col": 2}]}
        out = simulate_combat_2d(team_a, team_b, seed=42, use_s12_ref_stats=True)
        self.assertIn(out["winner"], ("A", "B", "draw"))
        self.assertGreater(out["duration_s"], 0.0)

    def test_rust_parity_on_lot1_features_if_v2_binary_present(self):
        bin_path = find_fastfight_binary()
        if not bin_path:
            self.skipTest(f"No fresh Rust v{ENGINE_VERSION} binary built locally")
        eng = FastFightEngine(binary_path=bin_path, prefer_rust=True)
        try:
            battles = [
                {
                    "team_a": {
                        "units": [
                            {"name": "knight", "star": 2, "row": 0, "col": 2, "tile": "cursed"},
                            {"name": "x_bow", "star": 2, "row": 3, "col": 0},
                            {"name": "royal_ghost", "star": 2, "row": 1, "col": 3},
                        ],
                        "card_level": 14,
                    },
                    "team_b": {
                        "units": [
                            {"name": "giant", "star": 2, "row": 0, "col": 2},
                            {"name": "inferno_tower", "star": 2, "row": 2, "col": 2},
                            {"name": "musketeer", "star": 2, "row": 3, "col": 4, "tile": "invisibility"},
                        ],
                        "card_level": 16,
                    },
                    "modifier": "none",
                    "seed": 101,
                    "ability_time_scale": 1.0,
                }
            ]
            r_out = eng.simulate_batch(battles)[0]
            p_out = simulate_combat_2d(
                battles[0]["team_a"],
                battles[0]["team_b"],
                match_modifier=battles[0]["modifier"],
                seed=battles[0]["seed"],
                ability_time_scale=battles[0]["ability_time_scale"],
            )
            self.assertEqual(r_out["winner"], p_out["winner"])
            self.assertEqual(r_out["survivors_a"], p_out["survivors_a"])
            self.assertEqual(r_out["survivors_b"], p_out["survivors_b"])
            self.assertAlmostEqual(r_out["score"], p_out["score"], delta=0.05)
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
