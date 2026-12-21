"""Unit tests for P2 match modifier detection, adaptive policies, and simulator support."""

import glob
import os
import random
import unittest

import cv2
import numpy as np

from config.modifiers import DEFAULT_MODIFIER, MODIFIERS, get_modifier
from core.board_state import BoardReader, ShopCard
from core.image_processing import ImageProcessor
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner
from sim.tournament_lab import _build_combat_team, play_4player_lobby


class TestP2Modifiers(unittest.TestCase):
    def test_modifier_registry_and_templates_exist(self):
        expected = (
            "bebida_monstruosa",
            "negocios_fructiferos",
            "invita_la_casa",
            "orbes_por_doquier",
            "el_banco_de_pandora",
        )
        for mod_id in expected:
            self.assertIn(mod_id, MODIFIERS)
            path = os.path.join("templates", "modifiers", f"{mod_id}.png")
            self.assertTrue(os.path.isfile(path), f"Missing modifier template: {path}")
            self.assertIsNotNone(cv2.imread(path))
        self.assertEqual(get_modifier(None), DEFAULT_MODIFIER)
        self.assertEqual(get_modifier("unknown_future_mod"), DEFAULT_MODIFIER)

    def test_detect_modifier_zero_false_positives_on_empty_arena(self):
        br = BoardReader(ImageProcessor())
        # Uniform green arena grass (900x1600) must return None
        grass = np.full((1600, 900, 3), (45, 130, 85), dtype=np.uint8)
        self.assertIsNone(br.detect_modifier(grass))
        self.assertFalse(br.has_modifier_banner(grass))

    def test_detect_modifier_synthetic_centered_template_all_five(self):
        br = BoardReader(ImageProcessor())
        for mod_id in (
            "bebida_monstruosa",
            "negocios_fructiferos",
            "invita_la_casa",
            "orbes_por_doquier",
            "el_banco_de_pandora",
        ):
            canvas = np.full((1600, 900, 3), (40, 120, 80), dtype=np.uint8)
            tpl = cv2.imread(os.path.join("templates", "modifiers", f"{mod_id}.png"))
            th, tw = tpl.shape[:2]
            canvas[484 : 484 + th, 392 : 392 + tw] = tpl
            self.assertEqual(br.detect_modifier(canvas), mod_id)

    def test_invita_la_casa_buys_5cost_free_at_zero_elixir(self):
        planner = TurnSearchPlanner(None, None, ruler_id="royale_king")
        st = RunState(round_num=3, pivoted=True, modifier="invita_la_casa")
        cards = [
            ShopCard("knight", 2, (255, 1460)),
            ShopCard("archer_queen", 5, (405, 1460)),
            ShopCard("bomber", 2, (555, 1460)),
        ]
        # Even at 0 elixir, buy #1 of the round is FREE and grabs the 5-cost!
        choice, tag = planner.choose_action(cards, 0, st)
        self.assertIsNotNone(choice)
        self.assertEqual(choice.name, "archer_queen")
        self.assertEqual(planner._effective_cost(choice, st), 0)

        # After buy #1, round_buys == 1 -> no longer free!
        st.buy(choice.name, cost=0)
        self.assertEqual(st.round_spent_elixir, 0)
        choice2, reason2 = planner.choose_action(cards, 0, st)
        self.assertIsNone(choice2)
        self.assertEqual(reason2, "nothing affordable")

    def test_invita_la_casa_r1_controlled_loss_cycles_free_5cost_for_profit(self):
        planner = DeployPlanner(None, None, ruler_id="royale_king")
        st = RunState(round_num=1, pivoted=False, modifier="invita_la_casa")
        cards = [
            ShopCard("knight", 2, (255, 1460)),
            ShopCard("skeleton_king", 5, (405, 1460)),
            ShopCard("bomber", 2, (555, 1460)),
        ]
        choice, tag = planner.choose_action(cards, 5, st)
        self.assertEqual(choice.name, "skeleton_king")
        self.assertEqual(tag, "cycle")

    def test_negocios_fructiferos_expands_cycle_cap_and_drops_reserve(self):
        planner = DeployPlanner(None, None, ruler_id="royale_king")
        st_std = RunState(round_num=3, pivoted=True, modifier=None)
        st_mod = RunState(round_num=3, pivoted=True, modifier="negocios_fructiferos")
        base_roster = {
            "knight": 2,
            "valkyrie": 2,
            "musketeer": 2,
            "giant": 2,
            "archer_queen": 2,
            "skeleton_king": 2,
        }
        st_std.copies = dict(base_roster)
        st_mod.copies = dict(base_roster)
        # Already hit standard max_cycle_buys -> std stops, negocios continues!
        st_std.round_cycle_buys = planner.weights.max_cycle_buys
        st_mod.round_cycle_buys = planner.weights.max_cycle_buys
        cards = [
            ShopCard("bomber", 2, (255, 1460)),
            ShopCard("goblin", 2, (405, 1460)),
            ShopCard("royal_ghost", 3, (555, 1460)),
        ]
        c_std, _ = planner.choose_action(cards, 6, st_std)
        c_mod, t_mod = planner.choose_action(cards, 6, st_mod)
        self.assertIsNone(c_std)
        self.assertIsNotNone(c_mod)
        self.assertEqual(t_mod, "cycle")

    def test_bebida_monstruosa_boosts_lowest_hp_troop_in_combat_sim(self):
        mods = {"extra_traits": {}, "num_dummies": 0, "equipments": [], "undead_kos": 0}
        team_std, _ = _build_combat_team(
            [("giant", 2), ("firecracker", 2)], mods, "royale_king", 0, match_modifier="none"
        )
        team_mod, _ = _build_combat_team(
            [("giant", 2), ("firecracker", 2)],
            mods,
            "royale_king",
            0,
            match_modifier="bebida_monstruosa",
        )
        fc_std = next(u for u in team_std if u.name == "firecracker")
        fc_mod = next(u for u in team_mod if u.name == "firecracker")
        g_std = next(u for u in team_std if u.name == "giant")
        g_mod = next(u for u in team_mod if u.name == "giant")
        self.assertAlmostEqual(fc_mod.max_hp, fc_std.max_hp * 2.0, places=3)
        self.assertAlmostEqual(fc_mod.dmg, fc_std.dmg * 1.5, places=3)
        self.assertAlmostEqual(g_mod.max_hp, g_std.max_hp, places=3)

    def test_run_state_logs_modifier_in_record_and_summary(self):
        st = RunState(round_num=2, modifier="negocios_fructiferos")
        rec = st.build_round_record(ruler_id="royale_king")
        self.assertEqual(rec["modifier"], "negocios_fructiferos")
        self.assertIn("mod=negocios_fructiferos", st.match_summary("Royale King"))

    def test_tournament_lab_runs_with_all_modeled_modifiers(self):
        from config.strategy_weights import ACTIVE_WEIGHTS

        for mod_id in ("negocios_fructiferos", "invita_la_casa", "bebida_monstruosa"):
            res = play_4player_lobby(
                seed=777,
                candidate_weights=ACTIVE_WEIGHTS,
                match_modifier=mod_id,
                candidate_knows_modifier=True,
            )
            self.assertIn(res["place"], (1, 2, 3, 4))


if __name__ == "__main__":
    unittest.main()
