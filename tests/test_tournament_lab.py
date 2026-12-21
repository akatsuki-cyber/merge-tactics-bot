"""Focused tests for the isolated experimental tournament simulator."""

import random
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.strategy_weights import BASELINE_WEIGHTS
from config.target_comp import LOCKED_TROOPS
from config.unit_costs import unit_costs
from sim.tournament_lab import (
    OpponentArchetype,
    POOL_COPIES_BY_COST,
    STARTING_TROOPS,
    SharedPool,
    SimPlayer,
    _advance_forest_cloak,
    _apply_damage,
    _build_combat_team,
    _grant_round_income,
    _select_opponents,
    evaluate_config,
    paired_z_score,
    play_4player_lobby,
    simulate_battle,
)


def _empty_mods():
    return {
        "equipments": [],
        "extra_traits": {},
        "undead_kos": 0,
        "num_dummies": 0,
    }


class TournamentLabTests(unittest.TestCase):
    def test_opponent_mix_is_reproducible_and_varies_across_seeds(self):
        first = [p.name for p in _select_opponents(17)]
        self.assertEqual(first, [p.name for p in _select_opponents(17)])
        self.assertEqual(len(first), 3)
        self.assertEqual(len(set(first)), 3)
        self.assertNotEqual(first, [p.name for p in _select_opponents(18)])

    def test_custom_opponent_pool_is_supported_and_validated(self):
        pool = [
            OpponentArchetype(f"custom_{i}", "royale_king", BASELINE_WEIGHTS)
            for i in range(3)
        ]
        self.assertEqual(
            {p.name for p in _select_opponents(1, pool=pool)},
            {p.name for p in pool},
        )
        result = play_4player_lobby(1, BASELINE_WEIGHTS, opponent_pool=pool)
        self.assertIn(result["place"], (1, 2, 3, 4))
        with self.assertRaisesRegex(ValueError, "at least three"):
            _select_opponents(1, pool=pool[:2])
        with self.assertRaisesRegex(ValueError, "unique"):
            _select_opponents(1, pool=[pool[0], pool[0], pool[2]])

    def test_mirrored_battles_do_not_favor_side_a(self):
        wins = {"A": 0, "B": 0}
        for seed in range(160):
            winner, *_ = simulate_battle(
                [("knight", 1)],
                _empty_mods(),
                "royale_king",
                0,
                [("knight", 1)],
                _empty_mods(),
                "royale_king",
                0,
                random.Random(seed),
            )
            wins[winner] += 1
        self.assertLessEqual(abs(wins["A"] - wins["B"]), 40, wins)

    def test_lobby_repeats_exactly_for_same_seed(self):
        first = play_4player_lobby(41, BASELINE_WEIGHTS)
        second = play_4player_lobby(41, BASELINE_WEIGHTS)
        self.assertEqual(first, second)

    def test_legacy_opponent_lineup_remains_selectable(self):
        result = play_4player_lobby(7, BASELINE_WEIGHTS, opponent_mode="legacy")
        self.assertIn(result["place"], (1, 2, 3, 4))

    def test_evaluation_and_pairing_reject_invalid_samples(self):
        with self.assertRaisesRegex(ValueError, "at least one seed"):
            evaluate_config(BASELINE_WEIGHTS, [])
        with self.assertRaisesRegex(ValueError, "same non-zero number"):
            paired_z_score({"trophies_list": [1]}, {"trophies_list": []})
        with self.assertRaisesRegex(ValueError, "identical seeds"):
            paired_z_score(
                {"trophies_list": [1], "seeds": [1]},
                {"trophies_list": [1], "seeds": [2]},
            )

    def test_pool_sizes_follow_troop_cost_and_starters_cost_two(self):
        pool = SharedPool(random.Random(0))
        self.assertTrue(
            all(
                count == POOL_COPIES_BY_COST[unit_costs[name]]
                for name, count in pool.counts.items()
            )
        )
        self.assertEqual(
            {unit_costs[name] for name, count in pool.counts.items() if count == 8},
            {2},
        )
        self.assertEqual(
            {unit_costs[name] for name, count in pool.counts.items() if count == 6},
            {3},
        )
        self.assertEqual(
            {unit_costs[name] for name, count in pool.counts.items() if count == 4},
            {4, 5},
        )
        self.assertTrue(STARTING_TROOPS)
        self.assertTrue(all(unit_costs[name] == 2 for name in STARTING_TROOPS))
        self.assertTrue(all(name not in LOCKED_TROOPS for name in STARTING_TROOPS))

    def test_quest_troop_rewards_match_documented_tiers(self):
        player = SimPlayer(0, "test", "royale_king", None, units={"archer": 1})
        tier_one = {
            player._pick_quest_reward_troop(1, random.Random(seed))
            for seed in range(50)
        }
        self.assertTrue(all(unit_costs[name] == 2 for name in tier_one))
        self.assertTrue(any(name != "archer" for name in tier_one))

        draws = 10000
        cost_counts = {cost: 0 for cost in (2, 3, 4, 5)}
        for seed in range(draws):
            name = player._pick_quest_reward_troop(3, random.Random(seed))
            cost_counts[unit_costs[name]] += 1
        expected = {2: 0.45, 3: 0.35, 4: 0.15, 5: 0.05}
        for cost, probability in expected.items():
            observed = cost_counts[cost] / draws
            self.assertLess(abs(observed - probability), 0.02)

    def test_round_income_and_clan_heal_use_separate_official_values(self):
        player = SimPlayer(0, "test", "royale_king", None, elixir=2)
        _grant_round_income(player)
        self.assertEqual(player.elixir, 6)
        player.steady_income_left = 1
        _grant_round_income(player)
        self.assertEqual(player.elixir, 11)
        self.assertEqual(player.steady_income_left, 0)

        team, _ = _build_combat_team(
            [("archer", 1), ("barbarian", 1), ("knight", 1)],
            _empty_mods(),
            "standard",
            0,
        )
        target = team[2]
        attacker_team, _ = _build_combat_team(
            [("knight", 1)], _empty_mods(), "standard", 0
        )
        target.hp = target.max_hp * 0.49
        _apply_damage(
            attacker_team[0], target, 1, 0, team, attacker_team, [0]
        )
        expected_hp = (target.max_hp * 0.49 - 1 + target.max_hp * 0.30) / target.max_hp
        self.assertAlmostEqual(target.hp / target.max_hp, expected_hp)
        self.assertAlmostEqual(target.clan_haste, 0.15)
        self.assertTrue(all(unit.clan_haste_timer == 3.0 for unit in team))

    def test_ace_captain_gets_triple_bonus_without_extra_health(self):
        plain, _ = _build_combat_team(
            [("pekka", 1)], _empty_mods(), "standard", 0
        )
        ace_team, _ = _build_combat_team(
            [("pekka", 1), ("dark_prince", 1)], _empty_mods(), "standard", 0
        )
        captain = next(unit for unit in ace_team if unit.name == "pekka")
        self.assertAlmostEqual(captain.dmg / plain[0].dmg, 1.24)
        self.assertAlmostEqual(captain.lifesteal, 0.24)
        self.assertEqual(captain.max_hp, plain[0].max_hp)

    def test_assassin_haste_is_temporary_and_tank_immunity_ends_on_break(self):
        assassins, _ = _build_combat_team(
            [("goblin", 1), ("bandit", 1)], _empty_mods(), "standard", 0
        )
        defenders, _ = _build_combat_team(
            [("knight", 1)], _empty_mods(), "standard", 0
        )
        attacker = assassins[0]
        target = defenders[0]
        target.hp = 1
        _apply_damage(attacker, target, 10, 0, defenders, assassins, [0])
        self.assertEqual(attacker.ass_kill_haste_timer, 3.0)
        self.assertEqual(attacker.as_mult, 1.0)

        tanks, _ = _build_combat_team(
            [("knight", 1), ("giant", 1)], _empty_mods(), "standard", 0
        )
        tank = tanks[0]
        tank.tank_shield = 1.0
        _apply_damage(attacker, tank, 1.0, 1.0, tanks, assassins, [0])
        self.assertEqual(tank.tank_shield, 0.0)
        self.assertEqual(tank.stun_timer, 1.0)

    def test_undead_stacks_without_an_artificial_cap_and_forest_cloaks_on_cadence(self):
        undead = [("bomber", 1), ("giant_skeleton", 1)]
        unstacked, _ = _build_combat_team(undead, _empty_mods(), "standard", 0)
        stacked, _ = _build_combat_team(
            undead,
            {**_empty_mods(), "undead_kos": 20},
            "standard",
            0,
        )
        self.assertAlmostEqual(stacked[0].max_hp / unstacked[0].max_hp, 1.20)
        self.assertAlmostEqual(stacked[0].dmg / unstacked[0].dmg, 1.20)

        forests, _ = _build_combat_team(
            [("firecracker", 1), ("magic_archer", 1)],
            _empty_mods(),
            "standard",
            0,
        )
        forests[0].hp = forests[0].max_hp * 0.8
        forests[1].hp = forests[1].max_hp * 0.4
        timer = 0.0
        for _ in range(9):
            timer = _advance_forest_cloak(forests, timer, 0.5)
        self.assertEqual(forests[0].cloak_timer, 0.0)
        self.assertEqual(forests[1].cloak_timer, 2.0)

    def test_superstar_uses_tier_charge_and_fixed_recast_chance(self):
        team, _ = _build_combat_team(
            [
                ("pekka", 1),
                ("witch", 1),
                ("royal_giant", 1),
                ("goblin_machine", 1),
            ],
            _empty_mods(),
            "standard",
            0,
        )
        for unit in team:
            self.assertAlmostEqual(unit.ability_timer / unit.ability_cd, 2 / 3)
            self.assertEqual(unit.superstar_recast, 0.50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
