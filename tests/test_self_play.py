"""Unit tests for sim.self_play genome, Hall of Fame, and promotion gate."""

import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.strategy_weights import CHAMPION_WEIGHTS
from config.unit_roles import DEFAULT_POWER_WEIGHTS
from core.turn_search import DEFAULT_SEARCH_CONFIG
from sim.self_play import (
    GENOME_SPEC,
    SimpleCMAES,
    _genome_to_unit,
    _unit_to_genome,
    build_league_pool,
    check_promotion_gate,
    configs_from_genome,
    entry_to_configs,
    format_genome_diff,
    genome_from_configs,
    load_hall_of_fame,
    mutate_genome,
    save_hall_of_fame,
)


class SelfPlayTests(unittest.TestCase):
    def test_genome_round_trip_and_bounded_mutation(self):
        g = genome_from_configs(CHAMPION_WEIGHTS, DEFAULT_SEARCH_CONFIG, DEFAULT_POWER_WEIGHTS)
        self.assertEqual(len(g), len(GENOME_SPEC))
        w2, s2, p2 = configs_from_genome(g)
        self.assertEqual(w2, CHAMPION_WEIGHTS)
        self.assertEqual(s2, DEFAULT_SEARCH_CONFIG)
        self.assertEqual(p2, DEFAULT_POWER_WEIGHTS)
        self.assertEqual(format_genome_diff(g, g), [])

        rng = random.Random(123)
        child = mutate_genome(g, rng, scale=1.5)
        self.assertNotEqual(child, g)
        self.assertTrue(format_genome_diff(g, child))
        for val, (_, _, lo, hi, _, is_int) in zip(child, GENOME_SPEC):
            self.assertGreaterEqual(val, lo)
            self.assertLessEqual(val, hi)
            if is_int:
                self.assertIsInstance(val, int)

    def test_hall_of_fame_persistence_and_league_pool(self):
        from dataclasses import asdict

        entry = {
            "id": "gen0_test",
            "generation": 0,
            "weights": asdict(CHAMPION_WEIGHTS),
            "search_config": asdict(DEFAULT_SEARCH_CONFIG),
            "power_weights": asdict(DEFAULT_POWER_WEIGHTS),
            "metrics": {"n": 100, "avg_trophies": 9.0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hof.json")
            save_hall_of_fame([entry], path=path)
            loaded = load_hall_of_fame(path=path)
            self.assertEqual(len(loaded), 1)
            w, s, p = entry_to_configs(loaded[0])
            self.assertEqual(w, CHAMPION_WEIGHTS)
            self.assertEqual(s, DEFAULT_SEARCH_CONFIG)
            self.assertEqual(p, DEFAULT_POWER_WEIGHTS)
            pool = build_league_pool(loaded)
            self.assertTrue(any(p.name == "hof_gen0_test" for p in pool))

    def test_promotion_gate_enforces_z_and_hof_non_regression(self):
        seeds = list(range(10))
        inc = {"seeds": seeds, "trophies_list": [0.0] * 10}
        cand_good = {"seeds": seeds, "trophies_list": [5.0 if i % 2 == 0 else 4.0 for i in range(10)]}
        cand_noisy = {"seeds": seeds, "trophies_list": [2.0 if i % 2 == 0 else -1.5 for i in range(10)]}

        ok, _, _, z, reason = check_promotion_gate(cand_good, inc, hof_worst_delta=0.2, min_z=2.5)
        self.assertTrue(ok, reason)
        self.assertGreater(z, 2.5)

        ok_reg, _, _, _, reason_reg = check_promotion_gate(cand_good, inc, hof_worst_delta=-3.0, min_z=2.5)
        self.assertFalse(ok_reg)
        self.assertIn("hof_regression", reason_reg)

        ok_z, _, _, _, reason_z = check_promotion_gate(cand_noisy, inc, hof_worst_delta=0.0, min_z=2.5)
        self.assertFalse(ok_z)
        self.assertIn("z=", reason_z)

    def test_cmaes_ask_tell_converges_on_sphere(self):
        import numpy as np

        target = np.full(6, 0.7)
        cma = SimpleCMAES(np.full(6, 0.2), sigma=0.2, pop_size=10, seed=7)
        d0 = float(np.linalg.norm(cma.mean - target))
        for _ in range(15):
            xs = cma.ask()
            fits = [-float(np.sum((x - target) ** 2)) for x in xs]
            cma.tell(fits)
        d1 = float(np.linalg.norm(cma.mean - target))
        self.assertLess(d1, d0 * 0.4, f"CMA-ES failed to converge: {d0:.3f} -> {d1:.3f}")

        g = genome_from_configs(CHAMPION_WEIGHTS, DEFAULT_SEARCH_CONFIG, DEFAULT_POWER_WEIGHTS)
        g_rt = _unit_to_genome(_genome_to_unit(g))
        self.assertEqual(format_genome_diff(g, g_rt), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
