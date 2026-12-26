"""Unit tests for Lot 2 — Field Human Board Bank, Flight Recorder Extractor, FieldLobbyEnv & CRN A/B."""

import unittest

from config.unit_costs import unit_costs
from sim.combat_2d import BUILDING_IDS
from sim.field_env import (
    DEFAULT_FIELD_PATH,
    FieldLobbyEnv,
    SUPPORTED_RULERS,
    load_field_bank,
    split_field_sessions,
)
from utils.extract_field_boards import extract_flight_recorder_boards, merge_into_field_bank
from utils.paired_ab import (
    compute_paired_stats,
    make_expectimax_factory,
    run_paired_field_ab,
    run_paired_tournament_ab,
)


class TestLot2FieldAndCRN(unittest.TestCase):
    def test_field_bank_canonical_names_and_disjoint_split(self):
        bank = load_field_bank(str(DEFAULT_FIELD_PATH))
        self.assertGreater(len(bank["rows"]), 500)
        valid = set(unit_costs.keys()) | BUILDING_IDS | {"trait_dummy"}
        for row in bank["rows"]:
            for entry in row["board"]:
                tid = entry[2]
                self.assertNotEqual(tid, "stab_goblin", "Must normalize stab_goblin -> goblin")
                self.assertIn(tid, valid)
        dev, check = split_field_sessions(str(DEFAULT_FIELD_PATH))
        self.assertGreater(len(dev), 0)
        self.assertGreater(len(check), 0)
        self.assertTrue(dev.isdisjoint(check))

    def test_flight_recorder_extractor_and_merge(self):
        rows = extract_flight_recorder_boards()
        # Local logs/flight_recorder may be empty in CI; test both extraction & merge contract
        if rows:
            for r in rows:
                self.assertIn("board", r)
                self.assertTrue(0.0 <= r["power"] <= 1.0)
        synthetic = [
            {
                "session": "fr_unit_test_001",
                "match": 0,
                "round": 3,
                "ruler": "royale_king",
                "modifier": "none",
                "verified": True,
                "board": [[0, 2, "knight", 2, None], [3, 0, "musketeer", 2, None]],
                "scout": [[0, 2, "knight", 2, False], [3, 0, "musketeer", 2, False]],
                "power": 0.5,
            }
        ]
        merged, added = merge_into_field_bank(DEFAULT_FIELD_PATH, synthetic)
        self.assertEqual(added, 1)
        self.assertEqual(len(merged["rows"]), len(load_field_bank()["rows"]) + 1)

    def test_field_lobby_env_multi_ruler_and_crn_reproducibility(self):
        for r in SUPPORTED_RULERS:
            out1 = FieldLobbyEnv(seed=2026, hero_ruler=r, split="dev").run_match()
            out2 = FieldLobbyEnv(seed=2026, hero_ruler=r, split="dev").run_match()
            self.assertEqual(out1, out2, f"CRN determinism failed for ruler={r}")
            self.assertIn(out1["place"], (1, 2, 3, 4))

    def test_paired_ab_zero_delta_on_identical_arms(self):
        base_f = make_expectimax_factory()
        seeds = [41000, 41001, 41002, 41003, 41004]
        res_t = run_paired_tournament_ab(seeds, base_f, base_f)
        self.assertEqual(res_t["delta_trophies"], 0.0)
        self.assertEqual(res_t["top1"]["gain"], 0)
        self.assertEqual(res_t["top1"]["loss"], 0)
        self.assertFalse(res_t["strict_win"])

        res_f = run_paired_field_ab(seeds, base_f, base_f, split="all")
        self.assertEqual(res_f["delta_trophies"], 0.0)
        self.assertEqual(res_f["top1"]["gain"], 0)
        self.assertEqual(res_f["top1"]["loss"], 0)

    def test_compute_paired_stats_detects_clear_win(self):
        base = [{"seed": i, "place": 3, "trophies": -10} for i in range(40)]
        cand = [{"seed": i, "place": 1, "trophies": 30} for i in range(40)]
        st = compute_paired_stats(base, cand)
        self.assertEqual(st["delta_trophies"], 40.0)
        self.assertTrue(st["strict_win"])
        self.assertLess(st["top1"]["exact_p_one_sided"], 0.001)


if __name__ == "__main__":
    unittest.main(verbosity=2)
