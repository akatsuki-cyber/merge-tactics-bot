"""Unit tests for utils.autopsy_rounds and live Blackjack enemy scouting."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.board_manager import BoardManager
from core.board_state import DetectedUnit
from core.pool_tracker import PoolTracker
from core.strategy import RunState
from utils.autopsy_rounds import analyze_rounds, load_round_records, render_report


class AutopsyAndScoutTests(unittest.TestCase):
    def test_autopsy_detects_dead_valkyrie_and_heavy_loss(self):
        rec = {
            "match_id": "m1",
            "planner": "greedy",
            "round": 4,
            "hp_start": 8,
            "hp_end": 4,
            "hp_delta": -4,
            "result": "loss",
            "final_place": 3,
            "pivoted": True,
            "elixir_end": 0,
            "copies": {"valkyrie": 2, "musketeer": 3},
            "scout_intel": {
                "opp_slot": 2,
                "enemy_power": 18,
                "our_power": 12,
                "enemy_units": [{"name": "valkyrie", "row": 0, "col": 2, "star": 3, "copies": 4}],
                "enemy_copies": {"valkyrie": 4},
            },
            "decision_trace": [
                {
                    "shop": [["valkyrie", 3, False], ["bomber", 2, False], ["goblin", 2, False]],
                    "elixir": 6,
                    "choice": "valkyrie",
                    "tag": "merge",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rounds.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            loaded = load_round_records(path=path, planner_filter="greedy")
            self.assertEqual(len(loaded), 1)
            report = analyze_rounds(loaded)
            kinds = {item["kind"] for item in report["findings"]}
            self.assertIn("heavy_hp_loss", kinds)
            self.assertIn("dead_copy_buy", kinds)
            self.assertEqual(report["enemy_named_rounds"], 1)
            self.assertTrue(report["top_3_ev_errors"])
            self.assertGreater(report["top_3_ev_errors"][0]["ev_loss"], 0.0)
            rendered = render_report(report)
            self.assertIn("AUTOPSIE EV", rendered)
            self.assertIn("TOP 3 ERREURS EV", rendered)

    def test_scout_populates_pool_tracker_with_enemy_3star_valkyrie(self):
        class _FakeADB:
            def __init__(self):
                self.taps = []
            def tap(self, x, y):
                self.taps.append((x, y))
            def screenshot(self):
                return self.taps[-1] if self.taps else None

        class _FakeReader:
            def deploy_time_ratio(self, screen):
                return 0.80
            def top_bar_matchup(self, screen):
                return {"opp_slot": 2, "opp_center": (400, 100), "self_center": (200, 100)}
            def board_units(self, screen):
                return [DetectedUnit(300, 800, 2, 290, 750, row=0, col=1)]
            def enemy_units_detected(self, screen):
                return [
                    DetectedUnit(450, 700, 3, 430, 650, row=0, col=2),
                    DetectedUnit(600, 650, 1, 580, 600, row=2, col=4),
                ]
            def identify_unit(self, screen):
                if screen == (450, 700):
                    return "valkyrie"
                if screen == (600, 650):
                    return "magic_archer"
                return None

        bm = BoardManager(_FakeReader(), _FakeADB())
        st = RunState(round_num=4, pivoted=True, copies={"valkyrie": 2})
        tracker = PoolTracker()
        tracker.update_own({"valkyrie": 2})

        intel = bm.scout_next_opponent("dummy_frame", st, pool_tracker=tracker, max_identifies=2)
        self.assertIsNotNone(intel)
        self.assertEqual(intel["enemy_copies"], {"valkyrie": 4, "magic_archer": 1})
        self.assertEqual(len(intel["enemy_units"]), 2)
        # 6 base Valkyries - (2 own + 4 enemy 3*) = 0 remaining -> 3* IMPOSSIBLE!
        odds = tracker.next_star_odds("valkyrie", include_shop=True)
        self.assertEqual(odds["remaining"], 0)
        self.assertFalse(odds["feasible"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
