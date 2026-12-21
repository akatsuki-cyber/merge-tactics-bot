"""Unit tests for per-round JSONL telemetry and lab empty-board safeguard."""

import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.logging_config import append_round_record
from config.unit_costs import unit_costs
from core.strategy import RunState
from sim.tournament_lab import SimPlayer


class RoundTelemetryTests(unittest.TestCase):
    def test_build_and_persist_round_record(self):
        state = RunState()
        state.observe_hp(10)
        state.buy("knight", cost=2)
        state.buy("archer", cost=2)
        state.board_map[(0, 2)] = "knight"
        state.round_buys_list.extend(["knight", "archer"])
        state.round_sells_list.append("spear_goblin")
        state.round_decision_trace.append({
            "shop": [["knight", 2, False], ["archer", 2, False]],
            "elixir": 5,
            "choice": "knight",
            "tag": "plan_new",
        })
        state.scout_intel = {"heavy_side": "right", "backline_side": "left"}
        rec = state.build_round_record(
            ruler_id="royale_king",
            board_actions={"deploys": 1},
            reason="saving elixir",
            elixir_end=1,
        )
        rec["hp_end"] = 8
        rec["hp_delta"] = -2
        rec["result"] = "loss"

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rounds.jsonl")
            append_round_record(rec, path=path)
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 1)
            loaded = json.loads(lines[0])
            self.assertEqual(loaded["schema_version"], 1)
            self.assertEqual(loaded["match_id"], state.match_id)
            self.assertEqual(loaded["round"], 1)
            self.assertEqual(loaded["hp_start"], 10)
            self.assertEqual(loaded["hp_end"], 8)
            self.assertEqual(loaded["hp_delta"], -2)
            self.assertEqual(loaded["result"], "loss")
            self.assertEqual(loaded["board_map"], {"0,2": "knight"})
            self.assertEqual(loaded["buys"], ["knight", "archer"])
            self.assertEqual(loaded["sells"], ["spear_goblin"])
            self.assertEqual(len(loaded["decision_trace"]), 1)

        # next_round resets per-round fields and carries forward hp as round_start_hp
        state.observe_hp(8)
        state.next_round()
        self.assertEqual(state.round_num, 2)
        self.assertEqual(state.round_start_hp, 8)
        self.assertEqual(state.round_buys_list, [])
        self.assertEqual(state.round_sells_list, [])
        self.assertEqual(state.round_decision_trace, [])

    def test_lab_tier2_empty_board_safeguard(self):
        player = SimPlayer(0, "empty", "royale_king", None, units={})
        troop = player._pick_quest_reward_troop(2, random.Random(42))
        self.assertIn(troop, unit_costs)
        self.assertLessEqual(unit_costs[troop], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
