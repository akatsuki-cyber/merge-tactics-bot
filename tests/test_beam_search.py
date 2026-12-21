"""Unit tests for Lot D: core.beam_search multi-step visible-shop planner."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.beam_search import BeamSearchPlanner
from core.board_state import ShopCard
from core.strategy import RunState


class BeamSearchTests(unittest.TestCase):
    def test_beam_picks_spear_merge_to_unlock_unaffordable_3star(self):
        bp = BeamSearchPlanner(None, None, ruler_id="royale_king")
        # Only 2 elixir! `musketeer` (cost 3, instant 3*!) is unaffordable right now,
        # but `spear_goblin` (cost 2, merge -> +1 refund + 5 sell = 6 elixir!) unlocks it!
        st = RunState(
            round_num=4,
            pivoted=True,
            copies={"spear_goblin": 1, "musketeer": 3},
        )
        cards = [
            ShopCard("spear_goblin", 2, (255, 1460), is_merge=True),
            ShopCard("musketeer", 3, (405, 1460), is_merge=True),
            ShopCard("bomber", 2, (555, 1460), is_merge=False),
        ]
        t0 = time.perf_counter()
        seq, score = bp.plan_shop_beam(cards, 2, st)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreaterEqual(len(seq), 2)
        self.assertEqual(seq[0][0].name, "spear_goblin")
        self.assertEqual(seq[0][1], "spear_merge")
        self.assertEqual(seq[1][0].name, "musketeer")
        self.assertGreater(score, 80.0)
        self.assertLess(dt_ms, 25.0)

        pick, tag = bp.choose_action(cards, 2, st)
        self.assertEqual(pick.name, "spear_goblin")
        self.assertEqual(tag, "spear_merge")


if __name__ == "__main__":
    unittest.main(verbosity=2)
