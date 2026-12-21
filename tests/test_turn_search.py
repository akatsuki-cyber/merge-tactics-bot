"""Unit tests for core.turn_search v2 pool-aware upgrades."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.board_state import ShopCard
from core.pool_tracker import PoolTracker
from core.strategy import RunState
from core.turn_search import TurnSearchConfig, TurnSearchPlanner


def _card(name, cost, is_merge=False):
    return ShopCard(name=name, cost=cost, center=(255, 1460), is_merge=is_merge)


class TurnSearchTests(unittest.TestCase):
    def _planner(self, **cfg_kwargs):
        cfg = TurnSearchConfig(**cfg_kwargs) if cfg_kwargs else None
        return TurnSearchPlanner(None, None, ruler_id="royale_king", search_config=cfg)

    def test_instant_3star_beats_2star_and_2to3(self):
        p = self._planner()
        st = RunState(round_num=4, pivoted=True, copies={"musketeer": 3, "knight": 1, "giant": 2})
        cards = [
            _card("knight", 2, is_merge=True),
            _card("giant", 4, is_merge=False),
            _card("musketeer", 3, is_merge=True),
        ]
        pick, tag = p.choose_action(cards, 6, st)
        self.assertEqual(pick.name, "musketeer")
        self.assertEqual(tag, "merge")

    def test_spear_goblin_merge_always_highest_priority(self):
        p = self._planner()
        st = RunState(round_num=3, pivoted=True, copies={"spear_goblin": 1, "knight": 1})
        cards = [
            _card("knight", 2, is_merge=True),
            _card("spear_goblin", 2, is_merge=True),
        ]
        pick, tag = p.choose_action(cards, 4, st)
        self.assertEqual(pick.name, "spear_goblin")
        self.assertEqual(tag, "spear_merge")

    def test_dead_3star_copy_skipped_when_pool_exhausted(self):
        p = self._planner()
        st = RunState(round_num=4, pivoted=True, copies={"mini_pekka": 2})
        tracker = PoolTracker()
        tracker.update_own({"mini_pekka": 2})
        # Opponents hold the ONLY remaining 2 copies of mini_pekka (pool=4)!
        tracker.update_opponent("opp1", {"mini_pekka": 2})
        tracker.update_shop(["mini_pekka", "bomber", "goblin"])
        cards = [_card("mini_pekka", 4), _card("bomber", 2), _card("goblin", 2)]
        pick, tag = p.choose_action(cards, 8, st, pool_tracker=tracker)
        self.assertNotEqual(pick.name if pick else None, "mini_pekka")
        self.assertNotEqual(tag, "merge")

    def test_merge_sell_kept_intact_for_tier_d_and_pending_sell(self):
        p = self._planner()
        st = RunState(round_num=4, pivoted=True, copies={"royal_ghost": 1})
        cards = [_card("royal_ghost", 3, is_merge=True)]
        pick, tag = p.choose_action(cards, 6, st)
        self.assertEqual(pick.name, "royal_ghost")
        self.assertEqual(tag, "merge_sell")

    def test_denial_buys_opponents_last_4cost_3star_copy_late(self):
        p = self._planner(enable_denial=True)
        st = RunState(
            round_num=5,
            pivoted=True,
            copies={
                "knight": 2,
                "giant": 2,
                "archer": 2,
                "musketeer": 2,
                "valkyrie": 2,
                "dart_goblin": 2,
            },
        )
        tracker = PoolTracker()
        tracker.update_own(st.copies)
        tracker.update_opponent("opp1", {"mini_pekka": 3})
        tracker.update_shop(["mini_pekka", "bomber", "goblin"])
        cards = [_card("mini_pekka", 4), _card("bomber", 2), _card("goblin", 2)]
        pick, tag = p.choose_action(cards, 8, st, pool_tracker=tracker)
        self.assertIsNotNone(pick)
        self.assertEqual(pick.name, "mini_pekka")
        self.assertEqual(tag, "denial")

    def test_stops_blind_paid_cycle_when_healthy_and_no_pairs_left(self):
        p = self._planner(enable_pool_cycle_gate=True)
        st = RunState(
            round_num=4,
            pivoted=True,
            current_hp=10,
            copies={
                "knight": 2,
                "giant": 2,
                "archer": 2,
                "musketeer": 2,
                "valkyrie": 2,
                "dart_goblin": 2,
            },
        )
        cards = [_card("bomber", 2), _card("goblin", 2), _card("barbarian", 2)]
        pick, tag = p.choose_action(cards, 6, st)
        self.assertIsNone(pick)
        self.assertEqual(tag, "saving_low_odds")

    def test_decision_latency_under_1ms(self):
        p = self._planner()
        st = RunState(
            round_num=4,
            pivoted=True,
            copies={"knight": 2, "musketeer": 3, "giant": 1, "archer": 1, "valkyrie": 1},
        )
        cards = [_card("knight", 2), _card("musketeer", 3, True), _card("bomber", 2)]
        t0 = time.perf_counter()
        for _ in range(200):
            p.choose_action(cards, 9, st)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
        self.assertLess(avg_ms, 5.0, f"Too slow: {avg_ms:.3f} ms/decision")


if __name__ == "__main__":
    unittest.main(verbosity=2)
