"""Unit tests for core.pool_tracker exact shared-pool odds and denial logic."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.target_comp import LOCKED_TROOPS
from core.pool_tracker import (
    POOL_COPIES_BY_COST,
    PoolTracker,
    base_pool_count,
)


class PoolTrackerTests(unittest.TestCase):
    def test_base_pool_counts_match_season_12_costs(self):
        self.assertEqual(base_pool_count("knight"), 8)
        self.assertEqual(base_pool_count("dart_goblin"), 6)
        self.assertEqual(base_pool_count("pekka"), 6)
        self.assertEqual(base_pool_count("mini_pekka"), 4)
        self.assertEqual(base_pool_count("archer_queen"), 4)
        self.assertEqual(base_pool_count("nonexistent_troop"), 0)
        self.assertEqual(POOL_COPIES_BY_COST, {2: 8, 3: 6, 4: 4, 5: 4})

    def test_remaining_and_no_double_counting_on_opponent_update(self):
        tracker = PoolTracker()
        tracker.update_own({"mini_pekka": 1})
        tracker.update_opponent("opp1", {"mini_pekka": 2})
        tracker.update_shop(["mini_pekka", "knight", "archer"])
        # 4 base - (1 own + 2 opp + 1 shop) = 0 unseen
        self.assertEqual(tracker.remaining("mini_pekka", include_shop=True), 0)
        self.assertEqual(tracker.remaining("mini_pekka", include_shop=False), 1)
        # Re-scouting opp1 replaces snapshot instead of double-counting
        tracker.update_opponent("opp1", {"mini_pekka": 1})
        self.assertEqual(tracker.remaining("mini_pekka", include_shop=True), 1)

    def test_hypergeometric_draw_and_merge_odds(self):
        tracker = PoolTracker()
        tracker.update_own({"knight": 1, "mini_pekka": 3})
        tracker.update_shop(["archer", "bomber", "goblin"])

        tot = tracker.total_remaining(include_shop=True)
        rem_k = tracker.remaining("knight", include_shop=True)
        rem_p = tracker.remaining("mini_pekka", include_shop=True)
        self.assertEqual(rem_k, 7)
        self.assertEqual(rem_p, 1)

        expected_k = 1.0 - math.comb(tot - rem_k, 3) / math.comb(tot, 3)
        self.assertAlmostEqual(tracker.draw_prob("knight"), expected_k, places=10)

        # Merge hits should sum knight (1->2*) and pekka (3->3*)
        expected_merge = 1.0 - math.comb(tot - (rem_k + rem_p), 3) / math.comb(tot, 3)
        self.assertAlmostEqual(tracker.expected_shop_merge_prob(), expected_merge, places=10)

        # Multi-refresh probability monotonically increases
        p1 = tracker.hit_prob_in_refreshes("knight", refreshes=1)
        p3 = tracker.hit_prob_in_refreshes("knight", refreshes=3)
        self.assertGreater(p3, p1)
        self.assertAlmostEqual(p1, expected_k, places=10)

    def test_locked_troops_excluded_until_unlocked(self):
        tracker = PoolTracker()
        if not LOCKED_TROOPS:
            self.skipTest("No locked troops configured")
        locked = next(iter(LOCKED_TROOPS))
        self.assertEqual(tracker.draw_prob(locked), 0.0)
        tracker.unlock_troop(locked)
        self.assertGreater(tracker.draw_prob(locked), 0.0)

    def test_next_star_feasibility_detects_exhausted_pool(self):
        tracker = PoolTracker()
        tracker.update_own({"mini_pekka": 3})
        # Opponent holds the only other copy -> 3* is impossible right now!
        tracker.update_opponent("opp1", {"mini_pekka": 1})
        odds = tracker.next_star_odds("mini_pekka")
        self.assertEqual(odds["needed"], 1)
        self.assertEqual(odds["remaining"], 0)
        self.assertFalse(odds["feasible"])
        self.assertEqual(odds["prob_one_copy"], 0.0)

        # Opponent drops mini_pekka -> 1 copy left, 3* becomes feasible
        tracker.update_opponent("opp1", {})
        odds_ok = tracker.next_star_odds("mini_pekka")
        self.assertTrue(odds_ok["feasible"])
        self.assertGreater(odds_ok["prob_one_copy"], 0.0)

    def test_denial_signal_blocks_3star_spike(self):
        tracker = PoolTracker()
        # Opponent has 3 copies of mini_pekka (4-cost, pool=4); last copy is in our shop!
        tracker.update_opponent("opp1", {"mini_pekka": 3})
        tracker.update_shop(["mini_pekka", "knight", "archer"])
        sig = tracker.evaluate_denial("mini_pekka")
        self.assertTrue(sig.denies_3star)
        self.assertEqual(sig.blocked_opponents, 1)
        self.assertEqual(sig.remaining_before, 1)
        self.assertEqual(sig.remaining_after, 0)
        self.assertGreater(sig.score, 10.0)

        # Common 2-cost troop with plenty left yields zero hard block
        sig_common = tracker.evaluate_denial("knight")
        self.assertFalse(sig_common.denies_3star)
        self.assertEqual(sig_common.blocked_opponents, 0)
        self.assertEqual(sig_common.score, 0.0)

    def test_snapshot_summary_and_reset(self):
        tracker = PoolTracker()
        tracker.update_own({"knight": 1})
        tracker.update_opponent("opp1", {"archer": 2})
        snap = tracker.snapshot_summary()
        self.assertEqual(snap["own_kinds"], 1)
        self.assertEqual(snap["opponents_scouted"], 1)
        self.assertGreater(snap["merge_prob_next_shop"], 0.0)
        tracker.reset()
        self.assertEqual(tracker.snapshot_summary()["own_kinds"], 0)
        self.assertEqual(tracker.snapshot_summary()["opponents_scouted"], 0)

    def test_eliminate_and_prune_stale_opponents_and_rulers(self):
        from config.rulers import RULERS, get_ruler

        tracker = PoolTracker()
        tracker.update_own({"valkyrie": 2})
        tracker.update_opponent("slot_1", {"valkyrie": 4}, round_num=3)
        self.assertEqual(tracker.remaining("valkyrie"), 0)
        self.assertFalse(tracker.next_star_odds("valkyrie")["feasible"])

        # Eliminating slot_1 immediately frees all 4 Valkyrie copies back into the pool!
        tracker.eliminate_opponent("slot_1")
        self.assertEqual(tracker.remaining("valkyrie"), 4)
        self.assertTrue(tracker.next_star_odds("valkyrie")["feasible"])
        self.assertEqual(tracker.snapshot_summary()["opponents_eliminated"], 1)

        # Stale opponent snapshot (>2 rounds old) is pruned automatically
        tracker.update_opponent("slot_2", {"giant": 2}, round_num=2)
        stale = tracker.prune_stale_opponents(current_round=5, max_age=2)
        self.assertEqual(stale, ["slot_2"])
        self.assertNotIn("slot_2", tracker.opponent_copies)

        for rid in ("royale_king", "barbarian_king", "spirit_empress", "dagger_duchess", "standard"):
            self.assertIn(rid, RULERS)
            self.assertEqual(get_ruler(rid).id, rid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
