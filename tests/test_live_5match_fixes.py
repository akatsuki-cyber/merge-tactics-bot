"""Regression tests for the 5-match live session & Simon's Match 1-2 audit fixes."""

import unittest
from unittest.mock import MagicMock

from config.quest_rewards import choose_ids, score_any
from core.board_manager import BoardManager
from core.board_state import DetectedUnit, ShopCard
from core.expectimax_planner import ExpectimaxPlanner
from core.strategy import DeployPlanner, RunState


def _card(name, cost, is_merge=False, idx=0):
    return ShopCard(name=name, cost=cost, is_merge=is_merge, center=(260 + idx * 190, 1450))


class TestLive5MatchFixes(unittest.TestCase):
    def test_green_merge_arrow_beats_dead_chase_and_4copy_cap(self):
        """M2 R6-R7 & M1 R4 fix: live green merge arrow (`is_merge=True`) is NEVER a dead chase
        and ALWAYS buys Golden Knight / Firecracker instead of random synergy/cycle cards."""
        planner = ExpectimaxPlanner(reader=MagicMock(), adb=MagicMock(), ruler_id="royale_king")
        state = RunState()
        state.round_num = 6
        state.pivoted = True
        state.copies = {
            "golden_knight": 2,
            "musketeer": 3,
            "magic_archer": 2,
            "bomber": 3,
            "boss_bandit": 2,
            "firecracker": 4,  # over-counted by +1 in M2 R7!
        }
        state.board_map = {
            (0, 1): "boss_bandit",
            (0, 3): "golden_knight",
            (3, 1): "musketeer",
            (3, 2): "bomber",
            (3, 3): "magic_archer",
            (3, 4): "firecracker",
        }
        # M2 R6: golden_knight (5, is_merge=True) must beat skeleton_king (5) synergy
        shop_r6 = [
            _card("archer_queen", 5, False, 0),
            _card("golden_knight", 5, True, 1),
            _card("skeleton_king", 5, False, 2),
        ]
        choice, tag = planner.choose_action(shop_r6, elixir=7, state=state)
        self.assertIsNotNone(choice)
        self.assertEqual(choice.name, "golden_knight")
        self.assertEqual(tag, "merge")

        # M2 R7: firecracker (2, is_merge=True, Tier B, copies=4 over-counted) must beat bandit cycle
        shop_r7 = [
            _card("firecracker", 2, True, 0),
            _card("boss_bandit", 5, False, 1),
            _card("bandit", 4, False, 2),
        ]
        choice2, tag2 = planner.choose_action(shop_r7, elixir=13, state=state)
        self.assertIsNotNone(choice2)
        self.assertEqual(choice2.name, "firecracker")
        self.assertEqual(tag2, "merge")

        # M1 R4 / M2 R5: unaffordable green merge arrow (boss_bandit / golden_knight) is funded!
        wanted = planner._wanted_unaffordable_card(
            [_card("firecracker", 2, False, 0), _card("golden_knight", 5, True, 1)],
            elixir=2,
            state=state,
        )
        self.assertIsNotNone(wanted)
        self.assertEqual(wanted.name, "golden_knight")

    def test_pending_sell_purged_at_3star_and_included_in_summary(self):
        """M4 fix: spear_goblin reaching 3* (copies >= 4) is purged from pending_sell
        so active_troops() and match_summary() report 3*=1 and goblin synergy."""
        state = RunState()
        state.buy("spear_goblin", cost=2, is_cycle=True, from_merge_arrow=True)
        self.assertIn("spear_goblin", state.pending_sell)
        state.buy("spear_goblin", cost=2, is_cycle=True)
        state.buy("spear_goblin", cost=2, is_cycle=True)
        self.assertEqual(state.copies["spear_goblin"], 4)
        self.assertNotIn("spear_goblin", state.pending_sell)
        self.assertIn("spear_goblin", state.active_troops())
        self.assertIn("3*=1", state.match_summary("Royale King"))

    def test_royal_commission_ignores_sell_refunds(self):
        """M5 fix: selling bench units in-round must NOT trigger false Royal Commission bonuses."""
        state = RunState()
        state.round_num = 4
        state.current_hp = 4
        state.last_round_end_elixir = 6
        state.copies = {"golden_knight": 1, "valkyrie": 1}
        state.buy("goblin", cost=2, is_cycle=True)
        state.sold("golden_knight", sold_star=1)  # +4 elixir refund
        state.sold("valkyrie", sold_star=1)  # +2 elixir refund
        # Current elixir = 12 (6 start - 2 buy + 6 sell = 10, +2 orbs = 12)
        # True new elixir = 12 + 2 - 6 = 8 -> delta = 8 - 6 = +2 (< 7, NOT Royal Commission!)
        state.observe_elixir(12, loss_bonus_delta_min=7)
        self.assertEqual(state.loss_bonuses, 0)

    def test_equipment_cloak_beats_steady_income_and_melee_item_defers_for_frontliner(self):
        """M1 R2 + M2 R2 fixes: equipment_cloak > steady_income (< extra_elixir),
        and equipment_axe defers in R2 when only backline units are on board while a tank waits on bench."""
        self.assertGreater(score_any("equipment_cloak", tier=1), score_any("steady_income", tier=1))
        self.assertLess(score_any("equipment_cloak", tier=1), score_any("extra_elixir", tier=1))
        self.assertEqual(choose_ids(["equipment_cloak", "steady_income"], tier=1), "equipment_cloak")

        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.board_units.return_value = [
            DetectedUnit(x=321, y=1188, star=2, bar_x=0, bar_y=0, row=3, col=1),
            DetectedUnit(x=570, y=1188, star=2, bar_x=0, bar_y=0, row=3, col=3),
        ]
        adb = MagicMock()
        bm = BoardManager(reader=reader, adb=adb)
        state = RunState()
        state.round_num = 2
        state.copies = {"musketeer": 2, "magic_archer": 2, "golden_knight": 2}
        state.board_map = {(3, 1): "musketeer", (3, 3): "magic_archer"}
        state.pending_items = ["equipment_axe"]

        equipped = bm.equip_pending_items(screen=MagicMock(), state=state)
        self.assertEqual(equipped, 0)
        self.assertEqual(state.pending_items, ["equipment_axe"])
        adb.swipe.assert_not_called()

    def test_5cost_3rd_copy_1star_is_sellable_when_on_board(self):
        """M2 R5-R8 fix: a 1* 5-cost spare (copies==3, 2* on board) can be liquidated for +4 elixir."""
        state = RunState()
        state.copies = {"boss_bandit": 3, "musketeer": 3}
        state.board_map = {(0, 1): "boss_bandit", (3, 1): "musketeer"}
        self.assertTrue(
            DeployPlanner._can_sell_as_1star("boss_bandit", 1, state, allow_3rd_copy=False)
        )
        # 3-cost 3rd copy (musketeer) remains protected when allow_3rd_copy=False!
        self.assertFalse(
            DeployPlanner._can_sell_as_1star("musketeer", 1, state, allow_3rd_copy=False)
        )

    def test_no_false_funding_sell_when_bench_refund_cannot_reach_deficit(self):
        """M1 R2 fix: never sell dark_prince (+2) at elixir=0 to fund skeleton_king (5)."""
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.read_elixir.return_value = 0
        reader.shop_cards.return_value = [
            _card("skeleton_king", 5, False, 0),
            _card("archer_queen", 5, False, 1),
            _card("mini_pekka", 4, False, 2),
        ]
        reader.bench_units_detected.return_value = [
            DetectedUnit(x=240, y=1300, star=1, bar_x=0, bar_y=0, slot_idx=0),
            DetectedUnit(x=345, y=1300, star=1, bar_x=0, bar_y=0, slot_idx=1),
        ]
        reader.occupied_bench_slots.return_value = [0, 1]
        reader.deploy_time_ratio.return_value = 0.8
        reader.identify_unit.return_value = None
        reader.player_hp.return_value = 7
        reader.own_units.return_value = 3
        reader.board_units.return_value = []
        reader.perception = None
        reader.image_processor = MagicMock()
        reader.image_processor.read_elixir.return_value = 0

        adb = MagicMock()
        adb.screenshot.return_value = MagicMock()

        planner = DeployPlanner(reader=reader, adb=adb, ruler_id="royale_king")
        planner._sell_bench_unit = MagicMock(return_value="dark_prince")

        state = RunState()
        state.round_num = 2
        state.pivoted = True
        state.copies = {"boss_bandit": 2, "archer": 1, "royal_ghost": 1, "skeleton_king": 1, "dark_prince": 1}
        state.board_map = {(0, 2): "boss_bandit", (3, 1): "archer", (3, 2): "royal_ghost"}

        planner.play(screen=MagicMock(), state=state, max_buys=2)
        planner._sell_bench_unit.assert_not_called()

    def test_ghost_econ_hold_allows_elixir_14_in_r5_but_rolls_in_r7(self):
        """M2 R5 & R7 fix: ghost_econ_hold holds at elixir=14 in R5, but does NOT hold in R7+."""
        planner = ExpectimaxPlanner(reader=MagicMock(), adb=MagicMock(), ruler_id="royale_king")
        planner.surrogate = MagicMock()
        planner.surrogate.ready = True
        import numpy as np
        planner.surrogate.evaluate_boards_vs_meta.return_value = (np.array([0.75]), np.array([1.0]))

        state = RunState()
        state.round_num = 5
        state.pivoted = True
        state.current_hp = 7
        state.next_opp_is_ghost = True
        state.copies = {
            "bomber": 2, "boss_bandit": 2, "golden_knight": 2,
            "magic_archer": 2, "musketeer": 2, "firecracker": 2,
        }
        shop = [_card("mini_pekka", 4, False, 0), _card("goblin_machine", 4, False, 1), _card("royal_ghost", 3, False, 2)]

        choice_r5, tag_r5 = planner.choose_action(shop, elixir=14, state=state)
        self.assertIsNone(choice_r5)
        self.assertIn("ghost_econ_hold", tag_r5)

        # In R7 (late-game), keep rolling to beat live rivals!
        state.round_num = 7
        choice_r7, _ = planner.choose_action(shop, elixir=14, state=state)
        self.assertIsNotNone(choice_r7)


if __name__ == "__main__":
    unittest.main()
