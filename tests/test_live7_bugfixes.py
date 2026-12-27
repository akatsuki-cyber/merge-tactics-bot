"""Regression tests for all 9 live tablet bugs (Session 7-match audit)."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from config.board_layout import BENCH_CELLS, ITEM_TRAY_RECT, PLAYER_HEX_ROWS
from core.board_manager import BoardManager, _item_tray_has_item
from core.board_state import DetectedUnit, ShopCard
from core.expectimax_planner import ExpectimaxPlanner
from core.strategy import DeployPlanner, RunState
from core.yolo_vision import PerceivedUnit, UnitCropClassifier


def _make_live_expectimax():
    reader = MagicMock()
    reader.phase.return_value = "deploy"
    adb = MagicMock()
    planner = ExpectimaxPlanner(reader=reader, adb=adb, ruler_id="royale_king")
    return planner


class TestLive7TurnTreeBugs(unittest.TestCase):
    """Bugs #1, #2, #4 and #8 (copy cap on already-3* spare)."""

    def test_bug1_no_fatal_hoarding_in_all_in_and_negocios(self):
        """M4 R4 repro: HP=3, threat=HIGH, 14 elixir, negocios_fructiferos -> MUST NOT STOP!"""
        planner = _make_live_expectimax()
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 4
        state.current_hp = 3
        state.pivoted = True
        state.modifier = "negocios_fructiferos"
        state.scout_threat_high = True
        state.num_dummies = 1
        state.copies = {
            "knight": 2,
            "valkyrie": 2,
            "goblin": 2,
            "goblin_machine": 2,
            "executioner": 2,
            "dark_prince": 1,
        }
        state.board_map = {
            (0, 1): "knight",
            (0, 2): "valkyrie",
            (0, 3): "goblin_machine",
            (1, 1): "goblin",
            (3, 1): "executioner",
        }
        cards = [
            ShopCard("magic_archer", 3, (255, 1460)),
            ShopCard("musketeer", 3, (405, 1460)),
            ShopCard("archer", 2, (555, 1460)),
        ]
        choice, tag = planner.choose_action(cards, 14, state)
        self.assertIsNotNone(choice, f"Must spend 14 elixir in All-In/negocios, got None ({tag})")
        self.assertNotIn("stop", tag)

    def test_bug2_live_sell_to_fund_never_stalls_affordable_shop(self):
        """M7 R3 repro: live mode with 4 elixir & affordable 2/3-cost cards must not stall on sell_to_fund."""
        planner = _make_live_expectimax()
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 3
        state.current_hp = 7
        state.pivoted = True
        state.copies = {
            "knight": 2,
            "archer": 1,
            "goblin": 1,
            "skeleton_king": 1,
        }
        # Incomplete ONNX board_map (only 2/4 mapped)
        state.board_map = {(0, 1): "knight", (3, 1): "archer"}
        cards = [
            ShopCard("skeleton_king", 5, (255, 1460), is_merge=True),
            ShopCard("bomber", 2, (405, 1460)),
            ShopCard("dart_goblin", 3, (555, 1460)),
        ]
        choice, tag = planner.choose_action(cards, 4, state)
        self.assertFalse(
            str(tag).startswith("sell_to_fund:"),
            f"Live mode must not stall on {tag} while affordable buys exist",
        )

    def test_bug4_green_arrow_merge_beats_paid_cycle(self):
        """M2 R5 / M5 R3 repro: affordable non-Tier-D cur==1 merge/merge_sell beats paid -1 cycle."""
        planner = _make_live_expectimax()
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 5
        state.current_hp = 5
        state.pivoted = True
        state.copies = {
            "knight": 4,
            "pekka": 2,
            "mega_knight": 2,
            "dark_prince": 2,
            "musketeer": 2,
            "dart_goblin": 1,
        }
        state.board_map = {
            (0, 1): "knight",
            (0, 2): "pekka",
            (0, 3): "mega_knight",
            (0, 4): "dark_prince",
            (3, 1): "musketeer",
        }
        cards = [
            ShopCard("dart_goblin", 3, (255, 1460), is_merge=True),
            ShopCard("goblin", 2, (405, 1460)),
            ShopCard("royal_ghost", 3, (555, 1460)),
        ]
        choice, tag = planner.choose_action(cards, 4, state)
        self.assertIsNotNone(choice)
        if tag == "cycle":
            self.fail(f"Must not pick paid cycle {choice.name} over affordable green-arrow dart_goblin")
        self.assertEqual(choice.name, "dart_goblin")
        self.assertIn(tag, ("merge", "merge_sell"))

    def test_bug8_already_3star_5copy_green_arrow_does_not_force_instant34(self):
        """M3 R6 repro: knight at copies=5 (3* + 1* spare) must not force unconditional merge to 6->7."""
        planner = _make_live_expectimax()
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 6
        state.current_hp = 4
        state.pivoted = True
        state.copies = {
            "knight": 5,
            "dark_prince": 3,  # real 1-away from 3*!
            "pekka": 2,
            "goblin_machine": 2,
            "musketeer": 2,
            "spear_goblin": 4,
        }
        state.board_map = {
            (0, 0): "knight",
            (0, 1): "goblin_machine",
            (0, 3): "pekka",
            (2, 1): "dark_prince",
            (3, 2): "spear_goblin",
        }
        cards = [
            ShopCard("knight", 2, (255, 1460), is_merge=True),
            ShopCard("dark_prince", 3, (405, 1460), is_merge=True),
            ShopCard("archer", 2, (555, 1460)),
        ]
        choice, tag = planner.choose_action(cards, 6, state)
        self.assertIsNotNone(choice)
        self.assertEqual(choice.name, "dark_prince")
        self.assertEqual(tag, "merge")


class TestLive7StrategyBugs(unittest.TestCase):
    """Bugs #3 and #8 (bench-full R3 unblock, post-retry phantom-buy & 3* occluded clamp)."""

    def _make_planner(self):
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.player_hp.return_value = None
        reader.all_players_hp.return_value = (None, None)
        reader.deploy_time_ratio.return_value = 0.60
        reader.own_units.return_value = 4
        reader.board_units.return_value = [
            DetectedUnit(272, 958, 2, 260, 835, row=0, col=0),
            DetectedUnit(368, 958, 2, 355, 835, row=0, col=1),
            DetectedUnit(464, 958, 1, 450, 835, row=0, col=2),
            DetectedUnit(321, 1188, 1, 305, 1040, row=3, col=1),
        ]
        reader.bench_units_detected.return_value = [
            DetectedUnit(214, 1295, 2, 200, 1210, slot_idx=0),
            DetectedUnit(307, 1295, 1, 290, 1210, slot_idx=1),
            DetectedUnit(399, 1295, 1, 385, 1210, slot_idx=2),
            DetectedUnit(492, 1295, 1, 475, 1210, slot_idx=3),
            DetectedUnit(584, 1295, 1, 570, 1210, slot_idx=4),
        ]
        reader.occupied_bench_slots.return_value = [0, 1, 2, 3, 4]
        reader.perception = None
        reader.image_processor = MagicMock()
        adb = MagicMock()
        adb.control_active = False
        adb.stream_active = False
        planner = DeployPlanner(reader=reader, adb=adb, ruler_id="royale_king")
        return planner, reader, adb

    def test_bug3_bench_full_r3_frees_1star_instead_of_freezing(self):
        """M5 R3 repro: bench 5/5 with 4x 1* in R3 must allow freeing a 1* slot instead of freezing."""
        planner, reader, adb = self._make_planner()
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 3
        state.current_hp = 5
        state.pivoted = True
        state.copies = {
            "knight": 2,
            "valkyrie": 2,
            "boss_bandit": 1,
            "mega_knight": 1,
            "firecracker": 1,
            "spear_goblin": 1,
        }
        state.board_map = {(0, 0): "knight", (0, 1): "valkyrie"}

        cards = [ShopCard("dart_goblin", 3, (255, 1460))]
        reader.shop_cards.side_effect = [cards, [], [], []]
        reader.image_processor.read_elixir.side_effect = [3, 5, 2, 2, 2, 2]
        # After freeing 1 slot, bench drops to 4/5
        reader.occupied_bench_slots.side_effect = [
            [0, 1, 2, 3, 4],  # pre-tap check
            [0, 1, 2, 3],     # after pre-tap sell
            [0, 1, 2, 3, 4],  # after buy
            [0, 1, 2, 3, 4],
        ]
        adb.screenshot.return_value = "frame"
        adb.tap_and_screenshot.return_value = "frame_post"

        captured_kwargs = {}

        def fake_sell(screen, st, **kwargs):
            captured_kwargs.update(kwargs)
            return "firecracker"

        with patch.object(planner, "choose_action", side_effect=[(cards[0], "cycle"), (None, "nothing affordable")]), \
             patch.object(planner, "_sell_bench_unit", side_effect=fake_sell):
            summary = planner.play("frame", state, dry_run=False)

        self.assertTrue(captured_kwargs.get("allow_any_1star"), "R3 full bench must set allow_any_1star=True")
        self.assertIn("firecracker", summary["sold"])
        self.assertIn("dart_goblin", summary["bought"])

    def test_bug8_post_retry_stale_shop_never_credits_phantom_buy(self):
        """M1 R3 / M3 R4 repro: tap retry hitting stale shop (elixir unchanged, card vanished) must NOT credit buy."""
        planner, reader, adb = self._make_planner()
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 3
        state.pivoted = True
        state.copies = {"knight": 2}
        reader.occupied_bench_slots.return_value = [0]

        card = ShopCard("knight", 2, (255, 1460))
        # Sequence of shop_cards calls:
        # 1. initial read -> [card]
        # 2. first tap check (still_offered=True) -> [card]
        # 3. post-retry check (card vanished while elixir stayed unchanged!) -> [other]
        # 4. next loop iteration -> [] (exit)
        other = ShopCard("archer", 2, (255, 1460))
        # 1. initial read -> [card]
        # 2. tap 1 check -> [card] (still_offered)
        # 3. ADB settle check -> [card] (still_offered -> triggers retry!)
        # 4. post-retry check -> [other] (card vanished while elixir unchanged!)
        # 5. next loop iteration -> [] (exit cleanly)
        reader.shop_cards.side_effect = [[card], [card], [card], [other], [], [], []]
        reader.image_processor.read_elixir.side_effect = [6, 6, 6, 6, 6, 6]
        adb.screenshot.return_value = "frame"
        adb.tap_and_screenshot.return_value = "frame"

        with patch.object(planner, "choose_action", return_value=(card, "merge")), \
             patch("core.strategy.time.sleep", return_value=None):
            summary = planner.play("frame", state, dry_run=False)

        self.assertEqual(state.copies.get("knight"), 2, "Stale post-retry buy must NOT increment copies to 3")
        self.assertEqual(summary["bought"], [])

    def test_bug8_star3_verify_does_not_clamp_occluded_board_unit(self):
        """3* verify must not falsely clamp copies 4->3 when the bought troop sits on an occluded non-empty hex."""
        planner, reader, adb = self._make_planner()
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 5
        state.pivoted = True
        state.copies = {"dark_prince": 3, "knight": 2}
        state.board_map = {(0, 0): "knight", (2, 1): "dark_prince"}
        # Health-bar scan misses occluded (2,1) dark_prince, only sees (0,0) knight 2*!
        reader.board_units.return_value = [DetectedUnit(272, 958, 2, 260, 835, row=0, col=0)]
        reader.bench_units_detected.return_value = []
        reader.occupied_bench_slots.return_value = []
        reader.is_hex_empty.side_effect = lambda frame, r, c: (r, c) != (2, 1)

        card = ShopCard("dark_prince", 3, (255, 1460), is_merge=True)
        reader.shop_cards.side_effect = [[card], [], [], []]
        reader.image_processor.read_elixir.side_effect = [6, 4, 4, 4]
        adb.screenshot.return_value = "frame"
        adb.tap_and_screenshot.return_value = "frame_post"

        with patch.object(planner, "choose_action", side_effect=[(card, "merge"), (None, "nothing affordable")]), \
             patch("core.strategy.wait_for_frame", return_value=("frame_post", False)), \
             patch("core.strategy.time.sleep", return_value=None):
            planner.play("frame", state, dry_run=False)

        self.assertEqual(state.copies["dark_prince"], 4, "Occluded real 3* dark_prince must NOT be clamped to 3")


class TestLive7BoardAndVisionBugs(unittest.TestCase):
    """Bugs #5, #6, #7 and #9."""

    def test_bug5_occluded_board_map_hex_not_pruned_and_single_bounce_locks_full(self):
        """M3 R6 repro: occluded (2,1) stays in board_map & 1st bounce on full arena locks deploy_full."""
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.perception = None
        reader.deploy_time_ratio.return_value = 0.50
        # 5 health bars detected, 6th unit occluded at (2,1)
        board_u = [
            DetectedUnit(272, 958, 3, 260, 835, row=0, col=0),
            DetectedUnit(368, 958, 2, 355, 845, row=0, col=1),
            DetectedUnit(560, 958, 2, 545, 838, row=0, col=3),
            DetectedUnit(420, 1188, 3, 405, 1040, row=3, col=2),
            DetectedUnit(618, 1188, 2, 598, 1055, row=3, col=4),
        ]
        bench_u = [
            DetectedUnit(307, 1295, 1, 290, 1210, slot_idx=1),
            DetectedUnit(399, 1295, 1, 385, 1210, slot_idx=2),
        ]
        reader.board_units.return_value = board_u
        reader.bench_units_detected.return_value = bench_u
        reader.occupied_bench_slots.return_value = [1, 2]
        # (2,1) is visually occupied grass!
        occ_set = {(0, 0), (0, 1), (0, 3), (2, 1), (3, 2), (3, 4)}
        reader.is_hex_empty.side_effect = lambda scr, r, c: (r, c) not in occ_set
        reader.identify_unit.return_value = "dart_goblin"

        adb = MagicMock()
        adb.control_active = True
        adb.stream_active = True
        adb.screenshot.return_value = "frame"

        bm = BoardManager(reader=reader, adb=adb)
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 6
        state.pivoted = True
        state.copies = {"knight": 4, "goblin_machine": 2, "pekka": 2, "dark_prince": 4, "spear_goblin": 4, "dart_goblin": 1}
        state.board_map = {
            (0, 0): "knight",
            (0, 1): "goblin_machine",
            (0, 3): "pekka",
            (2, 1): "dark_prince",
            (3, 2): "spear_goblin",
        }
        state._board_map_miss = {(2, 1): 3}

        with patch.object(bm, "_identify_cell", return_value="dart_goblin"), \
             patch.object(bm, "_drag"):
            bm.optimize("frame", state, allow_deploy=True, budget=4.0)
        self.assertEqual(state.board_map.get((2, 1)), "dark_prince", "Visually occupied hex (2,1) must NOT be pruned")

        # Now simulate unmapped occluded 6th unit (true_board_count=5 < 6, occupied=6) -> 1 bounce stops immediately!
        state.board_map = {
            (0, 0): "knight",
            (0, 1): "goblin_machine",
            (0, 3): "pekka",
            (3, 2): "spear_goblin",
        }
        state.pending_sell.clear()
        state._board_deploy_full_round = 0
        with patch("core.board_manager.wait_for_frame", return_value=("frame", False)), \
             patch("core.board_manager.is_fast_transport", return_value=True), \
             patch.object(bm, "_identify_cell", return_value="dart_goblin"), \
             patch.object(bm, "_drag") as mock_drag:
            bm.optimize("frame", state, allow_deploy=True, budget=4.0)

        self.assertEqual(state._board_deploy_full_round, 6, "First bounce on visually 6/6 arena must lock deploy_full")
        self.assertEqual(mock_drag.call_count, 1, "Must stop after 1 bounce with 0 slow retries on full arena")

    def test_bug6_unconfirmed_role_swap_preserves_board_map_and_resync_fixes_conflict(self):
        """M6 R3/R4 repro: failed role swap keeps board_map intact; resync fixes role conflict even on skip_hexes."""
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        adb = MagicMock()
        bm = BoardManager(reader=reader, adb=adb)

        # Row-3 grab point stays safely above bench lip
        gx, gy = bm._hex_grab_point(3, 3)
        self.assertEqual((gx, gy), (PLAYER_HEX_ROWS[3][3][0], PLAYER_HEX_ROWS[3][3][1] - 20))

        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 3
        state.pivoted = True
        state.copies = {"magic_archer": 2, "dark_prince": 2}
        state.board_map = {(0, 2): "magic_archer", (3, 3): "dark_prince"}
        bu = [
            DetectedUnit(464, 958, 2, 449, 863, row=0, col=2),
            DetectedUnit(519, 1188, 2, 499, 1029, row=3, col=3),
        ]
        actions = {"star_swaps": 0, "deploys": 0, "value_swaps": 0, "repositions": 0}
        with patch.object(bm, "_verified_drag", return_value=(False, None)):
            bm._optimize_positioning(bu, {(0, 2), (3, 3)}, state, deadline=1e12, actions=actions, screen=None)

        # Failed drag must NOT silently invert board_map!
        self.assertEqual(state.board_map[(0, 2)], "magic_archer")
        self.assertEqual(state.board_map[(3, 3)], "dark_prince")
        self.assertEqual(actions["repositions"], 0)

        # Pre-position resync fixes role conflict EVEN when hex is in skip_hexes!
        state.board_map[(0, 2)] = "dark_prince"
        perc = MagicMock()
        perc.enabled = True
        perc.perceive_own.return_value = {
            "board": [
                PerceivedUnit(
                    name="magic_archer", star=2, confidence=0.89, zone="board",
                    x=464, y=958, row=0, col=2, source="crop"
                )
            ],
            "bench": [],
        }
        reader.perception = perc
        fixes = bm._resync_board_map_before_positioning("frame", state, skip_hexes={(0, 2)})
        self.assertEqual(fixes, 1)
        self.assertEqual(state.board_map[(0, 2)], "magic_archer")

    def test_bug7_crop_classifier_bar_anchored_fallback_rescues_board_units(self):
        """UnitCropClassifier rescues missed/low-conf board units via bar-anchored torso fallback."""
        clf = UnitCropClassifier.__new__(UnitCropClassifier)
        clf.input_size = 96
        clf.min_conf = 0.65
        clf.min_margin = 0.10
        clf.classes = ("goblin", "dark_prince", "_background")
        runner = MagicMock()
        runner.ready = True
        runner.backend = "onnxruntime"
        # Call 1 (primary hex crop): unit 0 misses (0.45), unit 1 low-conf (0.72)
        # Call 2 (bar-anchored fallback): unit 0 rescued (0.94), unit 1 upgraded (0.96)
        primary_probs = np.array([[0.45, 0.35, 0.20], [0.14, 0.72, 0.14]], dtype=np.float32)
        fallback_probs = np.array([[0.94, 0.04, 0.02], [0.02, 0.96, 0.02]], dtype=np.float32)
        runner.run.side_effect = [primary_probs, fallback_probs]
        clf.runner = runner

        screen = np.zeros((1600, 900, 3), dtype=np.uint8)
        units = [
            DetectedUnit(222, 1188, 2, 210, 1055, row=3, col=0),
            DetectedUnit(519, 1188, 2, 499, 1029, row=3, col=3),
        ]
        res = clf.classify_units(screen, units, zone="board")
        self.assertEqual(len(res), 2)
        by_pos = {(u.row, u.col): u for u in res}
        self.assertEqual(by_pos[(3, 0)].name, "goblin")
        self.assertAlmostEqual(by_pos[(3, 0)].confidence, 0.94, places=2)
        self.assertEqual(by_pos[(3, 3)].name, "dark_prince")
        self.assertAlmostEqual(by_pos[(3, 3)].confidence, 0.96, places=2)

    def test_bug9_item_tray_empty_clears_phantom_requeue_in_zero_drags(self):
        """M3 R5-R6 repro: empty floating item tray clears phantom re-queued equipment_cloak with 0 drags."""
        # Construct realistic textured 900x1600 empty wooden tray vs blue-framed occupied tray
        rng = np.random.default_rng(42)
        empty_screen = np.full((1600, 900, 3), (45, 105, 165), dtype=np.uint8)  # warm wood BGR
        noise = rng.integers(-22, 23, size=(1600, 900, 3), dtype=np.int16)
        empty_screen = np.clip(empty_screen.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        occ_screen = empty_screen.copy()
        x0, y0, x1, y1 = ITEM_TRAY_RECT
        occ_screen[y0 + 10 : y1 - 10, x0 + 10 : x1 - 10] = (230, 150, 30)  # bright blue item box BGR

        self.assertFalse(_item_tray_has_item(empty_screen))
        self.assertTrue(_item_tray_has_item(occ_screen))

        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.board_units.return_value = [DetectedUnit(420, 1188, 3, 402, 1041, row=3, col=2)]
        reader.perception = None
        adb = MagicMock()
        adb.screenshot.return_value = empty_screen

        bm = BoardManager(reader=reader, adb=adb)
        state = RunState()
        state.ruler_id = "royale_king"
        state.round_num = 5
        state.pending_items = ["equipment_cloak"]
        state.board_map = {(3, 2): "spear_goblin"}

        with patch.object(bm, "_drag") as mock_drag:
            eq = bm.equip_pending_items(empty_screen, state)

        self.assertEqual(eq, 0)
        self.assertEqual(state.pending_items, [], "Empty tray must clear phantom re-queued item")
        self.assertEqual(mock_drag.call_count, 0, "Must perform 0 wasted drags on an empty tray")


if __name__ == "__main__":
    unittest.main()
