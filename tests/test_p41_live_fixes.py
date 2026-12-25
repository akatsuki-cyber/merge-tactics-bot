"""Unit tests for Hotfix P4.1 live bugfixes (bench full, R4 liquidation, gold orbs, T1->T2 quest, star-swap pullback, ultimo_esfuerzo)."""

import os
import sys
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot import MergeTacticsBot
from config.board_layout import BENCH_CELLS, PLAYER_HEX_ROWS, SELL_DROP_POINT
from core.board_manager import BoardManager
from core.board_state import BoardReader, DetectedUnit, ShopCard
from core.expectimax_planner import ExpectimaxPlanner
from core.image_processing import ImageProcessor
from core.strategy import DeployPlanner, RunState


class _StubADB:
    def __init__(self):
        self.taps = []
        self.swipes = []
        self.stream_active = False

    def tap(self, x, y):
        self.taps.append((x, y))

    def tap_many(self, pts, delay_s=0.04):
        for p in pts:
            self.taps.append(p)

    def swipe(self, x1, y1, x2, y2, duration_ms=300):
        self.swipes.append((x1, y1, x2, y2, duration_ms))

    def swipe_and_screenshot(self, x1, y1, x2, y2, duration_ms=280, wait_s=0.18):
        self.swipes.append((x1, y1, x2, y2, duration_ms))
        return object()

    def tap_and_screenshot(self, x, y, wait_s=0.14):
        self.taps.append((x, y))
        return object()

    def screenshot(self):
        return object()


class TestP41LiveFixes(unittest.TestCase):
    def test_royal_commission_not_falsely_triggered_at_full_10hp(self):
        st = RunState(round_num=2, current_hp=10, last_round_end_elixir=2)
        st.observe_elixir(10, loss_bonus_delta_min=7)
        self.assertEqual(st.loss_bonuses, 0)
        # Once HP dropped below 10, Royal Commission detects cleanly
        st.current_hp = 8
        st.observe_elixir(10, loss_bonus_delta_min=7)
        self.assertEqual(st.loss_bonuses, 1)

    def test_saturated_gold_orb_detected_and_deploy_never_blacklisted(self):
        reader = BoardReader(ImageProcessor())
        frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        # Bright saturated GOLD orb (HSV: H=24, S=245, V=250 -> BGR ~(10, 200, 250))
        cv2.circle(frame, (420, 900), 32, (10, 205, 250), -1)
        orbs = reader.orbs(frame)
        self.assertEqual(len(orbs), 1)
        self.assertLess(abs(orbs[0][0] - 420), 8)
        self.assertLess(abs(orbs[0][1] - 900), 8)

        # In deploy phase, a stationary orb must NEVER be blacklisted (e.g. waiting for bench slot!)
        bot = MergeTacticsBot.__new__(MergeTacticsBot)
        bot.adb = _StubADB()
        bot.game_logic = MagicMock()
        bot.game_logic.reader = reader
        bot.game_logic.run_state = RunState()
        bot._orb_taps = []
        bot._orb_spot_hits = []
        bot._orb_static_blacklist = []

        for _ in range(3):
            bot._orb_taps = []  # simulate cooldown elapsed
            cnt = bot.collect_orbs(frame, is_battle=False)
            self.assertEqual(cnt, 1)
        self.assertEqual(bot._orb_static_blacklist, [])

        # In battle phase, repeated static glow at same pixel IS blacklisted
        bot._orb_taps = []
        bot.collect_orbs(frame, is_battle=True)
        bot._orb_taps = []
        bot.collect_orbs(frame, is_battle=True)
        self.assertEqual(len(bot._orb_static_blacklist), 1)

    def test_sell_bench_unit_does_not_skip_protected_slot_when_prefer_names_given(self):
        adb = _StubADB()
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.occupied_bench_slots.return_value = [0, 1]
        reader.bench_units_detected.return_value = [
            DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=2, bar_x=BENCH_CELLS[0][0] - 20, bar_y=BENCH_CELLS[0][1] - 70, slot_idx=0),
            DetectedUnit(x=BENCH_CELLS[1][0], y=BENCH_CELLS[1][1], star=1, bar_x=BENCH_CELLS[1][0] - 20, bar_y=BENCH_CELLS[1][1] - 70, slot_idx=1),
        ]
        # Bench[0] holds our merge_sell target `valkyrie`, even though slot 0 was in protected_slots!
        reader.identify_unit.side_effect = ["knight", "valkyrie"]
        reader.image_processor = MagicMock()
        reader.image_processor.find_template.return_value = (450, 1400)

        planner = DeployPlanner(reader, adb)
        st = RunState(round_num=3, pivoted=True, copies={"valkyrie": 2, "knight": 2})
        st.pending_sell.add("valkyrie")

        sold = planner._sell_bench_unit(
            object(),
            st,
            protected_slots={0},
            empty_slots=set(),
            prefer_names={"valkyrie"},
            only_preferred=True,
        )
        self.assertEqual(sold, "valkyrie")

    def test_bench_full_on_3star_merge_sacrifices_protected_1star_instead_of_freezing(self):
        adb = _StubADB()
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.player_hp.return_value = 4
        reader.deploy_time_ratio.return_value = 0.70
        reader.own_units.return_value = 6
        reader.board_units.return_value = []
        reader.image_processor = MagicMock()
        reader.image_processor.find_template.return_value = (450, 1400)

        # Elixir=9 stays 9 on first buy (bench full!), jumps to 11 after selling 1* bench,
        # then drops to 8 when dart_goblin 3* buy succeeds!
        elix_seq = [9, 9, 9, 11, 8, 8]
        elix_idx = [0]

        def _read_e(_screen, _rect, force=True):
            v = elix_seq[min(elix_idx[0], len(elix_seq) - 1)]
            elix_idx[0] += 1
            return v

        reader.image_processor.read_elixir.side_effect = _read_e
        dg_card = ShopCard("dart_goblin", 3, (255, 1460), is_merge=True)
        shop_calls = [0]

        def _shop(_s):
            shop_calls[0] += 1
            if shop_calls[0] <= 4:
                return [dg_card]
            return []

        reader.shop_cards.side_effect = _shop
        occ_calls = [0]

        def _occ(_s):
            occ_calls[0] += 1
            return [0, 1, 2, 3, 4] if occ_calls[0] <= 4 else [0, 1, 2, 3]

        reader.occupied_bench_slots.side_effect = _occ
        reader.bench_units_detected.return_value = [
            DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=1, bar_x=BENCH_CELLS[0][0] - 20, bar_y=BENCH_CELLS[0][1] - 70, slot_idx=0),
        ]
        # `giant` is 1* and shares tank synergy with knight (so state.is_protected("giant") is True!)
        reader.identify_unit.return_value = "giant"

        planner = ExpectimaxPlanner(reader, adb)
        planner.board_manager = None
        st = RunState(
            round_num=6,
            pivoted=True,
            current_hp=4,
            copies={"dart_goblin": 3, "knight": 2, "giant": 1, "goblin": 2, "pekka": 2},
        )
        orb_calls = [0]
        summary = planner.play(object(), st, max_buys=2, orb_collector=lambda _s: orb_calls.__setitem__(0, orb_calls[0] + 1))
        self.assertIn("giant", summary["sold"])
        self.assertIn("dart_goblin", summary["bought"])
        self.assertGreaterEqual(orb_calls[0], 1)

    def test_crowded_r4_bench_liquidates_useless_1star_when_out_of_elixir(self):
        adb = _StubADB()
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.player_hp.return_value = 8
        reader.deploy_time_ratio.return_value = 0.65
        reader.own_units.return_value = 5
        reader.board_units.return_value = []
        reader.image_processor = MagicMock()
        reader.image_processor.find_template.return_value = (450, 1400)
        # Starts with 1 elixir (cannot afford 3-cost), sells 1* bench warmer -> 4 elixir -> buys merge!
        elix_seq = [1, 4, 1, 1]
        e_i = [0]
        reader.image_processor.read_elixir.side_effect = lambda _s, _r, force=True: elix_seq[
            min((e_i.__setitem__(0, e_i[0] + 1) or e_i[0] - 1), len(elix_seq) - 1)
        ]
        card = ShopCard("valkyrie", 3, (255, 1460), is_merge=True)
        full_shop = [
            card,
            ShopCard("mega_knight", 5, (405, 1460)),
            ShopCard("princess", 4, (555, 1460)),
        ]
        sc_cnt = [0]
        reader.shop_cards.side_effect = lambda _s: full_shop if (sc_cnt.__setitem__(0, sc_cnt[0] + 1) or sc_cnt[0] <= 2) else []
        occ_cnt = [0]
        reader.occupied_bench_slots.side_effect = lambda _s: [0, 1, 2] if (occ_cnt.__setitem__(0, occ_cnt[0] + 1) or occ_cnt[0] <= 2) else [0, 1]
        reader.bench_units_detected.return_value = [
            DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=1, bar_x=BENCH_CELLS[0][0] - 20, bar_y=BENCH_CELLS[0][1] - 70, slot_idx=0),
            DetectedUnit(x=BENCH_CELLS[1][0], y=BENCH_CELLS[1][1], star=1, bar_x=BENCH_CELLS[1][0] - 20, bar_y=BENCH_CELLS[1][1] - 70, slot_idx=1),
            DetectedUnit(x=BENCH_CELLS[2][0], y=BENCH_CELLS[2][1], star=1, bar_x=BENCH_CELLS[2][0] - 20, bar_y=BENCH_CELLS[2][1] - 70, slot_idx=2),
        ]
        reader.identify_unit.return_value = "bomber"

        planner = ExpectimaxPlanner(reader, adb)
        planner.board_manager = None
        st = RunState(
            round_num=4,
            pivoted=True,
            current_hp=8,  # Healthy (NOT All-In!), yet 3 useless 1* sit on bench!
            copies={"valkyrie": 1, "knight": 2, "archer": 2, "musketeer": 2, "giant": 2, "bomber": 1},
        )
        summary = planner.play(object(), st, max_buys=2)
        self.assertIn("bomber", summary["sold"])
        self.assertIn("valkyrie", summary["bought"])

    def test_take_reward_credits_t1_when_chained_directly_into_t2(self):
        bot = MergeTacticsBot.__new__(MergeTacticsBot)
        bot.adb = _StubADB()
        bot.game_logic = MagicMock()
        bot.game_logic.run_state = RunState(round_num=5, current_hp=4)
        bot._last_reward_claimed_ts = 0.0
        bot._last_reward_sig = None
        bot.save_unknown_rewards = MagicMock()

        reader = MagicMock()
        # Panel stays OPEN, but options immediately change from T1 to T2!
        reader.reward_panel_open.return_value = True
        reader.reward_options.side_effect = [
            ["steady_income", "equipment_potion"],
            ["merge_elixir", "trait_dummy"],
        ]
        bot.game_logic.reader = reader

        chosen = bot.take_reward(object())
        self.assertEqual(chosen, "steady_income")
        self.assertEqual(bot.game_logic.run_state.rewards_taken, ["steady_income"])

    def test_star_swap_pulls_back_ranged_carry_off_frontline(self):
        adb = _StubADB()
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.deploy_time_ratio.return_value = 0.70
        reader.occupied_bench_slots.return_value = [0]
        # One 1* frontline unit at hex(0,1), one 2* musketeer (back) on bench[0]
        hx0, hy0 = PLAYER_HEX_ROWS[0][1]
        bx0, by0 = BENCH_CELLS[0]
        bu = DetectedUnit(x=bx0, y=by0, star=2, bar_x=bx0 - 20, bar_y=by0 - 70, slot_idx=0)
        fu = DetectedUnit(x=hx0, y=hy0, star=1, bar_x=hx0 - 30, bar_y=hy0 - 128, row=0, col=1)
        reader.board_units.side_effect = [
            [fu],  # initial scan
            [DetectedUnit(x=hx0, y=hy0, star=2, bar_x=hx0 - 30, bar_y=hy0 - 128, row=0, col=1)],  # swap settled
            [DetectedUnit(x=hx0, y=hy0, star=2, bar_x=hx0 - 30, bar_y=hy0 - 128, row=3, col=0)],  # post-swap scan
        ]
        reader.bench_units_detected.side_effect = [[bu], []]
        reader.is_hex_empty.side_effect = lambda _s, r, c: (r, c) != (0, 1)
        reader.identify_unit.return_value = "musketeer"
        reader.perception = None

        bm = BoardManager(reader, adb)
        st = RunState(round_num=1, pivoted=True, copies={"musketeer": 2, "knight": 2})
        st.board_map[(0, 2)] = "knight"
        # Fill board_cap=2 (R1 cap) so Step 2 star_swap fires (not Step 1 empty deploy)
        fu2 = DetectedUnit(x=PLAYER_HEX_ROWS[0][2][0], y=PLAYER_HEX_ROWS[0][2][1], star=2, bar_x=400, bar_y=700, row=0, col=2)
        reader.board_units.side_effect = [
            [fu, fu2],  # initial scan (full cap=2!)
            [DetectedUnit(x=hx0, y=hy0, star=2, bar_x=hx0 - 30, bar_y=hy0 - 128, row=0, col=1), fu2],  # swap settled
            [DetectedUnit(x=hx0, y=hy0, star=2, bar_x=hx0 - 30, bar_y=hy0 - 128, row=3, col=0), fu2],  # post-swap scan
        ]
        reader.is_hex_empty.side_effect = lambda _s, r, c: (r, c) not in ((0, 1), (0, 2))
        actions = bm.optimize(object(), st, allow_deploy=True, budget=4.0)
        self.assertEqual(actions["star_swaps"], 1)
        self.assertGreaterEqual(actions["repositions"], 1)
        # musketeer must be moved off row 0 onto row 3 backline!
        musk_hexes = [pos for pos, nm in st.board_map.items() if nm == "musketeer"]
        self.assertEqual(len(musk_hexes), 1)
        self.assertGreaterEqual(musk_hexes[0][0], 2)

    def test_ultimo_esfuerzo_modifier_template_matches_live_capture(self):
        img_path = os.path.join("debug_images", "modifiers", "unknown_20261221_210528_81e20d.png")
        tpl_path = os.path.join("templates", "modifiers", "ultimo_esfuerzo.png")
        self.assertTrue(os.path.isfile(tpl_path))
        if os.path.isfile(img_path):
            reader = BoardReader(ImageProcessor())
            img = cv2.imread(img_path)
            mod_id, method, score = reader.detect_modifier_info(img)
            self.assertEqual(mod_id, "ultimo_esfuerzo")
            self.assertEqual(method, "TM")
            self.assertGreaterEqual(score, 0.95)

    def test_allow_any_1star_never_sells_tracked_2star_even_if_star_badge_occluded(self):
        adb = _StubADB()
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        reader.occupied_bench_slots.return_value = [0]
        # Silver badge occluded -> bench_units_detected returns empty (vis_star defaults to 1!)
        reader.bench_units_detected.return_value = []
        reader.identify_unit.return_value = "goblin_machine"
        reader.image_processor = MagicMock()
        reader.image_processor.find_template.return_value = (450, 1400)

        planner = DeployPlanner(reader, adb)
        st = RunState(round_num=3, pivoted=True, copies={"goblin_machine": 2})
        sold = planner._sell_bench_unit(
            object(),
            st,
            protected_slots=set(),
            empty_slots=set(),
            allow_isolated_plan=True,
            allow_any_1star=True,
        )
        self.assertIsNone(sold)
        self.assertEqual(st.copies["goblin_machine"], 2)

    def test_under_fielded_r2_unblocks_dead_high_cost_shop_at_7_elixir(self):
        planner = ExpectimaxPlanner(None, None, ruler_id="royale_king")
        st = RunState(round_num=2, pivoted=True, current_hp=10, copies={"magic_archer": 1})
        cards = [
            ShopCard("archer_queen", 5, (255, 1460), False),
            ShopCard("princess", 4, (405, 1460), False),
        ]
        pick, tag = planner.choose_action(cards, 7, st)
        self.assertIsNotNone(pick)
        self.assertEqual(pick.name, "princess")
        self.assertEqual(tag, "cycle")

    def test_trait_emblem_ranger_reward_template_exists_and_scores(self):
        from config.quest_rewards import score_any

        self.assertTrue(os.path.isfile(os.path.join("templates", "rewards", "trait_emblem_ranger.png")))
        self.assertEqual(score_any("trait_emblem_ranger", tier=2), 20)


if __name__ == "__main__":
    unittest.main()
