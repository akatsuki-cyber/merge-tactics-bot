"""Unit tests for live Match 2 patches:
- Bright-pink Ghost Round detection via top-bar HP-bar absence (`dead_slots` + `opp_is_ghost`)
- Pure-HSV 4* pearl-platinum badge classification vs 1*/2*/3*
- Live equipment template ID role mapping (`equipment_cloak`, `equipment_harpoon`, etc.)
- Safe battle-phase shop cycling (`DeployPlanner.choose_battle_action` & `MergeTacticsBot.battle_shop_cycle`)
"""

import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

from bot import MergeTacticsBot
from core.board_manager import choose_item_bearer
from core.board_state import BoardReader, DetectedUnit, ShopCard
from core.strategy import DeployPlanner, RunState


class TestLiveMatch2Patches(unittest.TestCase):
    def test_top_bar_matchup_detects_bright_pink_ghost_via_zero_hp_bar(self):
        # Reproduces live Match 2 f_040.jpg: dead slot 3 has a BRIGHT PINK next-opponent
        # glow (high sat/val, NOT grey!) and 0 HP (no red bar at y=0.080..0.086), while
        # self (slot 1) has a live cyan HP bar and living opponents (slots 0, 2) have red bars.
        h, w = 1600, 900
        frame = np.full((h, w, 3), (40, 120, 40), dtype=np.uint8)
        band_h = int(h * 0.095)
        cw = w // 4
        y_hp0 = int(h * 0.080)
        y_hp1 = int(h * 0.086) + 1

        cyan_bgr = cv2.cvtColor(np.uint8([[[100, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        red_bgr = cv2.cvtColor(np.uint8([[[2, 230, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        pink_bgr = cv2.cvtColor(np.uint8([[[165, 210, 235]]]), cv2.COLOR_HSV2BGR)[0, 0]

        # Living slot 0 (dark neutral portrait + red HP bar)
        frame[0:band_h, 0:cw] = (90, 70, 50)
        frame[y_hp0:y_hp1, 15 : cw - 40] = red_bgr

        # Self slot 1 (cyan glow + cyan HP bar)
        frame[0:band_h, cw : 2 * cw] = cyan_bgr
        frame[y_hp0:y_hp1, cw + 15 : 2 * cw - 40] = cyan_bgr

        # Living slot 2 (neutral portrait + red HP bar)
        frame[0:band_h, 2 * cw : 3 * cw] = (110, 90, 60)
        frame[y_hp0:y_hp1, 2 * cw + 15 : 3 * cw - 60] = red_bgr

        # Dead Ghost slot 3: BRIGHT SATURATED PINK portrait, NO HP bar!
        frame[0:band_h, 3 * cw : 4 * cw] = pink_bgr
        frame[y_hp0:y_hp1, 3 * cw : 4 * cw] = (20, 20, 20)

        reader = BoardReader(image_processor=None)
        mu = reader.top_bar_matchup(frame)
        self.assertIsNotNone(mu)
        self.assertEqual(mu["self_slot"], 1)
        self.assertEqual(mu["dead_slots"], [3])
        self.assertEqual(mu["opp_slot"], 3)
        self.assertTrue(mu["opp_is_ghost"])

    def test_classify_star_distinguishes_4star_pearl_from_2star_silver(self):
        # Synthetic 900x1600 HSV canvas testing all 4 star badge colors
        def _make_hsv_badge(h_val, s_val, v_val):
            hsv = np.zeros((1600, 900, 3), dtype=np.uint8)
            bar_x, bar_y, bar_h = 400, 800, 12
            # Paint a 24x14 star cluster inside [bar_x-28:bar_x-4, bar_y-4:bar_y+10]
            hsv[bar_y - 4 : bar_y + 10, bar_x - 28 : bar_x - 4] = (h_val, s_val, v_val)
            return hsv, bar_x, bar_y, bar_h

        # 1* bronze
        hsv1, bx, by, bh = _make_hsv_badge(12, 180, 200)
        self.assertEqual(BoardReader._classify_star(hsv1, bx, by, bh), 1)
        # 2* cool silver (steel blue-grey: H=100, S=25, V=195)
        hsv2, bx, by, bh = _make_hsv_badge(100, 25, 195)
        self.assertEqual(BoardReader._classify_star(hsv2, bx, by, bh), 2)
        # 3* gold (H=25, S=210, V=235)
        hsv3, bx, by, bh = _make_hsv_badge(25, 210, 235)
        self.assertEqual(BoardReader._classify_star(hsv3, bx, by, bh), 3)
        # 4* pearl-ivory (warm pastel: H=20, S=45, V=220)
        hsv4, bx, by, bh = _make_hsv_badge(20, 45, 220)
        self.assertEqual(BoardReader._classify_star(hsv4, bx, by, bh), 4)

    def test_equipment_id_role_mapping_matches_live_templates(self):
        state = RunState(round_num=4, current_hp=7, pivoted=True)
        state.copies = {"mega_knight": 2, "musketeer": 2, "valkyrie": 2}
        state.board_map = {
            (0, 2): "mega_knight",
            (1, 1): "valkyrie",
            (3, 4): "musketeer",
        }
        units = [
            DetectedUnit(x=464, y=958, star=2, bar_x=0, bar_y=0, row=0, col=2),
            DetectedUnit(x=321, y=1034, star=2, bar_x=0, bar_y=0, row=1, col=1),
            DetectedUnit(x=618, y=1188, star=2, bar_x=0, bar_y=0, row=3, col=4),
        ]
        # Backline items -> Musketeer (row 3)
        for item_id in ("equipment_cloak", "equipment_wings", "equipment_lance"):
            bearer = choose_item_bearer(item_id, units, state)
            self.assertEqual((bearer.row, bearer.col), (3, 4), msg=item_id)
        # Tank items -> Mega Knight (row 0)
        for item_id in ("equipment_harpoon", "equipment_potion", "equipment_shield"):
            bearer = choose_item_bearer(item_id, units, state)
            self.assertEqual((bearer.row, bearer.col), (0, 2), msg=item_id)
        # Melee items -> front/mid (never backline Musketeer)
        for item_id in ("equipment_sword", "equipment_axe"):
            bearer = choose_item_bearer(item_id, units, state)
            self.assertIn((bearer.row, bearer.col), ((0, 2), (1, 1)), msg=item_id)

    def test_choose_battle_action_guardrails_and_positive_ev_buys(self):
        planner = DeployPlanner(reader=None, adb=None, ruler_id="royale_king")
        shop_merge = [
            ShopCard(name="musketeer", cost=3, center=(255, 1460), is_merge=True),
            ShopCard(name="bomber", cost=2, center=(405, 1460)),
            ShopCard(name="barbarian", cost=2, center=(555, 1460)),
        ]
        # 1. Pre-pivot R1: hold regular buys during battle
        st_r1 = RunState(round_num=1, current_hp=10, pivoted=False)
        st_r1.copies = {"musketeer": 1}
        card, reason = planner.choose_battle_action(shop_merge, elixir=4, state=st_r1, bench_occupied_count=1)
        self.assertIsNone(card)
        self.assertIn("pre-pivot", reason)

        # 2. Pre-pivot R1: still take pure +2 profit spear_merge!
        st_r1.copies = {"spear_goblin": 1}
        shop_spear = [
            ShopCard(name="spear_goblin", cost=2, center=(255, 1460), is_merge=True),
            ShopCard(name="bomber", cost=2, center=(405, 1460)),
        ]
        card, tag = planner.choose_battle_action(shop_spear, elixir=2, state=st_r1, bench_occupied_count=1)
        self.assertEqual(card.name, "spear_goblin")
        self.assertEqual(tag, "spear_merge")

        # 3. Full bench (5/5): never tap during battle
        st_piv = RunState(round_num=5, current_hp=5, pivoted=True)
        st_piv.copies = {"musketeer": 2, "mega_knight": 2}
        card, reason = planner.choose_battle_action(shop_merge, elixir=6, state=st_piv, bench_occupied_count=5)
        self.assertIsNone(card)
        self.assertEqual(reason, "bench full")

        # 4. Pivoted with room on bench: buy merge immediately
        card, tag = planner.choose_battle_action(shop_merge, elixir=6, state=st_piv, bench_occupied_count=2)
        self.assertEqual(card.name, "musketeer")
        self.assertEqual(tag, "merge")

        # 5. Pivoted with no merge/synergy: buy free Spear Goblin cycle if bench <= 3
        st_full_comp = RunState(round_num=5, current_hp=5, pivoted=True)
        st_full_comp.copies = {
            "mega_knight": 2, "musketeer": 2, "valkyrie": 2,
            "knight": 2, "magic_archer": 2, "pekka": 2,
        }
        shop_cycle = [
            ShopCard(name="spear_goblin", cost=2, center=(255, 1460)),
            ShopCard(name="bomber", cost=2, center=(405, 1460)),
            ShopCard(name="barbarian", cost=2, center=(555, 1460)),
        ]
        card, tag = planner.choose_battle_action(shop_cycle, elixir=4, state=st_full_comp, bench_occupied_count=2)
        self.assertEqual(card.name, "spear_goblin")
        self.assertEqual(tag, "spear_cycle")

        # 6. Pivoted with only junk (no merge, no synergy, no spear): hold!
        shop_junk = [
            ShopCard(name="bomber", cost=2, center=(255, 1460)),
            ShopCard(name="barbarian", cost=2, center=(405, 1460)),
        ]
        card, reason = planner.choose_battle_action(shop_junk, elixir=6, state=st_full_comp, bench_occupied_count=2)
        self.assertIsNone(card)
        self.assertEqual(reason, "battle hold")

    def test_battle_shop_cycle_verifies_elixir_change_before_updating_state(self):
        bot = MergeTacticsBot.__new__(MergeTacticsBot)
        bot._battle_shop_buys = 0
        bot._last_battle_shop_ts = 0.0
        bot.last_elixir_value = 4

        state = RunState(round_num=5, current_hp=5, pivoted=True)
        state.copies = {"musketeer": 1}

        fake_frame_before = np.zeros((1600, 900, 3), dtype=np.uint8)
        fake_frame_after = np.ones((1600, 900, 3), dtype=np.uint8)

        class _FakeAdb:
            stream_active = True

            def __init__(self):
                self.taps = []

            def tap(self, x, y):
                self.taps.append((x, y))

            def screenshot(self):
                return fake_frame_after

        bot.adb = _FakeAdb()

        bot.image_processor = MagicMock()
        # Before tap -> 4 elixir; after tap -> 2 elixir (3 cost - 1 merge refund)
        bot.image_processor.read_elixir.side_effect = (
            lambda f, rect, force=True: 4 if f is fake_frame_before else 2
        )

        reader = MagicMock()
        reader.reward_panel_open.return_value = False
        reader.occupied_bench_slots.return_value = [0, 1]
        reader.shop_cards.return_value = [
            ShopCard(name="musketeer", cost=3, center=(255, 1460), is_merge=True),
        ]

        planner = DeployPlanner(reader=reader, adb=bot.adb, ruler_id="royale_king")
        bot.game_logic = MagicMock()
        bot.game_logic.reader = reader
        bot.game_logic.planner = planner
        bot.game_logic.run_state = state
        bot.game_logic.phase.return_value = "battle"

        bought = bot.battle_shop_cycle(fake_frame_before)
        self.assertTrue(bought)
        self.assertEqual(state.copies["musketeer"], 2)
        self.assertEqual(bot._battle_shop_buys, 1)
        self.assertEqual(state.last_round_end_elixir, 2)
        self.assertEqual(bot.adb.taps, [(255, 1460)])

    def test_live3_regressions_4star_arrow_tier_d_cap_and_battle_no_buyback(self):
        from core.expectimax_planner import ExpectimaxPlanner
        from core.placement_solver import score_layout, solve_placement
        from core.state_grounding import reconcile_state_with_perception
        from core.yolo_vision import PerceivedUnit

        planner = ExpectimaxPlanner(None, None, ruler_id="royale_king")
        # 1. Green merge arrow (`is_merge=True`) MUST bypass `4 <= copies < 7`
        #    so an over-counted 3* or a 3*+2* Dark Prince chasing 4* is NEVER skipped!
        st_dp = RunState(round_num=6, current_hp=4, pivoted=True)
        st_dp.copies = {"dark_prince": 4, "musketeer": 4, "valkyrie": 2, "knight": 2, "bomber": 2, "magic_archer": 2}
        st_dp.board_map = {(0, 2): "dark_prince", (3, 4): "musketeer"}
        shop_arrow = [
            ShopCard(name="dark_prince", cost=3, center=(255, 1460), is_merge=True),
            ShopCard(name="goblin", cost=2, center=(405, 1460), is_merge=False),
        ]
        card, tag = planner.choose_action(shop_arrow, elixir=6, state=st_dp)
        self.assertIsNotNone(card)
        self.assertEqual(card.name, "dark_prince")
        self.assertEqual(tag, "merge")

        # 2. Tier-D (royal_ghost) already at copies >= 2 must NOT keep chaining `merge_sell`!
        st_rg = RunState(round_num=6, current_hp=3, pivoted=True)
        st_rg.copies = {
            "royal_ghost": 2, "archer": 4, "firecracker": 4,
            "dark_prince": 4, "spear_goblin": 4, "pekka": 2, "bandit": 2,
        }
        shop_rg = [
            ShopCard(name="royal_ghost", cost=3, center=(255, 1460), is_merge=True),
            ShopCard(name="knight", cost=2, center=(405, 1460), is_merge=False),
        ]
        c_rg, t_rg = planner.choose_action(shop_rg, elixir=6, state=st_rg)
        self.assertNotEqual((c_rg.name if c_rg else None, t_rg), ("royal_ghost", "merge_sell"))

        # 3. Battle-shop in R6 with full 6-troop comp must NOT buy back a new 1* (`mega_knight`)
        st_b = RunState(round_num=6, current_hp=4, pivoted=True)
        st_b.copies = {
            "bomber": 4, "dark_prince": 4, "dart_goblin": 4,
            "magic_archer": 4, "valkyrie": 2, "musketeer": 2,
        }
        shop_mk = [
            ShopCard(name="mega_knight", cost=4, center=(255, 1460), is_merge=False),
            ShopCard(name="princess", cost=4, center=(405, 1460), is_merge=False),
        ]
        cb, rb = planner.choose_battle_action(shop_mk, elixir=4, state=st_b, bench_occupied_count=1)
        self.assertIsNone(cb)
        self.assertEqual(rb, "battle hold")

        # 4. anti_assassin must NEVER pull our SOLE melee frontline (`mini_pekka`) off row 0 to row 3!
        intel_gob = {
            "enemy_units": [
                {"name": "goblin", "row": 0, "col": 2, "star": 2},
                {"name": "musketeer", "row": 3, "col": 2, "star": 2},
            ],
            "enemy_count": 2,
        }
        stars_mp = {"mini_pekka": 3, "bomber": 3, "magic_archer": 3, "dart_goblin": 3}
        front_lay = {(0, 2): "mini_pekka", (3, 1): "bomber", (3, 2): "magic_archer", (3, 3): "dart_goblin"}
        empty_front = {(3, 0): "mini_pekka", (3, 1): "bomber", (3, 2): "magic_archer", (3, 3): "dart_goblin"}
        self.assertGreater(
            score_layout(front_lay, stars=stars_mp, scout_intel=intel_gob),
            score_layout(empty_front, stars=stars_mp, scout_intel=intel_gob),
        )
        plan_mp = solve_placement(
            ["mini_pekka", "bomber", "magic_archer", "dart_goblin"],
            stars=stars_mp,
            scout_intel=intel_gob,
        )
        mp_pos = next(p for p, n in plan_mp["layout"].items() if n == "mini_pekka")
        self.assertLessEqual(mp_pos[0], 1)

        # 5. State grounding must NOT inject unowned YOLO hallucinations (`executioner`) into board_map!
        st_g = RunState(round_num=5, current_hp=4, pivoted=True)
        st_g.copies = {"bomber": 4, "dark_prince": 4, "magic_archer": 4}
        st_g.board_map = {(3, 0): "bomber"}
        perceived = {
            "board": [
                PerceivedUnit(name="executioner", star=2, confidence=0.90, zone="board", x=222, y=1188, row=3, col=0, source="yolo"),
                PerceivedUnit(name="executioner", star=2, confidence=0.80, zone="board", x=321, y=1188, row=3, col=1, source="crop"),
            ],
            "bench": [],
        }
        reconcile_state_with_perception(st_g, perceived, total_board_detected=2, total_bench_detected=0)
        self.assertEqual(st_g.board_map.get((3, 0)), "bomber")
        self.assertNotIn("executioner", st_g.board_map.values())

    def test_pekka_sword_beats_extra_elixir_and_spear_goblin_3star_profit_math(self):
        from config.quest_rewards import choose_ids, score_any
        from config.unit_costs import sell_value

        # P.E.K.K.A's Sword beats +3 elixir; weaker T1 equipments stay below +3 elixir
        self.assertGreater(score_any("equipment_sword", tier=1), score_any("extra_elixir", tier=1))
        self.assertEqual(choose_ids(["equipment_sword", "extra_elixir"], tier=1), "equipment_sword")
        self.assertEqual(choose_ids(["equipment_shield", "extra_elixir"], tier=1), "extra_elixir")
        self.assertEqual(choose_ids(["equipment_wings", "extra_elixir"], tier=1), "extra_elixir")

        # Verify exact Season 12 Spear Goblin scaling: 2* -> sell 5 (+2), 3* -> sell 11 (+6!)
        self.assertEqual(sell_value("spear_goblin", star=2), 5)
        self.assertEqual(sell_value("spear_goblin", star=3), 11)

    def test_strong_hold_requires_multiple_2stars_and_full_board_skips_deploy(self):
        from core.board_manager import BoardManager
        from core.expectimax_planner import ExpectimaxConfig, ExpectimaxPlanner

        # 1. In R3 with only ONE 2* (rest 1*) and 6 elixir, surrogate_strong_hold MUST NOT
        #    freeze rolling (fixes M2 R3 saving 6 elixir with dark_prince 2* + 3x 1*)!
        planner = ExpectimaxPlanner(
            None, None, ruler_id="royale_king",
            expectimax_config=ExpectimaxConfig(enable_icm_tempo=True, strong_board_hold_p=0.70),
        )

        class _OverconfidentSurr:
            ready = True
            def evaluate_boards_vs_meta(self, embs, round_num=3, opp_emb=None):
                return np.full(len(embs), 0.99, dtype=np.float32), np.zeros(len(embs), dtype=np.float32)

        planner.surrogate = _OverconfidentSurr()
        st_r3 = RunState(round_num=3, current_hp=8, pivoted=True)
        st_r3.copies = {"dark_prince": 2, "mega_knight": 1, "musketeer": 1, "dart_goblin": 1, "knight": 1, "goblin": 1}
        shop_r3 = [
            ShopCard("princess", 4, (255, 1460)),
            ShopCard("archer_queen", 5, (405, 1460)),
            ShopCard("golden_knight", 5, (555, 1460)),
        ]
        card, tag = planner.choose_action(shop_r3, elixir=6, state=st_r3)
        self.assertNotIn("surrogate_strong_hold", tag)

        # 2. BoardManager open-slot deploy: when a deploy drag bounces back on a full
        #    4/4 board (occluded health bar), it locks `_board_deploy_full_round` so
        #    subsequent optimize() calls in the same round do 0 wasted deploy drags!
        st_full = RunState(round_num=3, current_hp=8, pivoted=True)  # team_cap = 4
        st_full.copies = {"dark_prince": 2, "mega_knight": 1, "musketeer": 1, "dart_goblin": 1}
        st_full.board_map = {(0, 2): "dark_prince", (0, 0): "mega_knight", (3, 4): "musketeer"}
        occ = {(0, 2), (0, 0), (3, 4)}

        class _FullBoardReader:
            perception = None
            def phase(self, _):
                return "deploy"
            def board_units(self, _):
                return [
                    DetectedUnit(464, 958, 2, 0, 0, row=0, col=2),
                    DetectedUnit(272, 958, 1, 0, 0, row=0, col=0),
                    DetectedUnit(618, 1188, 1, 0, 0, row=3, col=4),
                ]
            def bench_units_detected(self, _):
                return [DetectedUnit(214, 1295, 1, 0, 0, slot_idx=0)]
            def occupied_bench_slots(self, _):
                # Bench slot 0 stays occupied -> bounce-back proves arena is full!
                return [0]
            def is_hex_empty(self, _, r, c):
                return (r, c) not in occ
            def identify_unit(self, _):
                return "dart_goblin"

        class _FastBounceAdb:
            stream_active = True
            def __init__(self):
                self.swipes = []
            def tap(self, *args, **kwargs):
                pass
            def swipe(self, *args, **kwargs):
                self.swipes.append(args)
            def screenshot(self):
                return np.zeros((1600, 900, 3), dtype=np.uint8)

        adb = _FastBounceAdb()
        bm = BoardManager(_FullBoardReader(), adb)
        act1 = bm.optimize(np.zeros((1600, 900, 3), dtype=np.uint8), st_full, allow_deploy=True)
        self.assertEqual(act1["deploys"], 0)
        self.assertEqual(getattr(st_full, "_board_deploy_full_round", 0), 3)
        swipes_after_1 = len(adb.swipes)
        act2 = bm.optimize(np.zeros((1600, 900, 3), dtype=np.uint8), st_full, allow_deploy=True)
        self.assertEqual(act2["deploys"], 0)
        self.assertEqual(len(adb.swipes), swipes_after_1)  # ZERO repeated deploy drags!


if __name__ == "__main__":
    unittest.main()
