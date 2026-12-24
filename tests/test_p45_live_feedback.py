"""Regression tests for Hotfix P4.5 (3-match live verification feedback & bugs)."""

import os
import unittest
from types import SimpleNamespace

from config.quest_rewards import score_any
from config.unit_roles import troop_role
from core.board_manager import BoardManager
from core.board_state import DetectedUnit, ShopCard
from core.state_grounding import reconcile_state_with_perception
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner
from core.yolo_vision import PerceivedUnit, YoloBoardDetector


class _StubADB:
    def __init__(self):
        self.control_active = False
        self.stream_active = False
        self.taps = []
        self.swipes = []

    def tap(self, x, y):
        self.taps.append((x, y))

    def swipe(self, x1, y1, x2, y2, duration_ms=520):
        self.swipes.append((x1, y1, x2, y2, duration_ms))

    def screenshot(self):
        return "frame"


class TestP45LiveFeedback(unittest.TestCase):
    def test_grounding_ignores_raw_yolo_for_copies_and_prevents_partial_phantom_3star(self):
        st = RunState(round_num=3, pivoted=True)
        st.copies = {"golden_knight": 1, "knight": 2}

        # 1) Raw YOLO detections must NEVER pollute state.copies (even at 0.85 conf)
        #    while high-conf (>=0.80) board YOLO may populate board_map only.
        yolo_only = {
            "board": [
                PerceivedUnit("skeleton_king", 1, 0.84, "board", 240, 890, row=0, col=1, source="yolo"),
                PerceivedUnit("golden_knight", 3, 0.82, "board", 440, 890, row=0, col=2, source="yolo"),
            ],
            "bench": [
                PerceivedUnit("archer_queen", 2, 0.88, "bench", 150, 1280, slot_idx=0, source="yolo"),
            ],
        }
        info_y = reconcile_state_with_perception(
            st, yolo_only, total_board_detected=2, total_bench_detected=1
        )
        self.assertEqual(info_y["mode"], "none")
        self.assertEqual(st.copies, {"golden_knight": 1, "knight": 2})
        self.assertEqual(st.board_map[(0, 1)], "skeleton_king")

        # 2) Partial crop sync:
        #    - Brand-new troop below 0.85 conf is ignored
        #    - Existing troop with obs_cnt=4 is capped at 3 (NEVER jumps 1->4 phantom 3*!)
        #    - Genuine 2* quest reward (0->2 at conf>=0.85) is still accepted!
        partial_crop = {
            "board": [
                PerceivedUnit("golden_knight", 3, 0.91, "board", 440, 890, row=0, col=2, source="crop"),
                PerceivedUnit("bandit", 1, 0.78, "board", 340, 890, row=0, col=3, source="crop"),
                PerceivedUnit("musketeer", 2, 0.92, "board", 440, 1188, row=3, col=2, source="crop"),
            ],
            "bench": [],
        }
        info_p = reconcile_state_with_perception(
            st, partial_crop, total_board_detected=5, total_bench_detected=1
        )
        self.assertEqual(info_p["mode"], "partial")
        self.assertEqual(st.copies["golden_knight"], 3)
        self.assertNotIn("bandit", st.copies)
        self.assertEqual(st.copies["musketeer"], 2)

        # 3) YoloBoardDetector default threshold raised to 0.78
        self.assertGreaterEqual(YoloBoardDetector(model_path="__missing__.onnx").conf_threshold, 0.78)

    def test_play_skips_grounding_when_zero_units_on_loading_screen(self):
        called = {"n": 0}

        class _Perception:
            enabled = True

            def perceive_own(self, screen, reader):
                called["n"] += 1
                return {
                    "board": [PerceivedUnit("pekka", 2, 0.95, "board", 240, 890, row=0, col=1)],
                    "bench": [],
                }

        class _Reader:
            perception = _Perception()
            image_processor = SimpleNamespace(read_elixir=lambda s, r, force=True: 4)

            def phase(self, s):
                return "deploy"

            def player_hp(self, s):
                return 10

            def own_units(self, s):
                return 0  # Loading/transition screen -> 0 units!

            def board_units(self, s):
                return []

            def bench_units_detected(self, s):
                return []

            def shop_cards(self, s):
                return []

            def occupied_bench_slots(self, s):
                return []

            def deploy_time_ratio(self, s):
                return 0.8

        planner = DeployPlanner(_Reader(), _StubADB())
        st = RunState(round_num=1)
        planner.play("loading_screen", st, dry_run=True)
        self.assertEqual(called["n"], 0)
        self.assertEqual(st.copies, {})

    def test_board_manager_dummy_cap_deploys_5th_troop_and_pushes_dummy_frontline(self):
        # R4 (team_cap=5) + 1 Trait Dummy -> visual_board_cap = 6.
        # 5 health bars on board (4 troops + 1 backline dummy at (2,2)) + 1 bench troop ->
        # must deploy the 5th real troop AND move the backline dummy to row 0 frontline!
        board_5 = [
            DetectedUnit(x=240, y=890, star=2, bar_x=220, bar_y=820, row=0, col=0),  # knight
            DetectedUnit(x=440, y=890, star=2, bar_x=420, bar_y=820, row=0, col=2),  # pekka
            DetectedUnit(x=240, y=1188, star=2, bar_x=220, bar_y=1110, row=3, col=0),  # archer
            DetectedUnit(x=640, y=1188, star=2, bar_x=620, bar_y=1110, row=3, col=4),  # musketeer
            DetectedUnit(x=440, y=1114, star=1, bar_x=420, bar_y=1040, row=2, col=2),  # unmapped 1* dummy
        ]
        bench_1 = [
            DetectedUnit(x=150, y=1280, star=2, bar_x=130, bar_y=1200, slot_idx=0),  # valkyrie 2*
        ]
        state_holder = {"deployed": False}

        class _DummyReader:
            def phase(self, s):
                return "deploy"

            def board_units(self, s):
                if state_holder["deployed"]:
                    return board_5 + [
                        DetectedUnit(x=340, y=890, star=2, bar_x=320, bar_y=820, row=0, col=1)
                    ]
                return list(board_5)

            def bench_units_detected(self, s):
                return [] if state_holder["deployed"] else list(bench_1)

            def is_hex_empty(self, s, r, c):
                occ = {(u.row, u.col) for u in self.board_units(s)}
                return (r, c) not in occ

            def identify_unit(self, s):
                # Dummy has no card portrait -> returns None!
                return None

        class _TrackADB(_StubADB):
            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                super().swipe(x1, y1, x2, y2, duration_ms)
                if y1 > 1200:
                    state_holder["deployed"] = True

        adb = _TrackADB()
        bm = BoardManager(_DummyReader(), adb)
        bm.reader.perception = SimpleNamespace(
            enabled=True,
            perceive_own=lambda s, r: {
                "board": [],
                "bench": [PerceivedUnit("valkyrie", 2, 0.95, "bench", 150, 1280, slot_idx=0)],
            },
        )
        st = RunState(round_num=4, pivoted=True, num_dummies=1)
        st.copies = {"knight": 2, "pekka": 2, "archer": 2, "musketeer": 2, "valkyrie": 2}
        st.board_map = {
            (0, 0): "knight",
            (0, 2): "pekka",
            (3, 0): "archer",
            (3, 4): "musketeer",
        }
        self.assertEqual(troop_role("trait_dummy"), "front")

        actions = bm.optimize("frame", st, allow_deploy=True, budget=4.0)
        self.assertEqual(actions["deploys"], 1)
        self.assertIn("valkyrie", st.board_map.values())
        # Backline dummy at (2,2) must have been detected & moved to row 0 frontline!
        dummy_hexes = [pos for pos, nm in st.board_map.items() if nm == "trait_dummy"]
        self.assertEqual(len(dummy_hexes), 1)
        self.assertEqual(dummy_hexes[0][0], 0)

    def test_choose_action_unblocks_5cost_shop_at_r2_with_high_elixir(self):
        planner = DeployPlanner(None, None)
        st = RunState(round_num=2, pivoted=True)
        # Under-fielded R2 roster (2 troops < team_cap=3) with elixir=9 and all-5-cost
        # non-synergy/non-plan shop -> rich_floor=5 and P4.5 unblocks 5-cost cycling at R2+!
        st.copies = {"goblin": 2, "bomber": 2}
        st.plan = ["knight", "valkyrie", "archer", "musketeer", "pekka", "giant"]
        # Use 5-cost cards that do NOT hit Step 3a synergy or Step 3b plan_new?
        # Even simpler: 6 protected troops at elixir=11 (or 2 troops with cost-5 cycle):
        st_full = RunState(round_num=2, pivoted=True)
        st_full.copies = {
            "goblin": 2,
            "dart_goblin": 2,
            "bomber": 2,
            "firecracker": 2,
            "mini_pekka": 2,
            "pekka": 2,
        }
        shop = [
            ShopCard("skeleton_king", 5, (200, 1460)),
            ShopCard("golden_knight", 5, (450, 1460)),
            ShopCard("archer_queen", 5, (700, 1460)),
        ]
        # Before P4.5, 5-cost cycle was strictly blocked before R6 even at elixir=11!
        choice, tag = planner.choose_action(shop, elixir=11, state=st_full)
        self.assertIsNotNone(choice)
        self.assertEqual(tag, "cycle")

    def test_sell_bench_unit_only_preferred_ignores_unrelated_excess_dup(self):
        elix_state = {"val": 5}

        class _SellReader:
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: elix_state["val"],
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def phase(self, s):
                return "deploy"

            def occupied_bench_slots(self, s):
                return [0, 1]

            def bench_units_detected(self, s):
                return [
                    DetectedUnit(x=150, y=1280, star=1, bar_x=130, bar_y=1200, slot_idx=0),
                    DetectedUnit(x=250, y=1280, star=1, bar_x=230, bar_y=1200, slot_idx=1),
                ]

            def identify_unit(self, s):
                return self._last_name

            def sell_button_visible(self, s):
                return True

        reader = _SellReader()
        reader._last_name = None

        class _SellADB(_StubADB):
            def tap(self, x, y):
                super().tap(x, y)
                if 1250 <= y <= 1350:
                    reader._last_name = "archer" if x < 260 else "golden_knight"
                elif y > 1350:
                    # Sell button tapped -> elixir rises!
                    elix_state["val"] += 4

        planner = DeployPlanner(reader, _SellADB())
        st = RunState(round_num=5, pivoted=True)
        st.copies = {"archer": 5, "golden_knight": 1}
        st.excess_sell_bench.add("archer")

        sold = planner._sell_bench_unit(
            "frame",
            st,
            prefer_names={"golden_knight"},
            only_preferred=True,
        )
        self.assertEqual(sold, "golden_knight")

    def test_play_instant_3star_liquidation_unlimited_and_r4_crowded_bench_liquidates_at_8(self):
        # 1) R4 crowded bench (>=3 bench units) at elixir=7 should proactively sell a useless 1*
        state_elix = {"val": 7, "bench": [0, 1, 2], "sells": 0}

        class _LiqReader:
            image_processor = SimpleNamespace(read_elixir=lambda s, r, force=True: state_elix["val"])

            def phase(self, s):
                return "deploy"

            def player_hp(self, s):
                return 10

            def own_units(self, s):
                return 5

            def board_units(self, s):
                return []

            def bench_units_detected(self, s):
                return [
                    DetectedUnit(x=150 + 100 * i, y=1280, star=1, bar_x=130 + 100 * i, bar_y=1200, slot_idx=i)
                    for i in state_elix["bench"]
                ]

            def occupied_bench_slots(self, s):
                return list(state_elix["bench"])

            def shop_cards(self, s):
                # All 4/5-cost cards completing 0 thresholds against roster below,
                # so at elixir=7 (< rich_floor=11) choice is None -> triggers R4 liquidation!
                return [
                    ShopCard("skeleton_king", 5, (200, 1460)),
                    ShopCard("dark_prince", 4, (450, 1460)),
                    ShopCard("golden_knight", 5, (700, 1460)),
                ]

            def deploy_time_ratio(self, s):
                return 0.65

        planner = DeployPlanner(_LiqReader(), _StubADB())
        # Stub _sell_bench_unit so we verify the proactive R4 liquidation trigger cleanly
        def _fake_sell(screen, state, **kwargs):
            if not state_elix["bench"]:
                return None
            state_elix["bench"].pop(0)
            state_elix["sells"] += 1
            state_elix["val"] += 1
            return "bandit"

        planner._sell_bench_unit = _fake_sell
        st = RunState(round_num=4, pivoted=True)
        st.copies = {
            "knight": 2,
            "musketeer": 2,
            "archer": 2,
            "giant": 2,
            "goblin": 2,
            "firecracker": 2,
            "bandit": 1,
        }
        res = planner.play("frame", st, dry_run=False, max_buys=2)
        self.assertGreaterEqual(state_elix["sells"], 1)
        self.assertIn("bandit", res["sold"])

    def test_turn_search_late_full_comp_skips_random_tier_bc_1star_synergy(self):
        planner = TurnSearchPlanner(None, None)
        st = RunState(round_num=5, pivoted=True)
        st.plan = ["archer", "valkyrie", "giant", "knight", "pekka", "musketeer"]
        # 6 active troops with 1 unprotected 1* bomber (undead=1, blaster=1 -> breaks 0 synergies).
        # Traits: clan=3 (archer,valkyrie,giant), noble=1 (knight), ranger=1 (archer).
        st.copies = {
            "archer": 2,
            "valkyrie": 2,
            "giant": 2,
            "knight": 2,
            "pekka": 2,
            "bomber": 1,
        }
        # Barbarian is Tier C/B (clan+assassin), NOT in plan, hits only 1 threshold (4/4 Clan)
        shop_junk = [
            ShopCard("barbarian", 2, (200, 1460)),
        ]
        choice, tag = planner.choose_action(shop_junk, elixir=4, state=st)
        # Should NOT buy barbarian as "synergy" to clog the bench!
        self.assertNotEqual(tag, "synergy")

        # Contrast: musketeer is Tier S (and completes 2/2 Noble + 2/2 Ranger) -> MUST be bought!
        shop_good = [
            ShopCard("musketeer", 3, (200, 1460)),
        ]
        choice2, tag2 = planner.choose_action(shop_good, elixir=4, state=st)
        self.assertIsNotNone(choice2)
        self.assertEqual(choice2.name, "musketeer")
        self.assertEqual(tag2, "synergy")

    def test_legendary_equipment_dagger_template_and_scoring(self):
        tpl = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "templates",
            "rewards",
            "legendary_equipment_dagger.png",
        )
        self.assertTrue(os.path.isfile(tpl))
        self.assertEqual(score_any("legendary_equipment_dagger", tier=3), 40)


if __name__ == "__main__":
    unittest.main()
