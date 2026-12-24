"""Regression tests for Hotfix P4.6 (5-match live run forensic bugs)."""

import os
import unittest
from types import SimpleNamespace

from config.modifiers import get_modifier
from config.quest_rewards import score_any
from core.board_state import DetectedUnit, ShopCard
from core.expectimax_planner import ExpectimaxPlanner
from core.pool_tracker import PoolTracker
from core.state_grounding import reconcile_state_with_perception
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner
from core.yolo_vision import PerceivedUnit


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


class TestP46FiveMatchFixes(unittest.TestCase):
    def test_sold_subtracts_exact_star_copies_without_wiping_board_2star(self):
        st = RunState(round_num=4, pivoted=True)
        st.copies = {"knight": 3}
        st.sold("knight", sold_star=1)
        self.assertEqual(st.copies["knight"], 2)
        st.sold("knight", sold_star=2)
        self.assertNotIn("knight", st.copies)

    def test_crowded_bench_never_sells_3rd_copy_or_advisory_2star(self):
        class _Reader:
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: 5,
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def phase(self, s):
                return "deploy"

            def occupied_bench_slots(self, s):
                return [0, 1]

            def bench_units_detected(self, s):
                return [
                    DetectedUnit(x=214, y=1295, star=1, bar_x=184, bar_y=1215, slot_idx=0),  # knight 1* (3rd copy!)
                    DetectedUnit(x=307, y=1295, star=2, bar_x=277, bar_y=1215, slot_idx=1),  # valkyrie 2*
                ]

            def identify_unit(self, s):
                return self._name

        reader = _Reader()
        reader._name = None

        class _ADB(_StubADB):
            def tap(self, x, y):
                super().tap(x, y)
                if 1250 <= y <= 1350:
                    reader._name = "knight" if x < 260 else "valkyrie"

        st = RunState(round_num=4, pivoted=True)
        st.copies = {"knight": 3, "valkyrie": 2}
        st.board_map = {(0, 1): "knight"}

        planner = DeployPlanner(reader, _ADB())
        sold = planner._sell_bench_unit(
            "frame",
            st,
            prefer_names={"valkyrie"},
            only_preferred=False,
            allow_isolated_plan=True,
            allow_any_1star=True,
            allow_3rd_copy=False,
        )
        self.assertIsNone(sold)
        self.assertEqual(st.copies, {"knight": 3, "valkyrie": 2})

    def test_bench_full_r7_41_elixir_sells_occluded_2star_and_2star_excess_3star_dup(self):
        # Case A: occluded-badge off-board 2* (vis_star=1, copies=2) sold via allow_2star_overflow
        class _ReaderA:
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: 41,
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def phase(self, s):
                return "deploy"

            def occupied_bench_slots(self, s):
                return [0]

            def bench_units_detected(self, s):
                return [DetectedUnit(x=214, y=1295, star=1, bar_x=184, bar_y=1215, slot_idx=0)]

            def identify_unit(self, s):
                return "mega_knight"

        st_a = RunState(round_num=7, pivoted=True)
        st_a.copies = {"mega_knight": 2, "knight": 4}
        st_a.board_map = {(0, 1): "knight"}
        planner_a = DeployPlanner(_ReaderA(), _StubADB())
        sold_a = planner_a._sell_bench_unit(
            "frame",
            st_a,
            allow_any_1star=True,
            allow_3rd_copy=True,
            allow_2star_overflow=True,
        )
        self.assertEqual(sold_a, "mega_knight")
        self.assertNotIn("mega_knight", st_a.copies)

        # Case B: 2* bench duplicate of an already-3* board unit -> immediate excess_3star sell
        class _ReaderB(_ReaderA):
            def bench_units_detected(self, s):
                return [DetectedUnit(x=214, y=1295, star=2, bar_x=184, bar_y=1215, slot_idx=0)]

            def identify_unit(self, s):
                return "dart_goblin"

        st_b = RunState(round_num=7, pivoted=True)
        st_b.copies = {"dart_goblin": 4}
        st_b.board_map = {(3, 4): "dart_goblin"}
        planner_b = DeployPlanner(_ReaderB(), _StubADB())
        sold_b = planner_b._sell_bench_unit("frame", st_b, allow_2star_overflow=False)
        self.assertEqual(sold_b, "dart_goblin")
        self.assertEqual(st_b.copies["dart_goblin"], 4)

    def test_spear_cycle_blocked_when_spear_goblin_already_3star(self):
        st = RunState(round_num=7, pivoted=True)
        st.copies = {
            "spear_goblin": 4,
            "knight": 4,
            "bomber": 4,
            "firecracker": 4,
            "goblin": 4,
            "dart_goblin": 4,
        }
        shop = [ShopCard("spear_goblin", 2, (200, 1460))]
        for cls in (DeployPlanner, TurnSearchPlanner, ExpectimaxPlanner):
            choice, tag = cls(None, None).choose_action(shop, elixir=10, state=st)
            self.assertNotEqual(tag, "spear_cycle")
            self.assertIsNone(choice)

    def test_negocios_sells_all_cycles_and_board_pending_sells_unmapped_1star_cycle(self):
        self.assertTrue(get_modifier("negocios_fructiferos").immediate_sell_all_cycles)

        class _BoardReader:
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: 5,
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def phase(self, s):
                return "deploy"

            def board_units(self, s):
                return [
                    DetectedUnit(x=368, y=958, star=2, bar_x=338, bar_y=878, row=0, col=1),
                    DetectedUnit(x=464, y=958, star=1, bar_x=434, bar_y=878, row=0, col=2),  # unmapped cycle!
                ]

            def identify_unit(self, s):
                return "boss_bandit"

        st = RunState(round_num=4, pivoted=True)
        st.copies = {"pekka": 2, "boss_bandit": 1}
        st.board_map = {(0, 1): "pekka"}
        planner = DeployPlanner(_BoardReader(), _StubADB())
        sold = planner._sell_board_pending("frame", st, {"boss_bandit"})
        self.assertEqual(sold, "boss_bandit")
        self.assertNotIn("boss_bandit", st.copies)

    def test_grounding_protects_real_troops_on_hidden_bar_and_warrior_emblem_exists(self):
        st = RunState(round_num=1)
        st.copies = {"valkyrie": 1, "goblin": 2}
        # Only 1 of 2 units visible during merge animation -> must NOT full-sync delete goblin!
        perceived = {
            "board": [PerceivedUnit("valkyrie", 1, 0.96, "board", 368, 958, row=0, col=1)],
            "bench": [],
        }
        info = reconcile_state_with_perception(
            st, perceived, total_board_detected=1, total_bench_detected=0
        )
        self.assertEqual(info["mode"], "partial")
        self.assertEqual(st.copies["goblin"], 2)

        tpl = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "templates",
            "rewards",
            "trait_emblem_warrior.png",
        )
        self.assertTrue(os.path.isfile(tpl))
        self.assertEqual(score_any("trait_emblem_warrior", tier=2), 20)

    def test_effective_plan_drops_unused_pregame_mega_knight_in_r3_plus(self):
        st = RunState(round_num=4, pivoted=True)
        st.plan = ["mega_knight", "musketeer", "dark_prince", "magic_archer", "boss_bandit", "golden_knight"]
        st.copies = {
            "bomber": 4,
            "dart_goblin": 4,
            "firecracker": 4,
            "goblin": 4,
            "knight": 4,
            "mega_knight": 1,
        }
        st.board_map = {
            (0, 1): "knight",
            (0, 2): "goblin",
            (3, 1): "bomber",
            (3, 2): "firecracker",
            (3, 4): "dart_goblin",
        }
        eff = st.effective_plan()
        self.assertNotIn("mega_knight", eff)
        self.assertIn("dart_goblin", eff)

    def test_zero_tap_fast_swipe_bench_sell_uses_zero_taps_and_protects_3star(self):
        elix = {"val": 2}

        class _FastADB(_StubADB):
            def __init__(self):
                super().__init__()
                self.control_active = True
                self.stream_active = True

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                super().swipe(x1, y1, x2, y2, duration_ms)
                elix["val"] += 7  # sold 2* mega_knight!

            def latest_frame(self):
                return ("frame", 9999999999.0)

        class _FastReader:
            image_processor = SimpleNamespace(read_elixir=lambda s, r, force=True: elix["val"])
            perception = SimpleNamespace(
                enabled=True,
                perceive_own=lambda s, r: {
                    "board": [],
                    "bench": [
                        PerceivedUnit("knight", 3, 0.96, "bench", 214, 1295, slot_idx=0, source="crop"),
                        PerceivedUnit("mega_knight", 2, 0.93, "bench", 307, 1295, slot_idx=1, source="crop"),
                    ],
                },
            )

            def phase(self, s):
                return "deploy"

            def occupied_bench_slots(self, s):
                return [0, 1]

            def bench_units_detected(self, s):
                return [
                    DetectedUnit(x=214, y=1295, star=3, bar_x=184, bar_y=1215, slot_idx=0),
                    DetectedUnit(x=307, y=1295, star=2, bar_x=277, bar_y=1215, slot_idx=1),
                ]

        adb = _FastADB()
        st = RunState(round_num=5, pivoted=True)
        st.copies = {"knight": 4, "mega_knight": 2, "bomber": 4, "dart_goblin": 4}
        st.board_map = {(0, 1): "bomber", (3, 1): "dart_goblin"}

        planner = DeployPlanner(_FastReader(), adb)
        sold = planner._sell_bench_unit("frame", st, allow_2star_overflow=True)
        self.assertEqual(sold, "mega_knight")
        self.assertEqual(len(adb.taps), 0)  # STRICTLY ZERO TAPS!
        self.assertEqual(len(adb.swipes), 1)
        self.assertNotIn("mega_knight", st.copies)
        self.assertEqual(st.copies["knight"], 4)  # 3* strictly untouched!

    def test_preemptive_merge_funding_sells_offboard_mega_knight_before_cycle_destroys_3star(self):
        # Shop has unaffordable instant 3* dark_prince (cost=3) + affordable junk bomber (cost=2) at elixir=2.
        # Bot MUST preemptively sell off-board mega_knight 2* to buy dark_prince 3* instead of cycling bomber!
        sim = {"elixir": 2, "bought_dp": False, "bench": [0]}

        class _PreemptADB(_StubADB):
            def tap_and_screenshot(self, x, y, wait_s=0.14):
                self.taps.append((x, y))
                if x == 200 and sim["elixir"] >= 3:
                    sim["elixir"] -= 3
                    sim["bought_dp"] = True
                return "frame"

        class _PreemptReader:
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: sim["elixir"],
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def phase(self, s):
                return "deploy"

            def player_hp(self, s):
                return 5

            def own_units(self, s):
                return 6

            def board_units(self, s):
                return [
                    DetectedUnit(x=368, y=958, star=3 if sim["bought_dp"] else 2, bar_x=338, bar_y=878, row=0, col=1)
                ]

            def bench_units_detected(self, s):
                return (
                    [DetectedUnit(x=214, y=1295, star=2, bar_x=184, bar_y=1215, slot_idx=0)]
                    if sim["bench"]
                    else []
                )

            def occupied_bench_slots(self, s):
                return list(sim["bench"])

            def identify_unit(self, s):
                return "mega_knight" if sim["bench"] else None

            def shop_cards(self, s):
                if sim["bought_dp"]:
                    return []
                return [
                    ShopCard("dark_prince", 3, (200, 1460), is_merge=True),
                    ShopCard("bomber", 2, (450, 1460), is_merge=False),
                ]

            def deploy_time_ratio(self, s):
                return 0.70

        adb = _PreemptADB()
        planner = DeployPlanner(_PreemptReader(), adb)
        # Stub _execute_sell to update sim elixir & bench cleanly
        def _fake_exec_sell(cx, cy, shot, elixir_before=None):
            sim["bench"].clear()
            sim["elixir"] += 7
            return "button"

        planner._execute_sell = _fake_exec_sell

        st = RunState(round_num=5, pivoted=True)
        st.copies = {
            "dark_prince": 3,
            "knight": 2,
            "archer": 2,
            "musketeer": 2,
            "valkyrie": 2,
            "pekka": 2,
            "mega_knight": 2,
        }
        st.board_map = {
            (0, 1): "dark_prince",
            (0, 2): "knight",
            (0, 3): "valkyrie",
            (3, 1): "archer",
            (3, 4): "musketeer",
        }
        res = planner.play("frame", st, max_buys=3, dry_run=False)
        self.assertIn("mega_knight", res["sold"])
        self.assertIn("dark_prince", res["bought"])
        self.assertNotIn("bomber", res["bought"])
        self.assertEqual(st.copies["dark_prince"], 4)

    def test_expectimax_late_full_comp_skips_tier_c_1star_synergy(self):
        planner = ExpectimaxPlanner(None, None)
        st = RunState(round_num=5, pivoted=True)
        st.plan = ["archer", "valkyrie", "giant", "knight", "pekka", "musketeer"]
        st.copies = {
            "archer": 2,
            "valkyrie": 2,
            "giant": 2,
            "knight": 2,
            "pekka": 2,
            "bomber": 1,
        }
        # Barbarian (Tier C, off-plan, comp=1) must NOT be bought as synergy in R5 full comp
        choice, tag = planner.choose_action([ShopCard("barbarian", 2, (200, 1460))], elixir=4, state=st)
        self.assertNotEqual(tag, "synergy")
        # Musketeer (Tier S, comp=2) MUST still be bought as synergy
        choice2, tag2 = planner.choose_action([ShopCard("musketeer", 3, (200, 1460))], elixir=4, state=st)
        self.assertIsNotNone(choice2)
        self.assertEqual(choice2.name, "musketeer")
        self.assertEqual(tag2, "synergy")

    def test_dead_chase_allows_uncontested_3cost_and_blocks_low_ev_dead_chases(self):
        for cls in (TurnSearchPlanner, ExpectimaxPlanner):
            planner = cls(None, None)
            # Uncontested 3-cost (pool=6): 2 owned + 1 in shop -> 3 unseen >= 2 -> FEASIBLE!
            st = RunState(round_num=5, pivoted=True)
            st.copies = {"musketeer": 2, "knight": 2}
            shop_3c = [ShopCard("musketeer", 3, (200, 1460))]
            pick, tag = planner.choose_action(shop_3c, elixir=6, state=st)
            self.assertIsNotNone(pick)
            self.assertEqual(pick.name, "musketeer")
            self.assertEqual(tag, "merge")

            # Scarce 4-cost (pool=4): 2 owned + 1 in shop leaves only 1 unseen (<2) -> blocked low-EV chase!
            st_4c = RunState(round_num=5, pivoted=True)
            st_4c.copies = {"mini_pekka": 2, "knight": 2}
            shop_4c = [ShopCard("mini_pekka", 4, (200, 1460))]
            pick_4c, tag_4c = planner.choose_action(shop_4c, elixir=6, state=st_4c)
            self.assertIsNone(pick_4c)
            self.assertEqual(tag_4c, "dead_copy_blocked")
            # _wanted_unaffordable_card must also skip blocked dead-chase cards!
            self.assertIsNone(planner._wanted_unaffordable_card(shop_4c, elixir=2, state=st_4c))

            # Contested 3-cost (pool=6): opponents own 2 -> 2 own + 2 opp + 1 shop = 1 unseen (<2) -> blocked!
            tracker = PoolTracker()
            tracker.update_own(st.copies)
            tracker.update_opponent("opp1", {"musketeer": 2})
            tracker.update_shop(["musketeer"])
            pick_dead, tag_dead = planner.choose_action(shop_3c, elixir=6, state=st, pool_tracker=tracker)
            self.assertIsNone(pick_dead)
            self.assertEqual(tag_dead, "dead_copy_blocked")
            self.assertIsNone(planner._wanted_unaffordable_card(shop_3c, elixir=1, state=st, pool_tracker=tracker))

    def test_preemptive_funding_never_sells_wanted_impossible_deficit_or_loops(self):
        # A: Bench ONLY holds wanted unit (dark_prince 2*) -> MUST NEVER sell dark_prince to fund dark_prince!
        class _SelfBenchReader:
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: 2,
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def phase(self, s):
                return "deploy"

            def player_hp(self, s):
                return 6

            def own_units(self, s):
                return 5

            def board_units(self, s):
                return [DetectedUnit(368, 958, 2, 338, 878, row=0, col=1)]

            def bench_units_detected(self, s):
                return [DetectedUnit(214, 1295, 2, 184, 1215, slot_idx=0)]

            def occupied_bench_slots(self, s):
                return [0]

            def identify_unit(self, s):
                return "dark_prince"

            def shop_cards(self, s):
                return [ShopCard("dark_prince", 3, (200, 1460), is_merge=True)]

            def deploy_time_ratio(self, s):
                return 0.7

            def is_hex_empty(self, s, r, c):
                return (r, c) != (0, 1)

        st_a = RunState(round_num=5, pivoted=True)
        st_a.copies = {"dark_prince": 2, "knight": 2}
        st_a.board_map = {(0, 1): "knight"}
        p_a = DeployPlanner(_SelfBenchReader(), _StubADB())
        res_a = p_a.play("frame", st_a, max_buys=4, dry_run=False)
        self.assertEqual(res_a["sold"], [])
        self.assertEqual(st_a.copies["dark_prince"], 2)

        # B: Deficit=5 (5-cost golden_knight at elixir=0) with only ONE 1* on bench (max refund 4 < 5)
        #    -> MUST NOT sell the 1* bench unit!
        class _ImpossibleReader(_SelfBenchReader):
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: 0,
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def bench_units_detected(self, s):
                return [DetectedUnit(214, 1295, 1, 184, 1215, slot_idx=0)]

            def identify_unit(self, s):
                return "archer"

            def shop_cards(self, s):
                return [ShopCard("golden_knight", 5, (200, 1460), is_merge=False)]

        st_b = RunState(round_num=3, pivoted=True)
        st_b.copies = {"archer": 1, "knight": 2}
        st_b.board_map = {(0, 1): "knight"}
        p_b = DeployPlanner(_ImpossibleReader(), _StubADB())
        res_b = p_b.play("frame", st_b, max_buys=3, dry_run=False)
        self.assertEqual(res_b["sold"], [])
        self.assertEqual(st_b.copies["archer"], 1)

        # C: Sell fails to raise elixir (read_elixir stays 0) -> aborts after 1 attempt, never loops!
        sell_calls = {"n": 0}

        class _StuckElixReader(_ImpossibleReader):
            def bench_units_detected(self, s):
                return [
                    DetectedUnit(214, 1295, 1, 184, 1215, slot_idx=0),
                    DetectedUnit(307, 1295, 1, 277, 1215, slot_idx=1),
                ]

            def occupied_bench_slots(self, s):
                return [0, 1]

            def shop_cards(self, s):
                return [ShopCard("dark_prince", 3, (200, 1460), is_merge=True)]

        st_c = RunState(round_num=5, pivoted=True)
        st_c.copies = {"dark_prince": 3, "archer": 1, "goblin": 1, "knight": 2}
        st_c.board_map = {(0, 1): "dark_prince", (0, 2): "knight"}
        p_c = DeployPlanner(_StuckElixReader(), _StubADB())

        def _stuck_sell(screen, state, **kwargs):
            sell_calls["n"] += 1
            return "archer"

        p_c._sell_bench_unit = _stuck_sell
        p_c.play("frame", st_c, max_buys=6, dry_run=False)
        self.assertEqual(sell_calls["n"], 1)

        # D: _wanted_unaffordable_card skips Tier D and already-free invita_la_casa cards
        st_d = RunState(round_num=4, pivoted=True, modifier="invita_la_casa")
        st_d.copies = {"knight": 3, "royal_ghost": 1}
        p_d = DeployPlanner(None, None)
        self.assertIsNone(
            p_d._wanted_unaffordable_card([ShopCard("knight", 2, (200, 1460), is_merge=True)], 0, st_d)
        )
        st_d.round_buys = 1
        self.assertIsNone(
            p_d._wanted_unaffordable_card([ShopCard("royal_ghost", 3, (200, 1460), is_merge=True)], 1, st_d)
        )

    def test_sell_bench_safety_invariants_3star_empty_board_map_and_occluded_2star(self):
        # A: Tap-fallback NEVER sells a 3* bench unit even with only_preferred/allow_any_bench
        class _ThreeStarReader:
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: 5,
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def phase(self, s):
                return "deploy"

            def occupied_bench_slots(self, s):
                return [0]

            def bench_units_detected(self, s):
                return [DetectedUnit(214, 1295, 3, 184, 1215, slot_idx=0)]

            def identify_unit(self, s):
                return "knight"

        st_3 = RunState(round_num=6, pivoted=True)
        st_3.copies = {"knight": 4}
        st_3.excess_sell_bench.add("knight")
        p_3 = DeployPlanner(_ThreeStarReader(), _StubADB())
        self.assertIsNone(
            p_3._sell_bench_unit("frame", st_3, prefer_names={"knight"}, only_preferred=True, allow_any_bench=True)
        )
        self.assertEqual(st_3.copies["knight"], 4)

        # B: Occluded 3* on bench (copies=4, vis_star=1, NOT in board_map) is protected!
        st_occ3 = RunState(round_num=6, pivoted=True)
        st_occ3.copies = {"knight": 4}
        st_occ3.board_map = {(0, 1): "valkyrie"}
        self.assertFalse(DeployPlanner._can_sell_as_1star("knight", 1, st_occ3))

        # C: allow_2star_overflow refuses when board_map is empty OR when copies == 3
        class _TwoStarReader(_ThreeStarReader):
            def bench_units_detected(self, s):
                return [DetectedUnit(214, 1295, 2, 184, 1215, slot_idx=0)]

            def identify_unit(self, s):
                return "mega_knight"

        st_empty_bm = RunState(round_num=6, pivoted=True)
        st_empty_bm.copies = {"mega_knight": 2}
        st_empty_bm.board_map = {}
        self.assertIsNone(
            DeployPlanner(_TwoStarReader(), _StubADB())._sell_bench_unit(
                "frame", st_empty_bm, allow_2star_overflow=True
            )
        )
        st_3copy = RunState(round_num=6, pivoted=True)
        st_3copy.copies = {"mega_knight": 3, "knight": 2}
        st_3copy.board_map = {(0, 1): "knight"}
        self.assertIsNone(
            DeployPlanner(_TwoStarReader(), _StubADB())._sell_bench_unit(
                "frame", st_3copy, allow_2star_overflow=True, allow_3rd_copy=False
            )
        )

        # D: Selling occluded 2* (vis_star=1, copies=2) via pending_sell wipes 2->0 (no phantom 1*)
        class _Occ2Reader(_ThreeStarReader):
            def bench_units_detected(self, s):
                return [DetectedUnit(214, 1295, 1, 184, 1215, slot_idx=0)]

            def identify_unit(self, s):
                return "bomber"

        st_occ2 = RunState(round_num=4, pivoted=True)
        st_occ2.copies = {"bomber": 2, "knight": 2}
        st_occ2.pending_sell.add("bomber")
        st_occ2.board_map = {(0, 1): "knight"}
        sold_occ2 = DeployPlanner(_Occ2Reader(), _StubADB())._sell_bench_unit(
            "frame", st_occ2, prefer_names={"bomber"}, only_preferred=True
        )
        self.assertEqual(sold_occ2, "bomber")
        self.assertNotIn("bomber", st_occ2.copies)

        # E: Zero-tap fast-swipe returns None immediately if battle starts mid-swipe (zero taps!)
        class _PhaseFlipADB(_StubADB):
            def __init__(self):
                super().__init__()
                self.control_active = True
                self.stream_active = True

            def screenshot(self):
                return "battle_frame"

            def latest_frame(self):
                return ("battle_frame", 9999999999.0)

        class _PhaseFlipReader:
            image_processor = SimpleNamespace(read_elixir=lambda s, r, force=True: 5)
            perception = SimpleNamespace(
                enabled=True,
                perceive_own=lambda s, r: {
                    "board": [],
                    "bench": [PerceivedUnit("bomber", 1, 0.95, "bench", 214, 1295, slot_idx=0, source="crop")],
                },
            )

            def phase(self, s):
                return "battle" if s == "battle_frame" else "deploy"

            def occupied_bench_slots(self, s):
                return [0]

            def bench_units_detected(self, s):
                return [DetectedUnit(214, 1295, 1, 184, 1215, slot_idx=0)]

        adb_pf = _PhaseFlipADB()
        st_pf = RunState(round_num=4, pivoted=True)
        st_pf.copies = {"bomber": 1}
        res_pf = DeployPlanner(_PhaseFlipReader(), adb_pf)._sell_bench_unit("deploy_frame", st_pf)
        self.assertIsNone(res_pf)
        self.assertEqual(len(adb_pf.taps), 0)

    def test_fast_swipe_3rd_spear_preserves_2star_and_strips_stale_prefetch_merge(self):
        # Buying 3rd spear_goblin (copies 2->3) -> fast-swipe sells the new 1* copy
        # -> copies MUST become 2 (NOT 0!) AND prefetched shop's stale merge arrow must be stripped!
        sim = {"elixir": 4, "step": 0, "bench": [0]}

        class _SyncRunner:
            def run_overlapped(self, fn_a, fn_b):
                return fn_a(), fn_b()

        class _SwipeADB(_StubADB):
            def tap_and_screenshot(self, x, y, wait_s=0.14):
                self.taps.append((x, y))
                if sim["step"] == 0:
                    sim["elixir"] -= 2
                    sim["bench"] = [0, 1]
                    sim["step"] = 1
                return f"frame_{sim['step']}"

            def swipe_and_screenshot(self, x1, y1, x2, y2, duration_ms=280, wait_s=0.18):
                self.swipes.append((x1, y1, x2, y2, duration_ms))
                sim["elixir"] += 2
                sim["bench"] = [0]
                sim["step"] = 2
                return "frame_2"

        class _SwipeReader:
            image_processor = SimpleNamespace(read_elixir=lambda s, r, force=True: sim["elixir"])

            def phase(self, s):
                return "deploy"

            def player_hp(self, s):
                return 8

            def own_units(self, s):
                return 2

            def board_units(self, s):
                return []

            def occupied_bench_slots(self, s):
                return list(sim["bench"])

            def bench_units_detected(self, s):
                return [DetectedUnit(214 + 90 * i, 1295, 1, 184 + 90 * i, 1215, slot_idx=i) for i in sim["bench"]]

            def deploy_time_ratio(self, s):
                return 0.8

            def shop_cards(self, s):
                if s == "frame_0":
                    return [ShopCard("spear_goblin", 2, (200, 1460), is_merge=True)]
                # Prefetched frame_1 right after buy still shows bomber with is_merge=True
                return [ShopCard("bomber", 2, (200, 1460), is_merge=False)]

        st = RunState(round_num=3, pivoted=True)
        st.copies = {"spear_goblin": 2, "knight": 2}
        planner = DeployPlanner(_SwipeReader(), _SwipeADB())
        planner.async_runner = _SyncRunner()
        res = planner.play("frame_0", st, max_buys=1, dry_run=False)
        self.assertEqual(res["bought"], ["spear_goblin"])
        self.assertEqual(res["sold"], ["spear_goblin"])
        self.assertEqual(st.copies["spear_goblin"], 2)  # 2* spear preserved!

        # Case B: Under negocios_fructiferos, cycle bomber (copies 0->1->0 via fast-swipe) while
        # prefetched shop (read before swipe) carries stale is_merge=True on another bomber.
        # Next buy of bomber MUST NOT seed phantom copies=2 from that stale merge arrow!
        sim2 = {"elixir": 5, "step": 0, "bench": []}

        class _SwipeADB2(_StubADB):
            def tap_and_screenshot(self, x, y, wait_s=0.14):
                self.taps.append((x, y))
                sim2["elixir"] -= 2
                sim2["bench"] = [0]
                sim2["step"] += 1
                return f"f_{sim2['step']}"

            def swipe_and_screenshot(self, x1, y1, x2, y2, duration_ms=280, wait_s=0.18):
                self.swipes.append((x1, y1, x2, y2, duration_ms))
                sim2["elixir"] += 1
                sim2["bench"] = []
                sim2["step"] += 1
                return f"f_{sim2['step']}"

        class _SwipeReader2(_SwipeReader):
            image_processor = SimpleNamespace(read_elixir=lambda s, r, force=True: sim2["elixir"])

            def occupied_bench_slots(self, s):
                return list(sim2["bench"])

            def bench_units_detected(self, s):
                return [DetectedUnit(214, 1295, 1, 184, 1215, slot_idx=i) for i in sim2["bench"]]

            def shop_cards(self, s):
                if s == "f_0":
                    return [ShopCard("bomber", 2, (200, 1460), is_merge=False)]
                # Pre-swipe f_1 still shows green merge arrow on bomber!
                return [ShopCard("bomber", 2, (200, 1460), is_merge=True)]

        st2 = RunState(round_num=4, pivoted=True, modifier="negocios_fructiferos")
        st2.copies = {"knight": 2, "archer": 2, "valkyrie": 2, "musketeer": 2, "giant": 2, "pekka": 2}
        planner2 = DeployPlanner(_SwipeReader2(), _SwipeADB2())
        planner2.async_runner = _SyncRunner()
        res2 = planner2.play("f_0", st2, max_buys=2, dry_run=False)
        self.assertEqual(res2["bought"], ["bomber", "bomber"])
        self.assertEqual(res2["sold"], ["bomber", "bomber"])
        # Stale merge arrow was stripped so buy #2 stayed 1* (not phantom 2*!) and sold cleanly to 0
        self.assertFalse(st2.round_decision_trace[1]["shop"][0][2])
        self.assertNotIn("bomber", st2.copies)

    def test_sell_board_pending_protects_3star_and_sold_keep_3star_copy_math(self):
        class _Board3Reader:
            image_processor = SimpleNamespace(
                read_elixir=lambda s, r, force=True: 5,
                find_template=lambda s, tpl, thr: (450, 1450),
            )

            def phase(self, s):
                return "deploy"

            def board_units(self, s):
                return [
                    DetectedUnit(368, 958, 3, 338, 878, row=0, col=1),
                    DetectedUnit(464, 958, 2, 434, 878, row=0, col=2),
                ]

            def identify_unit(self, s):
                return "spear_goblin"

        st = RunState(round_num=5, pivoted=True)
        st.copies = {"spear_goblin": 4, "knight": 2}
        st.board_map = {(0, 1): "spear_goblin", (0, 2): "knight"}
        sold = DeployPlanner(_Board3Reader(), _StubADB())._sell_board_pending("frame", st, {"spear_goblin"})
        self.assertIsNone(sold)
        self.assertEqual(st.copies["spear_goblin"], 4)

        # effective_plan excludes Tier D royal_ghost even if present in board_map
        st_ep = RunState(round_num=4, pivoted=True)
        st_ep.copies = {"knight": 2, "archer": 2, "valkyrie": 2, "royal_ghost": 1}
        st_ep.board_map = {(0, 1): "knight", (0, 2): "valkyrie", (3, 1): "archer", (1, 1): "royal_ghost"}
        self.assertNotIn("royal_ghost", st_ep.effective_plan())

        # sold(keep_3star=True, sold_star=1) from 7 copies preserves 6 (doesn't wipe 2* copy to 4!)
        st_k = RunState(round_num=7, pivoted=True)
        st_k.copies = {"knight": 7}
        st_k.sold("knight", keep_3star=True, sold_star=1)
        self.assertEqual(st_k.copies["knight"], 6)

    def test_bench_full_quick_deploy_accounts_for_trait_dummy_visual_cap(self):
        # R4 (team_cap=5) + 1 Trait Dummy -> visual_board_cap=6.
        # 5 visual board bars (4 troops + 1 dummy) + 5/5 full bench -> buying a card must
        # trigger quick-deploy into the open 5th real board hex instead of selling a bench unit!
        sim = {"elixir": 5, "bench": [0, 1, 2, 3, 4], "board_n": 5, "bought": False, "deploys": 0}

        class _DummyQuickADB(_StubADB):
            def tap_and_screenshot(self, x, y, wait_s=0.14):
                self.taps.append((x, y))
                if len(sim["bench"]) < 5 and not sim["bought"]:
                    sim["elixir"] -= 2
                    sim["bought"] = True
                return "frame"

        class _DummyQuickReader:
            image_processor = SimpleNamespace(read_elixir=lambda s, r, force=True: sim["elixir"])

            def phase(self, s):
                return "deploy"

            def player_hp(self, s):
                return 8

            def own_units(self, s):
                return sim["board_n"] + len(sim["bench"])

            def board_units(self, s):
                return [
                    DetectedUnit(240 + 80 * i, 958, 2, 210 + 80 * i, 878, row=0, col=i % 5)
                    for i in range(sim["board_n"])
                ]

            def bench_units_detected(self, s):
                return [
                    DetectedUnit(214 + 90 * i, 1295, 2, 184 + 90 * i, 1215, slot_idx=i)
                    for i in sim["bench"]
                ]

            def occupied_bench_slots(self, s):
                return list(sim["bench"])

            def shop_cards(self, s):
                return [] if sim["bought"] else [ShopCard("knight", 2, (200, 1460), is_merge=True)]

            def deploy_time_ratio(self, s):
                return 0.7

        planner = DeployPlanner(_DummyQuickReader(), _DummyQuickADB())

        def _fake_opt(screen, state, allow_deploy=True, budget=1.8):
            if allow_deploy and sim["board_n"] < 6 and sim["bench"]:
                sim["bench"].pop()
                sim["board_n"] += 1
                sim["deploys"] += 1
                return {"deploys": 1}
            return {"deploys": 0}

        planner.board_manager.optimize = _fake_opt
        st = RunState(round_num=4, pivoted=True, num_dummies=1)
        st.copies = {"knight": 2, "archer": 2, "valkyrie": 2, "musketeer": 2, "pekka": 2}
        res = planner.play("frame", st, max_buys=3, dry_run=False)
        self.assertEqual(sim["deploys"], 1)
        self.assertEqual(res["sold"], [])
        self.assertEqual(res["bought"], ["knight"])


if __name__ == "__main__":
    unittest.main()
