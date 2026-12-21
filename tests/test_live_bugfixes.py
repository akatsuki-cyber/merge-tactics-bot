"""Regression tests for live tablet validation bugfixes (2026-12-21)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.board_state import ShopCard
from core.strategy import DeployPlanner, RunState
from utils.autopsy_rounds import analyze_rounds
from utils.calibrate_lab import calibrate_records


class _FakeIP:
    def __init__(self, elixirs):
        self.elixirs = list(elixirs)
        self.idx = 0

    def read_elixir(self, _screen, _rect, force=True):
        if self.idx < len(self.elixirs):
            val = self.elixirs[self.idx]
            self.idx += 1
            return val
        return self.elixirs[-1] if self.elixirs else None


class _FakeReader:
    def __init__(self, elixirs, shop_seq, occ_bench):
        self.image_processor = _FakeIP(elixirs)
        self.shop_seq = list(shop_seq)
        self.shop_idx = 0
        self.occ_bench = list(occ_bench)

    def phase(self, _screen):
        return "deploy"

    def player_hp(self, _screen):
        return 8

    def own_units(self, _screen):
        return 3

    def next_opponent_ruler(self, _screen):
        return None

    def deploy_time_ratio(self, _screen):
        return 0.8

    def bench_units_detected(self, _screen):
        return []

    def board_units(self, _screen):
        return []

    def is_hex_empty(self, _screen, _r, _c):
        return True

    def identify_unit(self, _screen):
        return None

    def occupied_bench_slots(self, _screen):
        return list(self.occ_bench)

    def shop_cards(self, _screen):
        if self.shop_idx < len(self.shop_seq):
            cards = self.shop_seq[self.shop_idx]
            self.shop_idx += 1
            return list(cards)
        return list(self.shop_seq[-1]) if self.shop_seq else []


class _FakeADB:
    def __init__(self):
        self.taps = []
        self.shots = 0

    def tap_and_screenshot(self, x, y, wait_s=0.14):
        self.taps.append((x, y, wait_s))
        return object()

    def screenshot(self):
        self.shots += 1
        return object()

    def tap(self, x, y):
        self.taps.append((x, y, 0.0))


class LiveBugfixTests(unittest.TestCase):
    def test_slow_ui_settle_succeeds_without_false_bench_full_or_double_tap(self):
        card = ShopCard(name="pekka", cost=3, center=(300, 1460), is_merge=False)
        # initial=10, after tap=10 (slow frame), after settle=7 (buy registered!)
        reader = _FakeReader(
            elixirs=[10, 10, 7, 7],
            shop_seq=[[card], [card], [], []],
            occ_bench=[],
        )
        adb = _FakeADB()
        planner = DeployPlanner(reader, adb)
        state = RunState(round_num=2, pivoted=True)

        summary = planner.play(object(), state, max_buys=2)
        self.assertEqual(summary["bought"], ["pekka"])
        self.assertEqual(summary["sold"], [])
        self.assertNotIn("bench full", summary["reason"])
        self.assertEqual(len(adb.taps), 1)
        self.assertIn("copies", state.round_decision_trace[0])
        self.assertEqual(state.round_decision_trace[0]["copies"], {})

    def test_non_full_bench_retries_once_then_defers_with_tap_ignored(self):
        card = ShopCard(name="skeleton_king", cost=5, center=(450, 1460), is_merge=True)
        # Stuck at elixir=18 with card always present, bench only 2/5 occupied
        reader = _FakeReader(
            elixirs=[18, 18, 18, 18, 18],
            shop_seq=[[card]],
            occ_bench=[0, 1],
        )
        adb = _FakeADB()
        planner = DeployPlanner(reader, adb)
        state = RunState(round_num=4, pivoted=True)

        summary = planner.play(object(), state, max_buys=2)
        self.assertEqual(summary["reason"], "tap_ignored")
        self.assertEqual(summary["bought"], [])
        self.assertEqual(len(adb.taps), 2)

    def test_full_bench_still_triggers_bench_full_path(self):
        card = ShopCard(name="skeleton_king", cost=5, center=(450, 1460), is_merge=True)
        reader = _FakeReader(
            elixirs=[18, 18, 18, 18],
            shop_seq=[[card]],
            occ_bench=[0, 1, 2, 3, 4],
        )
        adb = _FakeADB()
        planner = DeployPlanner(reader, adb)
        planner._sell_bench_unit = lambda *args, **kwargs: None
        state = RunState(round_num=4, pivoted=True)

        summary = planner.play(object(), state, max_buys=2)
        self.assertEqual(summary["reason"], "bench full (all bench units protected)")
        self.assertEqual(len(adb.taps), 1)

    def test_autopsy_uses_per_step_copies_snapshot(self):
        rec = {
            "match_id": "m_snap",
            "planner": "search",
            "round": 5,
            "hp_start": 6,
            "hp_end": 1,
            "hp_delta": -5,
            "result": "loss",
            "pivoted": True,
            "loss_bonuses": 4,
            "elixir_end": 0,
            "copies": {"knight": 3, "mini_pekka": 2},
            "scout_intel": {},
            "decision_trace": [
                {
                    "shop": [["mini_pekka", 4, True], ["knight", 2, False], ["dark_prince", 3, True]],
                    "elixir": 28,
                    "choice": "mini_pekka",
                    "tag": "merge",
                    # At decision time, knight only had 1 copy (not 3!)
                    "copies": {"knight": 1, "mini_pekka": 1},
                }
            ],
        }
        rep = analyze_rounds([rec])
        kinds = {f["kind"] for f in rep["findings"]}
        self.assertNotIn("missed_instant_3star", kinds)

    def test_calibrate_flags_partial_scout(self):
        rec = {
            "match_id": "m_part",
            "ruler": "royale_king",
            "round": 4,
            "result": "loss",
            "hp_delta": -5,
            "loss_bonuses": 3,
            "copies": {"dark_prince": 2, "princess": 2, "knight": 1, "goblin": 1},
            "board_map": {"0,1": "dark_prince"},
            "scout_intel": {
                "enemy_count": 5,
                "enemy_units": [
                    {"name": "skeleton_king", "row": 0, "col": 2, "star": 2},
                    {"name": "valkyrie", "row": 0, "col": 1, "star": 2},
                ],
            },
        }
        rep = calibrate_records([rec], sim_trials=3)
        self.assertEqual(rep["n"], 1)
        self.assertEqual(rep["n_exact"], 0)
        self.assertEqual(rep["n_partial"], 1)
        self.assertTrue(rep["items"][0]["partial_scout"])

    def test_top_bar_matchup_skips_dead_grey_card(self):
        import numpy as np
        import cv2
        from core.board_state import BoardReader

        # Create synthetic 900x1600 frame: slot 0 = cyan (self), slot 1 = grey dead with dark red X,
        # slot 2 = vivid pink alive opponent, slot 3 = neutral living opponent
        frame = np.full((1600, 900, 3), (40, 120, 40), dtype=np.uint8)
        band_h = int(1600 * 0.095)
        cw = 900 // 4
        # Slot 0: cyan border (HSV ~100,220,230)
        cyan_bgr = cv2.cvtColor(np.uint8([[[100, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[0:band_h, 0:cw] = cyan_bgr
        # Slot 1: desaturated dark grey center + dark red border (V=150 < 195)
        frame[0:band_h, cw : 2 * cw] = (60, 60, 60)
        dark_red_bgr = cv2.cvtColor(np.uint8([[[2, 220, 150]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[0:14, cw : 2 * cw] = dark_red_bgr
        frame[band_h - 14 : band_h, cw : 2 * cw] = dark_red_bgr
        # Slot 2: vivid magenta/pink border (HSV ~165,200,230) + living portrait
        pink_bgr = cv2.cvtColor(np.uint8([[[165, 200, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[0:band_h, 2 * cw : 3 * cw] = (180, 120, 40)
        frame[0:18, 2 * cw : 3 * cw] = pink_bgr
        frame[band_h - 18 : band_h, 2 * cw : 3 * cw] = pink_bgr

        reader = BoardReader(image_processor=None)
        res = reader.top_bar_matchup(frame)
        self.assertIsNotNone(res)
        self.assertEqual(res["self_slot"], 0)
        self.assertEqual(res["opp_slot"], 2)
        self.assertIn(1, res["dead_slots"])

    def test_star_swap_prefers_frontline_for_tank_knight(self):
        from core.board_manager import BoardManager
        from core.board_state import DetectedUnit

        class _SwapReader:
            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                return [
                    DetectedUnit(x=272, y=958, bar_x=272, bar_y=868, star=1, row=0, col=0),
                    DetectedUnit(x=519, y=1188, bar_x=519, bar_y=1098, star=1, row=3, col=3),
                ]

            def bench_units_detected(self, _s):
                return [DetectedUnit(x=214, y=1295, bar_x=214, bar_y=1205, star=2, slot_idx=0)]

            def is_hex_empty(self, _s, r, c):
                return (r, c) not in {(0, 0), (3, 3)}

            def identify_unit(self, _s):
                return "knight"

        class _SwapADB:
            def __init__(self):
                self.swipes = []

            def tap(self, _x, _y):
                pass

            def swipe(self, x1, y1, x2, y2, duration_ms=0):
                self.swipes.append((x1, y1, x2, y2, duration_ms))

            def screenshot(self):
                return None

        adb = _SwapADB()
        bm = BoardManager(_SwapReader(), adb)
        st = RunState(round_num=1, pivoted=True)
        res = bm.optimize(object(), st, allow_deploy=True, budget=5.0)
        self.assertEqual(res["star_swaps"], 1)
        # Knight (tank) MUST swap onto row 0 (272, 958+16), NOT row 3 (519, 1188)!
        self.assertEqual((adb.swipes[0][2], adb.swipes[0][3]), (272, 974))

    def test_orb_collector_runs_inside_shop_loop(self):
        card = ShopCard(name="pekka", cost=3, center=(300, 1460), is_merge=False)
        reader = _FakeReader(elixirs=[10, 7, 7], shop_seq=[[card], []], occ_bench=[])
        adb = _FakeADB()
        orb_calls = []
        planner = DeployPlanner(reader, adb)
        state = RunState(round_num=2, pivoted=True)
        planner.play(object(), state, max_buys=2, orb_collector=lambda s: orb_calls.append(s) or 0)
        # Called at start, inside shop loop, and before board optimize
        self.assertGreaterEqual(len(orb_calls), 3)

    def test_instant_3star_beats_spear_and_never_buys_5th_copy_of_3star(self):
        from core.turn_search import TurnSearchPlanner

        planner = TurnSearchPlanner(None, None, ruler_id="royale_king")
        # Case A: Knight already 3* (copies=4) MUST NOT buy a 5th duplicate even if is_merge=True!
        st_kn = RunState(
            round_num=6,
            pivoted=True,
            copies={"knight": 4, "dark_prince": 4, "pekka": 4},
        )
        shop_kn = [
            ShopCard(name="knight", cost=2, center=(255, 1460), is_merge=True),
            ShopCard(name="spear_goblin", cost=2, center=(405, 1460), is_merge=False),
        ]
        pick_kn, tag_kn = planner.choose_action(shop_kn, 12, st_kn)
        self.assertIsNotNone(pick_kn)
        self.assertNotEqual(pick_kn.name, "knight")

        # Case B: Musketeer at 3 copies (instant 3*) beats spear_merge!
        st_mk = RunState(
            round_num=3,
            pivoted=True,
            copies={"musketeer": 3, "spear_goblin": 1},
        )
        shop_mk = [
            ShopCard(name="spear_goblin", cost=2, center=(255, 1460), is_merge=True),
            ShopCard(name="musketeer", cost=3, center=(405, 1460), is_merge=True),
        ]
        pick_mk, tag_mk = planner.choose_action(shop_mk, 6, st_mk)
        self.assertIsNotNone(pick_mk)
        self.assertEqual(pick_mk.name, "musketeer")
        self.assertEqual(tag_mk, "merge")

    def test_visual_3star_verify_clamps_overcounted_copies_back_to_3(self):
        from core.board_state import DetectedUnit

        card = ShopCard(name="firecracker", cost=2, center=(555, 1460), is_merge=False)
        reader = _FakeReader(elixirs=[10, 8, 8], shop_seq=[[card], []], occ_bench=[])
        # Board only shows 2* units (NO gold 3* badge after buying what tracker thought was #4!)
        reader.board_units = lambda _s: [
            DetectedUnit(x=272, y=958, bar_x=242, bar_y=868, star=2, row=0, col=0)
        ]
        adb = _FakeADB()
        planner = DeployPlanner(reader, adb)
        state = RunState(round_num=5, pivoted=True, copies={"firecracker": 3})
        planner.play(object(), state, max_buys=1)
        # Visual sanity check clamps 4->3 so the real 4th copy is never skipped!
        self.assertEqual(state.copies["firecracker"], 3)

    def test_duplicate_board_units_swap_out_keeping_2star_wait_and_selling_3star_excess(self):
        from core.board_manager import BoardManager
        from core.board_state import DetectedUnit

        class _DupReader:
            def __init__(self, primary_star, dup_star, bench_name):
                self._p = primary_star
                self._d = dup_star
                self._b = bench_name

            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                return [
                    DetectedUnit(x=368, y=958, bar_x=338, bar_y=868, star=self._p, row=0, col=1),
                    DetectedUnit(x=272, y=958, bar_x=242, bar_y=868, star=self._d, row=0, col=0),
                ]

            def bench_units_detected(self, _s):
                return [DetectedUnit(x=214, y=1295, bar_x=184, bar_y=1205, star=1, slot_idx=0)]

            def is_hex_empty(self, _s, r, c):
                return (r, c) not in {(0, 1), (0, 0)}

            def identify_unit(self, _s):
                return self._b

        class _DupADB:
            def __init__(self):
                self.swipes = []

            def tap(self, _x, _y):
                pass

            def swipe(self, x1, y1, x2, y2, duration_ms=0):
                self.swipes.append((x1, y1, x2, y2, duration_ms))

            def screenshot(self):
                return None

        # Case 1: Knight 2* + Knight 1* on board (waiting for 3*): swap dark_prince in,
        # send Knight 1* to bench WITHOUT marking it for selling!
        adb1 = _DupADB()
        bm1 = BoardManager(_DupReader(2, 1, "dark_prince"), adb1)
        st1 = RunState(
            round_num=1,
            pivoted=True,
            copies={"knight": 3, "dark_prince": 1},
            board_map={(0, 1): "knight", (0, 0): "knight"},
        )
        res1 = bm1.optimize(object(), st1, allow_deploy=True, budget=5.0)
        self.assertEqual(res1["value_swaps"], 1)
        self.assertEqual(st1.board_map.get((0, 0)), "dark_prince")
        self.assertNotIn("knight", st1.pending_sell)
        self.assertNotIn("knight", st1.excess_sell_bench)

        # Case 2: Royal Giant 3* + Royal Giant 2* on board: swap dark_prince in AND
        # mark the excess 2* duplicate in excess_sell_bench (sold keeping 3*!)
        adb2 = _DupADB()
        bm2 = BoardManager(_DupReader(3, 2, "dark_prince"), adb2)
        st2 = RunState(
            round_num=1,
            pivoted=True,
            copies={"royal_giant": 6, "dark_prince": 1},
            board_map={(0, 1): "royal_giant", (0, 0): "royal_giant"},
        )
        res2 = bm2.optimize(object(), st2, allow_deploy=True, budget=5.0)
        self.assertEqual(res2["value_swaps"], 1)
        self.assertEqual(st2.board_map.get((0, 0)), "dark_prince")
        self.assertIn("royal_giant", st2.excess_sell_bench)
        st2.sold("royal_giant", keep_3star=True)
        self.assertEqual(st2.copies.get("royal_giant"), 4)

    def test_sell_bench_unit_refuses_to_sell_during_battle(self):
        reader = _FakeReader(elixirs=[5], shop_seq=[[]], occ_bench=[0])
        reader.phase = lambda _s: "battle"
        adb = _FakeADB()
        planner = DeployPlanner(reader, adb)
        self.assertIsNone(planner._sell_bench_unit(object(), RunState()))

    def test_calibrate_partial_scout_completes_enemy_field_by_power(self):
        from utils.calibrate_lab import complete_enemy_field, infer_unnamed_stars

        stars = infer_unnamed_stars(3, 19)
        self.assertEqual(stars, [3, 3, 1])
        field, is_part = complete_enemy_field(
            [{"name": "pekka", "row": 0, "col": 2, "star": 2}],
            enemy_count=5,
            enemy_power=20,
        )
        self.assertTrue(is_part)
        self.assertEqual(len(field), 5)
        self.assertEqual(field[0], ("pekka", 2))

    def test_enemy_star_classification_ignores_red_bar_border_bleed(self):
        import cv2
        import numpy as np
        from core.board_state import BoardReader

        # 900x1600 blank green canvas
        canvas = np.full((1600, 900, 3), (40, 120, 40), dtype=np.uint8)
        bar_x, bar_y, bar_w, bar_h = 300, 720, 56, 12
        # Enemy red health bar (HSV ~2,220,230) with orange-red anti-aliased edge
        red_bgr = cv2.cvtColor(np.uint8([[[2, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        orange_bgr = cv2.cvtColor(np.uint8([[[10, 200, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        canvas[bar_y : bar_y + bar_h, bar_x : bar_x + bar_w] = red_bgr
        canvas[bar_y : bar_y + bar_h, bar_x - 5 : bar_x - 2] = orange_bgr
        # Crisp 2* silver badge strictly left of the bar (10x10 px -> 100 silver px)
        silver_bgr = cv2.cvtColor(np.uint8([[[0, 10, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        canvas[bar_y : bar_y + 10, bar_x - 30 : bar_x - 20] = silver_bgr
        hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
        self.assertEqual(BoardReader._classify_star(hsv, bar_x, bar_y, bar_h, is_enemy=True), 2)

        # 3* gold badge
        gold_bgr = cv2.cvtColor(np.uint8([[[25, 210, 240]]]), cv2.COLOR_HSV2BGR)[0, 0]
        canvas2 = np.full((1600, 900, 3), (40, 120, 40), dtype=np.uint8)
        canvas2[bar_y : bar_y + bar_h, bar_x : bar_x + bar_w] = red_bgr
        canvas2[bar_y : bar_y + 8, bar_x - 30 : bar_x - 22] = gold_bgr
        hsv2 = cv2.cvtColor(canvas2, cv2.COLOR_BGR2HSV)
        self.assertEqual(BoardReader._classify_star(hsv2, bar_x, bar_y, bar_h, is_enemy=True), 3)

    def test_value_swap_ranged_on_row0_pulls_back_immediately(self):
        from core.board_manager import BoardManager
        from core.board_state import DetectedUnit

        class _ValSwapReader:
            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                return [
                    DetectedUnit(x=560, y=958, bar_x=530, bar_y=868, star=1, row=0, col=3),
                    DetectedUnit(x=272, y=958, bar_x=242, bar_y=868, star=2, row=0, col=0),
                ]

            def bench_units_detected(self, _s):
                return [DetectedUnit(x=307, y=1295, bar_x=277, bar_y=1205, star=1, slot_idx=1)]

            def is_hex_empty(self, _s, r, c):
                return (r, c) not in {(0, 3), (0, 0)}

            def identify_unit(self, _s):
                return "magic_archer"

        class _ValSwapADB:
            def __init__(self):
                self.swipes = []

            def tap(self, _x, _y):
                pass

            def swipe(self, x1, y1, x2, y2, duration_ms=0):
                self.swipes.append((x1, y1, x2, y2, duration_ms))

            def screenshot(self):
                return None

        adb = _ValSwapADB()
        bm = BoardManager(_ValSwapReader(), adb)
        st = RunState(
            round_num=1,
            pivoted=True,
            copies={"knight": 2, "magic_archer": 1, "royal_ghost": 1},
            board_map={(0, 3): "royal_ghost", (0, 0): "knight"},
        )
        res = bm.optimize(object(), st, allow_deploy=True, budget=5.0)
        self.assertEqual(res["value_swaps"], 1)
        self.assertGreaterEqual(res["repositions"], 1)
        # magic_archer must NOT remain at row 0 (0,3); it must be pulled back to row 3!
        self.assertNotEqual(st.board_map.get((0, 3)), "magic_archer")
        ma_pos = [pos for pos, name in st.board_map.items() if name == "magic_archer"]
        self.assertEqual(len(ma_pos), 1)
        self.assertGreaterEqual(ma_pos[0][0], 2)

    def test_max_matches_2_stops_after_exactly_two_matches(self):
        import bot as bot_mod
        from unittest.mock import patch

        class _DummyWatchdog:
            def record_frame(self, *_a, **_kw):
                return type("S", (), {"action": "ok", "reason": ""})()

        b = object.__new__(bot_mod.MergeTacticsBot)
        b.watchdog = _DummyWatchdog()
        b._deploy_played = False
        b._deploy_done_elixir = None
        b._last_phase = None
        b._last_deploy_ts = 0.0
        b._last_quest_ts = 0.0
        b._summary_logged = False
        b._pending_round_record = None
        b._orb_taps = []

        # Sequence of phases: deploy (M1) -> lobby/rematch (M1 done) -> deploy (M2) -> lobby/rematch (M2 stop!)
        phases = iter(["deploy", None, "deploy", None, "deploy"])
        b.adb = type("ADB", (), {"screenshot": lambda self: object()})()
        b.game_logic = type(
            "GL",
            (),
            {
                "reader": type(
                    "R",
                    (),
                    {
                        "reward_panel_open": lambda self, s: False,
                        "player_hp": lambda self, s: 10,
                        "quest_icon": lambda self, s: None,
                    },
                )(),
                "phase": lambda self, s: next(phases, None),
                "run_state": RunState(),
                "planner": type("P", (), {"ruler": type("Ru", (), {"id": "royale_king"})(), "board_manager": None})(),
            },
        )()
        b.collect_orbs = lambda s: 0
        b.handle_deploy_phase = lambda s: {"elixir": 0, "reason": "nothing affordable"}
        b.search_match = lambda s: False
        end_calls = []

        def fake_end(_s, stop_on_rematch=False):
            end_calls.append(stop_on_rematch)
            if not stop_on_rematch:
                b._deploy_played = False
                b._deploy_done_elixir = None
                return "rematch"
            return "finished"

        b.handle_end_screen = fake_end

        with patch.object(bot_mod.time, "sleep", lambda _t: None):
            b.run(auto_search=False, max_matches=2)

        # Match 1: stop_on_rematch=False ("rematch" increments matches_done -> 1)
        # Match 2: stop_on_rematch=True  ("finished" increments matches_done -> 2 and breaks!)
        self.assertEqual(end_calls, [False, True])


if __name__ == "__main__":
    unittest.main()
