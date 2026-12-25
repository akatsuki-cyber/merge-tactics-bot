"""Regression tests for P4.12 execution/vision/timing/state-machine overhaul."""

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.board_layout import (
    BENCH_CELLS,
    PANEL_CLOSE_TAP,
    PLAYER_BOARD_BAR_RECT,
    PLAYER_HEX_ROWS,
)
from core.board_manager import BoardManager
from core.board_state import BoardReader, DetectedUnit, ShopCard
from core.state_grounding import reconcile_state_with_perception
from core.strategy import DeployPlanner, RunState


class _DummySurrogate:
    ready = True

    def __init__(self, probs):
        self._probs = np.array(probs, dtype=np.float32)

    def evaluate_boards_vs_meta(self, embs, round_num=5, opp_emb=None):
        n = len(embs)
        if len(self._probs) >= n:
            p = self._probs[:n]
        else:
            p = np.pad(self._probs, (0, n - len(self._probs)), constant_values=self._probs[-1])
        return p, np.zeros(n, dtype=np.float32)


class TestP412ExecutionOverhaul(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. _detect_friendly_bars: accept 49x5px Archer bar
    # ------------------------------------------------------------------
    def test_detect_friendly_bars_accepts_thin_5px_archer_bar(self):
        reader = BoardReader(MagicMock())
        canvas = np.full((1600, 900, 3), (40, 120, 40), dtype=np.uint8)
        cyan_bgr = cv2.cvtColor(np.uint8([[[102, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]

        # Archer (3,2) bar: 49x5 px (area=245) inside PLAYER_BOARD_BAR_RECT
        ax, ay = PLAYER_HEX_ROWS[3][2][0] - 24, PLAYER_HEX_ROWS[3][2][1] - 85
        canvas[ay : ay + 5, ax : ax + 49] = cyan_bgr

        # Noise bars that must still be rejected: too thin (3px) and too narrow (28x5)
        canvas[ay - 60 : ay - 57, ax : ax + 49] = cyan_bgr
        canvas[ay - 120 : ay - 115, ax : ax + 28] = cyan_bgr

        bars = reader._detect_friendly_bars(canvas, PLAYER_BOARD_BAR_RECT)
        self.assertEqual(len(bars), 1)
        gx, gy, w, h, _star = bars[0]
        self.assertEqual((w, h), (49, 5))
        self.assertEqual((gx, gy), (ax, ay))

    # ------------------------------------------------------------------
    # 2. _classify_star: golden halo on 1* bronze badge must NOT spoof 3*
    # ------------------------------------------------------------------
    def test_classify_star_rejects_golden_halo_on_1star_bronze_badge(self):
        bar_x, bar_y, bar_h = 400, 800, 10

        # Contaminated 1*: bronze_tight ~60 px + gold_tight ~75 px -> MUST be 1*
        hsv_halo = np.zeros((1600, 900, 3), dtype=np.uint8)
        # Inside sp_tight = [bar_x-26 : bar_x-2, bar_y-5 : bar_y+12] (24x17)
        hsv_halo[bar_y - 4 : bar_y + 2, bar_x - 24 : bar_x - 14] = (12, 180, 200)  # 60 bronze px
        hsv_halo[bar_y + 2 : bar_y + 7, bar_x - 24 : bar_x - 9] = (25, 210, 240)   # 75 gold px
        self.assertEqual(BoardReader._classify_star(hsv_halo, bar_x, bar_y, bar_h), 1)

        # Real 3* with amber rim (R5_anom_04_deploy_bounce.jpg N[2]: bt=18, gt=103) -> MUST be 3*
        hsv_3s_rim = np.zeros((1600, 900, 3), dtype=np.uint8)
        hsv_3s_rim[bar_y - 3 : bar_y + 7, bar_x - 20 : bar_x - 10] = (25, 210, 240)  # 100 gold px
        hsv_3s_rim[bar_y - 4 : bar_y - 1, bar_x - 26 : bar_x - 20] = (12, 180, 200)  # 18 bronze px
        self.assertEqual(BoardReader._classify_star(hsv_3s_rim, bar_x, bar_y, bar_h), 3)

        # Real 3*: gold_tight ~100 px + bronze_tight ~4 px -> MUST be 3*
        hsv_3s = np.zeros((1600, 900, 3), dtype=np.uint8)
        hsv_3s[bar_y - 3 : bar_y + 7, bar_x - 20 : bar_x - 10] = (25, 210, 240)    # 100 gold px
        hsv_3s[bar_y - 4 : bar_y - 2, bar_x - 24 : bar_x - 22] = (12, 180, 200)    # 4 bronze px
        self.assertEqual(BoardReader._classify_star(hsv_3s, bar_x, bar_y, bar_h), 3)

    # ------------------------------------------------------------------
    # 3a. Suppress board SIFT clicks when ONNX perception is enabled
    # ------------------------------------------------------------------
    def test_no_board_sift_clicks_when_perception_enabled(self):
        taps = []

        class _Perception:
            enabled = True

            def perceive_own(self, _s, _r):
                return {"board": [], "bench": []}

        class _Reader:
            perception = _Perception()
            image_processor = SimpleNamespace(read_elixir=lambda _f, _rect, force=True: 17)

            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                return [
                    DetectedUnit(
                        x=PLAYER_HEX_ROWS[0][1][0],
                        y=PLAYER_HEX_ROWS[0][1][1],
                        star=1,
                        bar_x=PLAYER_HEX_ROWS[0][1][0],
                        bar_y=850,
                        row=0,
                        col=1,
                    ),
                    DetectedUnit(
                        x=PLAYER_HEX_ROWS[3][2][0],
                        y=PLAYER_HEX_ROWS[3][2][1],
                        star=1,
                        bar_x=PLAYER_HEX_ROWS[3][2][0],
                        bar_y=1110,
                        row=3,
                        col=2,
                    ),
                ]

            def bench_units_detected(self, _s):
                return [
                    DetectedUnit(
                        x=BENCH_CELLS[0][0],
                        y=BENCH_CELLS[0][1],
                        star=1,
                        bar_x=BENCH_CELLS[0][0],
                        bar_y=1200,
                        slot_idx=0,
                    )
                ]

            def is_hex_empty(self, _s, r, c):
                return (r, c) not in ((0, 1), (3, 2))

            def deploy_time_ratio(self, _s):
                return 0.50

        class _Adb:
            stream_active = False
            control_active = False

            def tap(self, x, y):
                taps.append((x, y))

            def swipe(self, *args, **kwargs):
                pass

            def screenshot(self):
                return "frame"

        bm = BoardManager(_Reader(), _Adb())
        identified_coords = []

        def _spy_id(x, y):
            identified_coords.append((x, y))
            return "knight"

        bm._identify_cell = _spy_id
        state = RunState(round_num=1, pivoted=True)
        state._board_deploy_full_round = 1
        state.copies = {"knight": 1}

        bm.optimize("frame", state, allow_deploy=True, budget=3.0)
        # Bench probe is allowed, but NO board hex coordinate may be clicked via SIFT!
        board_coords = {PLAYER_HEX_ROWS[0][1], PLAYER_HEX_ROWS[3][2]}
        for pt in identified_coords:
            self.assertNotIn(pt, board_coords)

    # ------------------------------------------------------------------
    # 3b. _identify_cell always closes panel even when SIFT returns None
    # ------------------------------------------------------------------
    def test_identify_cell_always_closes_panel_when_sift_returns_none(self):
        taps = []

        class _Reader:
            def __init__(self, ph="deploy"):
                self._ph = ph

            def phase(self, _s):
                return self._ph

            def identify_unit(self, _s):
                return None

        class _Adb:
            stream_active = True
            control_active = True

            def tap(self, x, y):
                taps.append((x, y))

            def wait_until(self, pred, **_kw):
                pred("frame")
                return "frame", None

        bm = BoardManager(_Reader("deploy"), _Adb())
        res = bm._identify_cell(464, 1188)
        self.assertIsNone(res)
        self.assertEqual(taps, [(464, 1188), PANEL_CLOSE_TAP])

        # Battle phase: must NOT tap PANEL_CLOSE_TAP
        taps.clear()
        bm_battle = BoardManager(_Reader("battle"), _Adb())
        bm_battle._identify_cell(464, 1188)
        self.assertEqual(taps, [(464, 1188)])

    # ------------------------------------------------------------------
    # 3c. state_grounding promotes 2-scan stable unmapped orb unit
    # ------------------------------------------------------------------
    def test_state_grounding_promotes_2scan_stable_unmapped_orb_unit(self):
        state = RunState(round_num=3, pivoted=True)
        state.copies = {"musketeer": 2}
        state.board_map = {(0, 1): "musketeer"}

        archer_u = SimpleNamespace(
            name="archer", row=3, col=2, star=1, confidence=0.68, source="crop", slot_idx=None
        )
        # Scan 1: not promoted yet (prevents 1-frame noise)
        reconcile_state_with_perception(state, {"board": [archer_u], "bench": []})
        self.assertNotIn((3, 2), state.board_map)

        # If a different unit appears on scan 2, reset rather than promote
        knight_u = SimpleNamespace(
            name="knight", row=3, col=2, star=1, confidence=0.67, source="crop", slot_idx=None
        )
        reconcile_state_with_perception(state, {"board": [knight_u], "bench": []})
        self.assertNotIn((3, 2), state.board_map)

        # Two consecutive archer scans -> promoted to board_map
        reconcile_state_with_perception(state, {"board": [archer_u], "bench": []})
        self.assertNotIn((3, 2), state.board_map)
        archer_u2 = SimpleNamespace(
            name="archer", row=3, col=2, star=1, confidence=0.70, source="crop", slot_idx=None
        )
        reconcile_state_with_perception(state, {"board": [archer_u2], "bench": []})
        self.assertEqual(state.board_map.get((3, 2)), "archer")

    # ------------------------------------------------------------------
    # 4. Deploy bounce does NOT poison used_bench_slots -> Step 2 swaps 3*!
    # ------------------------------------------------------------------
    def test_deploy_bounce_does_not_poison_used_bench_slots_and_triggers_step2_swap(self):
        swipes = []
        swapped = [False]

        class _Reader:
            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                musk_star = 3 if swapped[0] else 1
                return [
                    DetectedUnit(x=PLAYER_HEX_ROWS[0][0][0], y=PLAYER_HEX_ROWS[0][0][1], star=2, bar_x=100, bar_y=850, row=0, col=0),
                    DetectedUnit(x=PLAYER_HEX_ROWS[0][2][0], y=PLAYER_HEX_ROWS[0][2][1], star=2, bar_x=400, bar_y=850, row=0, col=2),
                    DetectedUnit(x=PLAYER_HEX_ROWS[1][1][0], y=PLAYER_HEX_ROWS[1][1][1], star=2, bar_x=300, bar_y=930, row=1, col=1),
                    DetectedUnit(x=PLAYER_HEX_ROWS[3][0][0], y=PLAYER_HEX_ROWS[3][0][1], star=musk_star, bar_x=180, bar_y=1110, row=3, col=0),
                ]

            def bench_units_detected(self, _s):
                b_star = 1 if swapped[0] else 3
                return [
                    DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=b_star, bar_x=BENCH_CELLS[0][0], bar_y=1200, slot_idx=0)
                ]

            def occupied_bench_slots(self, _s):
                # Bench slot 0 stays occupied after bounce AND after swap (now holds 1*)
                return [0]

            def is_hex_empty(self, _s, r, c):
                return (r, c) not in ((0, 0), (0, 2), (1, 1), (3, 0))

            def deploy_time_ratio(self, _s):
                return 0.50

        class _Adb:
            stream_active = True
            control_active = True

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                swipes.append((x1, y1, x2, y2, duration_ms))
                # Swap targets hex(3,0); deploy targets an empty hex
                tx, ty = PLAYER_HEX_ROWS[3][0]
                if abs(x2 - tx) <= 20 and abs(y2 - ty) <= 25:
                    swapped[0] = True

            def screenshot(self):
                return "frame"

            def wait_until(self, pred, **_kw):
                res = pred("frame")
                return "frame", res

        bm = BoardManager(_Reader(), _Adb())
        bm._identify_cell = lambda x, y: "musketeer"
        state = RunState(round_num=5, pivoted=True)
        state.copies = {"knight": 2, "valkyrie": 2, "dark_prince": 2, "musketeer": 5}
        state.board_map = {
            (0, 0): "knight",
            (0, 2): "valkyrie",
            (1, 1): "dark_prince",
            (3, 0): "musketeer",
        }

        acts = bm.optimize("frame", state, allow_deploy=True, budget=4.0)
        self.assertEqual(acts["deploys"], 0)
        self.assertEqual(state._board_deploy_full_round, 5)
        self.assertEqual(acts["star_swaps"], 1)
        self.assertTrue(swapped[0])

    # ------------------------------------------------------------------
    # 5. Step 1 anti-duplicate skips bench copy with >= star on board
    # ------------------------------------------------------------------
    def test_step1_deploy_skips_duplicate_when_equal_or_higher_star_on_board(self):
        swipes = []

        class _Reader:
            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                return [
                    DetectedUnit(x=PLAYER_HEX_ROWS[3][0][0], y=PLAYER_HEX_ROWS[3][0][1], star=3, bar_x=180, bar_y=1110, row=3, col=0),
                ]

            def bench_units_detected(self, _s):
                return [
                    DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=1, bar_x=BENCH_CELLS[0][0], bar_y=1200, slot_idx=0),
                    DetectedUnit(x=BENCH_CELLS[1][0], y=BENCH_CELLS[1][1], star=1, bar_x=BENCH_CELLS[1][0], bar_y=1200, slot_idx=1),
                ]

            def occupied_bench_slots(self, _s):
                return [0] if swipes else [0, 1]

            def is_hex_empty(self, _s, r, c):
                return (r, c) != (3, 0)

            def deploy_time_ratio(self, _s):
                return 0.50

        class _Adb:
            stream_active = True
            control_active = True

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                swipes.append((x1, y1, x2, y2))

            def screenshot(self):
                return "frame"

            def wait_until(self, pred, **_kw):
                return "frame", pred("frame")

        bm = BoardManager(_Reader(), _Adb())
        bm._identify_cell = lambda x, _y: "musketeer" if abs(x - BENCH_CELLS[0][0]) < 30 else "knight"
        state = RunState(round_num=1, pivoted=False)
        state.copies = {"musketeer": 5, "knight": 1}
        state.board_map = {(3, 0): "musketeer"}

        acts = bm.optimize("frame", state, allow_deploy=True, budget=3.0)
        self.assertEqual(acts["deploys"], 1)
        # Must have deployed bench[1] (knight), NOT bench[0] (duplicate musketeer 1*)!
        self.assertEqual(len(swipes), 1)
        self.assertAlmostEqual(swipes[0][0], BENCH_CELLS[1][0], delta=5)

    # ------------------------------------------------------------------
    # 6a. Star swap never defaults swapped_ok=True outside verify_cutoff
    # ------------------------------------------------------------------
    def test_star_swap_not_assumed_ok_outside_verify_cutoff(self):
        class _Reader:
            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                return [
                    DetectedUnit(x=PLAYER_HEX_ROWS[0][0][0], y=PLAYER_HEX_ROWS[0][0][1], star=1, bar_x=180, bar_y=850, row=0, col=0),
                ]

            def bench_units_detected(self, _s):
                return [
                    DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=2, bar_x=BENCH_CELLS[0][0], bar_y=1200, slot_idx=0),
                ]

            def is_hex_empty(self, _s, r, c):
                return (r, c) != (0, 0)

        class _Adb:
            stream_active = False
            control_active = False

            def swipe(self, *args, **kwargs):
                pass

            def screenshot(self):
                return "frame"

        bm = BoardManager(_Reader(), _Adb())
        bm._identify_cell = lambda x, y: "knight"
        state = RunState(round_num=1, pivoted=False)
        state._board_deploy_full_round = 1
        state.board_map = {(0, 0): "goblin"}

        # budget=0.2 -> time.time() >= deadline - 0.5 (outside verify_cutoff for 2*)
        acts = bm.optimize("frame", state, allow_deploy=True, budget=0.2)
        self.assertEqual(acts["star_swaps"], 0)
        self.assertEqual(state.board_map[(0, 0)], "goblin")

    # ------------------------------------------------------------------
    # 6b. Cosmetic repositionings blocked when deploy_time_ratio < 0.06
    # ------------------------------------------------------------------
    def test_cosmetic_repositions_blocked_when_deploy_time_ratio_low(self):
        drags = []

        class _Adb:
            stream_active = False
            control_active = False

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                drags.append((x1, y1, x2, y2))

        bm = BoardManager(MagicMock(), _Adb())
        state = RunState(round_num=5, pivoted=True)
        state.scout_intel = {"heavy_side": "left", "backline_side": "right"}
        # Backline ranged on left (danger side) -> would trigger Priority 2b counter-dodge
        state.board_map = {
            (0, 0): "knight",
            (0, 1): "valkyrie",
            (3, 0): "musketeer",
        }
        board_units = [
            DetectedUnit(x=PLAYER_HEX_ROWS[0][0][0], y=PLAYER_HEX_ROWS[0][0][1], star=2, bar_x=0, bar_y=0, row=0, col=0),
            DetectedUnit(x=PLAYER_HEX_ROWS[0][1][0], y=PLAYER_HEX_ROWS[0][1][1], star=2, bar_x=0, bar_y=0, row=0, col=1),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][0][0], y=PLAYER_HEX_ROWS[3][0][1], star=2, bar_x=0, bar_y=0, row=3, col=0),
        ]
        actions = {"star_swaps": 0, "deploys": 0, "value_swaps": 0, "repositions": 0}
        bm._optimize_positioning(
            board_units, set(state.board_map.keys()), state, time.time() + 5.0, actions, t_ratio=0.04
        )
        self.assertEqual(actions["repositions"], 0)
        self.assertEqual(drags, [])

        # With t_ratio=0.25, counter-dodge runs normally
        bm._optimize_positioning(
            board_units, set(state.board_map.keys()), state, time.time() + 5.0, actions, t_ratio=0.25
        )
        self.assertGreaterEqual(actions["repositions"], 1)

    # ------------------------------------------------------------------
    # 6c. _surrogate_multi_swap protects copies==3 and active synergy tier
    # ------------------------------------------------------------------
    def test_surrogate_multi_swap_protects_3copies_and_active_synergy_tier(self):
        drags = []

        class _Adb:
            stream_active = False
            control_active = False

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                drags.append((x1, y1, x2, y2))

        # (a) Board unit with copies==3 (magic_archer) must be locked even at +10% dp
        bm = BoardManager(MagicMock(), _Adb(), surrogate=_DummySurrogate([0.50, 0.60, 0.60, 0.60]))
        state = RunState(round_num=6, pivoted=True)
        state.copies = {"knight": 4, "valkyrie": 4, "magic_archer": 3, "goblin": 2}
        state.board_map = {
            (0, 0): "knight",
            (0, 1): "valkyrie",
            (3, 0): "magic_archer",
        }
        board_units = [
            DetectedUnit(x=PLAYER_HEX_ROWS[0][0][0], y=PLAYER_HEX_ROWS[0][0][1], star=3, bar_x=0, bar_y=0, row=0, col=0),
            DetectedUnit(x=PLAYER_HEX_ROWS[0][1][0], y=PLAYER_HEX_ROWS[0][1][1], star=3, bar_x=0, bar_y=0, row=0, col=1),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][0][0], y=PLAYER_HEX_ROWS[3][0][1], star=2, bar_x=0, bar_y=0, row=3, col=0),
        ]
        bench_units = [
            DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=2, bar_x=0, bar_y=0, slot_idx=0)
        ]
        actions = {"star_swaps": 0, "deploys": 0, "value_swaps": 0, "repositions": 0}
        swapped = bm._surrogate_multi_swap(
            "frame", state, board_units, bench_units, set(state.board_map.keys()),
            set(), set(), {0: "goblin"}, deadline=9e9, actions=actions, max_swaps=3, min_dp_win=0.035,
        )
        self.assertFalse(swapped)
        self.assertEqual(drags, [])

        # (b) Breaking active ranger(4) -> ranger(3) rejected at +3.5% (< +5%), accepted at +6%
        state2 = RunState(round_num=6, pivoted=True)
        # 4 rangers on board: archer, dart_goblin, musketeer, archer_queen
        state2.copies = {
            "archer": 2, "dart_goblin": 4, "musketeer": 4, "archer_queen": 4, "knight": 2
        }
        state2.board_map = {
            (3, 0): "archer",
            (3, 1): "dart_goblin",
            (3, 2): "musketeer",
            (3, 3): "archer_queen",
        }
        board_u2 = [
            DetectedUnit(x=PLAYER_HEX_ROWS[3][0][0], y=PLAYER_HEX_ROWS[3][0][1], star=2, bar_x=0, bar_y=0, row=3, col=0),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][1][0], y=PLAYER_HEX_ROWS[3][1][1], star=3, bar_x=0, bar_y=0, row=3, col=1),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][2][0], y=PLAYER_HEX_ROWS[3][2][1], star=3, bar_x=0, bar_y=0, row=3, col=2),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][3][0], y=PLAYER_HEX_ROWS[3][3][1], star=3, bar_x=0, bar_y=0, row=3, col=3),
        ]
        bench_u2 = [
            DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=2, bar_x=0, bar_y=0, slot_idx=0)
        ]
        bm_low = BoardManager(MagicMock(), _Adb(), surrogate=_DummySurrogate([0.50, 0.535]))
        self.assertFalse(
            bm_low._surrogate_multi_swap(
                "frame", state2, board_u2, bench_u2, set(state2.board_map.keys()),
                set(), set(), {0: "knight"}, deadline=9e9, actions=actions, max_swaps=3, min_dp_win=0.035,
            )
        )
        bm_high = BoardManager(MagicMock(), _Adb(), surrogate=_DummySurrogate([0.50, 0.56]))
        self.assertTrue(
            bm_high._surrogate_multi_swap(
                "frame", state2, board_u2, bench_u2, set(state2.board_map.keys()),
                set(), set(), {0: "knight"}, deadline=9e9, actions=actions, max_swaps=3, min_dp_win=0.035,
            )
        )

    # ------------------------------------------------------------------
    # 7. 0-tap fast-swipe: 300ms in 1v1, vacated-slot & fresh-frame recheck
    # ------------------------------------------------------------------
    def test_0tap_fast_swipe_1v1_duration_and_fresh_frame_recheck(self):
        swipes = []
        taps = []

        class _Perception:
            enabled = True

            def perceive_own(self, _s, _r):
                return {
                    "board": [],
                    "bench": [
                        SimpleNamespace(
                            name="goblin", slot_idx=0, star=1, confidence=0.92, source="crop"
                        )
                    ],
                }

        class _Reader:
            perception = _Perception()
            image_processor = SimpleNamespace(read_elixir=lambda _f, _rect, force=True: 17)

            def phase(self, _s):
                return "deploy"

            def bench_units_detected(self, _s):
                return [
                    DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=1, bar_x=0, bar_y=0, slot_idx=0)
                ]

            def occupied_bench_slots(self, f):
                # On the fresh frame after timeout, slot 0 is vacated!
                return [] if f == "fresh_after_timeout" else [0]

            def elixir(self, f):
                return 17

            def identify_unit(self, _s):
                return None

        class _Adb:
            stream_active = True
            control_active = True

            def swipe(self, x1, y1, x2, y2, duration_ms=300):
                swipes.append(duration_ms)

            def tap(self, x, y):
                taps.append((x, y))

            def wait_until(self, pred, **_kw):
                # Simulate timeout on wait_for_frame
                return "stale_frame", False

            def screenshot(self):
                return "fresh_after_timeout"

        planner = DeployPlanner(_Reader(), _Adb())
        state = RunState(round_num=6, pivoted=True)
        state._alive_count = 2
        state.copies = {"goblin": 1}
        state.pending_sell = {"goblin"}

        sold = planner._sell_bench_unit(
            "initial_frame",
            state,
            allow_any_1star=True,
            empty_slots=set(),
            protected_slots=set(),
        )
        self.assertEqual(sold, "goblin")
        self.assertEqual(swipes, [300])
        self.assertEqual(taps, [])  # Never entered SIFT tap loop!

    # ------------------------------------------------------------------
    # 8. time_budget_for_board does NOT cut shop when board full 2* & rich
    # ------------------------------------------------------------------
    def test_time_budget_for_board_does_not_cut_shop_when_board_full_2star_and_rich(self):
        bought = [False]

        class _Reader:
            def __init__(self, board_star=2):
                self._board_star = board_star
                self.image_processor = SimpleNamespace(
                    read_elixir=lambda _f, _rect, force=True: (11 if bought[0] else 14)
                )

            def phase(self, _s):
                return "deploy"

            def elixir(self, _s):
                return 11 if bought[0] else 14

            def shop_cards(self, _s):
                if bought[0]:
                    return []
                return [
                    ShopCard(name="knight", cost=3, center=(200, 1450), is_merge=False)
                ]

            def deploy_time_ratio(self, _s):
                return 0.10  # < 0.13

            def bench_units_detected(self, _s):
                return [
                    DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=2, bar_x=0, bar_y=0, slot_idx=0)
                ]

            def board_units(self, _s):
                # Full 6/6 board
                return [
                    DetectedUnit(x=100 + i * 50, y=950, star=self._board_star, bar_x=0, bar_y=0, row=0, col=i % 5)
                    for i in range(6)
                ]

            def occupied_bench_slots(self, _s):
                return [0]

            def is_shop_frozen(self, _s):
                return False

            def player_hp(self, _s):
                return 8

            def all_player_hps(self, _s):
                return {0: 8, 1: 6}

            def active_modifier(self, _s):
                return None

            def own_units(self, _s):
                return 7

            def bench_count(self, _s):
                return 1

        class _Adb:
            stream_active = False
            control_active = False

            def screenshot(self):
                return "frame"

            def tap(self, x, y):
                bought[0] = True

            def tap_and_screenshot(self, x, y, wait_s=0.0):
                bought[0] = True
                return "frame"

        # Case A: Full 6/6 board of 2*, bench 2*, elixir=14, t_ratio=0.10 -> MUST NOT cut!
        planner = DeployPlanner(_Reader(board_star=2), _Adb())
        planner.board_manager = None
        planner.choose_action = lambda cards, elx, st: (cards[0], "plan_new") if cards else (None, "done")
        state = RunState(round_num=7, pivoted=True)
        state.copies = {"knight": 1}
        summary = planner.play("frame", state, dry_run=False)
        self.assertTrue(bought[0])
        self.assertEqual(summary["bought"], ["knight"])

        # Case B: Board has 1* (min_board_star=1 < max_bench_star=2) -> MUST cut for board swap!
        bought[0] = False
        planner2 = DeployPlanner(_Reader(board_star=1), _Adb())
        planner2.board_manager = None
        planner2.choose_action = lambda cards, elx, st: (cards[0], "plan_new") if cards else (None, "done")
        state2 = RunState(round_num=7, pivoted=True)
        state2.copies = {"knight": 1}
        summary2 = planner2.play("frame", state2, dry_run=False)
        self.assertFalse(bought[0])
        self.assertEqual(summary2["reason"], "time_budget_for_board")

    # ------------------------------------------------------------------
    # 9. Step 1 3* bounce with multiple bench units breaks immediately to Step 2
    # ------------------------------------------------------------------
    def test_step1_3star_bounce_breaks_immediately_to_step2_without_wasting_bench_drags(self):
        swipes = []
        swapped = [False]

        class _Reader:
            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                musk_star = 3 if swapped[0] else 1
                return [
                    DetectedUnit(x=PLAYER_HEX_ROWS[0][0][0], y=PLAYER_HEX_ROWS[0][0][1], star=2, bar_x=100, bar_y=850, row=0, col=0),
                    DetectedUnit(x=PLAYER_HEX_ROWS[0][2][0], y=PLAYER_HEX_ROWS[0][2][1], star=2, bar_x=400, bar_y=850, row=0, col=2),
                    DetectedUnit(x=PLAYER_HEX_ROWS[1][1][0], y=PLAYER_HEX_ROWS[1][1][1], star=2, bar_x=300, bar_y=930, row=1, col=1),
                    DetectedUnit(x=PLAYER_HEX_ROWS[3][0][0], y=PLAYER_HEX_ROWS[3][0][1], star=musk_star, bar_x=180, bar_y=1110, row=3, col=0),
                ]

            def bench_units_detected(self, _s):
                b0_star = 1 if swapped[0] else 3
                return [
                    DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=b0_star, bar_x=BENCH_CELLS[0][0], bar_y=1200, slot_idx=0),
                    DetectedUnit(x=BENCH_CELLS[1][0], y=BENCH_CELLS[1][1], star=1, bar_x=BENCH_CELLS[1][0], bar_y=1200, slot_idx=1),
                    DetectedUnit(x=BENCH_CELLS[2][0], y=BENCH_CELLS[2][1], star=1, bar_x=BENCH_CELLS[2][0], bar_y=1200, slot_idx=2),
                ]

            def occupied_bench_slots(self, _s):
                return [0, 1, 2]

            def is_hex_empty(self, _s, r, c):
                return (r, c) not in ((0, 0), (0, 2), (1, 1), (3, 0))

            def deploy_time_ratio(self, _s):
                return 0.50

        class _Adb:
            stream_active = True
            control_active = True

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                swipes.append((x1, y1, x2, y2, duration_ms))
                tx, ty = PLAYER_HEX_ROWS[3][0]
                if abs(x2 - tx) <= 20 and abs(y2 - ty) <= 25:
                    swapped[0] = True

            def screenshot(self):
                return "frame"

            def wait_until(self, pred, **_kw):
                return "frame", pred("frame")

        bm = BoardManager(_Reader(), _Adb())
        bm._identify_cell = lambda x, _y: (
            "musketeer" if abs(x - BENCH_CELLS[0][0]) < 30 else (
                "goblin" if abs(x - BENCH_CELLS[1][0]) < 30 else "archer"
            )
        )
        state = RunState(round_num=5, pivoted=True)
        state.copies = {
            "knight": 2, "valkyrie": 2, "dark_prince": 2,
            "musketeer": 5, "goblin": 1, "archer": 1,
        }
        state.board_map = {
            (0, 0): "knight",
            (0, 2): "valkyrie",
            (1, 1): "dark_prince",
            (3, 0): "musketeer",
        }

        acts = bm.optimize("frame", state, allow_deploy=True, budget=4.0)
        self.assertEqual(acts["deploys"], 0)
        self.assertEqual(state._board_deploy_full_round, 5)
        self.assertEqual(acts["star_swaps"], 1)
        self.assertTrue(swapped[0])
        # Step 1 must break immediately after bench[0] (3*) bounces: only bench[0]
        # is dragged before the Step 2 star swap onto hex(3,0) (never bench[1]/bench[2])!
        tx, ty = PLAYER_HEX_ROWS[3][0]
        swap_idx = next(
            i for i, (_sx, _sy, dx, dy, _dur) in enumerate(swipes)
            if abs(dx - tx) <= 20 and abs(dy - ty) <= 25
        )
        self.assertEqual(swap_idx, 2)  # initial deploy + 580ms retry on bench[0], then Step 2 swap
        for sx, _sy, _dx, _dy, _dur in swipes[: swap_idx + 1]:
            self.assertAlmostEqual(sx, BENCH_CELLS[0][0], delta=15)

    # ------------------------------------------------------------------
    # 10. Perception active + unmapped dummy only probes 1* board units
    # ------------------------------------------------------------------
    def test_dummy_probe_with_perception_active_skips_2star_and_3star_board_units(self):
        probed = []

        class _Perception:
            enabled = True

        class _Reader:
            perception = _Perception()

            def phase(self, _s):
                return "deploy"

        class _Adb:
            stream_active = False
            control_active = False

            def screenshot(self):
                return "frame"

            def swipe(self, *args, **kwargs):
                pass

        bm = BoardManager(_Reader(), _Adb())
        bm._identify_cell = lambda x, y: (probed.append((x, y)), None)[1]
        state = RunState(round_num=5, pivoted=True)
        state.num_dummies = 1
        state.board_map = {}

        u3 = DetectedUnit(x=PLAYER_HEX_ROWS[0][0][0], y=PLAYER_HEX_ROWS[0][0][1], star=3, bar_x=0, bar_y=0, row=0, col=0)
        u2 = DetectedUnit(x=PLAYER_HEX_ROWS[0][1][0], y=PLAYER_HEX_ROWS[0][1][1], star=2, bar_x=0, bar_y=0, row=0, col=1)
        u1 = DetectedUnit(x=PLAYER_HEX_ROWS[3][2][0], y=PLAYER_HEX_ROWS[3][2][1], star=1, bar_x=0, bar_y=0, row=3, col=2)
        actions = {"star_swaps": 0, "deploys": 0, "value_swaps": 0, "repositions": 0}
        bm._optimize_positioning(
            [u3, u2, u1], {(0, 0), (0, 1), (3, 2)}, state, time.time() + 5.0, actions, t_ratio=0.5
        )
        self.assertEqual(probed, [PLAYER_HEX_ROWS[3][2]])
        # Tagged as trait_dummy (and repositioned to row 0 frontline tank)
        self.assertIn("trait_dummy", state.board_map.values())

    def test_anti_assassin_role_order_no_star_map_name_error(self):
        """BRD-07 regression: anti_assassin back_protector selection uses `stars`, never `star_map`."""
        from core.placement_solver import _assign_role_order

        layout = _assign_role_order(
            ["mega_knight", "bandit", "firecracker", "musketeer"],
            {"mega_knight": 2, "bandit": 2, "firecracker": 2, "musketeer": 2},
            {"enemy_units": [{"name": "goblin", "row": 0, "col": 2, "star": 2}]},
            "anti_assassin",
        )
        self.assertEqual(len(layout), 4)

    def test_selling_equipment_bearer_requeues_item_to_pending_items(self):
        """EQP-02 regression: selling a troop carrying an equipment re-queues it for re-equip."""
        state = RunState(round_num=5, pivoted=True)
        state.copies = {"boss_bandit": 2, "musketeer": 4}
        state.equipped_items = [("equipment_sword", "boss_bandit")]
        state.sold("boss_bandit", sold_star=2)
        self.assertEqual(state.pending_items, ["equipment_sword"])
        self.assertEqual(state.equipped_items, [])

    def test_state_grounding_blocks_unowned_3star_2scan_promotion(self):
        """VIS-01 regression: 2-scan promotion must NEVER label a real 3* with an unowned troop."""
        from core.yolo_vision import PerceivedUnit

        state = RunState(round_num=5, pivoted=True, modifier="invita_la_casa")
        state.copies = {"bandit": 4, "musketeer": 2}
        state.board_map = {}
        perceived = {
            "board": [
                PerceivedUnit(
                    name="executioner",
                    star=3,
                    confidence=0.75,
                    zone="board",
                    x=560,
                    y=1188,
                    row=3,
                    col=3,
                    source="crop",
                )
            ],
            "bench": [],
        }
        reconcile_state_with_perception(state, perceived, total_board_detected=1, total_bench_detected=0)
        reconcile_state_with_perception(state, perceived, total_board_detected=1, total_bench_detected=0)
        self.assertNotIn((3, 3), state.board_map)


if __name__ == "__main__":
    unittest.main()
