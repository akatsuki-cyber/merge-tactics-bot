"""Regression tests for Hotfix P4.9 (1v1 speed, bench hygiene, Top-1 unblocks, tall-unit bench drag)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from config.board_layout import BENCH_CELLS, PLAYER_HEX_ROWS
from core.board_manager import BENCH_GRAB_DY, BoardManager
from core.board_state import DetectedUnit, ShopCard
from core.expectimax_planner import ExpectimaxPlanner
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner


class _DummySurrogate:
    ready = True

    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=np.float32)

    def evaluate_boards_vs_meta(self, embs, round_num=1, opp_emb=None):
        n = len(embs)
        if n <= len(self._probs):
            p = self._probs[:n]
        else:
            p = np.concatenate([self._probs, np.full(n - len(self._probs), self._probs[-1], dtype=np.float32)])
        m = np.zeros(n, dtype=np.float32)
        return p, m


class TestP49Top1Fixes(unittest.TestCase):
    def test_m2_r6_r8_frozen_owned_shop_unblocks_with_cycle(self):
        """M2 R6/R7/R8: when all affordable cards are already owned (3* or dead-chase),
        both DeployPlanner and ExpectimaxPlanner cycle the cheapest card instead of freezing."""
        for planner_cls in (DeployPlanner, ExpectimaxPlanner):
            planner = planner_cls(None, None)
            state = RunState()
            state.round_num = 8
            state.current_hp = 1
            state.pivoted = True
            state._alive_count = 2
            state.copies = {
                "archer": 4,
                "bomber": 4,
                "knight": 4,
                "magic_archer": 4,
                "musketeer": 4,
                "valkyrie": 4,
                "golden_knight": 4 if planner_cls is DeployPlanner else 2,
            }
            cards = [
                ShopCard("golden_knight", 5, (250, 1480), is_merge=False),
                ShopCard("valkyrie", 3, (450, 1480), is_merge=False),
                ShopCard("bomber", 2, (650, 1480), is_merge=True),
            ]
            choice, tag = planner.choose_action(cards, elixir=9, state=state)
            self.assertIsNotNone(choice, f"{planner_cls.__name__} froze with 9 elixir in R8 1v1")
            self.assertEqual(tag, "cycle")
            self.assertEqual(choice.name, "bomber")

    def test_board_plan_2star_merge_beats_spear_merge_and_offplan_2star(self):
        """Core board/plan 1*->2* upgrade must beat Spear Goblin merge and random bench 2*."""
        for planner_cls in (DeployPlanner, TurnSearchPlanner, ExpectimaxPlanner):
            planner = planner_cls(None, None)
            state = RunState()
            state.round_num = 4
            state.pivoted = True
            state.copies = {
                "spear_goblin": 1,
                "dark_prince": 1,
                "bomber": 1,
                "musketeer": 2,
                "knight": 2,
            }
            state.board_map = {
                (0, 1): "dark_prince",
                (0, 2): "knight",
                (3, 1): "musketeer",
            }
            cards = [
                ShopCard("spear_goblin", 2, (250, 1480), is_merge=True),
                ShopCard("bomber", 2, (450, 1480), is_merge=True),
                ShopCard("dark_prince", 3, (650, 1480), is_merge=True),
            ]
            choice, tag = planner.choose_action(cards, elixir=6, state=state)
            self.assertEqual(choice.name, "dark_prince", f"{planner_cls.__name__} picked {choice.name}")
            self.assertEqual(tag, "merge")

    def test_no_4star_chase_for_offplan_non_board_tier_c_troop(self):
        """Do not prioritize 4* (copies==7) on an off-board Tier C troop, keep it for core carries."""
        planner = ExpectimaxPlanner(None, None)
        state = RunState()
        state.round_num = 6
        state.pivoted = True
        state.copies = {
            "goblin": 7,
            "dark_prince": 3,
            "musketeer": 4,
            "knight": 4,
            "mega_knight": 2,
            "magic_archer": 2,
        }
        state.board_map = {
            (0, 1): "dark_prince",
            (0, 2): "knight",
            (0, 3): "mega_knight",
            (3, 1): "musketeer",
            (3, 2): "magic_archer",
        }
        cards = [
            ShopCard("goblin", 2, (250, 1480), is_merge=True),
            ShopCard("dark_prince", 3, (450, 1480), is_merge=True),
        ]
        choice, tag = planner.choose_action(cards, elixir=5, state=state)
        self.assertEqual(choice.name, "dark_prince")
        self.assertEqual(tag, "merge")

    def test_pre_tap_full_bench_sells_before_tapping_shop(self):
        """When bench is already 5/5 and buy needs a slot, free a bench slot BEFORE tapping shop."""
        calls = []

        class _Reader:
            perception = None
            image_processor = SimpleNamespace(read_elixir=lambda _s, _r, force=True: 6)

            def phase(self, _s):
                return "deploy"

            def own_units(self, _s):
                return 6

            def player_hp(self, _s):
                return 8

            def elixir(self, _s):
                return 6

            def deploy_time_ratio(self, _s):
                return 0.70

            def shop_cards(self, _s):
                if calls.count("tap_shop") >= 1:
                    return []
                return [ShopCard("princess", 4, (250, 1480), is_merge=False)]

            def occupied_bench_slots(self, _s):
                return [0, 1, 2, 3, 4] if "sold" not in calls else [0, 1, 2, 3]

            def bench_units_detected(self, _s):
                return [
                    DetectedUnit(
                        x=BENCH_CELLS[i][0],
                        y=BENCH_CELLS[i][1],
                        star=1,
                        bar_x=BENCH_CELLS[i][0],
                        bar_y=BENCH_CELLS[i][1] - 80,
                        slot_idx=i,
                    )
                    for i in self.occupied_bench_slots(_s)
                ]

            def board_units(self, _s):
                return [
                    DetectedUnit(
                        x=PLAYER_HEX_ROWS[0][i][0],
                        y=PLAYER_HEX_ROWS[0][i][1],
                        star=2,
                        bar_x=PLAYER_HEX_ROWS[0][i][0],
                        bar_y=PLAYER_HEX_ROWS[0][i][1] - 70,
                        row=0,
                        col=i,
                    )
                    for i in range(5)
                ] + [
                    DetectedUnit(
                        x=PLAYER_HEX_ROWS[3][1][0],
                        y=PLAYER_HEX_ROWS[3][1][1],
                        star=2,
                        bar_x=PLAYER_HEX_ROWS[3][1][0],
                        bar_y=PLAYER_HEX_ROWS[3][1][1] - 70,
                        row=3,
                        col=1,
                    )
                ]

        class _Adb:
            stream_active = False
            control_active = False

            def screenshot(self):
                return "frame"

            def tap(self, x, y):
                calls.append("tap_shop")

            def tap_and_screenshot(self, x, y, wait_s=0.1):
                calls.append("tap_shop")
                return "frame"

        planner = DeployPlanner(reader=_Reader(), adb=_Adb())
        planner.board_manager = None
        planner._sell_bench_unit = MagicMock(side_effect=lambda *a, **kw: (calls.append("sold"), "goblin")[1])
        state = RunState()
        state.round_num = 5
        state.pivoted = True
        state.copies = {
            "knight": 2,
            "musketeer": 2,
            "dark_prince": 2,
            "mega_knight": 2,
            "archer": 2,
            "goblin": 1,
        }
        state.board_map = {(0, 0): "knight", (0, 1): "dark_prince", (0, 2): "mega_knight", (3, 1): "musketeer"}
        planner.play("frame", state, max_buys=1)
        self.assertIn("sold", calls)
        self.assertIn("tap_shop", calls)
        self.assertLess(calls.index("sold"), calls.index("tap_shop"))

    def test_sell_bench_keeps_synergistic_4cost_1star_behind_low_cost_clutter(self):
        """Mega Knight 1* sharing Tank/Warrior synergy with board Knight 2* must NOT be sold before Bomber 1*."""
        swiped_x = []

        class _FakePerception:
            enabled = True

            def perceive_own(self, _s, _r):
                return {
                    "board": [
                        SimpleNamespace(name="knight", star=2, confidence=0.95, source="crop"),
                        SimpleNamespace(name="musketeer", star=2, confidence=0.95, source="crop"),
                    ],
                    "bench": [
                        SimpleNamespace(name="mega_knight", star=1, slot_idx=0, confidence=0.95, source="crop"),
                        SimpleNamespace(name="bomber", star=1, slot_idx=1, confidence=0.95, source="crop"),
                    ],
                }

        class _Reader:
            perception = _FakePerception()
            image_processor = SimpleNamespace(
                read_elixir=lambda _s, _r, force=True: (5 if not swiped_x else 6)
            )

            def phase(self, _s):
                return "deploy"

            def elixir(self, _s):
                return 5 if not swiped_x else 6

            def occupied_bench_slots(self, _s):
                return [0, 1]

            def bench_units_detected(self, _s):
                return [
                    DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=1, bar_x=BENCH_CELLS[0][0], bar_y=1240, slot_idx=0),
                    DetectedUnit(x=BENCH_CELLS[1][0], y=BENCH_CELLS[1][1], star=1, bar_x=BENCH_CELLS[1][0], bar_y=1240, slot_idx=1),
                ]

        class _Adb:
            stream_active = True
            control_active = True

            def screenshot(self):
                return np.zeros((10, 10, 3), dtype=np.uint8)

            def swipe(self, x1, y1, x2, y2, duration_ms=300):
                swiped_x.append(x1)

            def wait_until(self, pred, **_kw):
                f = self.screenshot()
                return f, pred(f)

        planner = DeployPlanner(reader=_Reader(), adb=_Adb())
        state = RunState()
        state.round_num = 4
        state.pivoted = True
        state.copies = {"knight": 2, "musketeer": 2, "mega_knight": 1, "bomber": 1}
        state.board_map = {(0, 1): "knight", (3, 1): "musketeer"}
        sold = planner._sell_bench_unit(
            np.zeros((10, 10, 3), dtype=np.uint8),
            state,
            allow_isolated_plan=True,
            allow_any_1star=True,
        )
        self.assertEqual(sold, "bomber")
        self.assertEqual(swiped_x[0], BENCH_CELLS[1][0])

    def test_board_manager_deploy_uses_canonical_bench_cell_for_tall_units(self):
        """M3 R2/R3 Dark Prince fix: even with tall health bar at y=1140, deploy grabs BENCH_CELLS[slot_idx]."""
        drags = []

        class _Reader:
            perception = None

            def phase(self, _s):
                return "deploy"

            def board_units(self, _s):
                return [
                    DetectedUnit(
                        x=PLAYER_HEX_ROWS[0][2][0],
                        y=PLAYER_HEX_ROWS[0][2][1],
                        star=2,
                        bar_x=PLAYER_HEX_ROWS[0][2][0],
                        bar_y=PLAYER_HEX_ROWS[0][2][1] - 70,
                        row=0,
                        col=2,
                    )
                ]

            def bench_units_detected(self, _s):
                # Tall unit health bar detected high at y=1140!
                return [
                    DetectedUnit(
                        x=BENCH_CELLS[0][0], y=1140, star=2, bar_x=BENCH_CELLS[0][0], bar_y=1140, slot_idx=0
                    )
                ]

            def is_hex_empty(self, _s, r, c):
                return (r, c) != (0, 2)

            def identify_unit(self, _s):
                return "dark_prince"

        class _Adb:
            stream_active = False
            control_active = False

            def screenshot(self):
                return "frame"

            def tap(self, x, y):
                pass

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                drags.append((x1, y1, x2, y2, duration_ms))

        bm = BoardManager(_Reader(), _Adb())
        bm._identify_cell = MagicMock(return_value="dark_prince")
        state = RunState()
        state.round_num = 2
        state.pivoted = True
        state.copies = {"mega_knight": 2, "dark_prince": 2}
        state.board_map = {(0, 2): "mega_knight"}

        acts = bm.optimize("frame", state, allow_deploy=True, budget=3.0)
        self.assertEqual(acts["deploys"], 1)
        bx, by = BENCH_CELLS[0]
        self.assertEqual((drags[0][0], drags[0][1]), (bx, by + BENCH_GRAB_DY))

    def test_board_manager_retries_transient_empty_board_and_uses_fast_1v1_drag(self):
        """M2 R5 empty-board guard re-captures once; 1v1 caps scrcpy drags to 280ms."""
        shots = [0]
        drags = []

        class _Reader:
            perception = None

            def phase(self, _s):
                return "deploy"

            def board_units(self, s):
                if s == "empty_flash":
                    return []
                return [
                    DetectedUnit(
                        x=PLAYER_HEX_ROWS[0][2][0],
                        y=PLAYER_HEX_ROWS[0][2][1],
                        star=2,
                        bar_x=PLAYER_HEX_ROWS[0][2][0],
                        bar_y=PLAYER_HEX_ROWS[0][2][1] - 70,
                        row=0,
                        col=2,
                    )
                ]

            def bench_units_detected(self, _s):
                return [
                    DetectedUnit(
                        x=BENCH_CELLS[0][0], y=1200, star=2, bar_x=BENCH_CELLS[0][0], bar_y=1160, slot_idx=0
                    )
                ]

            def occupied_bench_slots(self, _s):
                return [] if drags else [0]

            def is_hex_empty(self, _s, r, c):
                return (r, c) != (0, 2)

        class _Adb:
            stream_active = True
            control_active = True

            def screenshot(self):
                shots[0] += 1
                return "real_frame"

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                drags.append(duration_ms)

            def wait_until(self, pred, **_kw):
                return "real_frame", True

        bm = BoardManager(_Reader(), _Adb())
        bm._identify_cell = MagicMock(return_value="dark_prince")
        state = RunState()
        state.round_num = 5
        state.pivoted = True
        state._alive_count = 2
        state.copies = {"mega_knight": 2, "dark_prince": 2}
        state.board_map = {(0, 2): "mega_knight"}

        acts = bm.optimize("empty_flash", state, allow_deploy=True, budget=3.0)
        self.assertGreaterEqual(shots[0], 1)
        self.assertEqual(acts["deploys"], 1)
        self.assertEqual(drags[0], 340)

    def test_surrogate_multi_swap_rewards_star_and_synergy_gain_on_modest_dp(self):
        """Structural star/synergy upgrade executes even when surrogate dp is +0.8% (< 2.5%)."""
        drags = []

        class _Adb:
            stream_active = False
            control_active = False

            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                drags.append((x1, y1, x2, y2))

        bm = BoardManager(MagicMock(), _Adb(), surrogate=_DummySurrogate([0.50, 0.508, 0.50, 0.50, 0.50]))
        state = RunState()
        state.round_num = 5
        state.pivoted = True
        state.copies = {"knight": 2, "dark_prince": 2, "musketeer": 2, "goblin": 1, "mega_knight": 2}
        state.board_map = {
            (0, 1): "knight",
            (0, 2): "dark_prince",
            (3, 1): "musketeer",
            (3, 2): "goblin",
        }
        board_units = [
            DetectedUnit(x=PLAYER_HEX_ROWS[0][1][0], y=PLAYER_HEX_ROWS[0][1][1], star=2, bar_x=PLAYER_HEX_ROWS[0][1][0], bar_y=820, row=0, col=1),
            DetectedUnit(x=PLAYER_HEX_ROWS[0][2][0], y=PLAYER_HEX_ROWS[0][2][1], star=2, bar_x=PLAYER_HEX_ROWS[0][2][0], bar_y=820, row=0, col=2),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][1][0], y=PLAYER_HEX_ROWS[3][1][1], star=2, bar_x=PLAYER_HEX_ROWS[3][1][0], bar_y=1110, row=3, col=1),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][2][0], y=PLAYER_HEX_ROWS[3][2][1], star=1, bar_x=PLAYER_HEX_ROWS[3][2][0], bar_y=1110, row=3, col=2),
        ]
        bench_units = [
            DetectedUnit(x=BENCH_CELLS[0][0], y=1145, star=2, bar_x=BENCH_CELLS[0][0], bar_y=1145, slot_idx=0)
        ]
        actions = {"star_swaps": 0, "deploys": 0, "value_swaps": 0, "repositions": 0}
        swapped = bm._surrogate_multi_swap(
            "frame",
            state,
            board_units,
            bench_units,
            set(state.board_map.keys()),
            set(),
            set(),
            {0: "mega_knight"},
            deadline=9e9,
            actions=actions,
            max_swaps=3,
            min_dp_win=0.025,
        )
        self.assertTrue(swapped)
        self.assertEqual(actions["value_swaps"], 1)
        # Verify canonical BENCH_CELLS grab and canonical PLAYER_HEX_ROWS drop!
        self.assertEqual((drags[0][0], drags[0][1]), (BENCH_CELLS[0][0], BENCH_CELLS[0][1] + BENCH_GRAB_DY))
        self.assertEqual((drags[0][2], drags[0][3]), PLAYER_HEX_ROWS[3][2])

    def test_surrogate_strong_hold_disabled_under_scout_threat_high(self):
        """M1 R4 fix: never hold 7 elixir when scout detected threat=HIGH (All-In!)."""
        planner = ExpectimaxPlanner(None, None)
        planner.surrogate = _DummySurrogate([0.96, 0.96, 0.96, 0.96])
        state = RunState()
        state.round_num = 4
        state.current_hp = 6
        state.pivoted = True
        state.scout_threat_high = True
        state.copies = {
            "goblin": 4,
            "bandit": 2,
            "boss_bandit": 1,
            "knight": 1,
            "magic_archer": 1,
            "musketeer": 1,
        }
        cards = [
            ShopCard("witch", 4, (250, 1480)),
            ShopCard("archer", 2, (450, 1480)),
            ShopCard("dart_goblin", 3, (650, 1480)),
        ]
        choice, tag = planner.choose_action(cards, elixir=7, state=state)
        self.assertNotIn("surrogate_strong_hold", str(tag))
        self.assertIsNotNone(choice)

    def test_crowded_bench_never_liquidates_keeper_bought_same_pass(self):
        """M1 R3 dark_prince / M2 R4 bandit fix: never immediately sell a keeper just bought in the same pass."""
        seen_excludes = []

        class _Reader:
            perception = None
            image_processor = SimpleNamespace(read_elixir=lambda _s, _r, force=True: (4 if not seen_excludes else 1))

            def __init__(self):
                self._step = 0

            def phase(self, _s):
                return "deploy"

            def own_units(self, _s):
                return 4

            def player_hp(self, _s):
                return 8

            def deploy_time_ratio(self, _s):
                return 0.70

            def shop_cards(self, _s):
                self._step += 1
                if self._step == 1:
                    return [ShopCard("bandit", 4, (250, 1480))]
                return [ShopCard("golden_knight", 5, (250, 1480))]

            def occupied_bench_slots(self, _s):
                return [0, 1, 2]

            def bench_units_detected(self, _s):
                return []

            def identify_unit(self, _s):
                return None

        class _Adb:
            stream_active = False
            control_active = False

            def screenshot(self):
                return "frame"

            def tap(self, x, y):
                pass

            def tap_and_screenshot(self, x, y, wait_s=0.1):
                return "frame"

        reader = _Reader()
        elix_vals = [4, 1, 1, 1]
        reader.image_processor = SimpleNamespace(
            read_elixir=lambda _s, _r, force=True: elix_vals.pop(0) if elix_vals else 1
        )
        planner = DeployPlanner(reader=reader, adb=_Adb())
        planner.board_manager = None

        def _fake_sell(*_a, **kw):
            seen_excludes.append(set(kw.get("exclude_names") or ()))
            return None

        planner._sell_bench_unit = MagicMock(side_effect=_fake_sell)
        state = RunState()
        state.round_num = 4
        state.pivoted = True
        state.copies = {"boss_bandit": 1, "dark_prince": 2, "knight": 2, "mega_knight": 2}
        planner.play("frame", state, max_buys=2)
        self.assertTrue(seen_excludes, "expected crowded-bench liquidation attempt")
        self.assertIn("bandit", seen_excludes[0])

    def test_no_cards_closes_lingering_unit_panel_before_retry(self):
        """M2 R4 fix: if shop_cards is empty while a troop info panel is open, tap PANEL_CLOSE_TAP."""
        from config.board_layout import PANEL_CLOSE_TAP

        taps = []

        class _Reader:
            perception = None
            image_processor = SimpleNamespace(read_elixir=lambda _s, _r, force=True: 3)

            def phase(self, _s):
                return "deploy"

            def own_units(self, _s):
                return 6

            def player_hp(self, _s):
                return 5

            def shop_cards(self, _s):
                return []

            def identify_unit(self, _s):
                return "golden_knight" if not taps else None

        class _Adb:
            stream_active = False
            control_active = False

            def screenshot(self):
                return "frame"

            def tap(self, x, y):
                taps.append((x, y))

        planner = DeployPlanner(reader=_Reader(), adb=_Adb())
        planner.board_manager = None
        state = RunState()
        state.round_num = 4
        state.pivoted = True
        planner.play("frame", state, max_buys=1)
        self.assertIn(PANEL_CLOSE_TAP, taps)


if __name__ == "__main__":
    unittest.main()
