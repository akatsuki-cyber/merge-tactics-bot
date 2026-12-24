"""Regression & integration tests for overnight winning upgrades (Tasks #1, #3, #6, #7)."""

import random
import unittest
from types import SimpleNamespace

import numpy as np

from core.async_runner import AsyncDecisionRunner
from core.board_manager import BoardManager
from core.board_state import DetectedUnit, ShopCard
from core.state_grounding import reconcile_state_with_perception
from core.strategy import DeployPlanner, RunState
from core.yolo_vision import PerceivedUnit
from sim.tournament_lab import simulate_battle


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


class _FakeSurrogate:
    """Deterministic surrogate favoring a 2-unit Clan/Ranger pivot (archer + valkyrie)."""

    ready = True

    def evaluate_boards_vs_meta(self, embs, round_num=4, opp_emb=None):
        from core.combat_surrogate import TEAM_BASE_DIM, _TROOP_IDX

        idx_arch = TEAM_BASE_DIM + _TROOP_IDX["archer"]
        idx_valk = TEAM_BASE_DIM + _TROOP_IDX["valkyrie"]
        idx_knight = TEAM_BASE_DIM + _TROOP_IDX["knight"]
        p = np.full(len(embs), 0.45, dtype=np.float32)
        m = np.zeros(len(embs), dtype=np.float32)
        for i in range(len(embs)):
            has_a = embs[i, idx_arch] > 0.0
            has_v = embs[i, idx_valk] > 0.0
            has_k = embs[i, idx_knight] > 0.0
            if has_a and has_v and has_k:
                p[i] = 0.78  # Huge non-linear 2-unit pivot spike!
                m[i] = 2.5
            elif (has_a or has_v) and has_k:
                p[i] = 0.46  # Single swap barely moves needle
                m[i] = 0.1
        return p, m


class TestP44WinningUpgrades(unittest.TestCase):
    def test_surrogate_multi_swap_executes_2unit_pivot_and_protects_3star(self):
        board_4 = [
            DetectedUnit(x=240, y=890, star=3, bar_x=220, bar_y=820, row=0, col=1),  # knight 3* (LOCKED)
            DetectedUnit(x=440, y=890, star=2, bar_x=420, bar_y=820, row=0, col=2),  # musketeer 2*
            DetectedUnit(x=340, y=1040, star=1, bar_x=320, bar_y=970, row=1, col=1),  # goblin 1*
            DetectedUnit(x=540, y=1188, star=1, bar_x=520, bar_y=1110, row=3, col=3),  # bandit 1*
        ]
        bench_2 = [
            DetectedUnit(x=150, y=1280, star=1, bar_x=130, bar_y=1200, slot_idx=0),  # archer 1*
            DetectedUnit(x=250, y=1280, star=1, bar_x=230, bar_y=1200, slot_idx=1),  # valkyrie 1*
        ]

        class _MultiSwapReader:
            def phase(self, s):
                return "deploy"

            def board_units(self, s):
                return list(board_4)

            def bench_units_detected(self, s):
                return list(bench_2)

            def is_hex_empty(self, s, r, c):
                return (r, c) not in {(0, 1), (0, 2), (1, 1), (3, 3)}

            def identify_unit(self, s):
                return None

        adb = _StubADB()
        runner = AsyncDecisionRunner()
        try:
            bm = BoardManager(_MultiSwapReader(), adb, surrogate=_FakeSurrogate(), async_runner=runner)
            st = RunState(round_num=3, pivoted=True)
            st.copies = {
                "knight": 4,
                "musketeer": 2,
                "goblin": 1,
                "bandit": 1,
                "archer": 1,
                "valkyrie": 1,
            }
            st.board_map = {
                (0, 1): "knight",
                (0, 2): "musketeer",
                (1, 1): "goblin",
                (3, 3): "bandit",
            }
            # Inject bench cache via perception mock
            bm.reader.perception = SimpleNamespace(
                enabled=True,
                perceive_own=lambda s, r: {
                    "board": [
                        PerceivedUnit("knight", 3, 0.95, "board", 240, 890, row=0, col=1),
                        PerceivedUnit("musketeer", 2, 0.95, "board", 440, 890, row=0, col=2),
                        PerceivedUnit("goblin", 1, 0.95, "board", 340, 1040, row=1, col=1),
                        PerceivedUnit("bandit", 1, 0.95, "board", 540, 1188, row=3, col=3),
                    ],
                    "bench": [
                        PerceivedUnit("archer", 1, 0.95, "bench", 150, 1280, slot_idx=0),
                        PerceivedUnit("valkyrie", 1, 0.95, "bench", 250, 1280, slot_idx=1),
                    ],
                },
            )

            actions = bm.optimize("frame", st, allow_deploy=True, budget=4.0)
            self.assertEqual(actions["value_swaps"], 2)
            self.assertEqual(st.board_map[(0, 1)], "knight")  # 3* strictly protected!
            self.assertIn("archer", st.board_map.values())
            self.assertIn("valkyrie", st.board_map.values())
            # Role-matched: ranged archer takes row 3 hex (3,3), front valkyrie took (1,1)
            # and Step 4 frontline positioning may advance it further to row 0!
            self.assertEqual(st.board_map[(3, 3)], "archer")
            valk_rows = [r for (r, _), nm in st.board_map.items() if nm == "valkyrie"]
            self.assertEqual(len(valk_rows), 1)
            self.assertLessEqual(valk_rows[0], 1)
        finally:
            runner.close()

    def test_pandora_slot_level_grounding_in_partial_coverage(self):
        st = RunState(round_num=4, pivoted=True)
        st.modifier = "el_banco_de_pandora"
        st.copies = {"knight": 2, "musketeer": 2, "archer": 2, "pekka": 1}

        # Round 4a: bench[4] is confidently pekka (coverage 3/4 = 75% < 90% partial!)
        p1 = {
            "board": [
                PerceivedUnit("knight", 2, 0.95, "board", 240, 890, row=0, col=1),
                PerceivedUnit("musketeer", 2, 0.95, "board", 440, 1188, row=3, col=2),
            ],
            "bench": [
                PerceivedUnit("pekka", 1, 0.95, "bench", 550, 1280, slot_idx=4),
            ],
        }
        reconcile_state_with_perception(st, p1, total_board_detected=3, total_bench_detected=1)
        self.assertEqual(st.copies["pekka"], 1)

        # Round 5: Pandora mutates bench[4] pekka -> mini_pekka while 1 board unit is still <0.72!
        p2 = {
            "board": [
                PerceivedUnit("knight", 2, 0.95, "board", 240, 890, row=0, col=1),
                PerceivedUnit("musketeer", 2, 0.95, "board", 440, 1188, row=3, col=2),
            ],
            "bench": [
                PerceivedUnit("mini_pekka", 1, 0.95, "bench", 550, 1280, slot_idx=4),
            ],
        }
        res = reconcile_state_with_perception(st, p2, total_board_detected=3, total_bench_detected=1)
        self.assertEqual(res["mode"], "partial")
        self.assertNotIn("pekka", st.copies)
        self.assertEqual(st.copies["mini_pekka"], 1)
        # Unrecognized board unit (`archer`) is safely preserved!
        self.assertEqual(st.copies["archer"], 2)

    def test_ultimo_esfuerzo_doubles_last_survivor_damage_and_is_symmetric(self):
        empty_mods = {"equipments": [], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}
        # 1. Symmetry check: identical teams win ~50/50
        wins_a = 0
        for s in range(200):
            w, _, _, _, _, _ = simulate_battle(
                [("knight", 2), ("musketeer", 2)],
                empty_mods, "royale_king", 0,
                [("knight", 2), ("musketeer", 2)],
                empty_mods, "royale_king", 0,
                random.Random(s),
                match_modifier="ultimo_esfuerzo",
            )
            if w == "A":
                wins_a += 1
        self.assertGreater(wins_a, 75)
        self.assertLess(wins_a, 125)

        # 2. Mechanics check: 1 solo 2* pekka vs (knight 2* + valkyrie 2*)
        #    loses under `"none"` but dominates under `ultimo_esfuerzo` (+100% dmg from tick 0!).
        solo_wins_std = 0
        solo_wins_ult = 0
        for s in range(100):
            w1, _, _, _, _, _ = simulate_battle(
                [("pekka", 2)], empty_mods, "royale_king", 0,
                [("knight", 2), ("valkyrie", 2)], empty_mods, "royale_king", 0,
                random.Random(1000 + s),
                match_modifier="none",
            )
            w2, _, _, _, _, _ = simulate_battle(
                [("pekka", 2)], empty_mods, "royale_king", 0,
                [("knight", 2), ("valkyrie", 2)], empty_mods, "royale_king", 0,
                random.Random(1000 + s),
                match_modifier="ultimo_esfuerzo",
            )
            solo_wins_std += int(w1 == "A")
            solo_wins_ult += int(w2 == "A")
        self.assertGreater(solo_wins_ult, solo_wins_std + 30)

    def test_async_runner_overlaps_fast_swipe_shop_read(self):
        calls = {"shop_reads": 0}

        class _FastSwipeReader:
            def __init__(self):
                self.image_processor = SimpleNamespace(
                    read_elixir=lambda s, r, force=True: s["elixir"],
                    find_template=lambda *a, **k: None,
                )

            def phase(self, s):
                return "deploy"

            def own_units(self, s):
                return 2

            def occupied_bench_slots(self, s):
                return s["bench"]

            def bench_units_detected(self, s):
                return []

            def deploy_time_ratio(self, s):
                return 0.70

            def shop_cards(self, s):
                calls["shop_reads"] += 1
                return s["shop"]

            def player_hp(self, s):
                return 8

            def next_opponent_ruler(self, s):
                return None

        class _FastSwipeADB:
            stream_active = False
            control_active = False

            def __init__(self):
                self.step = 0

            def tap_and_screenshot(self, x, y, wait_s=0.14):
                # Buy bomber (cost 2) -> elixir 4->2, lands on bench[0], shop has 3 unaffordable 5-costs
                self.step = 1
                unaff = [
                    ShopCard("boss_bandit", 5, (260, 1460)),
                    ShopCard("skeleton_king", 5, (450, 1460)),
                    ShopCard("golden_knight", 5, (640, 1460)),
                ]
                return {"elixir": 2, "bench": [0], "shop": unaff}

            def swipe_and_screenshot(self, x1, y1, x2, y2, duration_ms=280, wait_s=0.18):
                # Sell bomber -> elixir 2 -> 3 (still < 5, unaffordable!), same 3-card shop!
                self.step = 2
                unaff = [
                    ShopCard("boss_bandit", 5, (260, 1460)),
                    ShopCard("skeleton_king", 5, (450, 1460)),
                    ShopCard("golden_knight", 5, (640, 1460)),
                ]
                return {"elixir": 3, "bench": [], "shop": unaff}

            def screenshot(self):
                unaff = [
                    ShopCard("boss_bandit", 5, (260, 1460)),
                    ShopCard("skeleton_king", 5, (450, 1460)),
                    ShopCard("golden_knight", 5, (640, 1460)),
                ]
                return {"elixir": 3, "bench": [], "shop": unaff}

        runner = AsyncDecisionRunner()
        try:
            planner = DeployPlanner(_FastSwipeReader(), _FastSwipeADB())
            planner.async_runner = runner
            planner.board_manager = None
            st = RunState(round_num=5, pivoted=True)
            st.current_hp = 3  # All-In so cycle triggers immediate fast-swipe cashout
            st.copies = {
                "archer": 2, "knight": 2, "musketeer": 2,
                "valkyrie": 2, "firecracker": 2, "dart_goblin": 2,
            }
            init_screen = {
                "elixir": 4,
                "bench": [],
                "shop": [ShopCard("bomber", 2, (260, 1460))],
            }
            summary = planner.play(init_screen, st, max_buys=2)
            self.assertIn("bomber", summary["bought"])
            self.assertIn("bomber", summary["sold"])
            # shop_cards was prefetched during the fast-swipe animation (only 2 reads total,
            # not 3, and the prefetched shop was reused on iteration 2!)
            self.assertEqual(calls["shop_reads"], 2)
        finally:
            runner.close()

    def test_row3_star_swap_centered_drop_retry_and_phase_end_safety(self):
        from config.board_layout import BENCH_CELLS, PLAYER_HEX_ROWS

        hx3, hy3 = PLAYER_HEX_ROWS[3][2]
        bx0, by0 = BENCH_CELLS[0]

        # 1) Row 3 attempt 1 drops centered at hy3 (1188, NOT 1204); if occluded bar
        #    while bench still holds 2*, it must NOT false-positive, then retries from
        #    plank center (bx0, by0) and succeeds!
        step = {"drag": 0}

        class _Row3ADB(_StubADB):
            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                super().swipe(x1, y1, x2, y2, duration_ms)
                step["drag"] += 1

        class _Row3Reader:
            def phase(self, s):
                return "deploy"

            def board_units(self, s):
                if step["drag"] == 0:
                    return [
                        DetectedUnit(x=272, y=958, star=2, bar_x=242, bar_y=830, row=0, col=0),
                        DetectedUnit(x=hx3, y=hy3, star=1, bar_x=402, bar_y=1030, row=3, col=2),
                    ]
                if step["drag"] == 1:
                    # Target bar momentarily missing after failed drag 1, bench STILL 2*!
                    return [DetectedUnit(x=272, y=958, star=2, bar_x=242, bar_y=830, row=0, col=0)]
                return [
                    DetectedUnit(x=272, y=958, star=2, bar_x=242, bar_y=830, row=0, col=0),
                    DetectedUnit(x=hx3, y=hy3, star=2, bar_x=402, bar_y=1030, row=3, col=2),
                ]

            def bench_units_detected(self, s):
                if step["drag"] < 2:
                    return [DetectedUnit(x=bx0, y=by0, star=2, bar_x=bx0 - 20, bar_y=by0 - 80, slot_idx=0)]
                return [DetectedUnit(x=bx0, y=by0, star=1, bar_x=bx0 - 20, bar_y=by0 - 80, slot_idx=0)]

            def is_hex_empty(self, s, r, c):
                return (r, c) not in {(0, 0), (3, 2)}

            def identify_unit(self, s):
                return "musketeer"

        adb = _Row3ADB()
        bm = BoardManager(_Row3Reader(), adb)
        st = RunState(round_num=1, pivoted=True, copies={"knight": 2, "musketeer": 2})
        st.board_map = {(0, 0): "knight"}
        res = bm.optimize("frame", st, allow_deploy=True, budget=4.0)
        self.assertEqual(res["star_swaps"], 1)
        self.assertGreaterEqual(len(adb.swipes), 2)
        # Attempt 1 dropped centered on Row 3 (hy3=1188), retry grabbed at plank center by0 (1295)
        self.assertEqual((adb.swipes[0][2], adb.swipes[0][3]), (hx3, hy3))
        self.assertEqual((adb.swipes[1][0], adb.swipes[1][1]), (bx0, by0))
        self.assertIn("musketeer", st.board_map.values())

        # 2) If battle starts mid-swap, board_map must NOT be corrupted!
        phase_state = {"p": "deploy"}

        class _BattleADB(_StubADB):
            def swipe(self, x1, y1, x2, y2, duration_ms=520):
                super().swipe(x1, y1, x2, y2, duration_ms)
                phase_state["p"] = "battle"

        class _BattleReader(_Row3Reader):
            def phase(self, s):
                return phase_state["p"]

            def board_units(self, s):
                return [
                    DetectedUnit(x=272, y=958, star=2, bar_x=242, bar_y=830, row=0, col=0),
                    DetectedUnit(x=hx3, y=hy3, star=1, bar_x=402, bar_y=1030, row=3, col=2),
                ]

            def bench_units_detected(self, s):
                return [DetectedUnit(x=bx0, y=by0, star=2, bar_x=bx0 - 20, bar_y=by0 - 80, slot_idx=0)]

        st2 = RunState(round_num=1, pivoted=True, copies={"knight": 2, "musketeer": 2, "goblin": 1})
        st2.board_map = {(0, 0): "knight", (3, 2): "goblin"}
        res2 = BoardManager(_BattleReader(), _BattleADB()).optimize("frame", st2, allow_deploy=True, budget=4.0)
        self.assertEqual(res2["star_swaps"], 0)
        self.assertEqual(st2.board_map[(3, 2)], "goblin")

    def test_surrogate_multi_swap_handles_double_dups_dummy_and_bench_star_dedup(self):
        # Board has 2 duplicate pairs (goblin x2, bandit x2) + 1 trait_dummy, and bench has
        # a 2* valkyrie on slot 0 PLUS a 1* valkyrie on slot 1 (3 copies total).
        # Surrogate must: (a) not abort due to trait_dummy, (b) evict one duplicate cleanly,
        # (c) swap from the 2* bench[0] slot, never the 1* bench[1] slot!
        board_5 = [
            DetectedUnit(x=272, y=958, star=2, bar_x=242, bar_y=830, row=0, col=0),  # goblin 2*
            DetectedUnit(x=368, y=958, star=1, bar_x=338, bar_y=830, row=0, col=1),  # goblin 1* (dup)
            DetectedUnit(x=464, y=958, star=2, bar_x=434, bar_y=830, row=0, col=2),  # bandit 2*
            DetectedUnit(x=560, y=958, star=1, bar_x=530, bar_y=830, row=0, col=3),  # bandit 1* (dup)
            DetectedUnit(x=656, y=958, star=1, bar_x=626, bar_y=830, row=0, col=4),  # trait_dummy
        ]
        bench_2 = [
            DetectedUnit(x=214, y=1295, star=2, bar_x=184, bar_y=1215, slot_idx=0),  # valkyrie 2*
            DetectedUnit(x=307, y=1295, star=1, bar_x=277, bar_y=1215, slot_idx=1),  # valkyrie 1*
        ]

        class _AlwaysImproveSurrogate:
            ready = True

            def __init__(self):
                self.seen_opp_emb = []

            def evaluate_boards_vs_meta(self, embs, round_num=4, opp_emb=None):
                self.seen_opp_emb.append(opp_emb)
                p = np.full(len(embs), 0.70, dtype=np.float32)
                p[0] = 0.40
                return p, np.zeros(len(embs), dtype=np.float32)

        class _Reader:
            def phase(self, s):
                return "deploy"

            def board_units(self, s):
                return list(board_5)

            def bench_units_detected(self, s):
                return list(bench_2)

            def is_hex_empty(self, s, r, c):
                return r > 0

            def identify_unit(self, s):
                return None

        surr = _AlwaysImproveSurrogate()
        adb = _StubADB()
        bm = BoardManager(_Reader(), adb, surrogate=surr)
        st = RunState(round_num=4, pivoted=True, num_dummies=1)
        st.copies = {"goblin": 3, "bandit": 3, "valkyrie": 3}
        st.board_map = {
            (0, 0): "goblin",
            (0, 1): "goblin",
            (0, 2): "bandit",
            (0, 3): "bandit",
            (0, 4): "trait_dummy",
        }
        # Partial scout (only 2 of 6 enemy units named) -> must NOT pass partial opp_emb!
        st.scout_intel = {
            "enemy_count": 6,
            "enemy_units": [
                {"name": "goblin", "row": 0, "col": 1, "star": 3},
                {"name": "archer", "row": 3, "col": 2, "star": 2},
            ],
        }
        actions = {"star_swaps": 0, "deploys": 0, "value_swaps": 0, "repositions": 0}
        swapped = bm._surrogate_multi_swap(
            "frame",
            st,
            board_5,
            bench_2,
            {(0, i) for i in range(5)},
            set(),
            set(),
            {0: "valkyrie", 1: "valkyrie"},
            deadline=9999999999.0,
            actions=actions,
        )
        self.assertTrue(swapped)
        self.assertEqual(actions["value_swaps"], 1)
        self.assertEqual(st.board_map[(0, 4)], "trait_dummy")
        # Must have dragged from bench[0] (2* at x=214), NOT bench[1] (1* at x=307)!
        self.assertEqual(adb.swipes[0][0], 214)
        # Partial 2/6 scout must fall back to meta bank (opp_emb is None)
        self.assertEqual(surr.seen_opp_emb, [None])

    def test_placement_solver_sim_partial_scout_fallback_and_duplicate_enemy_stars(self):
        from core.placement_solver import solve_placement_sim

        # 1) Partial scout (2 named out of 6 enemy_count) -> falls back to geometric mode
        partial_intel = {
            "heavy_side": "left",
            "backline_side": "right",
            "enemy_count": 6,
            "enemy_units": [
                {"name": "goblin", "row": 0, "col": 1, "star": 3},
                {"name": "archer", "row": 3, "col": 4, "star": 2},
            ],
        }
        res_geo = solve_placement_sim(
            ["knight", "musketeer", "archer"],
            stars={"knight": 2, "musketeer": 2, "archer": 2},
            scout_intel=partial_intel,
            current_map={(0, 2): "knight", (3, 0): "musketeer", (3, 4): "archer"},
        )
        self.assertEqual(res_geo["mode"], "geometric")

        # 2) Full scout with duplicate enemy troop at different stars (goblin 3* + goblin 1*)
        full_intel = {
            "heavy_side": "left",
            "backline_side": "left",
            "enemy_count": 2,
            "enemy_units": [
                {"name": "goblin", "row": 0, "col": 0, "star": 3},
                {"name": "goblin", "row": 1, "col": 1, "star": 1},
            ],
        }
        cur = {(0, 0): "musketeer", (3, 4): "knight", (3, 0): "archer"}
        res_sim = solve_placement_sim(
            list(cur.values()),
            stars={"musketeer": 2, "knight": 2, "archer": 2},
            scout_intel=full_intel,
            current_map=cur,
            max_moves=2,
        )
        self.assertEqual(res_sim["mode"], "micro_sim_2d")
        if res_sim["swaps"]:
            self.assertGreater(res_sim["score"], res_sim["current_score"])


if __name__ == "__main__":
    unittest.main()
