"""Comprehensive regression tests for Pack P0 Stockfish Audit fixes."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.board_layout import BENCH_CELLS, BENCH_SLOT_RECTS, ITEM_TRAY_RECT, PLAYER_HEX_ROWS
from config.rulers import RULERS, get_ruler
from core.board_manager import BoardManager
from core.board_state import BoardReader, DetectedUnit, ShopCard
from core.combat_surrogate import NeuralCombatSurrogate, encode_team
from core.expectimax_planner import ExpectimaxPlanner
from core.placement_solver import _UNIT_2D_PROFILE, simulate_layout_2d
from core.pool_tracker import PoolTracker
from core.state_grounding import reconcile_state_with_perception
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner
from core.yolo_vision import PerceivedUnit, ZeroTapPerception
from ml.train_p4_surrogate import _kmeans_prototypes
from sim.self_play import build_league_pool
from sim.tournament_lab import TROOP_SPECS
from utils.auto_audit import audit_matches


class TestStockfishP0Fixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # P0.1: Pool-math next_star_odds exposes exact `available` & keeps OOS-validated
    # scarce-pool EV gate + TurnSearch respects green arrow `is_merge=True`
    # ------------------------------------------------------------------
    def test_pool_tracker_exposes_available_and_keeps_oos_validated_scarce_gate(self):
        tracker = PoolTracker()
        # 4-cost / 5-cost base pool = 4; owned=2 + 1 in shop -> remaining=1, available=2.
        # Scarce-chase EV gate (P4.8 OOS +0.78 troph/m) keeps feasible=False for 1 unseen copy,
        # while exposing `available=2` accurately.
        tracker.update_own({"boss_bandit": 2})
        tracker.update_shop(["boss_bandit", "knight", "archer"])
        odds = tracker.next_star_odds("boss_bandit", include_shop=True)
        self.assertEqual(odds["remaining"], 1)
        self.assertEqual(odds["available"], 2)
        self.assertFalse(odds["feasible"])

        # Uncontested 3-cost (pool=6): owned=2 + 1 in shop -> remaining=3, available=4 -> FEASIBLE!
        tracker.reset()
        tracker.update_own({"musketeer": 2})
        tracker.update_shop(["musketeer", "knight", "archer"])
        odds3 = tracker.next_star_odds("musketeer", include_shop=True)
        self.assertEqual(odds3["remaining"], 3)
        self.assertEqual(odds3["available"], 4)
        self.assertTrue(odds3["feasible"])

    def test_turn_search_respects_live_green_arrow_is_merge_on_5cost(self):
        planner = TurnSearchPlanner(None, None, ruler_id="royale_king")
        state = RunState(round_num=5, pivoted=True)
        state.copies = {"boss_bandit": 2, "knight": 2}
        # Live green arrow (`is_merge=True`) MUST bypass `_is_dead_chase` in TurnSearchPlanner!
        cards = [ShopCard(name="boss_bandit", cost=5, center=(200, 1450), is_merge=True)]
        choice, tag = planner.choose_action(cards, elixir=10, state=state)
        self.assertIsNotNone(choice, "TurnSearchPlanner must never block live green arrow `is_merge=True`!")
        self.assertEqual(choice.name, "boss_bandit")
        self.assertEqual(tag, "merge")

    # ------------------------------------------------------------------
    # P0.2: Dynamic MAX_DISTINCT_TROOPS unlocks 7th unit on +1 team_size & Elixir Loong
    # ------------------------------------------------------------------
    def test_dynamic_max_distinct_troops_allows_7th_troop_with_team_size_or_loong(self):
        cards = [ShopCard(name="archer_queen", cost=5, center=(200, 1450), is_merge=False)]
        six_roster = {
            "knight": 2,
            "valkyrie": 2,
            "musketeer": 2,
            "magic_archer": 2,
            "dark_prince": 2,
            "pekka": 2,
        }

        # Standard 6-cap Royale King with 6 active troops -> does NOT buy a 7th unrelated plan_new
        st6 = RunState(round_num=6, pivoted=True, has_extra_team_size=False)
        st6.copies = dict(six_roster)
        ep = ExpectimaxPlanner(None, None, ruler_id="royale_king")
        self.assertEqual(ep._max_distinct_troops(st6), 6)

        # With Tier-3 +1 team_size quest -> cap becomes 7 and buys 7th troop!
        st7 = RunState(round_num=6, pivoted=True, has_extra_team_size=True)
        st7.copies = dict(six_roster)
        self.assertEqual(ep._max_distinct_troops(st7), 7)
        choice, tag = ep.choose_action(cards, elixir=10, state=st7)
        self.assertIsNotNone(choice)
        self.assertEqual(choice.name, "archer_queen")
        self.assertIn(tag, ("synergy", "plan_new"))

        # Elixir Loong ruler also gets 7-troop cap
        loong_ep = ExpectimaxPlanner(None, None, ruler_id="elixir_loong")
        self.assertEqual(loong_ep._max_distinct_troops(st6), 7)
        self.assertEqual(loong_ep._team_cap(st6), 7)

    # ------------------------------------------------------------------
    # P0.3: Vision grounding, YOLO 68ms skip, enemy min_h=4 & bench[0]/ITEM_TRAY mask
    # ------------------------------------------------------------------
    def test_state_grounding_blocks_r5_unowned_1star_2star_hallucination(self):
        state = RunState(round_num=5, pivoted=True)
        state.copies = {"musketeer": 2, "knight": 2}
        state.board_map = {(0, 1): "knight"}

        halluc = PerceivedUnit(
            name="executioner", star=2, confidence=0.73, zone="board",
            x=420, y=1188, row=3, col=3, source="crop",
        )
        # Two consecutive R5 scans of an unowned 2* at conf=0.73 must NOT promote!
        reconcile_state_with_perception(state, {"board": [halluc], "bench": []})
        reconcile_state_with_perception(state, {"board": [halluc], "bench": []})
        self.assertNotIn((3, 3), state.board_map)

    def test_perceive_own_skips_slow_yolo_by_default_when_crop_ready(self):
        p = ZeroTapPerception(yolo_path=None, crop_path=None)
        p.crop_classifier = MagicMock(ready=True)
        p.crop_classifier.classify_units.return_value = []
        p.yolo_detector = MagicMock(ready=True)

        reader = MagicMock()
        reader.board_units.return_value = []
        reader.bench_units_detected.return_value = []
        screen = np.zeros((1600, 900, 3), dtype=np.uint8)

        p.perceive_own(screen, reader)
        p.yolo_detector.detect_units.assert_not_called()

        # Explicit use_yolo=True still invokes YOLO on demand
        p.perceive_own(screen, reader, use_yolo=True)
        p.yolo_detector.detect_units.assert_called_once()

    def test_enemy_units_detected_accepts_thin_5px_bar_and_bench0_ignores_item_tray(self):
        reader = BoardReader(MagicMock())

        # (a) Thin 49x5px red enemy bar inside playable grass -> must be detected!
        canvas = np.full((1600, 900, 3), (40, 120, 40), dtype=np.uint8)
        red_bgr = cv2.cvtColor(np.uint8([[[2, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        canvas[700:705, 400:449] = red_bgr
        enemies = reader.enemy_units_detected(canvas)
        self.assertEqual(len(enemies), 1)

        # (b) Empty wooden bench[0] with bright cyan/white item icon painted inside ITEM_TRAY_RECT
        #     must NOT spoof bench[0] as occupied!
        wood_bgr = cv2.cvtColor(np.uint8([[[15, 115, 180]]]), cv2.COLOR_HSV2BGR)[0, 0]
        bench_img = np.full((1600, 900, 3), wood_bgr, dtype=np.uint8)
        tx0, ty0, tx1, ty1 = ITEM_TRAY_RECT
        bench_img[ty0:ty1, tx0:tx1] = (255, 255, 255)  # loud non-wood item icon in tray
        occ = reader.occupied_bench_slots(bench_img)
        self.assertNotIn(0, occ, "Floating item inside ITEM_TRAY_RECT must NOT spoof bench[0] occupied!")

    # ------------------------------------------------------------------
    # P0.4: VIS-04 copy over-count guards (read=None, orb-rise, Lock B on merge)
    # ------------------------------------------------------------------
    def test_vis04_unreadable_elixir_or_orb_rise_never_credits_phantom_copy(self):
        # Case A: read_elixir returns None after tap -> MUST NOT call state.buy()
        calls = [0]

        class _ReaderNone:
            def __init__(self):
                self.image_processor = SimpleNamespace(
                    read_elixir=lambda _f, _r, force=True: (8 if calls[0] == 0 else None)
                )

            def phase(self, _s):
                return "deploy"

            def elixir(self, _s):
                return 8 if calls[0] == 0 else None

            def shop_cards(self, _s):
                return [ShopCard(name="musketeer", cost=3, center=(200, 1450), is_merge=False)]

            def occupied_bench_slots(self, _s):
                return []

            def deploy_time_ratio(self, _s):
                return 0.50

            def player_hp(self, _s):
                return 8

            def board_units(self, _s):
                return []

            def bench_units_detected(self, _s):
                return []

            def own_units(self, _s):
                return 2

            def bench_count(self, _s):
                return 0

        class _Adb:
            stream_active = False
            control_active = False

            def screenshot(self):
                return "frame"

            def tap_and_screenshot(self, _x, _y, wait_s=0.0):
                calls[0] += 1
                return "after"

        planner = DeployPlanner(_ReaderNone(), _Adb())
        planner.board_manager = None
        state = RunState(round_num=4, pivoted=True)
        state.copies = {"musketeer": 2}
        summary = planner.play("init", state, dry_run=False)
        self.assertEqual(summary["reason"], "no_elixir")
        self.assertEqual(state.copies["musketeer"], 2, "Must NOT add phantom copy when elixir unreadable!")

    def test_vis04_orb_rise_with_card_still_in_shop_never_credits_phantom_copy(self):
        # Orb adds +2 elixir mid-tap (8 -> 10) while musketeer stays in the exact same slot
        # and bench doesn't change -> MUST NOT credit a phantom buy!
        taps = [0]

        class _ReaderOrbRise:
            def __init__(self):
                self.image_processor = SimpleNamespace(
                    read_elixir=lambda _f, _r, force=True: (8 if taps[0] == 0 else 10)
                )

            def phase(self, _s):
                return "deploy"

            def elixir(self, _s):
                return 8 if taps[0] == 0 else 10

            def shop_cards(self, _s):
                if taps[0] >= 2:
                    return []
                return [ShopCard(name="musketeer", cost=3, center=(200, 1450), is_merge=False)]

            def occupied_bench_slots(self, _s):
                return [0]

            def deploy_time_ratio(self, _s):
                return 0.50

            def player_hp(self, _s):
                return 8

            def board_units(self, _s):
                return []

            def bench_units_detected(self, _s):
                return []

            def own_units(self, _s):
                return 2

            def bench_count(self, _s):
                return 1

        class _Adb:
            stream_active = False
            control_active = False

            def screenshot(self):
                return "frame"

            def tap_and_screenshot(self, _x, _y, wait_s=0.0):
                taps[0] += 1
                return "after"

        planner = DeployPlanner(_ReaderOrbRise(), _Adb())
        planner.board_manager = None
        state = RunState(round_num=4, pivoted=True)
        state.copies = {"musketeer": 2}
        planner.play("init", state, dry_run=False)
        self.assertEqual(state.copies["musketeer"], 2, "Orb elixir rise while card stayed in shop must NOT credit phantom copy!")

    def test_barbarian_king_innate_plus_one_clan_scoring(self):
        bk = DeployPlanner(None, None, ruler_id="barbarian_king")
        rk = DeployPlanner(None, None, ruler_id="royale_king")
        state = RunState(round_num=3, pivoted=True)
        state.copies = {"knight": 2}  # 0 Clan units currently
        valk = ShopCard(name="valkyrie", cost=3, center=(200, 1450), is_merge=False)
        # Barbarian King gets 2/2 Clan immediately with 1st Clan troop -> higher score than Royale King!
        self.assertGreater(bk._score_new_card(valk, state), rk._score_new_card(valk, state))

    def test_sold_bench_spare_does_not_requeue_board_bearers_item(self):
        state = RunState(round_num=5, pivoted=True)
        state.copies = {"boss_bandit": 3}  # 2* on board + 1* spare on bench
        state.board_map = {(0, 2): "boss_bandit"}
        state.equipped_items = [("equipment_sword", "boss_bandit")]
        state.pending_items = []

        # Selling the 1* spare leaves copies=2 on board -> item stays on board bearer!
        state.sold("boss_bandit", sold_star=1)
        self.assertEqual(state.copies["boss_bandit"], 2)
        self.assertEqual(state.pending_items, [])
        self.assertEqual(state.equipped_items, [("equipment_sword", "boss_bandit")])

        # Selling the 2* board bearer drops copies to 0 -> item MUST re-queue!
        state.sold("boss_bandit", sold_star=2)
        self.assertEqual(state.pending_items, ["equipment_sword"])
        self.assertEqual(state.equipped_items, [])

    # ------------------------------------------------------------------
    # P0.5: Rulers unification, 2D sim sync + symmetry, k-medoids, auto_audit, HoF
    # ------------------------------------------------------------------
    def test_rulers_sync_2d_profile_and_surrogate_empress(self):
        self.assertIn("elixir_loong", RULERS)
        self.assertEqual(get_ruler("empress").id, "spirit_empress")
        # Both "empress" and "spirit_empress" must encode identically in combat_surrogate
        e1 = encode_team([("knight", 2)], ruler_type="empress")
        e2 = encode_team([("knight", 2)], ruler_type="spirit_empress")
        np.testing.assert_array_equal(e1, e2)
        self.assertEqual(e1[36], 1.0)  # empress one-hot slot (34 + 2), NOT royale_king (34)!

        # Every troop in TROOP_SPECS has identical (hp, dmg, hs) in placement_solver._UNIT_2D_PROFILE
        for name, spec in TROOP_SPECS.items():
            self.assertIn(name, _UNIT_2D_PROFILE)
            p = _UNIT_2D_PROFILE[name]
            self.assertAlmostEqual(p[0], spec[0], places=3, msg=f"HP mismatch for {name}")
            self.assertAlmostEqual(p[1], spec[1], places=3, msg=f"DMG mismatch for {name}")
            self.assertAlmostEqual(p[2], spec[2], places=3, msg=f"HitSpeed mismatch for {name}")

    def test_kmedoids_returns_real_on_manifold_exemplars_and_weights(self):
        rng = np.random.default_rng(7)
        # Discrete sparse vectors (0 or 1 entries)
        vecs = rng.integers(0, 2, size=(60, 12)).astype(np.float32)
        meds, weights = _kmeans_prototypes(vecs, k=5, seed=7, return_weights=True)
        self.assertEqual(meds.shape, (5, 12))
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=5)
        # Every medoid must be an EXACT row from `vecs` (zero fractional OOD averages!)
        for row in meds:
            self.assertTrue(any(np.array_equal(row, v) for v in vecs))

    def test_build_league_pool_preserves_hof_search_and_power_weights(self):
        from config.strategy_weights import BASELINE_WEIGHTS
        from core.turn_search import DEFAULT_SEARCH_CONFIG
        from dataclasses import asdict

        fake_hof = [{
            "id": "gen1_test",
            "weights": asdict(BASELINE_WEIGHTS),
            "search_config": asdict(DEFAULT_SEARCH_CONFIG),
            "power_weights": None,
        }]
        pool = build_league_pool(fake_hof, max_hof_opponents=1)
        hof_opp = next(o for o in pool if o.name == "hof_gen1_test")
        self.assertIsNotNone(hof_opp.search_config)
        self.assertEqual(hof_opp.search_config, DEFAULT_SEARCH_CONFIG)

    def test_auto_audit_flags_onnx_board_coverage_collapse(self):
        import json
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            mid = "20261225_230000_cov1"
            mdir = os.path.join(tmp, mid)
            os.makedirs(mdir)
            with open(os.path.join(mdir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"match_id": mid, "final_place": 3, "frames": []}, f)
            ev = {
                "kind": "snapshot",
                "round": 5,
                "payload": {
                    "tag": "end",
                    "board_map": {"0,0": "knight", "0,2": "valkyrie", "3,0": "archer", "3,2": "musketeer"},
                    "onnx_board": [],
                },
            }
            with open(os.path.join(mdir, "events.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(ev) + "\n")

            rep = audit_matches([], recorder_dir=tmp, last_matches=5)
            codes = [f["code"] for f in rep["findings"]]
            self.assertIn("ONNX_BOARD_COVERAGE_LOW", codes)

    def test_step3b_refreshes_screen_before_preposition_resync(self):
        # After Step 3b executes a value_swap, Step 4 MUST fetch a fresh screenshot
        # before `_resync_board_map_before_positioning()` so a stale pre-swap frame
        # never reverts `board_map`!
        adb = MagicMock()
        adb.stream_active = False
        adb.control_active = False
        adb.screenshot.return_value = "fresh_post_swap_frame"
        reader = MagicMock()
        reader.phase.return_value = "deploy"
        # Full board (round 1 -> cap 2) with equal 1* stars so Step 1 & Step 2 skip
        # and Step 3b value_swap executes cleanly!
        reader.board_units.return_value = [
            DetectedUnit(x=240, y=900, star=1, bar_x=220, bar_y=850, row=0, col=0),
            DetectedUnit(x=420, y=1180, star=1, bar_x=400, bar_y=1130, row=3, col=2),
        ]
        reader.bench_units_detected.return_value = [
            DetectedUnit(x=214, y=1295, star=1, bar_x=194, bar_y=1245, slot_idx=0),
        ]
        reader.occupied_bench_slots.return_value = [0]
        reader.deploy_time_ratio.return_value = 0.6
        reader.perception = SimpleNamespace(
            enabled=True,
            perceive_own=MagicMock(return_value={"board": [], "bench": []}),
        )

        bm = BoardManager(reader, adb)
        bm.surrogate = None  # force Step 3b path directly
        bm._occupied_hexes = MagicMock(return_value={(0, 0), (3, 2)})
        bm._identify_cell = MagicMock(return_value="pekka")
        bm._drag = MagicMock()
        bm._optimize_positioning = MagicMock()
        seen_screens = []
        bm._resync_board_map_before_positioning = lambda scr, st, skip_hexes=None: (
            seen_screens.append(scr),
            0,
        )[1]

        state = RunState(round_num=1, pivoted=True)
        state.copies = {"pekka": 1, "goblin": 1, "musketeer": 1}
        state.pending_sell = {"goblin"}
        state.board_map = {(0, 0): "goblin", (3, 2): "musketeer"}

        actions = bm.optimize("stale_initial_frame", state, budget=5.0)
        self.assertEqual(actions["value_swaps"], 1)
        self.assertTrue(seen_screens, "Pre-position resync should run in Step 4")
        self.assertEqual(
            seen_screens[-1],
            "fresh_post_swap_frame",
            "Step 4 must resync on fresh post-swap frame, NOT stale_initial_frame!",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
