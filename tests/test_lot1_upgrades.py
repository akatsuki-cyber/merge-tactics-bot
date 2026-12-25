"""Unit tests for Lot 1 Sim-to-Real fixes, meta research loader, and exp_01..exp_05 hooks."""

from dataclasses import replace
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.quest_rewards import choose_ids, score_any
from config.strategy_weights import ACTIVE_WEIGHTS
from config.traits import synergy_value_broken, threshold_value_completed
from core.board_state import ShopCard
from core.combat_surrogate import _STAR_DMG_MULT as SURR_DMG, _STAR_HP_MULT as SURR_HP, _TROOP_BASE
from core.expectimax_planner import ExpectimaxConfig, ExpectimaxPlanner
from core.placement_solver import score_layout, simulate_layout_2d
from core.pool_tracker import PoolTracker
from core.strategy import RunState
from core.turn_search import TurnSearchConfig, TurnSearchPlanner
from sim.tournament_lab import (
    TROOP_SPECS,
    _STAR_DMG_MULT as SIM_DMG,
    _STAR_HP_MULT as SIM_HP,
    SharedPool,
    SimPlayer,
    simulate_battle,
)
from utils.meta_research_report import aggregate_lots, load_lots


def _card(name, cost, is_merge=False):
    return ShopCard(name=name, cost=cost, center=(255, 1460), is_merge=is_merge)


class TestPhase0And1SimToReal(unittest.TestCase):
    def test_lot1_json_loads_and_validates(self):
        research_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "meta_research",
        )
        lots = load_lots(research_dir)
        self.assertGreaterEqual(len(lots), 1)
        agg = aggregate_lots(lots)
        self.assertIn("firecracker", agg["tier_votes"])
        self.assertIn("boss_bandit", agg["tier_votes"])
        self.assertGreaterEqual(len(agg["rk_rules"]), 15)
        self.assertGreaterEqual(len(agg["excluded_rules"]), 2)

    def test_surrogate_troops_and_star_scaling_synced_with_simulator(self):
        self.assertEqual(set(_TROOP_BASE.keys()), set(TROOP_SPECS.keys()))
        self.assertEqual(len(_TROOP_BASE), 29)
        self.assertEqual(SURR_HP, SIM_HP)
        self.assertEqual(SURR_DMG, SIM_DMG)

    def test_mp_pancake_promotes_ally_not_self_heal_only(self):
        # Mini P.E.K.K.A. 4* (6s timer) paired with a 3* tank vs a sturdy dummy wall
        # should upgrade the ally to 4* during a sustained duel and win decisively.
        mods = {"equipments": [], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}
        win_with_mp = 0
        for seed in range(10):
            w, _, _, _, _, _ = simulate_battle(
                [("mini_pekka", 3), ("giant", 3)],
                mods,
                "royale_king",
                0,
                [("giant", 3), ("knight", 3)],
                mods,
                "royale_king",
                0,
                random.Random(seed),
            )
            if w == "A":
                win_with_mp += 1
        self.assertGreaterEqual(win_with_mp, 8)

    def test_goblin_unit_passive_exact_s12_hits_and_elixir(self):
        mods = {"equipments": [], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}
        # Official S12 Goblin unit passive: 3* Goblin grants +4 elixir after 4 hits (no trait needed!)
        _, _, gob_3star, _, _, _ = simulate_battle(
            [("goblin", 3)],
            mods,
            "royale_king",
            0,
            [("giant", 3)],
            mods,
            "royale_king",
            0,
            random.Random(42),
        )
        self.assertEqual(gob_3star, 4)

    def test_legendary_lance_instant_ko_and_duchess_dagger(self):
        # Legendary Lance knocks a single unshielded target out of the arena on 1st hit!
        mods_a = {"equipments": ["legendary_lance"], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}
        mods_b = {"equipments": [], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}
        winner, _, _, _, kos_a, _ = simulate_battle(
            [("archer", 1)],
            mods_a,
            "royale_king",
            0,
            [("pekka", 3)],
            mods_b,
            "royale_king",
            0,
            random.Random(7),
        )
        self.assertEqual(winner, "A")
        self.assertGreaterEqual(kos_a, 1)

    def test_trusty_trait_picks_most_common_board_trait(self):
        pool = SharedPool(random.Random(99))
        p = SimPlayer(
            0,
            "RK",
            "royale_king",
            TurnSearchPlanner(None, None, ruler_id="royale_king", weights=ACTIVE_WEIGHTS),
            elixir=5,
            forced_quests=None,
        )
        # 3 Tank units on board (knight=noble/tank, giant=clan/tank, mega_knight=ace/tank) -> Tank is uniquely #1!
        p.units = {"knight": 2, "giant": 2, "mega_knight": 2}
        p.state.copies = dict(p.units)
        p.state.round_num = 4
        # Force high score on trait_emblem so it's always picked whenever offered in T2
        p.quest_scores = {2: {"trait_emblem": 100, "troop_copy_2": 10, "trait_dummy": 10, "unlock_2": 10, "merge_elixir": 10}}
        emblem_picked = []
        for seed in range(30):
            p.quests_claimed = 1
            p.state.rewards_taken = []
            p.mods["extra_traits"] = {}
            p.claim_ruler_quest(2, pool, random.Random(seed))
            for rw in p.state.rewards_taken:
                if rw.startswith("trait_emblem_"):
                    emblem_picked.append(rw)
        self.assertTrue(len(emblem_picked) >= 3)
        self.assertTrue(all(rw == "trait_emblem_tank" for rw in emblem_picked))

    def test_quest_pre_choice_reveal_exact_ids(self):
        rng = random.Random(123)
        pool = SharedPool(random.Random(123))
        seen = set()
        for seed in range(40):
            p = SimPlayer(
                0,
                "RK",
                "royale_king",
                TurnSearchPlanner(None, None, ruler_id="royale_king", weights=ACTIVE_WEIGHTS),
                elixir=5,
            )
            p.units = {"knight": 2, "giant": 2}
            p.state.copies = dict(p.units)
            p.claim_ruler_quest(1, pool, random.Random(seed))
            p.claim_ruler_quest(2, pool, random.Random(seed + 100))
            p.claim_ruler_quest(3, pool, random.Random(seed + 200))
            seen.update(p.state.rewards_taken)
        # No generic "equipment" / "trait_emblem" / "legendary_equipment" leaked when unforced
        self.assertNotIn("equipment", seen)
        self.assertNotIn("trait_emblem", seen)
        self.assertNotIn("legendary_equipment", seen)


class TestPhase2HypothesisHooks(unittest.TestCase):
    def test_exp01_superlinear_4trait_threshold_value(self):
        # 3 Tanks on board: adding Giant completes Tank:4 -> value == mult_4
        board = ["knight", "mega_knight", "boss_bandit"]
        self.assertEqual(threshold_value_completed(board, "giant", mult_4=2.2), 2.2)
        self.assertEqual(synergy_value_broken(board + ["giant"], "giant", mult_4=2.2), 2.2)

    def test_exp02_expectimax_wires_1v1_denial_and_protects_from_liquidation(self):
        scfg = TurnSearchConfig(
            enable_denial=True,
            denial_only_1v1=True,
            denial_min_round=5,
            denial_allow_key_3cost=True,
            denial_allow_4star=True,
        )
        planner = ExpectimaxPlanner(
            None,
            None,
            ruler_id="royale_king",
            weights=ACTIVE_WEIGHTS,
            search_config=scfg,
            expectimax_config=ExpectimaxConfig(),
        )
        state = RunState(round_num=6, current_hp=5, pivoted=True)
        state._alive_count = 2
        state.copies = {
            "knight": 4,
            "musketeer": 4,
            "princess": 2,
            "golden_knight": 2,
            "firecracker": 4,
            "dart_goblin": 2,
        }
        state.board_map = {(0, i): nm for i, nm in enumerate(state.copies)}
        tracker = PoolTracker()
        tracker.update_own(state.copies)
        # Opponent holding 3 Giants (needs 1 more from 4-copy pool for 3*!)
        tracker.update_opponent("opp1", {"giant": 3}, round_num=6)
        shop = [_card("giant", 4), _card("witch", 4), _card("goblin", 2)]
        tracker.update_shop([c.name for c in shop])

        card, tag = planner.choose_action(shop, elixir=8, state=state, pool_tracker=tracker)
        self.assertEqual(tag, "denial")
        self.assertEqual(card.name, "giant")
        self.assertIn("giant", state.denial_holds)

        # Liquidation must NOT sell the 1* giant denial hold while elixir >= 3!
        units = dict(state.copies)
        units["giant"] = 1
        liq = planner.choose_bench_liquidation(
            units,
            state,
            [_card("witch", 4), _card("goblin", 2), _card("bomber", 2)],
            elixir=5,
            team_cap=6,
        )
        self.assertNotEqual(liq, "giant")

    def test_exp02_pool_tracker_detects_4star_denial(self):
        tracker = PoolTracker()
        tracker.update_own({})
        # Opponent has 7 Knights (pool=8, needs 1 remaining copy for 4*!)
        tracker.update_opponent("opp1", {"knight": 7}, round_num=7)
        sig = tracker.evaluate_denial("knight")
        self.assertTrue(sig.denies_4star)
        self.assertGreater(sig.score, 9.0)

    def test_exp03_granular_quest_scoring(self):
        # T1: Maiden's Shield outranks steady_income (50) when granular enabled
        c1 = choose_ids(["steady_income", "equipment_shield"], tier=1, granular=True)
        self.assertEqual(c1, "equipment_shield")
        # T2: Tank Emblem completing 4-Tank outranks trait_dummy (50)
        c2 = choose_ids(
            ["trait_dummy", "trait_emblem_tank"],
            owned={"knight", "giant", "mega_knight"},
            tier=2,
            granular=True,
        )
        self.assertEqual(c2, "trait_emblem_tank")
        # T3: Legendary Shield beats team_size (60) on finalized 6-unit comp
        c3 = choose_ids(
            ["team_size", "legendary_equipment_shield"],
            owned={"knight", "giant", "mega_knight", "boss_bandit", "musketeer", "magic_archer"},
            tier=3,
            granular=True,
        )
        self.assertEqual(c3, "legendary_equipment_shield")

    def test_exp04_selective_2cost_4star_chase_only_when_feasible(self):
        scfg = TurnSearchConfig(enable_2cost_4star_chase=True)
        planner = ExpectimaxPlanner(
            None,
            None,
            ruler_id="royale_king",
            weights=ACTIVE_WEIGHTS,
            search_config=scfg,
        )
        state = RunState(round_num=6, current_hp=8, pivoted=True)
        state.copies = {"firecracker": 5, "pekka": 5}
        state.board_map = {(3, 0): "firecracker", (0, 2): "pekka"}
        tracker = PoolTracker()
        tracker.update_own(state.copies)
        # 2-cost firecracker has 3 remaining copies in 8-copy pool -> feasible!
        self.assertTrue(planner._allow_4star_chase("firecracker", state, tracker))
        # 3-cost pekka has only 1 remaining copy in 6-copy pool (needs 3) -> blocked!
        self.assertFalse(planner._allow_4star_chase("pekka", state, tracker))
        # If opponent holds 1 firecracker (only 2 left, needs 3) -> blocked!
        tracker.update_opponent("opp1", {"firecracker": 1}, round_num=6)
        self.assertFalse(planner._allow_4star_chase("firecracker", state, tracker))

    def test_exp05_r4_double_orb_lethal_guard_and_s12_placement(self):
        w_tank = replace(ACTIVE_WEIGHTS, rk_enable_r4_double_orb_tank=True)
        planner = TurnSearchPlanner(None, None, ruler_id="royale_king", weights=w_tank)
        state = RunState(round_num=4, current_hp=7, pivoted=True)
        self.assertTrue(planner.should_deliberate_bench_r4(state, enemy_units_count=5, quests_claimed=1))
        # Against 6 enemy units (7 lethal dmg at 7 HP) -> FORBIDDEN!
        self.assertFalse(planner.should_deliberate_bench_r4(state, enemy_units_count=6, quests_claimed=1))
        # At 6 HP against 5 units (6 lethal dmg) -> FORBIDDEN!
        state.current_hp = 6
        self.assertFalse(planner.should_deliberate_bench_r4(state, enemy_units_count=5, quests_claimed=1))

        # S12 micro-placement: Boss Bandit back-offset + Giant Skeleton bomb + Legendary Lance bait
        intel = {
            "enemy_units": [{"name": "giant_skeleton", "col": 2}, {"name": "magic_archer", "col": 4}],
            "enemy_legendary_lance_col": 0,
        }
        good = score_layout(
            {(0, 2): "giant", (1, 4): "boss_bandit", (0, 0): "goblin", (3, 4): "princess"},
            stars={"giant": 2, "boss_bandit": 3, "goblin": 1, "princess": 3},
            scout_intel=intel,
        )
        bad = score_layout(
            {(0, 4): "giant", (0, 0): "boss_bandit", (0, 2): "goblin", (3, 0): "princess"},
            stars={"giant": 2, "boss_bandit": 3, "goblin": 1, "princess": 3},
            scout_intel=intel,
        )
        self.assertGreater(good, bad)

        # 2D sim runs cleanly with Giant Skeleton bomb + Boss Bandit dash + Firecracker recoil
        res = simulate_layout_2d(
            {(0, 2): "giant_skeleton", (1, 1): "boss_bandit", (3, 0): "firecracker"},
            {"giant_skeleton": 2, "boss_bandit": 2, "firecracker": 2},
            {(0, 2): "knight", (3, 1): "magic_archer"},
            {"knight": 2, "magic_archer": 2},
        )
        self.assertIn("win", res)

    def test_gate1_r4_bench_capacity_limit_and_elixir_loong(self):
        from sim.tournament_lab import _grant_round_income, opponent_archetypes

        # Elixir Loong archetype has +1 team_cap (6 in R4) and +1 elixir/round
        pool_with_loong = opponent_archetypes(include_loong=True)
        self.assertTrue(any(p.ruler_type == "elixir_loong" for p in pool_with_loong))
        loong = SimPlayer(
            1, "Loong", "elixir_loong",
            TurnSearchPlanner(None, None, ruler_id="standard", weights=ACTIVE_WEIGHTS),
            elixir=5,
        )
        loong.state.round_num = 4
        self.assertEqual(loong.team_cap(), 6)
        _grant_round_income(loong)
        self.assertEqual(loong.elixir, 10)  # 5 + 4 base + 1 Loong passive

        # Royale King with exp_05 enabled: legal when total_slots_used <= 6 (1 board + 5 bench)
        w_tank = replace(ACTIVE_WEIGHTS, rk_enable_r4_double_orb_tank=True)
        rk = SimPlayer(
            0, "RK", "royale_king",
            TurnSearchPlanner(None, None, ruler_id="royale_king", weights=w_tank),
            elixir=5,
        )
        rk.state.round_num = 4
        rk.state.current_hp = 7
        rk.quests_claimed = 1
        rk.units = {"knight": 2, "giant": 2, "musketeer": 2, "archer": 1, "bomber": 1, "goblin": 1}
        rk.state.copies = dict(rk.units)
        self.assertEqual(rk.total_slots_used(), 6)
        # Against 5-unit enemy -> benches to 1 unit!
        self.assertEqual(len(rk.select_field(enemy_board_size=5)), 1)
        # Against 6-unit Elixir Loong -> REFUSES to tank (lethal guard!)
        self.assertEqual(len(rk.select_field(enemy_board_size=6)), 5)
        # With 7 unit slots occupied (> 1 + 5 bench slots) -> REFUSES to tank (bench overflow!)
        rk.units["firecracker"] = 1
        rk.state.copies = dict(rk.units)
        self.assertEqual(rk.total_slots_used(), 7)
        self.assertEqual(len(rk.select_field(enemy_board_size=5)), 5)

    def test_live_auto_equip_selection_and_drag_verification(self):
        import numpy as np
        from config.board_layout import ITEM_TRAY_CENTER, ITEM_TRAY_RECT, PLAYER_HEX_ROWS
        from core.board_manager import (
            BoardManager,
            choose_item_bearer,
            is_equippable_reward,
        )
        from core.board_state import DetectedUnit

        self.assertTrue(is_equippable_reward("equipment"))
        self.assertTrue(is_equippable_reward("equipment_shield"))
        self.assertTrue(is_equippable_reward("legendary_equipment_lance"))
        self.assertTrue(is_equippable_reward("trait_emblem_ace"))
        self.assertFalse(is_equippable_reward("extra_elixir"))
        self.assertFalse(is_equippable_reward("trait_dummy"))
        self.assertFalse(is_equippable_reward("troop_copy:mega_knight"))
        self.assertFalse(is_equippable_reward(None))

        state = RunState(round_num=2, current_hp=7, pivoted=True)
        state.copies = {"mega_knight": 2, "magic_archer": 2}
        state.board_map = {
            (0, 1): "trait_dummy",
            (0, 2): "mega_knight",
            (3, 2): "magic_archer",
        }
        units = [
            DetectedUnit(x=PLAYER_HEX_ROWS[0][1][0], y=PLAYER_HEX_ROWS[0][1][1], star=1, bar_x=0, bar_y=0, row=0, col=1),
            DetectedUnit(x=PLAYER_HEX_ROWS[0][2][0], y=PLAYER_HEX_ROWS[0][2][1], star=2, bar_x=0, bar_y=0, row=0, col=2),
            DetectedUnit(x=PLAYER_HEX_ROWS[3][2][0], y=PLAYER_HEX_ROWS[3][2][1], star=2, bar_x=0, bar_y=0, row=3, col=2),
        ]

        # Maiden's Shield -> frontline Mega Knight (skips trait_dummy and backline)
        bearer_tank = choose_item_bearer("equipment_shield", units, state)
        self.assertEqual((bearer_tank.row, bearer_tank.col), (0, 2))
        # Ace Emblem -> Magic Archer (Mega Knight already has Ace!)
        bearer_emblem = choose_item_bearer("trait_emblem_ace", units, state)
        self.assertEqual((bearer_emblem.row, bearer_emblem.col), (3, 2))
        # Duchess's Dagger -> backline Magic Archer
        bearer_dps = choose_item_bearer("legendary_equipment_dagger", units, state)
        self.assertEqual((bearer_dps.row, bearer_dps.col), (3, 2))

        # Full drag + tray-diff verification flow
        x0, y0, x1, y1 = ITEM_TRAY_RECT
        screen_with_item = np.full((1600, 900, 3), 60, dtype=np.uint8)
        screen_with_item[y0:y1, x0:x1] = (30, 160, 240)  # bright orange shield in tray
        screen_empty_tray = np.full((1600, 900, 3), 60, dtype=np.uint8)

        class _FakeReader:
            def __init__(self, board):
                self._board = board
            def phase(self, _):
                return "deploy"
            def board_units(self, _):
                return list(self._board)

        class _FakeAdb:
            def __init__(self, after_frames):
                self.drags = []
                self._frames = list(after_frames)
            def swipe(self, sx, sy, dx, dy, duration_ms=500):
                self.drags.append((sx, sy, dx, dy))
            def screenshot(self):
                return self._frames.pop(0) if len(self._frames) > 1 else self._frames[0]

        # Empty board defers without dragging or consuming attempts
        state.pending_items = ["equipment_shield"]
        adb_empty = _FakeAdb([screen_with_item])
        bm_empty = BoardManager(_FakeReader([]), adb_empty)
        self.assertEqual(bm_empty.equip_pending_items(screen_with_item, state), 0)
        self.assertEqual(adb_empty.drags, [])
        self.assertEqual(state.pending_items, ["equipment_shield"])

        # Populated board drags ITEM_TRAY_CENTER -> Mega Knight hex and clears queue
        adb_ok = _FakeAdb([screen_empty_tray])
        bm_ok = BoardManager(_FakeReader(units), adb_ok)
        self.assertEqual(bm_ok.equip_pending_items(screen_with_item, state), 1)
        self.assertEqual(len(adb_ok.drags), 1)
        self.assertEqual(adb_ok.drags[0][:2], ITEM_TRAY_CENTER)
        self.assertEqual(adb_ok.drags[0][2:], PLAYER_HEX_ROWS[0][2])
        self.assertEqual(state.pending_items, [])
        self.assertEqual(state.equipped_items, [("equipment_shield", "mega_knight")])

        # Unverified drag retries once, then drops after 3 failed passes (never infinite-loops)
        state.pending_items = ["equipment_sword"]
        adb_stuck = _FakeAdb([screen_with_item] * 10)
        bm_stuck = BoardManager(_FakeReader(units), adb_stuck)
        for _ in range(3):
            self.assertEqual(bm_stuck.equip_pending_items(screen_with_item, state), 0)
        self.assertEqual(state.pending_items, [])

    def test_maidens_shield_blocks_fisherman_hook_and_knockback_cc(self):
        import random
        from sim.tournament_lab import _apply_damage, _build_combat_team, simulate_battle

        # Direct unit check: Fisherman's Hook vs Maiden's Shield (5-hit CC immunity)
        mod_a = {"equipments": ["fishermans_hook"], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}
        mod_b = {"equipments": ["maidens_shield"], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}
        ta, _ = _build_combat_team([("giant", 1)], mod_a, "royale_king", 0)
        tb, _ = _build_combat_team([("musketeer", 1)], mod_b, "royale_king", 0)
        self.assertTrue(ta[0].harpoon_ready)
        self.assertEqual(tb[0].shield_hits, 5)
        self.assertEqual(tb[0].row, 3)

        # Simulate battle briefly / verify attacker with Maiden's Shield is immune to Legendary Shield stun
        mod_leg = {"equipments": ["legendary_shield"], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}
        t_att, _ = _build_combat_team([("mega_knight", 2)], mod_b, "royale_king", 0)
        t_def, _ = _build_combat_team([("giant", 2)], mod_leg, "royale_king", 0)
        kos = [0]
        _apply_damage(t_att[0], t_def[0], 200.0, 0.0, t_def, t_att, kos)
        self.assertEqual(t_att[0].stun_timer, 0.0)  # blocked by attacker's Maiden's Shield!
        # Full battle runs cleanly without error
        w, surv, *_ = simulate_battle(
            [("giant", 1)], mod_a, "royale_king", 0,
            [("musketeer", 1)], mod_b, "royale_king", 0,
            random.Random(7),
        )
        self.assertIn(w, ("A", "B"))

    def test_t3_quest_bench_3star_replaces_same_troop_2star_on_board(self):
        import numpy as np
        from config.board_layout import BENCH_CELLS, PLAYER_HEX_ROWS
        from core.board_manager import BoardManager
        from core.board_state import DetectedUnit

        # Exact live scenario reported by Simon:
        # Full 6-unit R8 board with Magic Archer 2*, Valkyrie 2*, PEKKA 2*,
        # Mega Knight 3*, Dark Prince 3*, Dart Goblin 3*, and T3 quest spawns
        # Magic Archer 3* on bench[0] (state.copies["magic_archer"] = 6 -> star() == 3!).
        # BoardManager MUST swap Magic Archer 3* onto Magic Archer 2* (NOT Valkyrie/PEKKA, NOT skip!).
        state = RunState(round_num=8, current_hp=1, pivoted=True)
        state.copies = {
            "magic_archer": 6,
            "valkyrie": 2,
            "pekka": 2,
            "mega_knight": 4,
            "dark_prince": 4,
            "dart_goblin": 4,
        }
        state.board_map = {
            (0, 0): "pekka",
            (0, 1): "valkyrie",
            (0, 2): "mega_knight",
            (0, 3): "dark_prince",
            (2, 1): "dart_goblin",
            (3, 2): "magic_archer",
        }
        def _mk_board(ma_star):
            return [
                DetectedUnit(x=PLAYER_HEX_ROWS[0][0][0], y=PLAYER_HEX_ROWS[0][0][1], star=2, bar_x=0, bar_y=0, row=0, col=0),
                DetectedUnit(x=PLAYER_HEX_ROWS[0][1][0], y=PLAYER_HEX_ROWS[0][1][1], star=2, bar_x=0, bar_y=0, row=0, col=1),
                DetectedUnit(x=PLAYER_HEX_ROWS[0][2][0], y=PLAYER_HEX_ROWS[0][2][1], star=3, bar_x=0, bar_y=0, row=0, col=2),
                DetectedUnit(x=PLAYER_HEX_ROWS[0][3][0], y=PLAYER_HEX_ROWS[0][3][1], star=3, bar_x=0, bar_y=0, row=0, col=3),
                DetectedUnit(x=PLAYER_HEX_ROWS[2][1][0], y=PLAYER_HEX_ROWS[2][1][1], star=3, bar_x=0, bar_y=0, row=2, col=1),
                DetectedUnit(x=PLAYER_HEX_ROWS[3][2][0], y=PLAYER_HEX_ROWS[3][2][1], star=ma_star, bar_x=0, bar_y=0, row=3, col=2),
            ]
        board_before = _mk_board(2)
        board_after = _mk_board(3)
        bench_before = [
            DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=3, bar_x=0, bar_y=0, slot_idx=0),
        ]
        bench_after = [
            DetectedUnit(x=BENCH_CELLS[0][0], y=BENCH_CELLS[0][1], star=2, bar_x=0, bar_y=0, slot_idx=0),
        ]

        class _FakeReader:
            def __init__(self):
                self.swapped = False
                self.perception = None
            def phase(self, _):
                return "deploy"
            def board_units(self, _):
                return list(board_after if self.swapped else board_before)
            def bench_units_detected(self, _):
                return list(bench_after if self.swapped else bench_before)
            def is_hex_empty(self, _, r, c):
                return (r, c) not in state.board_map
            def identify_unit(self, _):
                return "magic_archer"

        reader = _FakeReader()

        class _FakeAdb:
            def __init__(self):
                self.swipes = []
                self.taps = []
            def tap(self, x, y):
                self.taps.append((x, y))
            def swipe(self, sx, sy, dx, dy, duration_ms=500):
                self.swipes.append((sx, sy, dx, dy))
                reader.swapped = True
            def screenshot(self):
                return np.zeros((1600, 900, 3), dtype=np.uint8)

        adb = _FakeAdb()
        bm = BoardManager(reader, adb)
        bm._identify_cell = lambda x, y: "magic_archer"
        actions = bm.optimize(adb.screenshot(), state, allow_deploy=True, budget=4.0)
        self.assertEqual(actions["star_swaps"], 1)
        self.assertGreaterEqual(len(adb.swipes), 1)
        # First swap MUST drop onto Magic Archer's hex (3, 2), NOT Valkyrie (0, 1) or PEKKA (0, 0)!
        self.assertEqual(adb.swipes[0][2:], PLAYER_HEX_ROWS[3][2])
        self.assertEqual(state.board_map[(3, 2)], "magic_archer")
        self.assertEqual(state.board_map[(0, 1)], "valkyrie")
        self.assertEqual(state.board_map[(0, 0)], "pekka")




if __name__ == "__main__":
    unittest.main()
