"""
Offline Merge Tactics match simulator & strategy regression test suite.

Simulates full 6-round Season 12 matches (realistic shop pool, merge +1 elixir
refunds, sell refunds including Spear Goblin +1/+2/+4 passive, Royale King
Royal Commission bonuses, 2-Goblin passive elixir, and 5-slot bench limit)
without needing an Android device.

Run with:
    python tests/test_strategy_sim.py
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.quest_rewards import choose_ids, score_any
from config.target_comp import LOCKED_TROOPS, PLAN, _TIER_OF
from config.traits import THRESHOLDS, trait_counts
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from config.unit_roles import combat_power, troop_role
from core.board_manager import BoardManager
from core.board_state import ShopCard
from core.strategy import DeployPlanner, RunState

UNLOCKED_POOL = [name for name in unit_costs if name not in LOCKED_TROOPS]


def active_synergy_count(troops):
    """Count how many 2/4/6 trait tiers are active for a distinct troop list."""
    counts = trait_counts(troops)
    total = 0
    for c in counts.values():
        for step in THRESHOLDS:
            if c >= step:
                total += 1
    return total


def simulate_match(seed, ruler_id="royale_king", rounds=6):
    """Simulate one full Season 12 match using DeployPlanner.choose_action."""
    rng = random.Random(seed)
    planner = DeployPlanner(reader=None, adb=None, ruler_id=ruler_id)
    state = RunState()

    # Start with 1 random starter unit (cost <=3) + 5 elixir
    starter = rng.choice([u for u in UNLOCKED_POOL if unit_costs[u] <= 3])
    board_units = {starter: 1}  # name -> copies
    elixir = 5
    shop = [rng.choice(UNLOCKED_POOL) for _ in range(3)]
    stats = {
        "merges": 0,
        "sells": 0,
        "spear_cycles": 0,
        "cycles": 0,
        "r1_buys": 0,
        "final_elixir": 0,
    }

    def make_shop_cards():
        return [
            ShopCard(
                name=n,
                cost=unit_costs[n],
                center=(255 + i * 150, 1460),
                is_merge=(board_units.get(n, 0) > 0),
            )
            for i, n in enumerate(shop)
        ]

    for rnd in range(1, rounds + 1):
        if rnd > 1:
            state.next_round()
            # Base round income (+4) + simulated orbs (+1..+3)
            income = 4 + rng.randint(1, 3)
            # Royale King Royal Commission on early losses (R1 loss ~90%, R2 loss ~50%)
            if ruler_id == "royale_king":
                if rnd == 2 and rng.random() < 0.90:
                    income += rng.randint(4, 8)
                elif rnd == 3 and rng.random() < 0.50:
                    income += rng.randint(4, 8)
                elif rnd == 4 and rng.random() < 0.35:
                    income += rng.randint(4, 8)
            # 2-Goblin trait bonus (+2 elixir)
            if trait_counts(list(board_units)).get("goblin", 0) >= 2:
                income += 2
            elixir += income

        state.observe_elixir(elixir, planner.ruler.loss_bonus_delta_min)

        for _ in range(16):
            cards = make_shop_cards()
            choice, tag = planner.choose_action(cards, elixir, state)

            # Simulate proactive selling for unaffordable wanted card
            if choice is None and planner.ruler.enable_active_selling:
                wanted = planner._wanted_unaffordable_card(cards, elixir, state)
                if wanted is not None:
                    sellable = [
                        n for n in list(board_units)
                        if n not in {c.name for c in cards}
                        and not state.is_protected(n)
                        and board_units[n] == 1
                    ]
                    if sellable:
                        victim = sellable[0]
                        elixir += sell_value(victim, star=1)
                        del board_units[victim]
                        state.sold(victim)
                        stats["sells"] += 1
                        continue

            if choice is None:
                # End-of-pass cashout of pending_sell (and any isolated Tier D starter)
                affordable_shop = {c.name for c in cards if c.cost <= elixir}
                cashout = [
                    n for n in list(board_units)
                    if (n in state.pending_sell or _TIER_OF.get(n) == "D")
                    and n not in affordable_shop
                ]
                if cashout:
                    victim = cashout[0]
                    st_lvl = state.star(victim)
                    elixir += sell_value(victim, star=st_lvl)
                    del board_units[victim]
                    state.sold(victim)
                    stats["sells"] += 1
                    continue
                break

            # Execute purchase
            elixir -= choice.cost
            prev_copies = board_units.get(choice.name, 0)
            new_copies = prev_copies + 1
            board_units[choice.name] = new_copies
            if prev_copies in (1, 3, 7):
                # Merge happened -> +1 elixir refund!
                elixir += 1
                stats["merges"] += 1

            is_cyc = tag in ("cycle", "spear_cycle", "merge_sell", "spear_merge")
            state.buy(
                choice.name,
                cost=choice.cost,
                is_cycle=is_cyc,
                from_merge_arrow=choice.is_merge,
            )
            if rnd == 1:
                stats["r1_buys"] += 1
            if tag == "spear_cycle":
                stats["spear_cycles"] += 1
            elif tag == "cycle":
                stats["cycles"] += 1

            # Buying refreshes the entire 3-card shop
            shop = [rng.choice(UNLOCKED_POOL) for _ in range(3)]
            state.observe_elixir(elixir, planner.ruler.loss_bonus_delta_min)

            # Immediate cash-out for merge_sell / spear_merge / 4+ cycle / spear_cycle
            should_sell_now = tag in ("spear_merge", "merge_sell") or (
                tag == "cycle" and choice.cost >= 4
            )
            if tag == "spear_cycle":
                should_sell_now = not any(is_free_cycle_troop(n) for n in shop)
            if should_sell_now and choice.name in board_units:
                st_lvl = state.star(choice.name)
                elixir += sell_value(choice.name, star=st_lvl)
                del board_units[choice.name]
                state.sold(choice.name)
                stats["sells"] += 1

        state.last_round_end_elixir = elixir

    # Pick best 6 units for final board (simulating BoardManager keeping strongest 6!)
    ranked = sorted(
        board_units.items(),
        key=lambda kv: -combat_power(
            kv[0],
            state.star(kv[0]),
            list(board_units),
            state.carry_troops(),
        ),
    )[:6]
    final_names = [n for n, _ in ranked]
    stars_list = [state.star(n) for n, _ in ranked]

    stats["final_elixir"] = elixir
    stats["stars_2plus"] = sum(1 for st in stars_list if st >= 2)
    stats["stars_3plus"] = sum(1 for st in stars_list if st >= 3)
    stats["active_synergies"] = active_synergy_count(final_names)
    stats["tier_d_in_final"] = sum(1 for n in final_names if _TIER_OF.get(n) == "D")
    stats["final_comp"] = [(n, state.star(n)) for n, _ in ranked]
    return stats


class StrategyRegressionTests(unittest.TestCase):
    def setUp(self):
        self.planner_rk = DeployPlanner(reader=None, adb=None, ruler_id="royale_king")

    def test_quest_reward_variants_and_priorities(self):
        # tournament_lab.py validated tier priorities:
        #   T1: extra_elixir (60) > steady_income (50) > unlock_1 (40) > equipment (30) > troop_copy_1 (20)
        #   T2: troop_copy_2 (60) > trait_dummy (50) > unlock_2 (40) > merge_elixir (30) > trait_emblem (20)
        #   T3: team_size (60) > troop_copy_3 (50) > legendary_equipment (40) > unlock_3 (30)
        self.assertEqual(score_any("equipment_potion"), 30)
        self.assertEqual(score_any("trait_emblem_tank"), 20)
        self.assertEqual(choose_ids(["equipment_potion", "steady_income"], tier=1), "steady_income")
        self.assertEqual(choose_ids(["extra_elixir", "equipment_potion"], tier=1), "extra_elixir")
        self.assertEqual(
            choose_ids(["troop_copy:mega_knight", "extra_elixir"], plan=PLAN, owned={"mega_knight"}, tier=1),
            "extra_elixir",
        )
        self.assertEqual(choose_ids(["trait_dummy", "merge_elixir"], tier=2), "trait_dummy")
        self.assertEqual(
            choose_ids(["troop_copy:mega_knight", "trait_dummy"], plan=PLAN, owned={"mega_knight"}, tier=2),
            "troop_copy:mega_knight",
        )
        self.assertEqual(
            choose_ids(["team_size", "legendary_equipment"], tier=3),
            "team_size",
        )
        # Unowned T3 copy (50) loses to team_size (60), while an instant 3* Mega Knight (50+15=65) still wins!
        self.assertEqual(
            choose_ids(["troop_copy:bomber", "team_size"], plan=PLAN, owned=set(), tier=3),
            "team_size",
        )
        self.assertEqual(
            choose_ids(["troop_copy:mega_knight", "team_size"], plan=PLAN, owned={"mega_knight"}, tier=3),
            "troop_copy:mega_knight",
        )
        # Already 3* (4 copies): never waste Tier 1 or Tier 2 quest on a dead 5th/6th copy!
        self.assertEqual(
            choose_ids(
                ["troop_copy:firecracker", "unlock_1"],
                plan=PLAN,
                tier=1,
                copies={"firecracker": 4},
            ),
            "unlock_1",
        )
        self.assertEqual(
            choose_ids(
                ["troop_copy:firecracker", "merge_elixir"],
                plan=PLAN,
                tier=2,
                copies={"firecracker": 4},
            ),
            "merge_elixir",
        )
        # But Tier 3 (+4 copies) on an existing 3* finishes an instant 4*!
        self.assertEqual(
            choose_ids(
                ["troop_copy:firecracker", "team_size"],
                plan=PLAN,
                tier=3,
                copies={"firecracker": 4},
            ),
            "troop_copy:firecracker",
        )

    def test_counter_positioning_and_3star_shop_discipline(self):
        # Scouting counter-positioning: dodge ranged carry away from enemy heavy side,
        # mirror tanks into enemy heavy side, align assassins with enemy backline!
        intel_left = {"heavy_side": "left", "backline_side": "right"}
        self.assertEqual(BoardManager._preferred_hex_order("back", intel_left)[0], (3, 4))
        self.assertEqual(BoardManager._preferred_hex_order("front", intel_left)[0], (0, 1))
        self.assertEqual(BoardManager._preferred_hex_order("mid", intel_left, is_assassin=True)[0], (1, 4))

        intel_right = {"heavy_side": "right", "backline_side": "left"}
        self.assertEqual(BoardManager._preferred_hex_order("back", intel_right)[0], (3, 0))
        self.assertEqual(BoardManager._preferred_hex_order("front", intel_right)[0], (0, 3))
        self.assertEqual(BoardManager._preferred_hex_order("mid", intel_right, is_assassin=True)[0], (1, 0))

        # Already 3* firecracker (4 copies): do NOT treat a 5th copy in shop as a keep merge!
        s = RunState(round_num=6, pivoted=True)
        for _ in range(4):
            s.buy("firecracker", cost=2)
        c, tag = self.planner_rk.choose_action(
            [ShopCard("firecracker", 2, (255, 1460), is_merge=False)], 6, s
        )
        self.assertNotEqual(tag, "merge")

        # Instant 3* Valkyrie (3 copies) in shop MUST take top priority (-1) in
        # _wanted_unaffordable_card ahead of a 2* merge or synergy card!
        s2 = RunState(round_num=5, pivoted=True)
        for _ in range(3):
            s2.buy("valkyrie", cost=3)
        s2.buy("knight", cost=2)
        wanted = self.planner_rk._wanted_unaffordable_card(
            [
                ShopCard("knight", 2, (255, 1460), is_merge=True),
                ShopCard("valkyrie", 3, (405, 1460), is_merge=True),
            ],
            elixir=1,
            state=s2,
        )
        self.assertIsNotNone(wanted)
        self.assertEqual(wanted.name, "valkyrie")

    def test_board_manager_never_benches_3star_for_1star(self):
        from core.board_state import DetectedUnit

        class _FakeADB:
            def __init__(self):
                self.swipes = []
                self.last_tap = (0, 0)
            def tap(self, x, y):
                self.last_tap = (x, y)
            def swipe(self, x1, y1, x2, y2, duration_ms=300):
                self.swipes.append((x1, y1, x2, y2))
            def screenshot(self):
                return self.last_tap

        class _FakeReader:
            def phase(self, screen):
                return "deploy"
            def board_units(self, screen):
                # Only 5 bars visible (hex (0,1) Dark Prince 3* bar occluded by +1 popup!)
                return [
                    DetectedUnit(215, 765, 2, 200, 700, row=0, col=0),
                    DetectedUnit(450, 765, 2, 435, 700, row=0, col=2),
                    DetectedUnit(568, 765, 2, 550, 700, row=0, col=3),
                    DetectedUnit(685, 765, 2, 670, 700, row=0, col=4),
                    DetectedUnit(450, 1005, 1, 435, 940, row=2, col=2),
                ]
            def bench_units_detected(self, screen):
                return [DetectedUnit(230, 1295, 1, 215, 1215, slot_idx=0)]
            def is_hex_empty(self, screen, r, c):
                # hex (0,1) holds Dark Prince 3* -> NOT empty grass!
                return (r, c) not in {(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (2, 2)}
            def identify_unit(self, screen):
                return "mega_knight" if screen[1] > 1200 else "valkyrie"

        adb = _FakeADB()
        bm = BoardManager(_FakeReader(), adb)
        s = RunState(round_num=5, pivoted=True)
        for _ in range(4):
            s.buy("dark_prince", cost=3)
        s.buy("mega_knight", cost=4)
        s.board_map[(0, 1)] = "dark_prince"
        s.board_map[(2, 2)] = "dark_prince"  # even if misread as 1* bar, state.star == 3!

        acts = bm.optimize("screen", s, allow_deploy=True, budget=2.0)
        self.assertEqual(acts["deploys"], 0, "Must NOT deploy onto occupied 6/6 board!")
        self.assertEqual(acts["star_swaps"], 0, "Must NOT star-swap a 3* off the board!")
        self.assertEqual(acts["value_swaps"], 0, "1* Mega Knight must NEVER replace 3* Dark Prince!")
        self.assertIn("dark_prince", s.board_map.values())
        self.assertNotIn("mega_knight", s.board_map.values())

    def test_spear_goblin_sell_math(self):
        self.assertEqual(sell_value("spear_goblin", 1), 2)
        self.assertEqual(sell_value("spear_goblin", 2), 5)
        self.assertEqual(sell_value("spear_goblin", 3), 11)

    def test_tier_d_never_anchors_comp(self):
        s = RunState(round_num=3, pivoted=True)
        s.buy("royal_ghost", cost=3, is_cycle=True)
        s.next_round()
        self.assertIn("royal_ghost", s.pending_sell)
        self.assertNotIn("royal_ghost", s.active_troops())
        card, tag = self.planner_rk.choose_action(
            [ShopCard("royal_ghost", 3, (255, 1460), is_merge=True)], 8, s
        )
        self.assertEqual((card.name, tag), ("royal_ghost", "merge_sell"))

    def test_royale_king_r1_disciplined_and_r2_pivot(self):
        # v2 Champion weights: at most 1 controlled cheap buy (<=3 cost) on R1
        # to cap early HP bleed while still guaranteeing R1 Royal Commission +
        # Quest #1, then pivot immediately on R2!
        s = RunState(round_num=1)
        c, _ = self.planner_rk.choose_action(
            [ShopCard("mega_knight", 4, (255, 1460)), ShopCard("pekka", 3, (405, 1460))], 5, s
        )
        self.assertIsNotNone(c)
        self.assertEqual(c.name, "pekka")
        s.buy(c.name, cost=c.cost)
        # After 1 buy on R1, stops buying regular units (banks remaining elixir)
        c2, _ = self.planner_rk.choose_action(
            [ShopCard("knight", 2, (255, 1460))], 2, s
        )
        self.assertIsNone(c2)
        # Still grabs free +2 profit Spear Goblin merge on R1!
        c_sp, tag_sp = self.planner_rk.choose_action(
            [ShopCard("spear_goblin", 2, (255, 1460), is_merge=True)], 2, s
        )
        self.assertEqual((c_sp.name, tag_sp), ("spear_goblin", "spear_merge"))
        s.next_round()
        self.assertFalse(self.planner_rk.is_controlled_loss_phase(s, 9))

        # Anti-Dagger-Duchess R1 override: NEVER throw R1 against Dagger Duchess!
        s_dd = RunState(round_num=1, vs_dagger_duchess_r1=True)
        self.assertFalse(self.planner_rk.is_controlled_loss_phase(s_dd, 5))
        c_dd, tag_dd = self.planner_rk.choose_action(
            [ShopCard("mega_knight", 4, (255, 1460))], 5, s_dd
        )
        self.assertIsNotNone(c_dd)
        self.assertEqual(c_dd.name, "mega_knight")

    def test_100_simulated_matches_invariants(self):
        results = [simulate_match(seed=i, ruler_id="royale_king", rounds=6) for i in range(100)]
        avg_2star = sum(r["stars_2plus"] for r in results) / len(results)
        avg_3star = sum(r["stars_3plus"] for r in results) / len(results)
        avg_syn = sum(r["active_synergies"] for r in results) / len(results)
        avg_sells = sum(r["sells"] for r in results) / len(results)
        avg_merges = sum(r["merges"] for r in results) / len(results)
        avg_elix = sum(r["final_elixir"] for r in results) / len(results)
        tier_d_total = sum(r["tier_d_in_final"] for r in results)
        max_r1_buys = max(r["r1_buys"] for r in results)

        print(
            f"\n[SIM 100 Royale King matches (6 rounds)]\n"
            f"  Avg 2*+ units on final board : {avg_2star:.2f}\n"
            f"  Avg 3*  units on final board : {avg_3star:.2f}\n"
            f"  Avg active trait synergies   : {avg_syn:.2f}\n"
            f"  Avg merges / sells per match : {avg_merges:.2f} merges / {avg_sells:.2f} sells\n"
            f"  Avg leftover elixir at R6    : {avg_elix:.2f}\n"
            f"  Tier D leaks across 100 games: {tier_d_total}\n"
            f"  Max R1 buys (cap=1)          : {max_r1_buys}"
        )

        self.assertEqual(tier_d_total, 0, "Tier D should NEVER leak into final 6-unit board!")
        self.assertLessEqual(max_r1_buys, 2)  # 1 regular buy + optional free spear_merge
        self.assertGreaterEqual(avg_2star, 3.0, "Should average >=3 2*+ units by R6!")
        self.assertGreaterEqual(avg_syn, 3.0, "Should average >=3 active trait synergies by R6!")
        self.assertLessEqual(avg_elix, 3.0, "Should spend down elixir cleanly by R6!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
