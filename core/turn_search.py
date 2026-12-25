"""
Pool-aware EV Turn Search Planner (P1 v2 — monotonic upgrade over DeployPlanner).

Unlike a scratch hand-weighted linear formula (v1 lost to greedy by starving
`plan_new` and misclassifying `merge_sell`), v2 preserves the validated
`DeployPlanner` backbone and layers four independently toggleable, exact
`PoolTracker`-backed upgrades on top:
1. `enable_star_spike_order`: strictly prioritize instant `4*`/`3*`/`2*` spikes
   over non-merging `2->3` buys, and rank `2->3` chases by exact pool odds.
2. `enable_dead_copy_gate`: skip buying a non-merging 3rd copy (`copies == 2`)
   when the remaining shared pool cannot physically finish `3*`.
3. `enable_pool_cycle_gate`: skip *paid* (-1 net) shop cycles when healthy and
   `expected_shop_merge_prob()` falls below `min_cycle_merge_prob` (saves elixir
   on dead boards while keeping free `spear_cycle` and `All-In` rolls active).
4. `enable_denial`: late-game (`round >= denial_min_round`) hate-draft of scarce
   4/5-Elixir troops that strictly block a scouted opponent's `3*` spike when
   no merge or synergy competes.

All knobs are exposed on `TurnSearchConfig` for P3 self-play / CMA-ES tuning.
"""

from dataclasses import dataclass

from config.rulers import DEFAULT_RULER
from config.target_comp import TARGET_COMP, TIER_SCORE, _TIER_OF
from config.traits import shared_traits_with, thresholds_completed
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from config.unit_roles import TIER_COMBAT_BONUS, troop_role
from core.pool_tracker import PoolTracker
from core.strategy import DeployPlanner, MAX_DISTINCT_TROOPS


@dataclass(frozen=True)
class TurnSearchConfig:
    """Toggleable P1 pool-aware upgrades (exposable to P3 CMA-ES / self-play)."""

    enable_star_spike_order: bool = True
    enable_dead_copy_gate: bool = True
    # Disabled by default after 1,000-seed ablation on tournament_lab.py:
    # - cycle_gate hurt by -1.01 troph/m (z=-2.53): rolling also finds synergies
    #   and Spear Goblin merges, not only existing odd-copy pairs.
    # - 4-player denial hurt by -0.22 troph/m (z=-1.31): paying 4-5 elixir helps
    #   the other two opponents; re-enable only for 1v1 finals tests.
    enable_pool_cycle_gate: bool = False
    min_cycle_merge_prob: float = 0.08
    enable_denial: bool = False
    denial_only_1v1: bool = False
    denial_min_round: int = 5
    denial_min_cost: int = 4
    denial_min_elixir_buffer: int = 2
    # Lot 1 A/B hooks (default OFF until z >= 2.5 promotion)
    denial_allow_key_3cost: bool = False
    denial_allow_4star: bool = False
    enable_2cost_4star_chase: bool = False
    # Keep high-odds 3* chase ahead of low-odds 3* chase (promoted by CMA-ES gen1)
    odds_tiebreak_weight: float = 10.0669


KEY_3COST_DENIAL = frozenset({"pekka", "valkyrie", "musketeer", "magic_archer"})


DEFAULT_SEARCH_CONFIG = TurnSearchConfig()


def _star_from_copies(copies):
    if copies >= 8:
        return 4
    if copies >= 4:
        return 3
    if copies >= 2:
        return 2
    return 1


def _instant_star_gain(prev_copies):
    """Return 4/3/2 if buying 1 copy completes that star tier immediately, else 0."""
    if prev_copies == 7:
        return 4
    if prev_copies == 3:
        return 3
    if prev_copies == 1:
        return 2
    return 0


class TurnSearchPlanner(DeployPlanner):
    """Pool-aware upgrade of `DeployPlanner` (live & simulator compatible)."""

    def __init__(
        self,
        reader,
        adb,
        tap_delay=0.14,
        ruler_id=DEFAULT_RULER,
        weights=None,
        search_config=None,
        dataset_collector=None,
    ):
        super().__init__(
            reader,
            adb,
            tap_delay=tap_delay,
            ruler_id=ruler_id,
            weights=weights,
            dataset_collector=dataset_collector,
        )
        self.search_config = search_config if search_config is not None else DEFAULT_SEARCH_CONFIG
        self.pool_tracker = PoolTracker()

    def _sync_tracker(self, state, cards, pool_tracker=None):
        tracker = pool_tracker if pool_tracker is not None else self.pool_tracker
        if pool_tracker is None:
            tracker.update_own(state.copies)
            tracker.update_shop([c.name for c in cards])
        return tracker

    def _is_dead_chase(self, name, state, tracker, is_merge=False):
        """True if buying a non-merging copy cannot reach the next star in the remaining pool.

        A live UI green merge arrow (`is_merge=True`) proves an immediate star upgrade
        is available right now, so it is NEVER a dead chase!
        """
        if is_merge:
            return False
        if not self.search_config.enable_dead_copy_gate or tracker is None:
            return False
        cur = state.copies.get(name, 0)
        if cur != 2 and not (4 <= cur < 7 and self.search_config.enable_2cost_4star_chase):
            return False
        odds = tracker.next_star_odds(name, include_shop=True)
        return not odds["feasible"]

    def _allow_4star_chase(self, name, state, tracker):
        """Allow copies 5-7 strictly in R5+ on uncontested 2-cost core carries (exp_04)."""
        if not self.search_config.enable_2cost_4star_chase or tracker is None:
            return False
        if state.round_num < 5 or unit_costs.get(name, 3) != 2:
            return False
        board_names = set(state.board_map.values())
        eff_plan = state.effective_plan()
        if (
            name not in board_names
            and name not in eff_plan
            and _TIER_OF.get(name) not in ("S", "A")
        ):
            return False
        odds = tracker.next_star_odds(name, include_shop=True)
        return bool(odds["feasible"])

    def _merge_sort_key(self, card, state, tracker):
        """Rank keep-merges by instant spike (4*>3*>2*) then pool feasibility & value."""
        name = card.name
        prev = state.copies.get(name, 0)
        if prev == 0 and card.is_merge:
            prev = 1
        inst = _instant_star_gain(prev)
        base_score = self._score_new_card(card, state)
        if not self.search_config.enable_star_spike_order:
            chase_3 = self.weights.chase_3star_bonus
            return (
                not state.is_protected(name),
                state.copies_to_next_star(name) - (chase_3 if state.star(name) >= 2 else 0.0),
                -base_score,
                card.cost,
            )

        # Tier 0: instant 4* / 3* / 2* (strictly highest instant value!)
        # Tier 1: non-merging 2->3 progress (ranked by live hit odds + tier)
        board_names = set(state.board_map.values())
        eff_plan = state.effective_plan()
        on_board_or_plan = (
            (name in board_names or name in eff_plan)
            if board_names
            else (name in eff_plan or state.is_protected(name))
        )
        if inst >= 4:
            rank_group = 0
        elif inst == 3:
            rank_group = 1
        elif inst == 2:
            rank_group = 2 if on_board_or_plan else 3
        else:
            rank_group = 4

        odds_bonus = 0.0
        if inst == 0 and tracker is not None:
            odds = tracker.next_star_odds(name, include_shop=True)
            if odds["feasible"]:
                odds_bonus = self.search_config.odds_tiebreak_weight * odds["prob_one_copy"]
            else:
                odds_bonus = -20.0

        tier_b = TIER_COMBAT_BONUS.get(_TIER_OF.get(name, "C"), 0.0) * 0.25
        return (
            rank_group,
            -(base_score + odds_bonus + tier_b),
            card.cost,
        )

    def _best_denial_card(self, affordable, state, tracker):
        """Return a high-value denial shop card when blocking an opponent's 3* spike."""
        cfg = self.search_config
        if not cfg.enable_denial or tracker is None:
            return None
        if cfg.denial_only_1v1 and getattr(state, "_alive_count", None) != 2:
            return None
        if state.round_num < cfg.denial_min_round:
            return None
        if not tracker.opponent_copies:
            return None
        best_card = None
        best_score = 0.0
        for c in affordable:
            if c.name in state.copies:
                continue
            cost_ok = (
                c.cost >= cfg.denial_min_cost
                or (cfg.denial_allow_key_3cost and c.name in KEY_3COST_DENIAL)
                or (cfg.denial_allow_4star and c.cost == 2)
            )
            if not cost_ok:
                continue
            if self.weights.mid_game_reserve > 0 and not self.is_all_in(state):
                if state.current_hp > self.weights.all_in_hp_threshold and (
                    c.cost + cfg.denial_min_elixir_buffer > state.round_peak_total_elixir
                ):
                    continue
            sig = tracker.evaluate_denial(c.name)
            blocks_spike = (
                sig.denies_3star
                or (cfg.denial_allow_4star and getattr(sig, "denies_4star", False))
                or (c.name == "mini_pekka" and sig.score >= 3.0)
            )
            if blocks_spike and sig.score > best_score:
                best_score = sig.score
                best_card = c
        return best_card

    def choose_action(self, cards, elixir, state, pool_tracker=None):
        """Select `(ShopCard, tag)` using validated DeployPlanner rules + pool awareness."""
        affordable = [c for c in cards if self._effective_cost(c, state) <= elixir]
        if not affordable:
            return None, "nothing affordable"

        # Mode A: keep Royale King R1 controlled-loss curve intact
        if self.is_controlled_loss_phase(state, elixir):
            return super().choose_action(cards, elixir, state)

        cfg = self.search_config
        active = state.active_troops()
        carries = state.carry_troops()
        all_in = self.is_all_in(state)
        tracker = self._sync_tracker(state, cards, pool_tracker=pool_tracker)

        # 0. ABSOLUTE #1 PRIORITY: Instant 3* power-spike (or optimal 4* on core board/plan carry only!)
        board_names = set(state.board_map.values())
        eff_plan = state.effective_plan()
        instant_3s = [
            c for c in affordable
            if _TIER_OF.get(c.name, "C") != "D"
            and (
                state.copies.get(c.name, 0) == 3
                or (
                    state.copies.get(c.name, 0) == 7
                    and (
                        c.name in board_names
                        or (not board_names and c.name in eff_plan)
                        or _TIER_OF.get(c.name) in ("S", "A")
                    )
                )
            )
        ]
        if instant_3s:
            instant_3s.sort(key=lambda c: self._merge_sort_key(c, state, tracker))
            return instant_3s[0], "merge"

        # 1. Spear Goblin MERGE (+2 pure elixir profit! Cap < 4 so it never stacks to x6!)
        #    Do NOT refresh the shop via Spear merge when a core board/plan 1*->2*
        #    upgrade is sitting in the exact same shop!
        has_core_2star_merge = any(
            not is_free_cycle_troop(c.name)
            and _TIER_OF.get(c.name, "C") != "D"
            and self._is_merge_candidate(c, state)
            and state.copies.get(c.name, 0) == 1
            and (c.name in board_names or c.name in eff_plan)
            for c in affordable
        )
        spear_merges = [
            c for c in affordable
            if is_free_cycle_troop(c.name)
            and self._is_merge_candidate(c, state)
            and state.copies.get(c.name, 0) < 4
        ]
        if spear_merges and not has_core_2star_merge:
            return spear_merges[0], "spear_merge"

        # 2. Merges (core keeps vs dead-copy-gated 2->3 vs merge_sell)
        #    Exclude already-3* troops at 4-6 copies unless selective 2-cost 4* chase is enabled.
        merges = [
            c for c in affordable
            if self._is_merge_candidate(c, state)
            and (
                not (4 <= state.copies.get(c.name, 0) < 7)
                or self._allow_4star_chase(c.name, state, tracker)
            )
        ]
        if merges:
            keep_merges = []
            sell_merges = []
            for c in merges:
                tier = _TIER_OF.get(c.name, "C")
                if tier == "D":
                    sell_merges.append(c)
                    continue
                already_2star = state.star(c.name) >= 2
                if c.name in state.pending_sell and not already_2star:
                    sell_merges.append(c)
                    continue
                is_weak_isolated = (
                    self.weights.sell_weak_c_merges
                    and not already_2star
                    and tier == "C"
                    and not state.is_protected(c.name)
                    and shared_traits_with(carries, c.name) == 0
                    and len(active) >= 4
                )
                if is_weak_isolated:
                    sell_merges.append(c)
                    continue
                # Pool-aware dead-copy gate: skip non-merging 3rd copy when no 4th left!
                if self._is_dead_chase(c.name, state, tracker, is_merge=c.is_merge):
                    continue
                max_distinct = self._max_distinct_troops(state)
                if (
                    already_2star
                    or state.is_protected(c.name)
                    or c.name in state.plan
                    or len(active) < max_distinct
                    or shared_traits_with(active, c.name) > 0
                    or tier in ("S", "A")
                ):
                    keep_merges.append(c)
                else:
                    sell_merges.append(c)

            if keep_merges:
                keep_merges.sort(key=lambda c: self._merge_sort_key(c, state, tracker))
                return keep_merges[0], "merge"

            if sell_merges:
                sell_merges.sort(key=lambda c: (c.cost, state.copies_to_next_star(c.name)))
                return sell_merges[0], "merge_sell"

        # 3. Dynamic New Troop Selection (exact same validated backbone)
        new_cards = [c for c in affordable if c.name not in state.copies]
        scored = [
            (self._score_new_card(c, state), thresholds_completed(active, c.name), c)
            for c in new_cards
            if not is_free_cycle_troop(c.name)
        ]
        # In R4+ once our 6-unit comp is already built, do NOT clog the bench with
        # off-plan Tier C 1* units just for a stray single-trait synergy — save elixir to
        # roll for 3* upgrades unless the card is in `state.plan`, Tier S/A/B, or hits
        # a major synergy spike (comp >= 2)!
        max_distinct = self._max_distinct_troops(state)
        late_full_comp = (state.round_num >= 4 and len(active) >= max_distinct)
        synergy_cards = [
            (sc, comp, c) for sc, comp, c in scored
            if comp > 0
            and _TIER_OF.get(c.name) != "D"
            and (
                not late_full_comp
                or c.name in state.plan
                or _TIER_OF.get(c.name) in ("S", "A", "B")
                or comp >= 2
            )
        ]
        if synergy_cards and (
            len(active) < max_distinct
            or any(not state.is_protected(n) for n in active)
        ):
            free_first = self._is_free_first_buy(state)
            synergy_cards.sort(
                key=lambda x: (-x[1], -x[0], -x[2].cost if free_first else x[2].cost)
            )
            return synergy_cards[0][2], "synergy"

        if len(active) < max_distinct:
            viable = [
                (sc, c) for sc, _, c in scored
                if sc >= self.weights.min_new_score and (c.name in TARGET_COMP or sc >= 6.0)
            ]
            if viable:
                free_first = self._is_free_first_buy(state)
                viable.sort(key=lambda x: (-x[0], -x[1].cost if free_first else x[1].cost))
                return viable[0][1], "plan_new"

        # 3c. Late-game surgical denial (only when no merge/synergy/plan card won!)
        den_card = self._best_denial_card(affordable, state, tracker)
        if den_card is not None and elixir >= den_card.cost + (0 if all_in else cfg.denial_min_elixir_buffer):
            return den_card, "denial"

        # 4. Free Spear Goblin shop cycle (0 net cost!)
        #    Under `invita_la_casa`, never spend a FREE buy on 2-cost Spear if a 3/4/5-cost exists!
        if self.ruler.enable_shop_cycling and not (
            self._is_free_first_buy(state) and any(c.cost >= 3 for c in affordable)
        ):
            spears = [
                c for c in affordable
                if is_free_cycle_troop(c.name) and state.copies.get(c.name, 0) < 4
            ]
            if spears:
                return spears[0], "spear_cycle"

        # 5. Pool-aware paid shop cycle gate (healthy mid-game only!)
        if (
            cfg.enable_pool_cycle_gate
            and not all_in
            and tracker is not None
            and self.ruler.enable_shop_cycling
            and state.round_cycle_buys < self.weights.max_cycle_buys
        ):
            merge_prob = tracker.expected_shop_merge_prob(include_shop=True)
            if merge_prob < cfg.min_cycle_merge_prob:
                return None, "saving_low_odds"

        # Delegate remaining paid-cycle logic directly to validated DeployPlanner,
        # excluding any dead-chase card already rejected by `enable_dead_copy_gate`.
        safe_cards = [c for c in cards if not self._is_dead_chase(c.name, state, tracker)]
        if not safe_cards:
            return None, "dead_copy_blocked"
        return super().choose_action(safe_cards, elixir, state)

    def _wanted_unaffordable_card(self, cards, elixir, state, pool_tracker=None):
        """Filter out dead-chase 3rd copies so play() never sells bench units for blocked cards."""
        tracker = self._sync_tracker(state, cards, pool_tracker=pool_tracker)
        safe_cards = [
            c for c in cards
            if not self._is_dead_chase(c.name, state, tracker, is_merge=c.is_merge)
        ]
        return super()._wanted_unaffordable_card(safe_cards, elixir, state)

    def score_shop(self, cards, elixir, state, pool_tracker=None):
        """Return diagnostic ranking of affordable shop cards for EV autopsy."""
        tracker = self._sync_tracker(state, cards, pool_tracker=pool_tracker)
        merge_prob = tracker.expected_shop_merge_prob(include_shop=True) if tracker else 0.0
        rows = []
        for c in cards:
            if c.cost > elixir:
                continue
            prev = state.copies.get(c.name, 0)
            odds = tracker.next_star_odds(c.name, include_shop=True) if tracker else None
            den = tracker.evaluate_denial(c.name) if tracker else None
            rows.append({
                "card": c.name,
                "cost": c.cost,
                "owned": prev,
                "instant_star": _instant_star_gain(prev),
                "feasible_next": odds["feasible"] if odds else True,
                "next_odds": round(odds["prob_one_copy"], 4) if odds else 0.0,
                "denial_score": round(den.score, 2) if den else 0.0,
                "shop_merge_prob": round(merge_prob, 4),
            })
        rows.sort(key=lambda r: (-r["instant_star"], -r["next_odds"], -r["denial_score"]))
        return rows
