"""
Stockfish v3 — Unified TurnTreeSolver for Royale King (`core/turn_tree_solver.py`).

Replaces the rigid Step 0->5 heuristic cascade for `royale_king` with a single
vectorized NumPy lookahead tree search (`~4-7 ms` CPU single-thread) evaluating
ALL legal shop actions in one common Expected Tournament Trophy currency:

    Q(s, a) = V_stockfish(s') + w_bellman * B_next(s') + prior(a)

where:
1. Legal Action Set `A(s)`:
   - `STOP` (save/bank elixir for future rounds).
   - `KEEP` (`merge`, `synergy`, `plan_new`) — with zero `TARGET_COMP` straightjacket,
     dynamic S12 4/4 & 6/6 synergy pivots, and Bayesian pool-depth reachability.
   - `SPEAR_ATM` (hold 1* `spear_goblin` on a spare bench slot so future copies
     convert into `+2` pure elixir profit via `spear_merge`!).
   - `CASHOUT` (`spear_merge`, `merge_sell`, `spear_cycle`, paid `cycle`) with
     strict anti-bench-lock discipline (never cycling owned 2/3-cost units!).
   - `SELL_TO_FUND` (planned liquidation of minimum-impact bench units to afford
     high-value unaffordable 3*/4*/2* merges or 4-trait spikes without destroying
     the current shop!).
2. Batched Value Evaluation `V_stockfish(s')`:
   - Optimal `team_cap` lineup `F*(s')` + `NeuralCombatSurrogate` (`90.9%` v2 acc)
     scaled by Markovian 4-player ICM (`analyze_icm_markov`).
   - On-policy `TournamentValueNet` `V_phi(s')` with survival-discounted elixir
     scaling (eliminates late-game R5-R7 elixir hoarding).
   - Pool-aware scaling potential: 3-copy/7-copy completion odds (with diminishing
     returns beyond 2 simultaneous chases), deep-pool 2/3-cost 3* reachability,
     4/4 & 6/6 S12 trait trajectories weighted by Bayesian pool availability,
     early Goblin elixir engine, Spear ATM option equity, and anti-bench-lock
     congestion guard.
3. Exact Bellman Fresh-Shop Continuation `B_next(s')`:
   - Telescoping hypergeometric Bayesian `grouped_chance_buckets` (zero Monte Carlo
     variance) with multi-roll continuation scaling when `elixir' >= 3`.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np

from config.quest_rewards import choose_ids, score_any
from config.target_comp import _TIER_OF
from config.traits import TROOP_TRAITS, shared_traits_with, thresholds_completed, trait_counts
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from config.unit_roles import combat_power
from core.combat_surrogate import encode_team
from core.tournament_value_net import encode_tournament_state

# High-value Season 12 4/4 & 6/6 combat traits validated on FastFight v2
STRONG_4TRAITS = frozenset({
    "tank",
    "warrior",
    "ace",
    "clan",
    "noble",
    "forest",
    "superstar",
})

TRAIT_MEMBERS = {}
for _troop, _trs in TROOP_TRAITS.items():
    for _tr in _trs:
        TRAIT_MEMBERS.setdefault(_tr, []).append(_troop)

_TIER_VAL = {"S": 1.0, "A": 0.85, "B": 0.65, "C": 0.35, "D": 0.0}


def _star_of(cnt: int) -> int:
    if cnt >= 8:
        return 4
    if cnt >= 4:
        return 3
    if cnt >= 2:
        return 2
    return 1


def _slots_used(copies: dict) -> int:
    slots = 0
    for c in (copies or {}).values():
        if c > 0:
            slots += bin(int(c)).count("1")
    return slots


def _board_star_power(copies: dict) -> float:
    pwr = 0.0
    for cnt in (copies or {}).values():
        if cnt > 0:
            st = _star_of(cnt)
            pwr += float(st * st)
    return max(1.0, pwr)


@dataclass(frozen=True)
class TurnTreeConfig:
    """Validated Stockfish v3 TurnTreeSolver hyperparameters for Royale King."""

    w_vphi: float = 0.90
    w_combat: float = 0.90
    w_margin: float = 0.45
    # Survival-discounted liquid elixir scaling (zero hoarding on R5-R7 / All-In / 1v1)
    w_elx_early: float = 0.10
    w_elx_mid: float = 0.00
    w_elx_late: float = 0.00
    vphi_elx_scale_early: float = 0.50
    vphi_elx_scale_mid: float = 0.25
    vphi_elx_scale_late: float = 0.05
    # Exact Bellman Bayesian fresh-shop continuation
    w_bellman: float = 1.40
    bellman_multi_roll: float = 0.85
    bellman_max_buckets: int = 6
    # Star-concentration, deep-pool 3* focus & S12 4/4 trait trajectories
    w_3star_finish_bonus: float = 2.50
    w_3copy_pot: float = 4.50
    w_3copy_diminish: float = 0.40
    w_7copy_pot: float = 8.50
    w_2star_pool: float = 1.80
    w_1star_pair: float = 0.45
    w_high_cost_1s_pen: float = 0.60
    w_4trait_3of4: float = 2.00
    w_4trait_active: float = 2.80
    w_offboard_pen: float = 0.65
    w_bench_full_pen: float = 1.80
    w_spear_atm: float = 2.40
    w_goblin_engine: float = 1.00
    w_cycle_pair_opt: float = 0.60
    w_contest_pen: float = 0.85
    roll_urgency_boost: float = 1.20
    allow_45_3star_r: int = 5
    max_paid_cycles: int = 14
    live_opp_blend_multi: float = 0.0
    live_opp_blend_1v1: float = 0.35
    liq_unused_2s_r: int = 4
    # Step 4 validated switches
    enable_pool_trait_reach: bool = True
    enable_4trait_emblem_quest: bool = True
    # Step 5 optional PolicyNet v3 tie-break (enabled only after CRN promotion!)
    enable_policy_tiebreak: bool = False
    policy_q_weight: float = 0.30
    # Optional exploration temperature used strictly during Step 5 on-policy data collection
    explore_temp: float = 0.0


DEFAULT_TURN_TREE_CONFIG = TurnTreeConfig()


class TurnTreeSolver:
    """Unified vectorized Turn-Tree Search engine specialized for Royale King."""

    def __init__(self, planner, config: TurnTreeConfig | None = None):
        self.planner = planner
        self.config = config if config is not None else DEFAULT_TURN_TREE_CONFIG
        self._field_cache = None  # (cache_key, field)
        self._rng = None

    def is_controlled_loss_phase(self, state, elixir) -> bool:
        """Royale King macro opening: 0-buy R1 + adaptive R2 ONLY if won R1 at 10 HP."""
        if state.pivoted:
            return False
        if state.round_num == 1:
            if state.vs_dagger_duchess_r1 or state.current_hp <= 7 or (elixir is not None and elixir >= 10):
                state.pivoted = True
                return False
            return True
        if state.round_num == 2 and not state.vs_dagger_duchess_r1:
            if state.loss_bonuses == 0 and state.current_hp >= 10 and (elixir is None or elixir < 11):
                return True
            state.pivoted = True
            return False
        state.pivoted = True
        return False

    def loss_phase_buy_cap(self, state) -> int:
        """Strictly 0 buys during Royale King R1 controlled-loss (except free/spear_merge)."""
        return 0

    def _cached_opt_field(self, units_dict, state, team_cap, opp_emb=None, mods=None, rounds_lost=None):
        from core.expectimax_planner import select_optimal_field

        p = self.planner
        rl = state.loss_bonuses if rounds_lost is None else int(rounds_lost)
        ex_tr = dict((mods or {}).get("extra_traits") if mods is not None else (getattr(state, "extra_traits", None) or {}))
        n_eq = len((mods or {}).get("equipments") if mods is not None else (getattr(state, "equipped_items", ()) or ()))
        n_dum = int((mods or {}).get("num_dummies") if mods is not None else getattr(state, "num_dummies", 0))
        u_kos = int((mods or {}).get("undead_kos") if mods is not None else getattr(state, "undead_kos", 0))
        has_opp = opp_emb is not None
        key = (
            state.round_num,
            team_cap,
            tuple(sorted((k, int(v)) for k, v in (units_dict or {}).items() if int(v) > 0)),
            tuple(sorted(ex_tr.items())),
            n_eq,
            n_dum,
            u_kos,
            has_opp,
        )
        if not has_opp and self._field_cache is not None and self._field_cache[0] == key:
            return self._field_cache[1]
        fld = select_optimal_field(
            units_dict,
            state,
            team_cap,
            p.surrogate,
            round_num=state.round_num,
            ruler_type=p._surrogate_ruler_id(),
            rounds_lost=rl,
            extra_traits=ex_tr,
            num_equipments=n_eq,
            num_dummies=n_dum,
            undead_kos=u_kos,
            opp_emb=opp_emb,
            two_pass=False,
            exact_subset_limit=28,
            margin_weight=p.expectimax_config.lineup_margin_w,
        )
        if not has_opp:
            self._field_cache = (key, fld)
        return fld

    def _fast_opt_field(self, copies_dict, state, team_cap, base_field=None, changed_troop=None):
        """Generate candidate optimal `team_cap` fields for a child roster cleanly & fast."""
        # Zero-approximation shortcut: upgrading an already-deployed unit needs 0 swaps!
        if base_field and changed_troop is not None:
            if (
                len(base_field) == team_cap
                and any(nm == changed_troop for nm, _ in base_field)
                and all(copies_dict.get(nm, 0) > 0 and nm not in state.pending_sell for nm, _ in base_field)
            ):
                return [[(nm, _star_of(copies_dict[nm])) for nm, _ in base_field]]

        units = []
        extra = []
        for nm, cnt in copies_dict.items():
            if cnt <= 0 or nm in state.pending_sell or _TIER_OF.get(nm) == "D":
                continue
            rem = int(cnt)
            first = True
            for st, need in ((4, 8), (3, 4), (2, 2), (1, 1)):
                while rem >= need:
                    if first:
                        units.append((nm, st))
                        first = False
                    else:
                        extra.append((nm, st))
                    rem -= need
        if not units:
            for nm, cnt in copies_dict.items():
                if cnt > 0:
                    units.append((nm, _star_of(cnt)))
        if len(units) <= team_cap:
            if len(units) < team_cap and extra:
                extra.sort(key=lambda u: -u[1])
                return [(units + extra)[:team_cap]]
            return [units]

        if base_field and changed_troop is not None:
            cur_map = {nm: st for nm, st in units}
            kept = [(nm, cur_map[nm]) for nm, _ in base_field if nm in cur_map]
            if len(kept) == team_cap:
                cands = [kept]
                if changed_troop in cur_map and all(nm != changed_troop for nm, _ in kept):
                    new_u = (changed_troop, cur_map[changed_troop])
                    for i in range(team_cap):
                        alt = list(kept)
                        alt[i] = new_u
                        cands.append(alt)
                return cands

        active = [n for n, _ in units]
        carries = [n for n, st in units if st >= 2]
        ranked = sorted(units, key=lambda u: -combat_power(u[0], u[1], active, carries))
        top_f = ranked[:team_cap]
        cands = [top_f]
        if len(ranked) > team_cap:
            b0 = ranked[team_cap]
            for i in range(max(0, team_cap - 3), team_cap):
                alt = list(top_f)
                alt[i] = b0
                cands.append(alt)
        return cands

    def _plan_sell_victims(self, wanted_card, cards, elixir, state, base_field_names):
        """Plan minimum-impact sell victims to fund `wanted_card` without selling 3*/4* cores."""
        eff_cost = self.planner._effective_cost(wanted_card, state)
        deficit = eff_cost - elixir
        if deficit <= 0:
            return [], 0
        shop_names = {c.name for c in cards}
        cur = state.copies.get(wanted_card.name, 0)
        is_3s = cur in (3, 7)
        live_board_names = set(state.board_map.values()) if getattr(state, "board_map", None) else set()

        pool_v = []
        for nm, cnt in state.copies.items():
            if cnt <= 0 or nm == wanted_card.name or nm in shop_names:
                continue
            st = _star_of(cnt)
            # Hard guardrail: NEVER sell 3*/4* carries or 1-away-from-3*/4* pairs!
            if st >= 3 or cnt in (3, 7):
                continue
            # Live tablet safety: DeployPlanner._sell_bench_unit only sells bench units,
            # never 1* units standing solely on the active board (`state.board_map`)!
            if live_board_names and cnt == 1 and nm in live_board_names:
                continue
            sv = sell_value(nm, star=st)
            if nm in state.pending_sell or _TIER_OF.get(nm) == "D":
                pool_v.append((0, -sv, nm, cnt, sv))
            elif is_free_cycle_troop(nm) and cnt == 1:
                pool_v.append((1, -sv, nm, cnt, sv))
            elif cnt == 1 and nm not in base_field_names:
                pool_v.append((2, -sv, nm, cnt, sv))
            elif cnt == 1 and not state.is_protected(nm):
                pool_v.append((3, -sv, nm, cnt, sv))
            elif is_3s and cnt == 1:
                pool_v.append((4, -sv, nm, cnt, sv))
            elif is_3s and cnt == 2 and nm not in base_field_names:
                pool_v.append((5, -sv, nm, cnt, sv))

        pool_v.sort()
        victims = []
        tot_ref = 0
        for _, _, nm, cnt, sv in pool_v:
            victims.append((nm, cnt, sv))
            tot_ref += sv
            if tot_ref >= deficit:
                return victims, tot_ref
        return None, 0

    def _scaling_potential(
        self,
        copies: dict,
        field: list,
        elixir: int,
        state,
        post_rem: dict,
        tot_rem: float,
        opp_trait_contest: dict,
        max_slots: int,
        v_elx_ref: float,
    ) -> float:
        """Compute multi-round scaling, 3* focus, 4/4 trait trajectory, and bench health."""
        cfg = self.config
        rnd = state.round_num
        field_names = {n for n, _ in field}
        pending = state.pending_sell
        future_horizon = 1.0 if (rnd <= 4 and state.current_hp >= 5) else (0.75 if rnd <= 6 else 0.45)

        val = 0.0
        n_offboard_1s = 0
        three_copy_vals = []

        for nm, cnt in copies.items():
            if cnt <= 0 or nm in pending or _TIER_OF.get(nm) == "D":
                continue
            cost = unit_costs.get(nm, 3)
            tier_w = _TIER_VAL.get(_TIER_OF.get(nm, "B"), 0.65)
            rem = post_rem.get(nm, 0.0)
            p_1shop = min(1.0, 3.0 * rem / max(1.0, tot_rem)) if rem > 0.05 else 0.0

            if is_free_cycle_troop(nm) and cnt == 1:
                p_hit_soon = 1.0 - (1.0 - p_1shop) ** 6
                val += 2.0 * v_elx_ref + cfg.w_spear_atm * p_hit_soon
                continue

            if cnt >= 8:
                val += cfg.w_3star_finish_bonus * 2.4
            elif cnt >= 4:
                if nm in field_names:
                    val += cfg.w_3star_finish_bonus * (0.90 + 0.08 * cost)
                if cnt == 7 and rem >= 0.4:
                    p_hit = 1.0 - (1.0 - p_1shop) ** (5 + min(7, elixir // 2))
                    val += cfg.w_7copy_pot * p_hit * (0.7 + 0.3 * tier_w)
            elif cnt == 3:
                if rem >= 0.30:
                    est_rolls = 5 + min(7, elixir // 2) + (3 if rnd <= 5 else 1)
                    p_hit = 1.0 - (1.0 - p_1shop) ** est_rolls
                    on_board_mult = 1.15 if nm in field_names else 0.80
                    cost_mult = 0.90 + 0.06 * cost
                    three_copy_vals.append(
                        cfg.w_3copy_pot * p_hit * on_board_mult * cost_mult * (0.65 + 0.35 * tier_w)
                    )
            elif cnt == 2:
                if nm in field_names:
                    reach_3s = min(1.0, max(0.0, rem - 1.0) / 3.5)
                    val += cfg.w_2star_pool * future_horizon * (0.35 + 0.65 * reach_3s) * (0.6 + 0.4 * tier_w)
                else:
                    val -= 0.35
            elif cnt == 1:
                if nm in field_names:
                    pool_depth = min(1.0, rem / 5.0)
                    val += cfg.w_1star_pair * future_horizon * pool_depth * (0.5 + 0.5 * tier_w)
                    if cost >= 4 and rnd <= 4:
                        val -= cfg.w_high_cost_1s_pen * (cost - 3)
                else:
                    n_offboard_1s += 1

            if nm == "goblin" and nm in field_names and rnd <= 4:
                st = _star_of(cnt)
                gob_elx = 1.0 if st == 1 else (2.0 if st == 2 else 4.0)
                rounds_rem = max(1.0, 5.0 - rnd)
                val += cfg.w_goblin_engine * gob_elx * min(2.5, rounds_rem) * 0.30

        if three_copy_vals:
            three_copy_vals.sort(reverse=True)
            for idx_3c, v3 in enumerate(three_copy_vals):
                val += v3 if idx_3c < 2 else (v3 * cfg.w_3copy_diminish)

        if n_offboard_1s > 0:
            val -= cfg.w_offboard_pen * n_offboard_1s * (1.25 if rnd >= 4 else 0.70)

        # Anti-bench-lock congestion penalty
        slots = _slots_used(copies)
        if slots >= max_slots:
            val -= cfg.w_bench_full_pen * 2.2
        elif slots == max_slots - 1:
            val -= cfg.w_bench_full_pen * 0.85

        # Dynamic S12 4/4 & 6/6 Trait Trajectory + Bayesian Pool Reachability
        tc = trait_counts(list(field_names))
        for tr, ex in (getattr(state, "extra_traits", None) or {}).items():
            tc[tr] = tc.get(tr, 0) + int(ex)
        for tr, cnt_t in tc.items():
            if tr not in STRONG_4TRAITS:
                continue
            contest_n = opp_trait_contest.get(tr, 0)
            contest_mult = 0.65 if contest_n >= 2 else (0.85 if contest_n == 1 else 1.0)
            if cnt_t >= 6:
                val += cfg.w_4trait_active * 2.0
            elif cnt_t >= 4:
                val += cfg.w_4trait_active * (1.25 if tr == "tank" else 1.0)
            elif cnt_t == 3 and rnd <= 5:
                val += cfg.w_4trait_3of4 * future_horizon * contest_mult
                if cfg.enable_pool_trait_reach:
                    avail_missing = sum(
                        post_rem.get(u, 0.0) for u in TRAIT_MEMBERS.get(tr, ()) if u not in field_names
                    )
                    if avail_missing < 1.5:
                        val -= 0.75
                    elif avail_missing >= 5.0:
                        val += 0.35
            elif cnt_t == 2 and rnd <= 4 and contest_n >= 2:
                val -= cfg.w_contest_pen * 0.25

        return val

    def choose_action(self, cards, elixir, state, pool_tracker=None, rng=None):
        """Select optimal `(ShopCard | None, tag)` via unified batched TurnTree search."""
        p = self.planner
        ecfg = p.expectimax_config
        cfg = self.config

        if not cards or elixir is None:
            return None, "nothing affordable"

        affordable = [c for c in cards if p._effective_cost(c, state) <= elixir]

        # Explicit Lot 3 unconditional 3*/4* flag (if enabled via config or env)
        if ecfg.enable_unconditional_3star or os.environ.get("MT_UNCONDITIONAL_3STAR", "0") == "1":
            uncond = [c for c in affordable if state.copies.get(c.name, 0) in (3, 7)]
            if uncond:
                uncond.sort(key=lambda c: (-state.copies.get(c.name, 0), -c.cost))
                return uncond[0], "merge"

        # Explicit Lot 3 1v1 belief denial flag or search_config.enable_denial (off by default)
        tracker = p._sync_tracker(state, cards, pool_tracker=pool_tracker)
        is_1v1 = getattr(state, "_alive_count", None) == 2
        board_names = set(state.board_map.values())
        eff_plan = state.effective_plan()

        # Absolute P0 invariant: NEVER let a paid cycle or STOP beat an affordable instant 3*/4* merge!
        instant_34 = [
            c for c in affordable
            if not is_free_cycle_troop(c.name)
            and _TIER_OF.get(c.name, "C") != "D"
            and (
                state.copies.get(c.name, 0) == 3
                or (
                    state.copies.get(c.name, 0) == 7
                    and (
                        not board_names
                        or c.name in board_names
                        or _TIER_OF.get(c.name) in ("S", "A")
                    )
                )
                or (
                    c.is_merge
                    and state.copies.get(c.name, 0) in (2, 4)
                    and c.name in board_names
                )
            )
        ]
        if len(instant_34) == 1:
            return instant_34[0], "merge"
        if len(instant_34) >= 2:
            instant_34.sort(
                key=lambda c: (
                    -state.copies.get(c.name, 0),
                    0 if c.name in board_names else 1,
                    -c.cost,
                )
            )
            return instant_34[0], "merge"

        # Instant Spear Goblin merge (+2 pure elixir profit) when no instant 3*/4* or core board/plan 2* competes
        has_core_merge = any(
            not is_free_cycle_troop(c.name)
            and _TIER_OF.get(c.name, "C") != "D"
            and (
                state.copies.get(c.name, 0) in (3, 7)
                or (
                    c.is_merge
                    and state.copies.get(c.name, 0) in (2, 4)
                    and c.name in board_names
                )
                or (
                    state.copies.get(c.name, 0) == 1
                    and (c.name in board_names or c.name in eff_plan)
                )
            )
            for c in affordable
        )
        if not has_core_merge:
            spear_merges = [
                c for c in affordable
                if is_free_cycle_troop(c.name)
                and (state.copies.get(c.name, 0) in (1, 3) or c.is_merge)
                and state.copies.get(c.name, 0) < 4
            ]
            if spear_merges:
                return spear_merges[0], "spear_merge"

        if (ecfg.enable_belief_1v1_denial or os.environ.get("MT_BELIEF_1V1_DENIAL", "0") == "1") and is_1v1 and state.round_num >= 4:
            has_merge_or_syn = any(
                p._is_merge_candidate(c, state) or thresholds_completed(state.active_troops(), c.name) > 0
                for c in affordable
                if _TIER_OF.get(c.name, "C") != "D"
            )
            if not has_merge_or_syn:
                best_d, best_sc = None, 8.0
                for c in affordable:
                    if c.name in state.copies or _TIER_OF.get(c.name) == "D":
                        continue
                    sig = tracker.evaluate_denial(c.name, is_1v1=True, round_num=state.round_num, enable_1v1_boost=True)
                    if (sig.denies_4star or sig.denies_3star) and sig.score > best_sc:
                        best_sc = sig.score
                        best_d = c
                if best_d is not None and elixir >= best_d.cost + (0 if p.is_all_in(state) else 2):
                    if hasattr(state, "denial_holds"):
                        state.denial_holds.add(best_d.name)
                    return best_d, "denial"

        mod = p._modifier(state)
        free_first = p._is_free_first_buy(state)
        icm = p._icm_for(state)
        all_in = p.is_all_in(state)
        is_ghost = bool(getattr(state, "next_opp_is_ghost", False))
        team_cap = p._team_cap(state)
        max_slots = team_cap + 5
        merge_elx_active = "merge_elixir" in (getattr(state, "rewards_taken", ()) or ())
        sell_next_orb = int(mod.sell_next_round_elixir)

        r_id = p._surrogate_ruler_id()
        ex_tr = dict(getattr(state, "extra_traits", None) or {})
        n_eq = len(getattr(state, "equipped_items", ()) or ())
        n_dum = int(getattr(state, "num_dummies", 0))
        u_kos = int(getattr(state, "undead_kos", 0))
        live_opp = p._live_scout_opp_emb(state)
        opp_blend = cfg.live_opp_blend_1v1 if is_1v1 else cfg.live_opp_blend_multi

        base_field = self._cached_opt_field(
            state.copies, state, team_cap, opp_emb=(live_opp if opp_blend > 0.0 else None)
        )
        base_field_names = {n for n, _ in base_field}

        ctx = p.bellman._context_from_state(state, team_cap=team_cap, ruler_id="royale_king", tracker=tracker)
        post_rem = tracker.bayesian_remaining_map(
            round_num=state.round_num, alive_opponents=ctx["alive_opps"], include_shop=True
        )
        tot_rem = max(1.0, sum(post_rem.values()))
        opp_trait_contest = {}
        if tracker.opponent_copies:
            for omap in tracker.opponent_copies.values():
                oc = trait_counts([u for u, cnt in omap.items() if cnt > 0])
                for tr, cnt_t in oc.items():
                    if cnt_t >= 2:
                        opp_trait_contest[tr] = opp_trait_contest.get(tr, 0) + 1

        if all_in or is_1v1 or state.round_num >= 5 or state.current_hp <= 4:
            vphi_elx_scale = cfg.vphi_elx_scale_late
            w_elx_extra = cfg.w_elx_late
        elif is_ghost and state.current_hp >= 5 and state.round_num <= 5:
            vphi_elx_scale = min(1.0, cfg.vphi_elx_scale_early * 1.25)
            w_elx_extra = cfg.w_elx_early * 1.4
        elif state.round_num <= 3 and state.current_hp >= 6:
            vphi_elx_scale = cfg.vphi_elx_scale_early
            w_elx_extra = cfg.w_elx_early
        else:
            vphi_elx_scale = cfg.vphi_elx_scale_mid
            w_elx_extra = cfg.w_elx_mid

        v_elx_ref = max(0.35, w_elx_extra + 0.40 * vphi_elx_scale)
        icm_swing = max(4.5, float(icm.marginal_swing)) * cfg.w_combat
        if is_1v1:
            icm_swing = max(icm_swing, 16.0)
        elif is_ghost and state.current_hp >= 6:
            icm_swing *= 0.65

        n_3cop = sum(1 for nm, cnt in state.copies.items() if cnt == 3 and _TIER_OF.get(nm) != "D")
        active = state.active_troops()
        n_distinct_active = len(active)
        base_tc = trait_counts(list(base_field_names))
        for tr, ex in ex_tr.items():
            base_tc[tr] = base_tc.get(tr, 0) + int(ex)
        all_2star_full = (
            n_distinct_active >= team_cap
            and state.round_num >= 4
            and all(
                cnt >= 2
                for nm, cnt in state.copies.items()
                if cnt > 0 and nm not in state.pending_sell and _TIER_OF.get(nm) != "D"
            )
        )
        cur_slots = _slots_used(state.copies)
        paid_cap = cfg.max_paid_cycles + (6 if (all_in or is_1v1 or state.round_num >= 6) else 0) + mod.extra_cycle_buys
        paid_cycles_allowed = (state.round_cycle_buys < paid_cap)
        blocked_dead_chase = False

        # --- Build complete legal action set A(s) ---
        actions = [{
            "card": None,
            "tag": "stop",
            "copies": dict(state.copies),
            "elixir": int(elixir),
            "refreshes": False,
            "changed_troop": None,
            "bonus": 0.0,
            "is_stf": False,
            "check_2s_full": False,
        }]

        for c in cards:
            eff_c = p._effective_cost(c, state)
            cur = state.copies.get(c.name, 0)
            tier = _TIER_OF.get(c.name, "C")
            is_spear = is_free_cycle_troop(c.name)

            if eff_c <= elixir:
                # 1. Spear Goblin Merge (+2 pure elixir profit + frees slot!)
                if is_spear and (cur in (1, 3) or c.is_merge) and cur < 4:
                    nc = dict(state.copies)
                    nc.pop(c.name, None)
                    ne = elixir - eff_c + 1 + (1 if merge_elx_active else 0) + sell_value(c.name, star=2) + sell_next_orb
                    actions.append({
                        "card": c, "tag": "spear_merge", "copies": nc, "elixir": ne,
                        "refreshes": True, "changed_troop": None, "bonus": 0.70, "is_stf": False,
                        "check_2s_full": False,
                    })
                    continue

                # 2. Spear Goblin ATM (only if >= 2 free slots) & Spear Cycle (0 slots, 0 cost)
                if is_spear and cur == 0:
                    if cur_slots <= max_slots - 2:
                        nc_atm = dict(state.copies)
                        nc_atm[c.name] = 1
                        actions.append({
                            "card": c, "tag": "plan_new", "copies": nc_atm, "elixir": elixir - eff_c,
                            "refreshes": True, "changed_troop": None, "bonus": 0.25, "is_stf": False,
                            "check_2s_full": False,
                        })
                    if cur_slots < max_slots:
                        ne_cyc = elixir - eff_c + sell_value(c.name, star=1) + sell_next_orb
                        actions.append({
                            "card": c, "tag": "spear_cycle", "copies": dict(state.copies), "elixir": ne_cyc,
                            "refreshes": True, "changed_troop": None, "bonus": 0.20, "is_stf": False,
                            "check_2s_full": False,
                        })
                    continue

                # 3. KEEP (merge / 3* / 4* / synergy / carry)
                allow_keep = (tier != "D")
                live_green_upgrade = (
                    c.is_merge
                    and cur in (2, 4)
                    and c.name in board_names
                    and not is_spear
                    and tier != "D"
                )
                completes_strong_4 = any(
                    tr in STRONG_4TRAITS and base_tc.get(tr, 0) in (3, 5)
                    for tr in TROOP_TRAITS.get(c.name, ())
                )
                if 4 <= cur < 7 and not live_green_upgrade:
                    allow_keep = (
                        cur == 6
                        and (c.name in base_field_names or tier in ("S", "A"))
                        and tracker.remaining(c.name, include_shop=True) >= 1
                    )
                if cur == 7 and board_names and c.name not in board_names and tier not in ("S", "A"):
                    allow_keep = False
                if cur == 2 and not live_green_upgrade:
                    if p._is_dead_chase(c.name, state, tracker, is_merge=c.is_merge):
                        allow_keep = False
                        blocked_dead_chase = True
                    elif tracker.remaining(c.name, include_shop=True) < 1:
                        allow_keep = False
                        blocked_dead_chase = True
                    elif c.cost >= 4 and state.round_num < cfg.allow_45_3star_r and not is_1v1:
                        allow_keep = False
                if cur == 0 and not c.is_merge:
                    # Skip off-plan Tier-C 1* when board already has full team_cap in R4+ (comp < 2)
                    if (
                        n_distinct_active >= team_cap
                        and state.round_num >= 4
                        and tier == "C"
                        and c.name not in eff_plan
                        and thresholds_completed(active, c.name) < 2
                    ):
                        allow_keep = False
                    # Skip isolated off-plan 4/5-cost 1* in R2 when rich enough to cycle for real pairs/synergies
                    elif (
                        state.round_num <= 2
                        and c.cost >= 4
                        and elixir >= 6
                        and c.name not in eff_plan
                        and shared_traits_with(active, c.name) == 0
                    ):
                        allow_keep = False
                if allow_keep:
                    if live_green_upgrade:
                        nxt = 4 if cur <= 4 else 8
                    elif cur == 0 and c.is_merge:
                        nxt = 2
                    else:
                        nxt = cur + 1
                    nc = dict(state.copies)
                    nc[c.name] = nxt
                    m_ref = (1 + (1 if merge_elx_active else 0)) if (
                        live_green_upgrade or cur in (1, 3, 7) or (cur == 0 and c.is_merge)
                    ) else 0
                    ne = elixir - eff_c + m_ref
                    slot_ok = True
                    if (cur % 2 == 0) and not live_green_upgrade and cur_slots >= max_slots:
                        victims = [
                            n for n in state.copies
                            if n in state.pending_sell or (not state.is_protected(n) and n != c.name)
                        ]
                        if victims:
                            v0 = victims[0]
                            ne += sell_value(v0, star=_star_of(state.copies[v0]))
                            nc.pop(v0, None)
                        else:
                            slot_ok = False
                    if slot_ok:
                        syn_comp_n = thresholds_completed(active, c.name) if cur == 0 else 0
                        if cur > 0 or c.is_merge:
                            tg = "merge"
                        elif syn_comp_n > 0:
                            tg = "synergy"
                        else:
                            tg = "plan_new"
                        live_bonus = 3.5 if live_green_upgrade else 0.0
                        is_late_s_double_syn = (
                            tg == "synergy"
                            and state.round_num >= 5
                            and n_distinct_active >= team_cap
                            and syn_comp_n >= 2
                            and tier == "S"
                            and (c.name in eff_plan or c.name in state.plan)
                        )
                        chk_2s = (
                            all_2star_full
                            and cur == 0
                            and not c.is_merge
                            and c.name not in eff_plan
                            and not completes_strong_4
                        )
                        actions.append({
                            "card": c, "tag": tg, "copies": nc, "elixir": ne,
                            "refreshes": True, "changed_troop": c.name, "bonus": live_bonus, "is_stf": False,
                            "check_2s_full": chk_2s,
                            "late_s_double_syn": is_late_s_double_syn,
                        })

                # 4. MERGE_SELL (cur == 1 or 5+1* spare -> merge +1, sell 2* -> 0 net cost + frees slot!)
                if not is_spear and (
                    (
                        cur == 1
                        and (
                            c.name in state.pending_sell
                            or tier in ("C", "D")
                            or c.name not in base_field_names
                            or (c.is_merge and c.name not in board_names)
                        )
                    )
                    or (cur == 5 and c.is_merge and c.name in board_names)
                ):
                    nc_ms = dict(state.copies)
                    if cur == 5:
                        nc_ms[c.name] = 4
                    else:
                        nc_ms.pop(c.name, None)
                    ne_ms = elixir - eff_c + 1 + (1 if merge_elx_active else 0) + sell_value(c.name, star=2) + sell_next_orb
                    actions.append({
                        "card": c, "tag": "merge_sell", "copies": nc_ms, "elixir": ne_ms,
                        "refreshes": True, "changed_troop": c.name, "bonus": 0.40, "is_stf": False,
                        "check_2s_full": False,
                    })

                # 5. PAID CYCLE (strictly cur == 0 non-spear -> ZERO un-sellable copies=5/6 clogs!)
                can_cycle = (
                    (free_first and cur == 0)
                    or (cur == 0 and paid_cycles_allowed and cur_slots < max_slots)
                )
                if can_cycle and not is_spear:
                    ne_c = elixir - eff_c + sell_value(c.name, star=1) + sell_next_orb
                    pair_bonus = 0.0
                    if (
                        c.cost <= 2
                        and elixir >= c.cost + 2
                        and cur_slots <= max_slots - 2
                        and not mod.immediate_sell_all_cycles
                    ):
                        p_pair = min(0.35, 3.0 * post_rem.get(c.name, 0.0) / tot_rem)
                        pair_bonus = cfg.w_cycle_pair_opt * p_pair
                    urg_bonus = 0.0
                    if (all_in or is_1v1 or state.round_num >= 5) and elixir >= 4:
                        urg_bonus = cfg.roll_urgency_boost * (0.45 + 0.35 * min(2, n_3cop))
                    elif n_distinct_active < team_cap and elixir >= 4:
                        urg_bonus = cfg.roll_urgency_boost * 0.85
                    actions.append({
                        "card": c, "tag": "cycle", "copies": dict(state.copies), "elixir": max(0, ne_c),
                        "refreshes": True, "changed_troop": None,
                        "bonus": pair_bonus + urg_bonus - 0.001 * float(c.cost),
                        "is_stf": False,
                        "check_2s_full": False,
                    })
            else:
                # 6. PLANNED SELL-TO-FUND for high-value unaffordable merges/pivots
                deficit = eff_c - elixir
                is_high_target = (
                    tier != "D"
                    and not is_spear
                    and deficit <= 6
                    and (
                        cur in (3, 7)
                        or cur == 1
                        or c.is_merge
                        or (cur == 0 and thresholds_completed(active, c.name) > 0 and state.round_num <= 5)
                    )
                )
                if is_high_target:
                    # Live tablet alignment (Bug #2 fix): DeployPlanner.play() already handles
                    # visual bench-aware funding via `_wanted_unaffordable_card()`. Never let
                    # speculative `sell_to_fund` abort live deploys while affordable buys exist,
                    # except for instant 3*/4* (`cur in (3, 7)`). Also require complete board_map
                    # coverage before treating a 1* as an off-board victim in live mode!
                    is_live_mode = p.reader is not None
                    live_stf_ok = True
                    if is_live_mode:
                        if affordable and cur not in (3, 7):
                            live_stf_ok = False
                        elif p._wanted_unaffordable_card([c], elixir, state, pool_tracker=tracker) is None:
                            live_stf_ok = False
                    victims, tot_ref = (
                        self._plan_sell_victims(c, cards, elixir, state, base_field_names)
                        if live_stf_ok
                        else (None, 0)
                    )
                    if is_live_mode and victims is not None and len(board_names) < team_cap:
                        # Incomplete ONNX board coverage: only trust explicitly off-board victims
                        if any(
                            vnm not in state.pending_sell
                            and not is_free_cycle_troop(vnm)
                            and vcnt <= 1
                            for vnm, vcnt, _ in victims
                        ):
                            victims = None
                    if victims is not None:
                        nc_stf = dict(state.copies)
                        for vnm, _, _ in victims:
                            nc_stf.pop(vnm, None)
                        nxt = 2 if (cur == 0 and c.is_merge) else (cur + 1)
                        nc_stf[c.name] = nxt
                        m_ref = (1 + (1 if merge_elx_active else 0)) if (cur in (1, 3, 7) or (cur == 0 and c.is_merge)) else 0
                        ne_stf = elixir + tot_ref - eff_c + m_ref + sell_next_orb * len(victims)
                        actions.append({
                            "card": c, "tag": f"sell_to_fund:{c.name}", "copies": nc_stf,
                            "elixir": max(0, ne_stf), "refreshes": True, "changed_troop": c.name,
                            "bonus": -0.10 * len(victims), "is_stf": True,
                            "check_2s_full": False,
                        })

        if len(actions) <= 1:
            # Late-game frozen-shop unblock if every affordable card was owned/3* (preserves M2 R6-R8 fix!)
            unblock_c, unblock_t = p._unblock_owned_cycle(cards, elixir, state)
            if unblock_c is not None:
                return unblock_c, unblock_t
            if blocked_dead_chase:
                return None, "dead_copy_blocked"
            return None, "nothing affordable"

        # --- Expand exact Bellman Bayesian chance leaves ---
        state_specs = []
        state_idx = {}

        def _reg_state(c_map, elx, chg=None):
            key = (tuple(sorted((k, int(v)) for k, v in c_map.items() if int(v) > 0)), int(elx))
            idx = state_idx.get(key)
            if idx is None:
                idx = len(state_specs)
                state_idx[key] = idx
                state_specs.append((c_map, int(elx), chg))
            return idx

        act_records = []
        bucket_cache = {}
        for act in actions:
            r_idx = _reg_state(act["copies"], act["elixir"], act["changed_troop"])
            child_links = []
            if act["refreshes"] and act["elixir"] >= 2:
                b_key = (tuple(sorted((k, int(v)) for k, v in act["copies"].items() if int(v) > 0)), int(act["elixir"]))
                bks = bucket_cache.get(b_key)
                if bks is None:
                    bks = tracker.grouped_chance_buckets(
                        act["copies"],
                        elixir=act["elixir"],
                        round_num=state.round_num,
                        alive_opponents=ctx["alive_opps"],
                        include_shop=True,
                        max_buckets=cfg.bellman_max_buckets,
                        pending_sell=state.pending_sell,
                    )
                    bucket_cache[b_key] = bks
                for b in bks:
                    if b["kind"] == "miss" or b["troop"] is None:
                        continue
                    bt = b["troop"]
                    bc = dict(act["copies"])
                    be = act["elixir"]
                    bprev = bc.get(bt, 0)
                    bcost = unit_costs.get(bt, 3)
                    if b["kind"] == "spear_merge":
                        bc.pop(bt, None)
                        be = be - bcost + 1 + (1 if merge_elx_active else 0) + sell_value(bt, star=2) + sell_next_orb
                    elif b["kind"] == "spear_free":
                        if _slots_used(bc) <= max_slots - 2:
                            bc[bt] = 1
                            be = max(0, be - bcost)
                    else:
                        bc[bt] = bprev + 1
                        be = max(0, be - bcost + ((1 + (1 if merge_elx_active else 0)) if bprev in (1, 3, 7) else 0))
                    l_idx = _reg_state(bc, be, bt)
                    child_links.append((b["prob"], l_idx))
            act_records.append((act, r_idx, child_links))

        # --- ONE VECTORIZED BATCH: Combat Surrogate + TournamentValueNet V_phi(s') ---
        roster_keys = []
        unique_rosters = {}
        for c_map, _, chg in state_specs:
            rk = tuple(sorted((k, int(v)) for k, v in c_map.items() if int(v) > 0))
            roster_keys.append(rk)
            if rk not in unique_rosters:
                unique_rosters[rk] = (c_map, chg)

        cand_fields_flat = []
        cand_embs = []
        roster_spans = {}
        for rk, (c_map, chg) in unique_rosters.items():
            f_list = self._fast_opt_field(c_map, state, team_cap, base_field=base_field, changed_troop=chg)
            lo = len(cand_embs)
            for fld in f_list:
                cand_fields_flat.append(fld)
                cand_embs.append(
                    encode_team(
                        fld,
                        ruler_type=r_id,
                        rounds_lost=state.loss_bonuses,
                        extra_traits=ex_tr,
                        num_equipments=n_eq,
                        num_dummies=n_dum,
                        undead_kos=u_kos,
                    )
                )
            roster_spans[rk] = (lo, len(cand_embs))

        embs_mat = np.stack(cand_embs, axis=0)
        n_cands = len(cand_embs)
        p_meta, m_meta = p.surrogate.evaluate_boards_vs_meta(embs_mat, round_num=state.round_num, opp_emb=None)
        if len(p_meta) == 1 and n_cands > 1:
            p_meta = np.full(n_cands, float(p_meta[0]), dtype=np.float32)
            m_meta = np.full(n_cands, float(m_meta[0]), dtype=np.float32)
        if live_opp is not None and opp_blend > 0.0:
            p_live, m_live = p.surrogate.evaluate_boards_vs_meta(embs_mat, round_num=state.round_num, opp_emb=live_opp)
            if len(p_live) == 1 and n_cands > 1:
                p_live = np.full(n_cands, float(p_live[0]), dtype=np.float32)
                m_live = np.full(n_cands, float(m_live[0]), dtype=np.float32)
            p_all = opp_blend * p_live + (1.0 - opp_blend) * p_meta
            m_all = opp_blend * m_live + (1.0 - opp_blend) * m_meta
        else:
            p_all, m_all = p_meta, m_meta

        roster_best = {}
        for rk, (lo, hi) in roster_spans.items():
            best_j = lo
            best_sc = -1e9
            for j in range(lo, hi):
                sc = float(p_all[j]) + 0.06 * float(m_all[j])
                if sc > best_sc:
                    best_sc = sc
                    best_j = j
            roster_best[rk] = (
                cand_fields_flat[best_j],
                float(p_all[best_j]),
                float(m_all[best_j]),
                float(p_meta[best_j]),
            )

        # Compute optional pool-uncontested ratio for enriched V_phi v3 features
        pool_ok_ratio = 0.5
        carry_rem_ratios = []
        for nm, cnt in state.copies.items():
            if cnt in (2, 3) and _TIER_OF.get(nm) != "D":
                base_c = 8.0 if unit_costs.get(nm, 3) == 2 else (6.0 if unit_costs.get(nm, 3) == 3 else 4.0)
                carry_rem_ratios.append(min(1.0, post_rem.get(nm, 0.0) / max(1.0, base_c - cnt)))
        if carry_rem_ratios:
            pool_ok_ratio = float(sum(carry_rem_ratios) / len(carry_rem_ratios))

        v_vecs = np.stack(
            [
                encode_tournament_state(
                    round_num=ctx["round_num"],
                    team_cap=ctx["team_cap"],
                    hp=ctx["hp"],
                    lobby_hps=ctx["lobby_hps"],
                    elixir=int(round(elx * vphi_elx_scale)),
                    copies=c_map,
                    ruler_id="royale_king",
                    loss_bonuses=ctx["loss_bonuses"],
                    quest_tier=ctx["quest_tier"],
                    num_equipments=ctx["num_equipments"],
                    num_dummies=ctx["num_dummies"],
                    extra_traits=ctx["extra_traits"],
                    has_extra_team_size=ctx["has_extra_team_size"],
                    next_opp_is_ghost=ctx["next_opp_is_ghost"],
                    board_win_prob=roster_best[rk][3],
                    avg_opp_power_ratio=_board_star_power(c_map) / ctx["ref_opp_pwr"],
                    modifier=ctx["modifier"],
                    is_post_deploy=True,
                    pool_uncontested_ratio=pool_ok_ratio,
                )
                for (c_map, elx, _), rk in zip(state_specs, roster_keys)
            ],
            axis=0,
        )
        _, vphi_arr, _ = p.bellman.value_net.predict_batch(v_vecs)

        state_vals = []
        for idx, ((c_map, elx, _), rk) in enumerate(zip(state_specs, roster_keys)):
            fld, pw, mg, _ = roster_best[rk]
            elx_val = w_elx_extra * (min(12.0, float(elx)) + 0.4 * max(0.0, float(elx) - 12.0))
            scale_val = self._scaling_potential(
                c_map, fld, elx, state, post_rem, tot_rem, opp_trait_contest, max_slots, v_elx_ref
            )
            v_tot = cfg.w_vphi * float(vphi_arr[idx]) + icm_swing * pw + cfg.w_margin * mg + elx_val + scale_val
            state_vals.append(v_tot)

        # Optional PolicyNet v3 tie-break prior
        p_logits = None
        if cfg.enable_policy_tiebreak and p.policy_net is not None and p.policy_net.ready:
            from core.policy_net import encode_action_features

            carries = state.carry_troops()
            a_vecs = [
                encode_action_features(
                    card=act["card"],
                    tag=("stop" if act["card"] is None else act["tag"]),
                    copies=state.copies,
                    elixir=elixir,
                    active_troops=active,
                    carry_troops=carries,
                    pool_draw_prob=(tracker.draw_prob(act["card"].name) if act["card"] is not None else 0.0),
                )
                for act in actions
            ]
            _, p_logits = p.policy_net.action_distribution(v_vecs[0], a_vecs)

        # --- Final Multi-Roll Bellman Q(s, a) ranking ---
        base_p = roster_best[roster_keys[0]][1]
        base_p_meta = roster_best[roster_keys[0]][3]
        q_scores = []
        for i_a, (act, r_idx, child_links) in enumerate(act_records):
            child_p_meta = roster_best[roster_keys[r_idx]][3]
            # On an all-2*+ full board (R4+), prune off-plan 1* bench clutter that yields no combat gain
            if act.get("check_2s_full"):
                if child_p_meta <= base_p_meta + 0.015:
                    q_scores.append(-1e9)
                    continue
            v_root = state_vals[r_idx]
            bell_opt = 0.0
            if act["refreshes"] and child_links:
                for prob, l_idx in child_links:
                    gain = state_vals[l_idx] - v_root
                    if gain > 0.0:
                        bell_opt += prob * gain
                elx_post = act["elixir"]
                if elx_post >= 3:
                    roll_horizon = min(1.0, (elx_post - 2.0) / 7.0)
                    bell_opt *= (1.0 + cfg.bellman_multi_roll * roll_horizon)
            # Late-game full-comp Tier-S double-synergy spike (+15% p_win jump) beats cycling it away
            syn_spike = 2.6 if (act.get("late_s_double_syn") and (child_p_meta - base_p_meta) >= 0.15) else 0.0
            p_bonus = (cfg.policy_q_weight * float(p_logits[i_a])) if p_logits is not None else 0.0
            q_scores.append(v_root + cfg.w_bellman * bell_opt + act["bonus"] + syn_spike + p_bonus)

        # Optional Boltzmann exploration strictly when `explore_temp > 0` during self-play training
        eff_rng = rng if rng is not None else self._rng
        if cfg.explore_temp > 0.0 and eff_rng is not None and len(q_scores) >= 2:
            arr_q = np.array(q_scores, dtype=np.float64)
            z = (arr_q - arr_q.max()) / max(0.05, float(cfg.explore_temp))
            pr = np.exp(np.clip(z, -30.0, 0.0))
            pr /= pr.sum()
            u_r = eff_rng.random()
            cum = 0.0
            best_i = len(q_scores) - 1
            for k_i, pk in enumerate(pr):
                cum += float(pk)
                if u_r <= cum:
                    best_i = k_i
                    break
        else:
            best_i = int(np.argmax(q_scores))

        best_act = actions[best_i]

        # Explicit search_config.enable_denial (off by default): deny opponent 3*/4* over cycle/stop
        if p.search_config.enable_denial and best_act["tag"] in ("cycle", "stop"):
            den_card = p._best_denial_card(affordable, state, tracker)
            if den_card is not None:
                if hasattr(state, "denial_holds"):
                    state.denial_holds.add(den_card.name)
                return den_card, "denial"

        # Compute ruler-adaptive strong-board hold threshold
        eff_strong_hold_p = ecfg.strong_board_hold_p
        if ecfg.enable_ruler_macro_tempo:
            alive_rulers = getattr(state, "alive_opp_rulers", ()) or ()
            if "empress" in alive_rulers and 3 <= state.round_num <= 5:
                eff_strong_hold_p = min(0.84, eff_strong_hold_p + 0.08)
            elif "elixir_loong" in alive_rulers and "empress" not in alive_rulers and 3 <= state.round_num <= 4:
                eff_strong_hold_p = max(0.62, eff_strong_hold_p - 0.04)

        # Honor explicit `enable_bellman_stopping=False`: prefer best cycle over STOP when below hold threshold
        if best_act["card"] is None and not ecfg.enable_bellman_stopping and base_p < eff_strong_hold_p:
            cyc_idxs = [i for i, a in enumerate(actions) if a["tag"] == "cycle" and q_scores[i] > -1e8]
            if cyc_idxs:
                best_i = max(cyc_idxs, key=lambda i: q_scores[i])
                best_act = actions[best_i]

        # Explicit search_config.enable_denial (off by default): deny opponent 3*/4* over cycle/stop
        if p.search_config.enable_denial and best_act["tag"] in ("cycle", "stop"):
            den_card = p._best_denial_card(affordable, state, tracker)
            if den_card is not None:
                if hasattr(state, "denial_holds"):
                    state.denial_holds.add(den_card.name)
                return den_card, "denial"

        # Bug #4 fix: NEVER pick a paid `-1` elixir `cycle` over an affordable 0-cost
        # `merge_sell` (cur == 1 off-board / live bench, or cur == 5 spare)!
        # Buying `merge_sell` costs 0 net elixir AND frees a bench slot while refreshing
        # the shop, strictly dominating a paid `-1` cycle (without forcing keeping dead 2*s!).
        if best_act["tag"] == "cycle" and not free_first:
            better_ms_idxs = [
                i for i, a in enumerate(actions)
                if a["card"] is not None
                and not a["is_stf"]
                and a["tag"] == "merge_sell"
                and _TIER_OF.get(a["card"].name, "C") != "D"
                and not is_free_cycle_troop(a["card"].name)
                and q_scores[i] > -1e8
            ]
            if better_ms_idxs:
                best_i = max(better_ms_idxs, key=lambda i: q_scores[i])
                best_act = actions[best_i]

        # Bug #1 fix: Extreme anti-hoarding guard (M4 R4: HP=3, threat=HIGH, 14 elixir,
        # negocios_fructiferos). Preserves smart 5-9 elixir holds in normal mid-game while
        # forbidding fatal hoarding (>=10 elixir at HP<=3 / threat=HIGH, >=6 elixir under
        # negocios_fructiferos where 2-cost cycles are 0 net cost, or >=16 elixir).
        if best_act["card"] is None:
            can_ghost_hold = (
                ecfg.enable_ghost_econ_hold
                and is_ghost
                and state.round_num <= 6
                and not getattr(state, "scout_threat_high", False)
                and not all_in
                and (state.current_hp >= 5 or (state.current_hp >= 4 and base_p >= 0.65))
                and elixir < 18
                and base_p >= ecfg.ghost_hold_min_p
                and any(cnt >= 2 for cnt in state.copies.values())
            )
            must_spend = (
                not can_ghost_hold
                and (
                    (
                        (getattr(state, "scout_threat_high", False) or state.current_hp <= 3)
                        and elixir >= 10
                    )
                    or (sell_next_orb > 0 and elixir >= 10)
                    or elixir >= 16
                )
            )
            if must_spend:
                spend_idxs = [
                    i for i, a in enumerate(actions)
                    if a["card"] is not None and not a["is_stf"] and q_scores[i] > -1e8
                ]
                if spend_idxs:
                    best_i = max(spend_idxs, key=lambda i: q_scores[i])
                    best_act = actions[best_i]

        # Preserve Ghost-Round econ hold & Ruler-Adaptive strong-board hold invariants on paid cycles!
        stars_2p = sum(1 for cnt in state.copies.values() if cnt >= 2)
        min_2stars_to_hold = min(3, max(2, state.round_num - 1))
        if best_act["tag"] == "cycle" and not getattr(state, "scout_threat_high", False) and mod.sell_next_round_elixir == 0:
            ghost_hp_ok = state.current_hp >= 5 or (state.current_hp >= 4 and base_p >= 0.65)
            if (
                ecfg.enable_ghost_econ_hold
                and is_ghost
                and state.round_num <= 6
                and ghost_hp_ok
                and elixir < 18
                and base_p >= ecfg.ghost_hold_min_p
                and any(cnt >= 2 for cnt in state.copies.values())
            ):
                return None, f"ghost_econ_hold(p={base_p:.2f})"

            if (
                ecfg.enable_icm_tempo
                and not all_in
                and not is_1v1
                and 3 <= state.round_num <= ecfg.strong_board_max_round
                and state.current_hp >= ecfg.strong_board_min_hp
                and base_p >= eff_strong_hold_p
                and n_3cop == 0
                and elixir < 12
                and stars_2p >= min_2stars_to_hold
            ):
                return None, f"surrogate_strong_hold(tree_p={base_p:.2f})"

        if best_act["card"] is None:
            if (
                ecfg.enable_ghost_econ_hold
                and is_ghost
                and state.round_num <= 6
                and not getattr(state, "scout_threat_high", False)
                and (state.current_hp >= 5 or (state.current_hp >= 4 and base_p >= 0.65))
                and elixir < 18
                and base_p >= ecfg.ghost_hold_min_p
                and any(cnt >= 2 for cnt in state.copies.values())
            ):
                return None, f"ghost_econ_hold(p={base_p:.2f})"
            if (
                ecfg.enable_icm_tempo
                and not all_in
                and not getattr(state, "scout_threat_high", False)
                and 3 <= state.round_num <= ecfg.strong_board_max_round
                and state.current_hp >= ecfg.strong_board_min_hp
                and base_p >= eff_strong_hold_p
                and stars_2p >= min_2stars_to_hold
            ):
                return None, f"surrogate_strong_hold(tree_p={base_p:.2f})"
            return None, f"turn_tree_stop(p={base_p:.2f})"

        if best_act["is_stf"]:
            return None, best_act["tag"]

        return best_act["card"], best_act["tag"]

    def choose_bench_liquidation(
        self, units_dict, state, cards, elixir, team_cap,
        mods=None, ruler_type="royale_king", rounds_lost=0, power_weights=None
    ):
        """Anti-bench-lock & sell-to-fund bench liquidation aligned with TurnTreeSolver."""
        p = self.planner
        if p.is_controlled_loss_phase(state, elixir) or not p.surrogate or not p.surrogate.ready:
            return None

        shop_names = {c.name for c in cards}
        is_1v1 = getattr(state, "_alive_count", None) == 2
        denial_holds = getattr(state, "denial_holds", set()) if (is_1v1 and elixir >= 3) else set()
        max_slots = team_cap + 5
        cur_slots = _slots_used(units_dict)

        def _opt_field_names():
            return {
                n
                for n, _ in self._cached_opt_field(
                    units_dict, state, team_cap, opp_emb=None, mods=mods, rounds_lost=rounds_lost
                )
            }

        # 0. Anti-bench-lock emergency unclogging when bench is near/at cap
        if cur_slots >= max_slots - 1:
            if "spear_goblin" in units_dict and units_dict["spear_goblin"] == 1 and "spear_goblin" not in shop_names:
                return "spear_goblin"
            field_names = _opt_field_names()
            b1 = [
                n for n, cnt in units_dict.items()
                if cnt == 1 and n not in field_names and n not in shop_names and n not in denial_holds
            ]
            if b1:
                b1.sort(key=lambda n: (-sell_value(n, star=1), unit_costs.get(n, 2)))
                return b1[0]
            b2 = [n for n, cnt in units_dict.items() if cnt == 2 and n not in field_names and n not in shop_names]
            if b2:
                b2.sort(key=lambda n: (-sell_value(n, star=2), unit_costs.get(n, 2)))
                return b2[0]

        # 1. Fund unaffordable instant 3*/4* or 2* merges sitting in the shop RIGHT NOW
        unaff_3s = [
            c for c in cards
            if p._effective_cost(c, state) > elixir
            and state.copies.get(c.name, 0) in (3, 7)
            and _TIER_OF.get(c.name, "C") != "D"
        ]
        unaff_2s = [
            c for c in cards
            if p._effective_cost(c, state) > elixir
            and state.copies.get(c.name, 0) == 1
            and not is_free_cycle_troop(c.name)
            and _TIER_OF.get(c.name, "C") != "D"
        ]
        if unaff_3s or unaff_2s:
            if "spear_goblin" in units_dict and units_dict["spear_goblin"] == 1 and "spear_goblin" not in shop_names:
                return "spear_goblin"
            field_names = _opt_field_names()
            b1 = [
                n for n, cnt in units_dict.items()
                if cnt == 1 and n not in field_names and n not in shop_names and n not in denial_holds
            ]
            if b1:
                b1.sort(key=lambda n: (-sell_value(n, star=1), unit_costs.get(n, 2)))
                return b1[0]
            if unaff_3s:
                b2 = [n for n, cnt in units_dict.items() if cnt == 2 and n not in field_names and n not in shop_names]
                if b2:
                    b2.sort(key=lambda n: (-sell_value(n, star=2), unit_costs.get(n, 2)))
                    return b2[0]

        # 2. Convert unused off-board 1* (R3+) and unused 2* bench warmers (R4+) into 3* rolls!
        if state.round_num >= 3 and elixir <= 8:
            field_names = _opt_field_names()
            b1 = [
                n for n, cnt in units_dict.items()
                if cnt == 1
                and n not in field_names
                and n not in shop_names
                and n not in denial_holds
                and not (is_free_cycle_troop(n) and elixir >= 2 and cur_slots <= max_slots - 2)
            ]
            if b1 and (state.round_num >= 4 or len(b1) >= 2):
                b1.sort(key=lambda n: (-sell_value(n, star=1), unit_costs.get(n, 2)))
                return b1[0]
            if state.round_num >= self.config.liq_unused_2s_r and elixir <= 6:
                b2 = [n for n, cnt in units_dict.items() if cnt == 2 and n not in field_names and n not in shop_names]
                if b2:
                    b2.sort(key=lambda n: (-sell_value(n, star=2), unit_costs.get(n, 2)))
                    return b2[0]

        return None

    def choose_quest_reward(self, options, state, tier=1, tier_scores=None, mods=None):
        """Royale King Quest picker: preserves REWARD_TIERS while promoting instant 4/4 & 6/6 Emblems."""
        if not options:
            return None
        if len(options) == 1 or not self.config.enable_4trait_emblem_quest:
            return choose_ids(
                options,
                plan=state.plan,
                owned=set(state.copies),
                tier=tier,
                tier_scores=tier_scores,
                copies=state.copies,
                round_num=state.round_num,
                hp=state.current_hp,
            )
        tc = trait_counts([n for n, c in state.copies.items() if c > 0])
        for tr, ex in ((mods or {}).get("extra_traits") or {}).items():
            tc[tr] = tc.get(tr, 0) + int(ex)
        best_opt, best_sc = None, -1e9
        for opt in options:
            if not opt:
                continue
            sc = float(
                score_any(
                    opt,
                    plan=state.plan,
                    owned=set(state.copies),
                    tier=tier,
                    tier_scores=tier_scores,
                    copies=state.copies,
                    round_num=state.round_num,
                    hp=state.current_hp,
                )
            )
            if opt.startswith("trait_emblem_"):
                tr = opt.split("trait_emblem_", 1)[1]
                if tr in STRONG_4TRAITS and tc.get(tr, 0) in (3, 5):
                    sc += 38.0
            if sc > best_sc:
                best_sc = sc
                best_opt = opt
        return best_opt
