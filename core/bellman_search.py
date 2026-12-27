"""
Stockfish P4 — Stochastic Expectimax Tree Search & Bellman Optimal Stopping Engine.

Replaces myopic 0-ply heuristics with an exact multi-ply stochastic dynamic program
over the shared Bayesian troop pool (`core/pool_tracker.py`), evaluated by the P3
Tournament Value Network `V_phi(s)` (`core/tournament_value_net.py`, 2 us/state)
and batched combat surrogate (`core/combat_surrogate.py`, 0.15 ms/batch):

    V_d(s, e) = max(
        V_stop(s, e),
        E_{b ~ BayesianPool(s)} [ max(V_stop(s, e'), V_{d-1}(T(s, e', b))) ]
    )

Key properties:
1. **Exact Bellman Optimal Stopping (`evaluate_stop_vs_roll`)**:
   Compares stopping & banking `e` elixir (`V_stop`) against paying `-1` net
   elixir to refresh a 3-card shop (`V_roll`), expanding exact telescoping
   hypergeometric chance buckets to depth `2` (or `3`) with ZERO Monte Carlo noise.
2. **Shop Opportunity-Cost Search (`rank_shop_candidates`)**:
   Because buying card `c_1` immediately destroys `(c_2, c_3)` and draws a fresh
   3-card shop, every affordable candidate is evaluated by its exact post-action
   `(copies', elixir')` PLUS its depth-1/2 chance backup `V_continue(s', e')`!
3. **Sub-millisecond Batched Execution**:
   Collects every unique board embedding and every value-net state vector across
   the search tree into ONE batched surrogate call + ONE batched `V_phi(s)` call
   (`< 0.8 ms` total on CPU).
"""

import logging
import numpy as np

from config.target_comp import _TIER_OF
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from core.combat_surrogate import encode_team
from core.tournament_value_net import (
    DEFAULT_VALUE_NET_PATH,
    TournamentValueNet,
    encode_tournament_state,
)

logger = logging.getLogger(__name__)

_VALUE_NET_CACHE = {}


def get_shared_value_net(path=DEFAULT_VALUE_NET_PATH) -> TournamentValueNet:
    key = path or "__none__"
    inst = _VALUE_NET_CACHE.get(key)
    if inst is None:
        inst = TournamentValueNet.load(path)
        _VALUE_NET_CACHE[key] = inst
    return inst


def _board_star_power(copies: dict) -> float:
    pwr = 0.0
    for cnt in (copies or {}).values():
        if cnt <= 0:
            continue
        st = 4 if cnt >= 8 else (3 if cnt >= 4 else (2 if cnt >= 2 else 1))
        pwr += float(st * st)
    return max(1.0, pwr)


def _top_field_fast(copies: dict, team_cap: int):
    """Fast deterministic `team_cap` board selection for tree-leaf surrogate encoding."""
    units = []
    for nm, cnt in (copies or {}).items():
        if cnt <= 0:
            continue
        st = 4 if cnt >= 8 else (3 if cnt >= 4 else (2 if cnt >= 2 else 1))
        cost = unit_costs.get(nm, 3)
        tier_b = {"S": 4, "A": 3, "B": 2, "C": 1, "D": 0}.get(_TIER_OF.get(nm, "B"), 1)
        units.append(((st * st) * 10 + tier_b * 2 + cost, nm, st))
    units.sort(key=lambda x: -x[0])
    return [(nm, st) for _, nm, st in units[: max(1, int(team_cap))]]


def _apply_buy_transition(
    copies: dict,
    elixir: int,
    troop: str,
    tag: str,
    ruler_id: str = "royale_king",
    free_first: bool = False,
    merge_elixir_active: bool = False,
    sell_next_round_elixir: int = 0,
):
    """Deterministic `(copies', elixir')` state transition for a single shop action."""
    new_c = dict(copies)
    prev = new_c.get(troop, 0)
    cost = 0 if free_first else unit_costs.get(troop, 3)
    new_e = max(0, int(elixir) - cost)
    nxt = prev + 1
    new_c[troop] = nxt

    # Merge elixir refund (+1 base, +1 Spirit Empress, +1 merge_elixir quest)
    if prev in (1, 3, 7):
        new_e += 1
        if ruler_id in ("spirit_empress", "empress"):
            new_e += 1
        if merge_elixir_active:
            new_e += 1

    # Immediate cashout tags (`cycle`, `spear_cycle`, `spear_merge`, `merge_sell`)
    if tag in ("cycle", "spear_cycle", "spear_merge", "merge_sell"):
        st = 4 if nxt >= 8 else (3 if nxt >= 4 else (2 if nxt >= 2 else 1))
        new_e += sell_value(troop, star=st)
        # Under `negocios_fructiferos`, selling grants +1 next-round orb (~+0.85 immediate value)
        if sell_next_round_elixir > 0:
            new_e += sell_next_round_elixir
        new_c.pop(troop, None)

    return new_c, new_e


class BellmanExpectimaxEngine:
    """Depth 2-3 Expectimax + Bellman Optimal Stopping engine backed by `V_phi(s)`."""

    def __init__(self, value_net=None, surrogate=None):
        self.value_net = value_net if value_net is not None else get_shared_value_net()
        self.surrogate = surrogate

    @property
    def ready(self):
        return self.value_net is not None and self.value_net.ready

    def _context_from_state(self, state, team_cap, ruler_id="royale_king", base_p=None, tracker=None):
        all_hps = getattr(state, "_all_hps", None)
        self_slot = getattr(state, "_self_slot", 0)
        if not all_hps:
            alive_cnt = getattr(state, "_alive_count", 4) or 4
            avg_opp = max(2, min(10, 11 - state.round_num))
            all_hps = [state.current_hp] + [avg_opp] * (alive_cnt - 1) + [0] * (4 - alive_cnt)
            self_slot = 0
        hps = [max(0, int(h)) for h in all_hps[:4]]
        while len(hps) < 4:
            hps.append(0)
        alive_opps = max(1, sum(1 for i, h in enumerate(hps) if h > 0 and i != self_slot))

        # Estimate average opponent star power from scouted opponents or round curve
        own_pwr = _board_star_power(state.copies)
        opp_pwrs = []
        if tracker is not None and tracker.opponent_copies:
            for omap in tracker.opponent_copies.values():
                if omap:
                    opp_pwrs.append(_board_star_power(omap))
        if opp_pwrs:
            ref_opp_pwr = sum(opp_pwrs) / len(opp_pwrs)
        else:
            # Calibrated Season 12 lobby power curve by round (R1~2, R2~5, R3~9, R4~14, R5~20, R6+~28)
            ref_opp_pwr = (2.0, 2.0, 5.0, 9.0, 14.0, 20.0, 28.0, 34.0)[min(7, max(1, state.round_num))]

        return {
            "round_num": int(state.round_num),
            "team_cap": int(team_cap),
            "hp": int(state.current_hp),
            "lobby_hps": hps,
            "alive_opps": alive_opps,
            "ruler_id": str(ruler_id or "royale_king"),
            "surr_ruler_id": "empress" if ruler_id == "spirit_empress" else (
                ruler_id if ruler_id in ("royale_king", "barbarian_king", "empress") else "royale_king"
            ),
            "loss_bonuses": int(getattr(state, "loss_bonuses", 0)),
            "quest_tier": int(len(getattr(state, "claimed_rewards", ()) or ())),
            "num_equipments": int(len(getattr(state, "equipped_items", ()) or ())),
            "num_dummies": int(getattr(state, "num_dummies", 0)),
            "extra_traits": dict(getattr(state, "extra_traits", None) or {}),
            "undead_kos": int(getattr(state, "undead_kos", 0)),
            "has_extra_team_size": bool(getattr(state, "has_extra_team_size", False)),
            "next_opp_is_ghost": bool(getattr(state, "next_opp_is_ghost", False)),
            "modifier": str(getattr(state, "modifier", None) or "none"),
            "ref_opp_pwr": max(1.0, float(ref_opp_pwr)),
            "base_p": float(base_p) if base_p is not None else None,
            "pending_sell": set(getattr(state, "pending_sell", ()) or ()),
        }

    def _batch_evaluate_states(self, specs, ctx):
        """Evaluate a list of `(copies, elixir, is_post_deploy)` tuples in ONE batched pass.

        Returns a list of `expected_trophies` floats aligned with `specs`.
        """
        if not specs:
            return []

        # 1. Deduplicate unique copy rosters so surrogate only runs ONCE per distinct board!
        roster_keys = []
        unique_rosters = {}
        for copies, _, _ in specs:
            rk = tuple(sorted((k, int(v)) for k, v in copies.items() if int(v) > 0))
            roster_keys.append(rk)
            if rk not in unique_rosters:
                unique_rosters[rk] = copies

        win_prob_map = {}
        if self.surrogate is not None and self.surrogate.ready:
            rk_list = list(unique_rosters.keys())
            embs = np.stack(
                [
                    encode_team(
                        _top_field_fast(unique_rosters[rk], ctx["team_cap"]),
                        ruler_type=ctx["surr_ruler_id"],
                        rounds_lost=ctx["loss_bonuses"],
                        extra_traits=ctx["extra_traits"],
                        num_equipments=ctx["num_equipments"],
                        num_dummies=ctx["num_dummies"],
                        undead_kos=ctx["undead_kos"],
                    )
                    for rk in rk_list
                ],
                axis=0,
            )
            p_arr, _ = self.surrogate.evaluate_boards_vs_meta(
                embs, round_num=ctx["round_num"], opp_emb=None
            )
            for rk, pv in zip(rk_list, p_arr):
                win_prob_map[rk] = float(pv)
        else:
            fallback_p = ctx["base_p"] if ctx["base_p"] is not None else 0.5
            for rk in unique_rosters:
                win_prob_map[rk] = fallback_p

        # 2. Encode all `V_phi(s)` state vectors and run ONE single NumPy MLP batch!
        vecs = np.stack(
            [
                encode_tournament_state(
                    round_num=ctx["round_num"],
                    team_cap=ctx["team_cap"],
                    hp=ctx["hp"],
                    lobby_hps=ctx["lobby_hps"],
                    elixir=elx,
                    copies=copies,
                    ruler_id=ctx["ruler_id"],
                    loss_bonuses=ctx["loss_bonuses"],
                    quest_tier=ctx["quest_tier"],
                    num_equipments=ctx["num_equipments"],
                    num_dummies=ctx["num_dummies"],
                    extra_traits=ctx["extra_traits"],
                    has_extra_team_size=ctx["has_extra_team_size"],
                    next_opp_is_ghost=ctx["next_opp_is_ghost"],
                    board_win_prob=win_prob_map[rk],
                    avg_opp_power_ratio=_board_star_power(copies) / ctx["ref_opp_pwr"],
                    modifier=ctx["modifier"],
                    is_post_deploy=is_post,
                )
                for (copies, elx, is_post), rk in zip(specs, roster_keys)
            ],
            axis=0,
        )
        _, ev_arr, _ = self.value_net.predict_batch(vecs)
        return [float(x) for x in ev_arr]

    def evaluate_stop_vs_roll(
        self,
        copies,
        elixir,
        state,
        tracker,
        team_cap,
        ruler_id="royale_king",
        base_p=None,
        depth=2,
        roll_cost=1,
        hold_margin=0.0,
        merge_elixir_active=False,
    ):
        """Exact depth 1..3 Bellman Optimal Stopping: compare STOP (`V_hold`) vs PAID ROLL (`V_roll`).

        Models the exact stochastic recursion over Bayesian grouped chance buckets:
            V_roll(s, e, d) = E_{b ~ B(s, e-roll_cost)} [ max(V_stop(s, e-roll_cost), Q(s, e-roll_cost, b, d-1)) ]
        where all terminal/intermediate states are evaluated in a SINGLE batched
        surrogate + `V_phi(s)` pass (`< 0.6 ms`).
        """
        if not self.ready or tracker is None or elixir < max(2, roll_cost + 1):
            return {
                "should_roll": False,
                "v_stop": 0.0,
                "v_roll": 0.0,
                "roll_ev": 0.0,
                "hit_prob": 0.0,
                "best_hit": None,
            }

        ctx = self._context_from_state(
            state, team_cap=team_cap, ruler_id=ruler_id, base_p=base_p, tracker=tracker
        )
        eff_depth = max(1, min(3, int(depth)))
        e_after_1 = max(0, int(elixir) - int(roll_cost))

        # Exact Bayesian grouped chance buckets after paying `roll_cost` to see a fresh 3-card shop
        buckets_1 = tracker.grouped_chance_buckets(
            copies,
            elixir=e_after_1,
            round_num=ctx["round_num"],
            alive_opponents=ctx["alive_opps"],
            include_shop=True,
            max_buckets=8,
            pending_sell=ctx["pending_sell"],
        )

        # Collect ALL states needed for exact depth 1..3 Bellman backup into ONE batch
        specs = []
        spec_index = {}

        def _reg(c_map, elx, is_post=True):
            key = (tuple(sorted((k, int(v)) for k, v in c_map.items() if int(v) > 0)), int(elx), bool(is_post))
            idx = spec_index.get(key)
            if idx is None:
                idx = len(specs)
                spec_index[key] = idx
                specs.append((c_map, int(elx), bool(is_post)))
            return idx

        idx_stop_0 = _reg(copies, elixir, True)
        idx_stop_1 = _reg(copies, e_after_1, True)

        # Register depth-1 hit transitions (plus exact free-refresh 3* follow-up on build_3s!)
        hit_entries = []  # (bucket, idx_hit_state, next_c, next_e, followup_4th)
        for b in buckets_1:
            if b["kind"] == "miss" or b["troop"] is None:
                continue
            tag = (
                "spear_merge"
                if b["kind"] == "spear_merge"
                else ("spear_cycle" if b["kind"] == "spear_free" else "merge")
            )
            nc, ne = _apply_buy_transition(
                copies,
                e_after_1,
                b["troop"],
                tag,
                ruler_id=ctx["ruler_id"],
                merge_elixir_active=merge_elixir_active,
            )
            followup_4th = None
            if (
                eff_depth >= 2
                and b["kind"] == "build_3s"
                and ne >= unit_costs.get(b["troop"], 3)
            ):
                # Buying copy #3 grants an automatic free shop refresh; price exact 3* completion odds
                rem_after = max(0.0, tracker.bayesian_remaining(
                    b["troop"], round_num=ctx["round_num"], alive_opponents=ctx["alive_opps"], include_shop=True
                ) - 1.0)
                if rem_after >= 0.5:
                    tot_after = max(3.0, sum(
                        tracker.bayesian_remaining_map(
                            round_num=ctx["round_num"], alive_opponents=ctx["alive_opps"], include_shop=True
                        ).values()
                    ) - 1.0)
                    p_1refresh = min(0.85, 3.0 * rem_after / tot_after)
                    # Multi-roll horizon across remaining rolls + next-round free refresh (3-copy persists!)
                    c_u = unit_costs.get(b["troop"], 3)
                    extra_rolls = min(5, max(1, (ne - c_u) // max(1, int(roll_cost)) + 2))
                    p_hit_4 = 1.0 - (1.0 - p_1refresh) ** (1 + extra_rolls)
                    nc4, ne4 = _apply_buy_transition(
                        nc,
                        max(c_u, ne),
                        b["troop"],
                        "merge",
                        ruler_id=ctx["ruler_id"],
                        merge_elixir_active=merge_elixir_active,
                    )
                    followup_4th = (p_hit_4, _reg(nc4, ne4, True))
            hit_entries.append((b, _reg(nc, ne, True), nc, ne, followup_4th))

        # Depth-2 / Depth-3 continuation on miss (and on spear_free / spear_merge!)
        e_after_2 = max(0, e_after_1 - int(roll_cost))
        buckets_2 = None
        hit_entries_2 = []
        idx_stop_2 = None
        if eff_depth >= 2 and e_after_1 >= max(2, roll_cost + 1):
            idx_stop_2 = _reg(copies, e_after_2, True)
            buckets_2 = tracker.grouped_chance_buckets(
                copies,
                elixir=e_after_2,
                round_num=ctx["round_num"],
                alive_opponents=ctx["alive_opps"],
                include_shop=True,
                max_buckets=7,
                pending_sell=ctx["pending_sell"],
            )
            for b2 in buckets_2:
                if b2["kind"] == "miss" or b2["troop"] is None:
                    continue
                tag2 = (
                    "spear_merge"
                    if b2["kind"] == "spear_merge"
                    else ("spear_cycle" if b2["kind"] == "spear_free" else "merge")
                )
                nc2, ne2 = _apply_buy_transition(
                    copies,
                    e_after_2,
                    b2["troop"],
                    tag2,
                    ruler_id=ctx["ruler_id"],
                    merge_elixir_active=merge_elixir_active,
                )
                hit_entries_2.append((b2, _reg(nc2, ne2, True)))

        # Optional Depth-3 tail when rolling deep with high elixir (>= 6)
        e_after_3 = max(0, e_after_2 - int(roll_cost))
        buckets_3 = None
        hit_entries_3 = []
        idx_stop_3 = None
        if eff_depth >= 3 and e_after_2 >= max(3, roll_cost + 2):
            idx_stop_3 = _reg(copies, e_after_3, True)
            buckets_3 = tracker.grouped_chance_buckets(
                copies,
                elixir=e_after_3,
                round_num=ctx["round_num"],
                alive_opponents=ctx["alive_opps"],
                include_shop=True,
                max_buckets=6,
                pending_sell=ctx["pending_sell"],
            )
            for b3 in buckets_3:
                if b3["kind"] == "miss" or b3["troop"] is None:
                    continue
                tag3 = (
                    "spear_merge"
                    if b3["kind"] == "spear_merge"
                    else ("spear_cycle" if b3["kind"] == "spear_free" else "merge")
                )
                nc3, ne3 = _apply_buy_transition(
                    copies,
                    e_after_3,
                    b3["troop"],
                    tag3,
                    ruler_id=ctx["ruler_id"],
                    merge_elixir_active=merge_elixir_active,
                )
                hit_entries_3.append((b3, _reg(nc3, ne3, True)))

        # ONE batched evaluation for the entire depth 2-3 tree!
        vals = self._batch_evaluate_states(specs, ctx)

        v_stop_0 = vals[idx_stop_0]
        v_stop_1 = vals[idx_stop_1]

        # Backward induction: depth 3 -> depth 2 -> depth 1
        v_miss_2 = vals[idx_stop_2] if idx_stop_2 is not None else v_stop_1
        if buckets_3 is not None and idx_stop_3 is not None:
            v_stop_3 = vals[idx_stop_3]
            p_miss_3 = buckets_3[-1]["prob"]
            v_roll_3 = p_miss_3 * v_stop_3
            for b3, idx3 in hit_entries_3:
                v_roll_3 += b3["prob"] * max(v_stop_3, vals[idx3])
            v_miss_2 = max(v_miss_2, v_roll_3)

        v_miss_1 = v_stop_1
        if buckets_2 is not None and idx_stop_2 is not None:
            p_miss_2 = buckets_2[-1]["prob"]
            v_roll_2 = p_miss_2 * v_miss_2
            for b2, idx2 in hit_entries_2:
                # Free spear refresh at depth 2 gives another shot at `v_miss_2`
                v_b2 = max(vals[idx2], v_miss_2) if b2["kind"] in ("spear_free", "spear_merge") else vals[idx2]
                v_roll_2 += b2["prob"] * max(vals[idx_stop_2], v_b2)
            v_miss_1 = max(v_stop_1, v_roll_2)

        p_miss_1 = buckets_1[-1]["prob"]
        v_roll_1 = p_miss_1 * v_miss_1
        best_hit = None
        best_hit_gain = -1e9
        for b1, idx1, _, _, followup_4th in hit_entries:
            v_hit = vals[idx1]
            if followup_4th is not None:
                p_hit_4, idx4 = followup_4th
                v_hit = (1.0 - p_hit_4) * v_hit + p_hit_4 * max(v_hit, vals[idx4])
            # Free spear cycle/merge also grants a fresh shop with `>= e_after_1` elixir!
            if b1["kind"] == "spear_free":
                v_hit = max(v_hit, v_miss_1)
            elif b1["kind"] == "spear_merge":
                v_hit = max(v_hit, v_miss_1 + 0.85)
            v_choice = max(v_miss_1, v_hit)
            v_roll_1 += b1["prob"] * v_choice
            if v_hit - v_stop_0 > best_hit_gain:
                best_hit_gain = v_hit - v_stop_0
                best_hit = b1["troop"]

        roll_ev = v_roll_1 - v_stop_0
        instant_merge_prob = sum(
            b["prob"]
            for b in buckets_1
            if b["kind"] in ("instant_4s", "instant_3s", "instant_2s", "spear_merge")
        )
        return {
            "should_roll": bool(roll_ev > hold_margin),
            "v_stop": float(v_stop_0),
            "v_roll": float(v_roll_1),
            "roll_ev": float(roll_ev),
            "hit_prob": float(max(0.0, 1.0 - p_miss_1)),
            "instant_merge_prob": float(instant_merge_prob),
            "best_hit": best_hit,
        }

    def rank_shop_candidates(
        self,
        candidates,
        copies,
        elixir,
        state,
        tracker,
        team_cap,
        ruler_id="royale_king",
        base_p=None,
        free_first=False,
        merge_elixir_active=False,
        sell_next_round_elixir=0,
        include_refresh_backup=True,
    ):
        """Rank competing affordable `(card, tag)` shop actions by exact Bellman Q-value `Q(s, a)`.

        Every action `a = (card, tag)` transitions `(copies, elixir) -> (copies', elixir')`
        AND draws a fresh 3-card shop (while destroying the other 2 open shop cards!).
        `Q(s, a) = V_phi(s', e') + expected_next_shop_option_value(s', e')` evaluated in
        ONE single batched call (`< 0.6 ms`).
        """
        if not self.ready or not candidates:
            return []

        ctx = self._context_from_state(
            state, team_cap=team_cap, ruler_id=ruler_id, base_p=base_p, tracker=tracker
        )
        specs = []
        spec_index = {}

        def _reg(c_map, elx):
            key = (tuple(sorted((k, int(v)) for k, v in c_map.items() if int(v) > 0)), int(elx))
            idx = spec_index.get(key)
            if idx is None:
                idx = len(specs)
                spec_index[key] = idx
                specs.append((c_map, int(elx), True))
            return idx

        idx_base = _reg(copies, elixir)
        cand_records = []  # (card, tag, idx_post, child_buckets)
        for card, tag in candidates:
            nc, ne = _apply_buy_transition(
                copies,
                elixir,
                card.name,
                tag,
                ruler_id=ctx["ruler_id"],
                free_first=free_first,
                merge_elixir_active=merge_elixir_active,
                sell_next_round_elixir=sell_next_round_elixir,
            )
            idx_post = _reg(nc, ne)
            child_entries = []
            if include_refresh_backup and tracker is not None and ne >= 2:
                # 1-ply chance backup over the fresh shop drawn right after buying `card`!
                bks = tracker.grouped_chance_buckets(
                    nc,
                    elixir=ne,
                    round_num=ctx["round_num"],
                    alive_opponents=ctx["alive_opps"],
                    include_shop=True,
                    max_buckets=5,
                    pending_sell=ctx["pending_sell"],
                )
                for b in bks:
                    if b["kind"] == "miss" or b["troop"] is None:
                        continue
                    t_sub = (
                        "spear_merge"
                        if b["kind"] == "spear_merge"
                        else ("spear_cycle" if b["kind"] == "spear_free" else "merge")
                    )
                    nc2, ne2 = _apply_buy_transition(
                        nc,
                        ne,
                        b["troop"],
                        t_sub,
                        ruler_id=ctx["ruler_id"],
                        merge_elixir_active=merge_elixir_active,
                        sell_next_round_elixir=sell_next_round_elixir,
                    )
                    child_entries.append((b["prob"], _reg(nc2, ne2)))
            cand_records.append((card, tag, idx_post, child_entries))

        vals = self._batch_evaluate_states(specs, ctx)
        v_base = vals[idx_base]

        ranked = []
        for card, tag, idx_post, child_entries in cand_records:
            v_post = vals[idx_post]
            opt_bonus = 0.0
            for prob, idx_c in child_entries:
                gain = vals[idx_c] - v_post
                if gain > 0.0:
                    opt_bonus += prob * gain
            q_val = v_post + opt_bonus
            ranked.append({
                "card": card,
                "tag": tag,
                "q_val": float(q_val),
                "v_post": float(v_post),
                "opt_bonus": float(opt_bonus),
                "delta_vs_stop": float(q_val - v_base),
            })
        ranked.sort(key=lambda r: -r["q_val"])
        return ranked


# ---------------------------------------------------------------------------
# Lot 3 — Monte-Carlo Shop Lookahead (1:1 Python twin of `sim_fastfight/src/lookahead.rs`)
# ---------------------------------------------------------------------------

def _lookahead_star(c: int) -> int:
    if c >= 8:
        return 4
    if c >= 4:
        return 3
    if c >= 2:
        return 2
    return 1


def _lookahead_eval_roster(copies: dict, elixir: int, team_cap: int) -> float:
    from config.traits import TROOP_TRAITS

    units = []
    for nm, cnt in copies.items():
        if cnt <= 0:
            continue
        st = _lookahead_star(cnt)
        cost = float(unit_costs.get(nm, 3))
        star_mult = (0.0, 1.0, 3.1, 7.2, 14.5)[st]
        units.append(((1.6 + 0.55 * cost) * star_mult, nm, st))
    units.sort(key=lambda x: -x[0])
    cap = min(len(units), max(1, int(team_cap)))

    board_val = 0.0
    tr_counts = {}
    for pwr, nm, _ in units[:cap]:
        board_val += pwr
        for tr in TROOP_TRAITS.get(nm, ()):
            tr_counts[tr] = tr_counts.get(tr, 0) + 1

    bench_val = 0.0
    for nm, cnt in copies.items():
        if cnt == 3:
            bench_val += 1.4 + 0.3 * float(unit_costs.get(nm, 3))
        elif cnt == 7:
            bench_val += 2.8 + 0.4 * float(unit_costs.get(nm, 3))

    syn_val = 0.0
    for c in tr_counts.values():
        if c >= 6:
            syn_val += 14.0
        elif c >= 4:
            syn_val += 7.0
        elif c >= 2:
            syn_val += 2.6

    elx_val = min(18.0, float(max(0, int(elixir)))) * 0.95
    return board_val + syn_val + bench_val + elx_val


def _lookahead_apply_buy(
    copies: dict,
    pool: dict,
    elixir: int,
    troop: str,
    cost: int,
    tag: str,
    ruler: str,
    merge_elixir_active: bool,
    sell_next_round_elixir: int,
) -> int:
    prev = copies.get(troop, 0)
    elx = max(0, int(elixir) - int(cost))
    if pool.get(troop, 0) > 0:
        pool[troop] -= 1
    nxt = prev + 1
    copies[troop] = nxt
    if prev in (1, 3, 7):
        elx += 1
        if ruler in ("spirit_empress", "empress"):
            elx += 1
        if merge_elixir_active:
            elx += 1
    if tag in ("cycle", "spear_cycle", "spear_merge", "merge_sell"):
        st = _lookahead_star(nxt)
        elx += sell_value(troop, star=st) + int(sell_next_round_elixir)
        pool[troop] = pool.get(troop, 0) + nxt
        copies.pop(troop, None)
    return elx


def simulate_shop_lookahead_py(req: dict) -> dict:
    """1:1 Python twin of Rust `sim_fastfight/src/lookahead.rs::run_shop_lookahead`."""
    from sim.combat_2d import SplitMix64

    base_copies = {k: int(v) for k, v in (req.get("copies") or {}).items() if int(v) > 0}
    base_pool = {k: int(v) for k, v in (req.get("pool") or {}).items()}
    candidates = list(req.get("candidates") or ())
    elixir0 = int(req.get("elixir", 0))
    team_cap = int(req.get("team_cap", 4))
    ruler = str(req.get("ruler") or "royale_king")
    samples = int(req.get("samples", 32))
    max_steps = int(req.get("max_steps", 6))
    seed = int(req.get("seed", 20261224))
    sell_next = int(req.get("sell_next_round_elixir", 0))
    merge_elx = bool(req.get("merge_elixir_active", False))

    stop_val = _lookahead_eval_roster(base_copies, elixir0, team_cap)
    if not candidates or samples <= 0:
        return {
            "best_index": -1,
            "stop_value": round(stop_val, 3),
            "option_values": [],
            "samples": 0,
        }

    pool_names = sorted(base_pool.keys())
    option_values = [0.0] * len(candidates)

    for ci, cand in enumerate(candidates):
        c_troop = str(cand["troop"])
        c_cost = int(cand["cost"])
        c_tag = str(cand.get("tag") or "buy")
        total = 0.0
        for s_idx in range(samples):
            rng = SplitMix64((seed + s_idx * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
            copies = dict(base_copies)
            pool = dict(base_pool)
            elx = _lookahead_apply_buy(
                copies, pool, elixir0, c_troop, c_cost, c_tag, ruler, merge_elx, sell_next
            )
            for _ in range(max_steps):
                if elx < 2:
                    break
                avail = [nm for nm in pool_names if pool.get(nm, 0) > 0]
                if not avail:
                    break
                shop = []
                for _ in range(3):
                    if not avail:
                        break
                    idx = int(rng.next_u64() % len(avail))
                    # swap_remove parity with Rust Vec::swap_remove
                    shop.append(avail[idx])
                    avail[idx] = avail[-1]
                    avail.pop()
                if not shop:
                    break
                best_v = _lookahead_eval_roster(copies, elx, team_cap)
                best_pick = None
                for nm in shop:
                    cost = unit_costs.get(nm, 3)
                    if cost > elx:
                        continue
                    if is_free_cycle_troop(nm):
                        tag = "spear_merge" if copies.get(nm, 0) == 1 else "spear_cycle"
                    elif nm in copies:
                        tag = "merge"
                    else:
                        tag = "buy"
                    c_try = dict(copies)
                    p_try = dict(pool)
                    e_try = _lookahead_apply_buy(
                        c_try, p_try, elx, nm, cost, tag, ruler, merge_elx, sell_next
                    )
                    v = _lookahead_eval_roster(c_try, e_try, team_cap)
                    if v > best_v:
                        best_v = v
                        best_pick = (nm, cost, tag)
                if best_pick is None:
                    break
                elx = _lookahead_apply_buy(
                    copies, pool, elx, best_pick[0], best_pick[1], best_pick[2], ruler, merge_elx, sell_next
                )
            total += _lookahead_eval_roster(copies, elx, team_cap)
        option_values[ci] = total / float(samples)

    best_idx = -1
    best_val = stop_val
    for i, v in enumerate(option_values):
        if v > best_val:
            best_val = v
            best_idx = i

    return {
        "best_index": best_idx,
        "stop_value": round(stop_val, 3),
        "option_values": [round(v, 3) for v in option_values],
        "samples": samples,
    }
