"""
P4 Expectimax + Neural Combat Surrogate + 4-Player ICM Planner (Stockfish Brain).

Extends `TurnSearchPlanner` with three high-leverage upgrades running in < 4 ms:
1. **Surrogate-Guided Lineup Selection (`select_optimal_field`)**:
   Evaluates the linear `combat_power` lineup plus all 1-swap alternatives in a
   single batched neural surrogate call (`~0.15 ms`), capturing non-linear
   Season 12 trait spikes (Clan 4, Tank 4, Noble 4, Ranger 4, Ace Captain).
2. **Surrogate + ICM Shop Valuation**:
   Computes exact win-probability delta `dP_win(card)` for every shop candidate
   (against the live scouted opponent when known, or the round's 8-prototype
   meta ensemble) scaled dynamically by exact 4-player ICM trophy urgency.
3. **Adaptive ICM + Board-Strength Rolling Gate**:
   - When healthy and our current board ALREADY dominates the round
     (`P_win >= strong_board_hold_p`), stops bleeding paid cycles (`-1` net) to
     bank elixir for late-game 3* spikes.
   - When weak (`P_win <= weak_board_roll_p`) or on the #2/#3 ICM bubble,
     expands roll budget & drops reserve to stabilize immediately.
"""

from dataclasses import dataclass
from itertools import combinations
import math
import os

import numpy as np

from config.quest_rewards import REWARD_TIERS, choose_ids, score_any
from config.rulers import DEFAULT_RULER
from config.target_comp import TARGET_COMP, _TIER_OF
from config.traits import shared_traits_with, thresholds_completed
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from config.unit_roles import combat_power
from core.bellman_search import BellmanExpectimaxEngine, get_shared_value_net
from core.combat_surrogate import (
    DEFAULT_SURROGATE_PATH,
    NeuralCombatSurrogate,
    encode_team,
)
from core.icm import analyze_icm, analyze_icm_markov
from core.policy_net import encode_action_features, get_shared_policy_net
from core.tournament_value_net import encode_tournament_state
from core.strategy import MAX_DISTINCT_TROOPS
from core.turn_search import DEFAULT_SEARCH_CONFIG, TurnSearchPlanner


@dataclass(frozen=True)
class ExpectimaxConfig:
    """Tunable P4 Expectimax + Surrogate + ICM hyperparameters."""

    # Surrogate merge tie-break (among equal-tier merges; 0.0 disables shop surrogate)
    w_surr_merge: float = 0.0
    # Cost-adjusted surrogate bonus on already-viable new cards (`dp / cost`)
    w_surr_new_eff: float = 0.0
    # Weight of expected HP margin delta
    w_margin_new: float = 0.0
    # Use neural surrogate for lineup optimization (`select_optimal_field`)
    enable_surrogate_lineup: bool = True
    # Evaluate exact C(n, cap) subsets up to `exact_subset_limit` boards in 1 batch
    exact_subset_limit: int = 84
    # Weight of expected HP margin in lineup scoring (`p_win + lineup_margin_w * margin`)
    lineup_margin_w: float = 0.06
    # Use live scouted opponent(s) from `scout_intel` / `pool_tracker` as surrogate target
    use_lobby_opponents: bool = True
    # Allow 2-step greedy swap when C(n, cap) > exact_subset_limit
    lineup_two_pass: bool = True
    # Unified Expectimax ICM + Surrogate tempo control
    enable_icm_tempo: bool = True
    # Stop paid cycling when healthy AND surrogate win prob already exceeds this threshold
    strong_board_hold_p: float = 0.70
    strong_board_min_hp: int = 6
    # Maximum round to apply strong-board hold (preserve late-game frenzy if needed)
    strong_board_max_round: int = 5
    # Additional hold when pool merge odds are low AND board is already above medium strength
    low_odds_hold_p: float = 0.62
    low_odds_merge_prob: float = 0.0
    # Expand paid cycling (+extra_weak_cycles) when surrogate win prob is below this threshold
    weak_board_roll_p: float = 0.48
    extra_weak_cycles: int = 3
    # ICM safe-lead restraint: skip panic All-In at HP 5..6 if ko_risk is low & board strong
    icm_safe_lead_restraint: bool = True
    # Allow ICM bubble/KO risk to trigger All-In
    icm_all_in: bool = True
    # Surrogate + ICM dynamic quest reward valuation (off: static causal REWARD_TIERS won ablation)
    enable_surrogate_quests: bool = False
    quest_surr_scale: float = 120.0
    # Surrogate-optimal sell victim selection (bench full / sell-to-fund)
    enable_surrogate_sell_victim: bool = True
    # Surrogate-guided liquidation of unused benched deadwood to fund live merges/rolls
    enable_bench_liquidation: bool = True
    # Minimum round to liquidate unused 1* bench deadwood when out of elixir
    liq_min_round: int = 4
    # Liquidate unused 1* bench deadwood whenever count of unused bench units >= this (or All-In)
    liq_min_bench_deadwood: int = 1
    # In All-In / ICM survival (hp <= 4 or bubble), also liquidate unused 2* bench units (copies==2)
    liq_all_in_2star: bool = True
    # Surrogate-guided sell-to-fund for high-impact unaffordable carries (off by default)
    enable_surrogate_sell_fund: bool = False
    min_sell_fund_dp: float = 0.14
    # Lot 2 (Neal 03:55, 09:05): Ghost-round greedy econ & alive-ruler macro tempo
    enable_ghost_econ_hold: bool = True
    ghost_hold_min_p: float = 0.50
    enable_ruler_macro_tempo: bool = True
    # Stockfish P4: Markovian ICM (Ghost + negative HP overflow) & Bellman Expectimax Stopping
    enable_markov_icm: bool = True
    enable_bellman_stopping: bool = True
    bellman_depth: int = 2
    bellman_hold_margin: float = 0.0
    bellman_extra_roll_ev: float = 0.25
    bellman_min_round: int = 3
    bellman_max_round: int = 6
    enable_bellman_shop_rerank: bool = False
    bellman_rerank_weight: float = 2.0
    # Stockfish P5: Neural Policy Network pi_theta(a | s) tie-break prior
    enable_policy_prior: bool = True
    policy_prior_weight: float = 4.0
    # Lot 3 feature flags (all default False until validated by paired CRN A/B Gatekeeper!)
    enable_mc_shop_lookahead: bool = False  # env: MT_RUST_LOOKAHEAD=1
    mc_lookahead_samples: int = 24
    mc_lookahead_max_steps: int = 5
    enable_unconditional_3star: bool = False  # env: MT_UNCONDITIONAL_3STAR=1
    enable_belief_1v1_denial: bool = False  # env: MT_BELIEF_1V1_DENIAL=1
    # Stockfish v3: Unified TurnTreeSolver specialized for Royale King
    enable_turn_tree_solver: bool = True
    turn_tree_config: object = None


DEFAULT_EXPECTIMAX_CONFIG = ExpectimaxConfig()

# Shared singleton cache so multiple planners/lobbies share the 80 KB weights in RAM
_SURROGATE_CACHE = {}


def get_shared_surrogate(weights_path=DEFAULT_SURROGATE_PATH) -> NeuralCombatSurrogate:
    key = weights_path or "__none__"
    inst = _SURROGATE_CACHE.get(key)
    if inst is None:
        inst = NeuralCombatSurrogate(weights_path=weights_path)
        _SURROGATE_CACHE[key] = inst
    return inst


def _star_from_copies(cnt):
    if cnt >= 8:
        return 4
    if cnt >= 4:
        return 3
    if cnt >= 2:
        return 2
    return 1


def _copies_to_owned_units(copies):
    """Expand `{troop: copies}` into deployed/bench `[(troop, star), ...]` instances."""
    out = []
    for name, cnt in copies.items():
        if cnt <= 0:
            continue
        rem = int(cnt)
        # Emit primary highest-star unit first, then any excess copies
        for step, st in ((8, 4), (4, 3), (2, 2), (1, 1)):
            while rem >= step:
                out.append((name, st))
                rem -= step
    return out


def select_optimal_field(
    units_dict,
    state,
    team_cap,
    surrogate,
    round_num=4,
    ruler_type="royale_king",
    rounds_lost=0,
    extra_traits=None,
    num_equipments=0,
    num_dummies=0,
    undead_kos=0,
    opp_emb=None,
    power_weights=None,
    two_pass=True,
    exact_subset_limit=56,
    margin_weight=0.03,
):
    """Pick the highest-surrogate-EV `team_cap` lineup from `units_dict` in ~0.3 ms.

    When `C(n_pool, team_cap) <= exact_subset_limit` (e.g. up to 8 troops for cap 6
    -> 28 subsets), evaluates EVERY exact subset in a single vectorized neural
    surrogate batch — capturing arbitrary 2-unit and 3-unit non-linear trait pivots!
    Otherwise starts from linear `combat_power` top-`team_cap` and runs 1/2-pass
    greedy swap search.
    """
    if not units_dict:
        return []
    distinct_units = []
    extra_dups = []
    for n, c in units_dict.items():
        if c <= 0:
            continue
        rem = int(c)
        first = True
        for st, need in ((4, 8), (3, 4), (2, 2), (1, 1)):
            while rem >= need:
                if first:
                    distinct_units.append((n, st))
                    first = False
                else:
                    extra_dups.append((n, st))
                rem -= need

    if len(distinct_units) <= team_cap:
        if len(distinct_units) < team_cap and extra_dups:
            extra_dups.sort(key=lambda u: -u[1])
            return (distinct_units + extra_dups)[:team_cap]
        return distinct_units

    active = [n for n, _ in distinct_units]
    carries = [n for n, st in distinct_units if st >= 2]
    ranked = sorted(
        distinct_units,
        key=lambda u: -combat_power(u[0], u[1], active, carries, power_weights=power_weights),
    )
    current_field = ranked[:team_cap]
    bench_pool = list(ranked[team_cap : team_cap + 5])
    # Also allow high-star excess duplicates (e.g., 2* dupe) to compete if bench has room
    for d in sorted(extra_dups, key=lambda u: -u[1])[:2]:
        if d[1] >= 2:
            bench_pool.append(d)

    if surrogate is None or not surrogate.ready or not bench_pool:
        return current_field

    def _score_candidates(candidates):
        embs = np.stack(
            [
                encode_team(
                    cand,
                    ruler_type=ruler_type,
                    rounds_lost=rounds_lost,
                    extra_traits=extra_traits,
                    num_equipments=num_equipments,
                    num_dummies=num_dummies,
                    undead_kos=undead_kos,
                )
                for cand in candidates
            ],
            axis=0,
        )
        p_wins, margins = surrogate.evaluate_boards_vs_meta(embs, round_num=round_num, opp_emb=opp_emb)
        return p_wins + margin_weight * margins

    # Exact global search over ALL C(n, team_cap) subsets when small enough!
    full_pool = current_field + bench_pool
    if exact_subset_limit > 0 and len(full_pool) > team_cap and math.comb(len(full_pool), team_cap) <= exact_subset_limit:
        candidates = [list(comb) for comb in combinations(full_pool, team_cap)]
        scores = _score_candidates(candidates)
        return candidates[int(np.argmax(scores))]

    def _eval_swaps(field, bench):
        candidates = [field]
        swap_meta = [None]
        for r_i in range(len(field)):
            for b_i, b_u in enumerate(bench):
                cand = list(field)
                cand[r_i] = b_u
                candidates.append(cand)
                swap_meta.append((r_i, b_i))
        scores = _score_candidates(candidates)
        best_idx = int(np.argmax(scores))
        return best_idx, candidates[best_idx], swap_meta[best_idx]

    best_idx, next_field, meta = _eval_swaps(current_field, bench_pool)
    if best_idx > 0 and two_pass and meta is not None:
        r_i, b_i = meta
        next_bench = list(bench_pool)
        next_bench[b_i] = current_field[r_i]
        _, next_field, _ = _eval_swaps(next_field, next_bench)
    return next_field


class ExpectimaxPlanner(TurnSearchPlanner):
    """P4 Neural Surrogate + 4-Player ICM + Multi-Step Expectimax Planner."""

    def __init__(
        self,
        reader,
        adb,
        tap_delay=0.14,
        ruler_id=DEFAULT_RULER,
        weights=None,
        search_config=None,
        expectimax_config=None,
        surrogate=None,
        surrogate_path=DEFAULT_SURROGATE_PATH,
        dataset_collector=None,
        value_net=None,
        value_net_path=None,
        policy_net=None,
        policy_net_path=None,
    ):
        super().__init__(
            reader,
            adb,
            tap_delay=tap_delay,
            ruler_id=ruler_id,
            weights=weights,
            search_config=search_config if search_config is not None else DEFAULT_SEARCH_CONFIG,
            dataset_collector=dataset_collector,
        )
        self.expectimax_config = (
            expectimax_config if expectimax_config is not None else DEFAULT_EXPECTIMAX_CONFIG
        )
        self.surrogate = (
            surrogate if surrogate is not None else get_shared_surrogate(surrogate_path)
        )
        vnet = (
            value_net
            if value_net is not None
            else (get_shared_value_net(value_net_path) if value_net_path is not None else get_shared_value_net())
        )
        self.bellman = BellmanExpectimaxEngine(
            value_net=vnet,
            surrogate=self.surrogate,
        )
        self.policy_net = (
            policy_net
            if policy_net is not None
            else (get_shared_policy_net(policy_net_path) if policy_net_path is not None else get_shared_policy_net())
        )
        self.turn_tree = None
        if self.ruler.id == "royale_king" and self.expectimax_config.enable_turn_tree_solver:
            from core.turn_tree_solver import TurnTreeSolver

            self.turn_tree = TurnTreeSolver(self, config=self.expectimax_config.turn_tree_config)
        if self.board_manager is not None:
            self.board_manager.surrogate = self.surrogate

    def is_controlled_loss_phase(self, state, elixir):
        if self.turn_tree is not None and self.ruler.id == "royale_king":
            return self.turn_tree.is_controlled_loss_phase(state, elixir)
        return super().is_controlled_loss_phase(state, elixir)

    def _loss_phase_buy_cap(self, state):
        if self.turn_tree is not None and self.ruler.id == "royale_king":
            return self.turn_tree.loss_phase_buy_cap(state)
        return super()._loss_phase_buy_cap(state)

    def _icm_for(self, state):
        all_hps = getattr(state, "_all_hps", None)
        self_slot = getattr(state, "_self_slot", 0)
        if not all_hps:
            # Fallback to 4-player approximation from own HP + alive count
            alive_cnt = getattr(state, "_alive_count", 4) or 4
            avg_opp = max(2, min(10, 11 - state.round_num))
            all_hps = [state.current_hp] + [avg_opp] * (alive_cnt - 1) + [0] * (4 - alive_cnt)
            self_slot = 0
        if self.expectimax_config.enable_markov_icm:
            return analyze_icm_markov(
                all_hps,
                self_idx=self_slot,
                round_num=state.round_num,
                next_opp_is_ghost=bool(getattr(state, "next_opp_is_ghost", False)),
            )
        return analyze_icm(all_hps, self_idx=self_slot, round_num=state.round_num)

    def _scouted_opp_emb(self, state, tracker=None):
        """Return target opponent embedding `(73,)` or live lobby bank `(K, 73)` when known."""
        if not self.expectimax_config.use_lobby_opponents:
            return None
        # 1. Live match: exact next opponent scouted by BoardManager
        intel = getattr(state, "scout_intel", None) or {}
        enemy_units = intel.get("enemy_units") or []
        if len(enemy_units) >= 3:
            field = [(e["name"], int(e.get("star", 1))) for e in enemy_units if e.get("name")]
            if field:
                return encode_team(field)
        # 2. PoolTracker: surviving lobby opponents' known boards (exact 1v1 or 2-3 lobby!)
        pt = tracker if tracker is not None else getattr(self, "pool_tracker", None)
        if pt is not None and pt.opponent_copies:
            cap = self._team_cap(state)
            opp_embs = []
            for opp_map in pt.opponent_copies.values():
                if not opp_map:
                    continue
                opp_field = select_optimal_field(opp_map, state, cap, None, round_num=state.round_num)
                if opp_field:
                    opp_embs.append(encode_team(opp_field))
            if opp_embs:
                return opp_embs[0] if len(opp_embs) == 1 else np.stack(opp_embs, axis=0)
        return None

    def _surrogate_ruler_id(self):
        rid = getattr(self.ruler, "id", "royale_king")
        if rid == "spirit_empress":
            return "empress"
        return rid if rid in ("royale_king", "barbarian_king", "empress") else "royale_king"

    def _team_cap(self, state):
        cap = min(6, state.round_num + 1) + (1 if getattr(state, "has_extra_team_size", False) else 0)
        if getattr(self.ruler, "id", "") == "elixir_loong":
            cap += 1
        return cap

    def _encode_state_board(self, copies_dict, state, force_unit=None):
        cap = self._team_cap(state)
        active = [n for n, c in copies_dict.items() if c > 0 and n not in state.pending_sell and _TIER_OF.get(n) != "D"]
        if not active:
            active = [n for n, c in copies_dict.items() if c > 0]
        carries = [n for n in active if _star_from_copies(copies_dict[n]) >= 2]
        ranked = sorted(
            [(n, _star_from_copies(copies_dict[n])) for n in active],
            key=lambda u: -combat_power(u[0], u[1], active, carries),
        )
        field = ranked[:cap]
        if force_unit and all(n != force_unit for n, _ in field) and copies_dict.get(force_unit, 0) > 0:
            forced_pair = (force_unit, _star_from_copies(copies_dict[force_unit]))
            if len(field) < cap:
                field = field + [forced_pair]
            elif field:
                field = field[:-1] + [forced_pair]
        return encode_team(
            field,
            ruler_type=self._surrogate_ruler_id(),
            rounds_lost=state.loss_bonuses,
            extra_traits=getattr(state, "extra_traits", None),
            num_equipments=len(getattr(state, "equipped_items", ()) or ()),
            num_dummies=int(getattr(state, "num_dummies", 0)),
            undead_kos=int(getattr(state, "undead_kos", 0)),
        )

    def _live_scout_opp_emb(self, state):
        """Return opponent embedding ONLY when live current-round `scout_intel` is observed."""
        if not self.expectimax_config.use_lobby_opponents:
            return None
        intel = getattr(state, "scout_intel", None) or {}
        enemy_units = intel.get("enemy_units") or []
        if len(enemy_units) >= 3:
            field = [(e["name"], int(e.get("star", 1))) for e in enemy_units if e.get("name")]
            if field:
                return encode_team(field)
        return None

    def _batch_card_deltas(self, cards, state):
        """Compute `(base_p_win, {card_name: (dp_win, dmargin)})` in ONE surrogate batch (~0.15 ms)."""
        if not self.surrogate or not self.surrogate.ready or not cards:
            return 0.5, {}
        # Use live current-round scouted opponent when observed; otherwise evaluate
        # against calibrated round `meta_bank` (never stale pre-deploy pool copies!).
        opp_emb = self._live_scout_opp_emb(state)
        base_emb = self._encode_state_board(state.copies, state)
        embs = [base_emb]
        seen_names = []
        # For each card, evaluate both natural rank AND forced-on-board (take max!)
        card_spans = []
        for c in cards:
            if c.name in seen_names:
                continue
            seen_names.append(c.name)
            sim_copies = dict(state.copies)
            prev = sim_copies.get(c.name, 0)
            sim_copies[c.name] = 2 if (prev == 0 and c.is_merge) else (prev + 1)
            start_i = len(embs)
            embs.append(self._encode_state_board(sim_copies, state))
            embs.append(self._encode_state_board(sim_copies, state, force_unit=c.name))
            card_spans.append((c.name, start_i, start_i + 2))

        p_wins, margins = self.surrogate.evaluate_boards_vs_meta(
            np.stack(embs, axis=0), round_num=state.round_num, opp_emb=opp_emb
        )
        base_p = float(p_wins[0])
        base_m = float(margins[0])
        deltas = {}
        for name, lo, hi in card_spans:
            best_j = lo if p_wins[lo] >= p_wins[lo + 1] else (lo + 1)
            deltas[name] = (float(p_wins[best_j]) - base_p, float(margins[best_j]) - base_m)
        return base_p, deltas

    def is_all_in(self, state):
        base_all_in = super().is_all_in(state)
        ecfg = self.expectimax_config
        if not ecfg.enable_icm_tempo:
            return base_all_in
        icm = self._icm_for(state)
        if ecfg.icm_all_in and (icm.bubble_survival or icm.ko_risk >= 0.48):
            return True
        # ICM safe-lead restraint: when HP is 5..6 and KO risk is low (we lead lobby),
        # avoid premature panic All-In if our board already beats the round meta!
        if (
            base_all_in
            and ecfg.icm_safe_lead_restraint
            and state.current_hp >= 5
            and state.round_num < self.weights.late_game_round
            and icm.ko_risk < 0.28
            and not icm.bubble_survival
        ):
            return False
        return base_all_in

    def choose_quest_reward(
        self,
        options,
        state,
        tier=1,
        tier_scores=None,
        mods=None,
        ruler_type="royale_king",
        rounds_lost=0,
    ):
        """Choose best Ruler Quest reward using Neural Surrogate board EV + 4-Player ICM."""
        if not options:
            return None
        if (
            self.turn_tree is not None
            and self.ruler.id == "royale_king"
            and not self.expectimax_config.enable_surrogate_quests
        ):
            return self.turn_tree.choose_quest_reward(
                options, state, tier=tier, tier_scores=tier_scores, mods=mods
            )
        if len(options) == 1 or not self.expectimax_config.enable_surrogate_quests:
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

        ecfg = self.expectimax_config
        icm = self._icm_for(state)
        use_surr = self.surrogate is not None and self.surrogate.ready
        cap = self._team_cap(state)
        extra_tr = dict((mods or {}).get("extra_traits") or {})
        n_eq = len((mods or {}).get("equipments") or ())
        n_dum = int((mods or {}).get("num_dummies") or 0)
        u_kos = int((mods or {}).get("undead_kos") or 0)

        def _field_emb(copies_map, cap_override=None, eq_add=0, dum_add=0):
            c_cap = cap_override if cap_override is not None else cap
            field = select_optimal_field(
                copies_map,
                state,
                c_cap,
                self.surrogate if use_surr else None,
                round_num=state.round_num,
                ruler_type=ruler_type,
                rounds_lost=rounds_lost,
                extra_traits=extra_tr,
                num_equipments=n_eq + eq_add,
                num_dummies=n_dum + dum_add,
                undead_kos=u_kos,
                two_pass=False,
                exact_subset_limit=28,
            )
            return encode_team(
                field,
                ruler_type=ruler_type,
                rounds_lost=rounds_lost,
                extra_traits=extra_tr,
                num_equipments=n_eq + eq_add,
                num_dummies=n_dum + dum_add,
                undead_kos=u_kos,
            )

        base_emb = _field_emb(state.copies) if use_surr else None
        embs = [base_emb] if use_surr else []
        opt_emb_idx = {}

        for idx, opt in enumerate(options):
            if not use_surr or not opt:
                continue
            if opt.startswith("troop_copy:"):
                troop = opt.split(":", 1)[1]
                gain = 1 if tier == 1 else (2 if tier == 2 else 4)
                sim_c = dict(state.copies)
                sim_c[troop] = sim_c.get(troop, 0) + gain
                opt_emb_idx[idx] = len(embs)
                embs.append(_field_emb(sim_c))
            elif opt == "team_size":
                opt_emb_idx[idx] = len(embs)
                embs.append(_field_emb(state.copies, cap_override=cap + 1))
            elif opt in ("equipment", "legendary_equipment"):
                opt_emb_idx[idx] = len(embs)
                embs.append(_field_emb(state.copies, eq_add=(2 if opt == "legendary_equipment" else 1)))
            elif opt == "trait_dummy":
                opt_emb_idx[idx] = len(embs)
                embs.append(_field_emb(state.copies, dum_add=1))

        dp_by_idx = {}
        if use_surr and len(embs) > 1:
            p_wins, _ = self.surrogate.evaluate_boards_vs_meta(
                np.stack(embs, axis=0), round_num=state.round_num, opp_emb=self._scouted_opp_emb(state)
            )
            p0 = float(p_wins[0])
            for idx, e_i in opt_emb_idx.items():
                dp_by_idx[idx] = float(p_wins[e_i]) - p0

        best_opt, best_sc = None, -1e9
        for idx, opt in enumerate(options):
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
            # Surrogate combat delta scaled by ICM urgency
            dp = dp_by_idx.get(idx, 0.0)
            sc += ecfg.quest_surr_scale * dp * icm.urgency
            # ICM survival penalty on slow multi-round income when KO risk is high
            if opt in ("steady_income", "merge_elixir") and icm.ko_risk >= 0.30:
                sc -= 22.0 * icm.ko_risk
            if opt == "extra_elixir" and (icm.bubble_survival or icm.ko_risk >= 0.35):
                sc += 12.0 * icm.ko_risk
            if sc > best_sc:
                best_sc = sc
                best_opt = opt
        return best_opt

    def choose_sell_victim(
        self,
        victims,
        units_dict,
        state,
        team_cap=None,
        mods=None,
        ruler_type="royale_king",
        rounds_lost=0,
        power_weights=None,
    ):
        """Pick which candidate in `victims` causes the SMALLEST surrogate combat loss."""
        if not victims:
            return None
        if len(victims) == 1 or not self.expectimax_config.enable_surrogate_sell_victim:
            return victims[0]
        if self.surrogate is None or not self.surrogate.ready:
            return victims[0]

        cap = team_cap if team_cap is not None else self._team_cap(state)
        extra_tr = dict((mods or {}).get("extra_traits") or {})
        n_eq = len((mods or {}).get("equipments") or ())
        n_dum = int((mods or {}).get("num_dummies") or 0)
        u_kos = int((mods or {}).get("undead_kos") or 0)

        # Always cash out explicit pending_sell, excess 3* duplicates, or Tier-D troops first
        priority_trash = [
            v for v in victims
            if v in state.pending_sell
            or v in state.excess_sell_bench
            or _TIER_OF.get(v) == "D"
            or units_dict.get(v, 0) >= 4
        ]
        pool_v = priority_trash if priority_trash else list(victims)
        if len(pool_v) == 1:
            return pool_v[0]

        board_names = set(state.board_map.values())
        embs = []
        for v in pool_v:
            rem_units = {}
            for k, c in units_dict.items():
                if c <= 0:
                    continue
                if k == v:
                    if c >= 4:
                        rem_units[k] = 4
                    elif c == 3 and v in board_names:
                        rem_units[k] = 2
                    continue
                rem_units[k] = c
            field = select_optimal_field(
                rem_units,
                state,
                cap,
                None,  # fast linear field for candidate embedding
                round_num=state.round_num,
                power_weights=power_weights,
            )
            embs.append(
                encode_team(
                    field,
                    ruler_type=ruler_type,
                    rounds_lost=rounds_lost,
                    extra_traits=extra_tr,
                    num_equipments=n_eq,
                    num_dummies=n_dum,
                    undead_kos=u_kos,
                )
            )
        # Permanent sale decision: use live current-round scouted opponent when observed,
        # else full round `meta_bank` (`opp_emb=None`) — never stale pre-deploy pool copies!
        p_wins, margins = self.surrogate.evaluate_boards_vs_meta(
            np.stack(embs, axis=0), round_num=state.round_num, opp_emb=self._live_scout_opp_emb(state)
        )
        # Keep the board with HIGHEST remaining win probability (smallest loss from selling `v`)
        # Tie-break by lower star & non-plan troop so we keep scaling pairs!
        best_i = max(
            range(len(pool_v)),
            key=lambda i: (
                float(p_wins[i]) + 0.02 * float(margins[i]),
                -state.copies.get(pool_v[i], 1),
                0 if pool_v[i] in state.plan else 1,
            ),
        )
        return pool_v[best_i]

    def choose_bench_liquidation(
        self,
        units_dict,
        state,
        cards,
        elixir,
        team_cap,
        mods=None,
        ruler_type="royale_king",
        rounds_lost=0,
        power_weights=None,
    ):
        """Return an unused benched troop to liquidate when out of elixir, or None.

        Uses `select_optimal_field` to know which troops are ACTUALLY fighting this
        round. Unused 1* troops sitting on the bench contribute 0 combat power;
        liquidating them converts frozen bench elixir into live shop merges/rolls!
        Under All-In / ICM survival, also liquidates unused 2* bench units (never
        selling a troop at 3 copies that is 1 copy away from 3*).
        """
        ecfg = self.expectimax_config
        if (
            self.turn_tree is not None
            and self.ruler.id == "royale_king"
            and ecfg.enable_bench_liquidation
        ):
            return self.turn_tree.choose_bench_liquidation(
                units_dict,
                state,
                cards,
                elixir,
                team_cap,
                mods=mods,
                ruler_type=ruler_type,
                rounds_lost=rounds_lost,
                power_weights=power_weights,
            )
        if not ecfg.enable_bench_liquidation or state.round_num < ecfg.liq_min_round:
            return None
        if self.is_controlled_loss_phase(state, elixir):
            return None
        is_1v1 = getattr(state, "_alive_count", None) == 2
        if elixir >= (9 if (is_1v1 or len(units_dict) >= 9) else 6):
            return None
        if self.surrogate is None or not self.surrogate.ready:
            return None

        extra_tr = dict((mods or {}).get("extra_traits") or {})
        n_eq = len((mods or {}).get("equipments") or ())
        n_dum = int((mods or {}).get("num_dummies") or 0)
        u_kos = int((mods or {}).get("undead_kos") or 0)
        # Permanent liquidation decision: use live current-round scouted opponent when
        # observed, else calibrated round `meta_bank` (never stale pre-deploy pool copies!).
        opt_field = select_optimal_field(
            units_dict,
            state,
            team_cap,
            self.surrogate,
            round_num=state.round_num,
            ruler_type=ruler_type,
            rounds_lost=rounds_lost,
            extra_traits=extra_tr,
            num_equipments=n_eq,
            num_dummies=n_dum,
            undead_kos=u_kos,
            opp_emb=self._live_scout_opp_emb(state),
            power_weights=power_weights,
            two_pass=ecfg.lineup_two_pass,
            exact_subset_limit=ecfg.exact_subset_limit,
            margin_weight=ecfg.lineup_margin_w,
        )
        field_names = {n for n, _ in opt_field}
        shop_names = {c.name for c in cards}
        all_in = self.is_all_in(state)
        icm = self._icm_for(state) if ecfg.enable_icm_tempo else None
        urgent = all_in or (icm is not None and (icm.bubble_survival or icm.ko_risk >= 0.40))

        eff_plan = state.effective_plan()
        denial_holds = getattr(state, "denial_holds", set())
        # Candidates strictly NOT on the optimal board and NOT currently in the shop
        benched_1star = [
            n for n, cnt in units_dict.items()
            if cnt == 1 and n not in field_names and n not in shop_names
        ]
        # Protect active 1v1 denial holds unless completely starved of elixir (< 3)
        if is_1v1 and denial_holds:
            non_denial = [n for n in benched_1star if n not in denial_holds]
            if non_denial or elixir >= 3:
                benched_1star = non_denial
        if benched_1star and (urgent or is_1v1 or len(benched_1star) >= ecfg.liq_min_bench_deadwood):
            # Sell low-cost / non-synergistic benched 1* deadwood FIRST;
            # keep high-cost (4/5) 1* units that share a trait with the real board
            # (e.g. Mega Knight 1* waiting for 2* to upgrade Knight 2*) as last resort!
            benched_1star.sort(
                key=lambda n: (
                    1 if (unit_costs.get(n, 2) >= 4 and (shared_traits_with(field_names, n) > 0 or n in eff_plan)) else 0,
                    0 if n not in eff_plan else 1,
                    0 if shared_traits_with(field_names, n) == 0 else 1,
                    -sell_value(n, star=1),
                )
            )
            return benched_1star[0]

        # Under All-In / ICM survival late-game, also liquidate unused 2* bench deadwood (cnt == 2)
        if (urgent or is_1v1) and ecfg.liq_all_in_2star and state.round_num >= 4 and elixir <= (6 if is_1v1 else 4):
            benched_2star = [
                n for n, cnt in units_dict.items()
                if cnt == 2 and n not in field_names and n not in shop_names
            ]
            if benched_2star:
                benched_2star.sort(
                    key=lambda n: (
                        0 if n not in eff_plan else 1,
                        -sell_value(n, star=2),
                    )
                )
                return benched_2star[0]

        return None

    def choose_action(self, cards, elixir, state, pool_tracker=None):
        """Select `(ShopCard, tag)` using Stockfish v3 TurnTreeSolver (RK) or P4 Expectimax."""
        if not cards or elixir is None:
            return None, "nothing affordable"

        # Preserve validated Royale King controlled-loss curve
        if self.is_controlled_loss_phase(state, elixir):
            return super().choose_action(cards, elixir, state, pool_tracker=pool_tracker)

        ecfg = self.expectimax_config
        # Stockfish v3: Unified TurnTreeSolver for Royale King (evaluates affordable +
        # planned sell-to-fund + STOP + exact Bellman fresh-shop lookahead in ONE batch!)
        if (
            self.turn_tree is not None
            and self.ruler.id == "royale_king"
            and ecfg.enable_icm_tempo
            and self.surrogate is not None
            and self.surrogate.ready
            and self.bellman is not None
            and self.bellman.ready
        ):
            return self.turn_tree.choose_action(cards, elixir, state, pool_tracker=pool_tracker)

        affordable = [c for c in cards if self._effective_cost(c, state) <= elixir]
        if not affordable:
            return None, "nothing affordable"
        use_surr_shop = (
            ecfg.w_surr_merge != 0.0
            or ecfg.w_surr_new_eff != 0.0
            or ecfg.w_margin_new != 0.0
        )
        need_surr = use_surr_shop or ecfg.enable_icm_tempo
        if not need_surr:
            return super().choose_action(cards, elixir, state, pool_tracker=pool_tracker)

        icm = self._icm_for(state) if ecfg.enable_icm_tempo else None
        urg = icm.urgency if icm is not None else 1.0
        base_p = None
        deltas = None

        def _ensure_deltas():
            nonlocal base_p, deltas
            if deltas is None:
                if use_surr_shop:
                    base_p, deltas = self._batch_card_deltas(affordable, state)
                else:
                    deltas = {}
            return deltas

        active = state.active_troops()
        carries = state.carry_troops()
        all_in = self.is_all_in(state)
        is_1v1 = getattr(state, "_alive_count", None) == 2
        board_names = set(state.board_map.values())
        eff_plan = state.effective_plan()
        tracker = self._sync_tracker(state, cards, pool_tracker=pool_tracker)

        # 0a. Lot 3 flag (`MT_UNCONDITIONAL_3STAR`): unconditionally complete any affordable
        #     3* (copies==3) or 4* (copies==7) without selling (arapchonok MATCH_PLANNER.md).
        use_uncond_3s = (
            ecfg.enable_unconditional_3star
            or os.environ.get("MT_UNCONDITIONAL_3STAR", "0") == "1"
        )
        if use_uncond_3s:
            uncond = [
                c for c in affordable
                if state.copies.get(c.name, 0) in (3, 7)
            ]
            if uncond:
                uncond.sort(key=lambda c: (-state.copies.get(c.name, 0), -c.cost))
                return uncond[0], "merge"

        # 0. Absolute #1: Instant 3* spike (or optimal 4* on a core board/plan carry only)
        instant_3s = [
            c for c in affordable
            if _TIER_OF.get(c.name, "C") != "D"
            and (
                state.copies.get(c.name, 0) == 3
                or (
                    c.is_merge
                    and state.copies.get(c.name, 0) in (2, 4, 5, 6)
                    and not is_free_cycle_troop(c.name)
                    and c.name in board_names
                )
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
            d_i3 = _ensure_deltas() if (use_surr_shop and len(instant_3s) >= 2 and ecfg.w_surr_merge != 0.0) else {}
            instant_3s.sort(
                key=lambda c: (
                    self._merge_sort_key(c, state, tracker)[0],
                    -(d_i3.get(c.name, (0.0, 0.0))[0] * ecfg.w_surr_merge * urg) if d_i3 else 0.0,
                    self._merge_sort_key(c, state, tracker)[1],
                )
            )
            return instant_3s[0], "merge"

        # 1. Spear Goblin MERGE (+2 pure elixir profit!)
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

        # 2. Merges ranked by instant-star group + Surrogate EV tie-break
        # Live green merge arrow (`c.is_merge`) on a non-Tier-D troop ALWAYS proves
        # a real merge is available (either `copies` over-counted a 3-copy 2*+1* -> 3*,
        # OR we already hold 3*+1*/2* scaling to 4*!). Also allow 6-copy core/S/A carries
        # (3* + 2* = 6 copies) to complete 4* directly!
        merges = [
            c for c in affordable
            if self._is_merge_candidate(c, state)
            and (
                not (4 <= state.copies.get(c.name, 0) < 7)
                or (
                    c.is_merge
                    and _TIER_OF.get(c.name, "C") != "D"
                    and not is_free_cycle_troop(c.name)
                    and (
                        c.name in board_names
                        or (
                            state.round_num <= 6
                            and state.copies.get(c.name, 0) == 4
                            and c.name in eff_plan
                        )
                    )
                )
                or (
                    state.copies.get(c.name, 0) >= 6
                    and (
                        c.name in board_names
                        or c.name in eff_plan
                        or _TIER_OF.get(c.name) in ("S", "A")
                    )
                )
                or self._allow_4star_chase(c.name, state, tracker)
            )
        ]
        if merges:
            keep_merges = []
            sell_merges = []
            for c in merges:
                tier = _TIER_OF.get(c.name, "C")
                if tier == "D":
                    # Never keep buying Tier-D troops (e.g. Royal Ghost) past 1 copy
                    # if previous cycle/merge_sell failed to cash out!
                    if state.copies.get(c.name, 0) <= 1:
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
                bell_merge_q = {}
                if (
                    ecfg.enable_bellman_shop_rerank
                    and len(keep_merges) >= 2
                    and self.bellman is not None
                    and self.bellman.ready
                ):
                    ranked_m = self.bellman.rank_shop_candidates(
                        [(c, "merge") for c in keep_merges],
                        state.copies,
                        elixir,
                        state,
                        tracker,
                        team_cap=self._team_cap(state),
                        ruler_id=getattr(self.ruler, "id", "royale_king"),
                        base_p=base_p,
                        free_first=self._is_free_first_buy(state),
                        include_refresh_backup=True,
                    )
                    for r in ranked_m:
                        bell_merge_q[r["card"].name] = r["q_val"]

                policy_merge_logits = {}
                if (
                    ecfg.enable_policy_prior
                    and len(keep_merges) >= 2
                    and self.policy_net is not None
                    and self.policy_net.ready
                ):
                    ctx_p = self.bellman._context_from_state(
                        state,
                        team_cap=self._team_cap(state),
                        ruler_id=getattr(self.ruler, "id", "royale_king"),
                        base_p=base_p,
                        tracker=tracker,
                    )
                    s_vec = encode_tournament_state(
                        round_num=ctx_p["round_num"],
                        team_cap=ctx_p["team_cap"],
                        hp=ctx_p["hp"],
                        lobby_hps=ctx_p["lobby_hps"],
                        elixir=elixir,
                        copies=state.copies,
                        ruler_id=ctx_p["ruler_id"],
                        loss_bonuses=ctx_p["loss_bonuses"],
                        quest_tier=ctx_p["quest_tier"],
                        num_equipments=ctx_p["num_equipments"],
                        num_dummies=ctx_p["num_dummies"],
                        extra_traits=ctx_p["extra_traits"],
                        has_extra_team_size=ctx_p["has_extra_team_size"],
                        next_opp_is_ghost=ctx_p["next_opp_is_ghost"],
                        board_win_prob=base_p if base_p is not None else 0.5,
                        is_post_deploy=False,
                    )
                    a_vecs = [
                        encode_action_features(
                            card=c,
                            tag="merge",
                            copies=state.copies,
                            elixir=elixir,
                            active_troops=active,
                            carry_troops=carries,
                            pool_draw_prob=tracker.draw_prob(c.name) if tracker is not None else 0.0,
                        )
                        for c in keep_merges
                    ]
                    _, logits_m = self.policy_net.action_distribution(s_vec, a_vecs)
                    for c, lg in zip(keep_merges, logits_m):
                        policy_merge_logits[c.name] = float(lg)

                d_m = _ensure_deltas() if (use_surr_shop and len(keep_merges) >= 2 and ecfg.w_surr_merge != 0.0) else {}

                def _surr_merge_key(c):
                    base_k = self._merge_sort_key(c, state, tracker)
                    bonus = 0.0
                    if d_m:
                        dp, dm = d_m.get(c.name, (0.0, 0.0))
                        bonus += urg * (ecfg.w_surr_merge * dp + ecfg.w_margin_new * dm)
                    if c.name in bell_merge_q:
                        bonus += ecfg.bellman_rerank_weight * bell_merge_q[c.name]
                    if c.name in policy_merge_logits:
                        bonus += ecfg.policy_prior_weight * policy_merge_logits[c.name]
                    if bonus == 0.0:
                        return base_k
                    return (base_k[0], base_k[1] - bonus, base_k[2])

                keep_merges.sort(key=_surr_merge_key)
                # Lot 3 flag (`MT_RUST_LOOKAHEAD`): Monte-Carlo end-of-deploy lookahead
                # reranks top-K merge candidates using FastFight Rust/Python rollout twin.
                use_mc_look = (
                    ecfg.enable_mc_shop_lookahead
                    or os.environ.get("MT_RUST_LOOKAHEAD", "0") == "1"
                )
                if use_mc_look and len(keep_merges) >= 2 and elixir >= 4 and tracker is not None:
                    from sim.fastfight_bridge import get_default_engine

                    top_m = keep_merges[:4]
                    pool_map = {t: tracker.remaining(t, include_shop=True) for t in tracker.active_pool_troops()}
                    lreq = {
                        "copies": dict(state.copies),
                        "pool": pool_map,
                        "candidates": [
                            {"troop": c.name, "cost": self._effective_cost(c, state), "tag": "merge"}
                            for c in top_m
                        ],
                        "elixir": int(elixir),
                        "team_cap": int(self._team_cap(state)),
                        "ruler": str(getattr(self.ruler, "id", "royale_king")),
                        "samples": int(ecfg.mc_lookahead_samples),
                        "max_steps": int(ecfg.mc_lookahead_max_steps),
                        "seed": 20261224 + state.round_num * 97 + int(elixir),
                        "sell_next_round_elixir": int(self._modifier(state).sell_next_round_elixir),
                        "merge_elixir_active": "merge_elixir" in (getattr(state, "claimed_rewards", ()) or ()),
                    }
                    lresp = get_default_engine().shop_lookahead(lreq)
                    opt_vals = lresp.get("option_values") or []
                    if len(opt_vals) == len(top_m):
                        best_i = max(range(len(top_m)), key=lambda i: opt_vals[i])
                        return top_m[best_i], "merge"
                return keep_merges[0], "merge"

            if sell_merges:
                sell_merges.sort(key=lambda c: (c.cost, state.copies_to_next_star(c.name)))
                return sell_merges[0], "merge_sell"

        # 3. Dynamic New Troop Selection (preserves validated economy; optional cost-efficiency tiebreak)
        new_cards = [c for c in affordable if c.name not in state.copies and not is_free_cycle_troop(c.name)]
        d_new = (
            _ensure_deltas()
            if (use_surr_shop and new_cards and (ecfg.w_surr_new_eff != 0.0 or ecfg.w_margin_new != 0.0))
            else {}
        )
        scored = []
        for c in new_cards:
            base_sc = self._score_new_card(c, state, tracker=tracker)
            eff_bonus = 0.0
            if d_new:
                dp, dm = d_new.get(c.name, (0.0, 0.0))
                eff_bonus = urg * (ecfg.w_surr_new_eff * (dp / max(2.0, float(c.cost))) + ecfg.w_margin_new * dm)
            comp = thresholds_completed(active, c.name)
            scored.append((base_sc + eff_bonus, base_sc, comp, c))

        free_first = self._is_free_first_buy(state)
        max_distinct = self._max_distinct_troops(state)
        late_full_comp = (state.round_num >= 4 and len(active) >= max_distinct)
        synergy_cards = [
            (sc, comp, c) for sc, _, comp, c in scored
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
            synergy_cards.sort(
                key=lambda x: (-x[1], -x[0], -x[2].cost if free_first else x[2].cost)
            )
            return synergy_cards[0][2], "synergy"

        if len(active) < max_distinct:
            viable = [
                (sc, c) for sc, base_sc, _, c in scored
                if base_sc >= self.weights.min_new_score and (c.name in TARGET_COMP or base_sc >= 6.0)
            ]
            if viable:
                viable.sort(key=lambda x: (-x[0], -x[1].cost if free_first else x[1].cost))
                return viable[0][1], "plan_new"

        # 3c. Late-game surgical denial (wired into ExpectimaxPlanner for exp_02)
        use_belief_1v1 = (
            ecfg.enable_belief_1v1_denial
            or os.environ.get("MT_BELIEF_1V1_DENIAL", "0") == "1"
        )
        if use_belief_1v1 and is_1v1 and tracker is not None and state.round_num >= 4:
            best_d_card, best_d_score = None, 8.0
            for c in affordable:
                if c.name in state.copies or _TIER_OF.get(c.name) == "D":
                    continue
                sig = tracker.evaluate_denial(
                    c.name, is_1v1=True, round_num=state.round_num, enable_1v1_boost=True
                )
                if (sig.denies_4star or sig.denies_3star) and sig.score > best_d_score:
                    best_d_score = sig.score
                    best_d_card = c
            if best_d_card is not None and elixir >= best_d_card.cost + (0 if all_in else 2):
                if hasattr(state, "denial_holds"):
                    state.denial_holds.add(best_d_card.name)
                return best_d_card, "denial"

        den_card = self._best_denial_card(affordable, state, tracker)
        if den_card is not None and elixir >= den_card.cost + (
            0 if all_in else self.search_config.denial_min_elixir_buffer
        ):
            if hasattr(state, "denial_holds"):
                state.denial_holds.add(den_card.name)
            return den_card, "denial"

        # 4. Free Spear Goblin shop cycle (unless free_first has 3/4/5-cost!)
        if self.ruler.enable_shop_cycling and not (
            free_first and any(c.cost >= 3 for c in affordable)
        ):
            spears = [
                c for c in affordable
                if is_free_cycle_troop(c.name) and state.copies.get(c.name, 0) < 4
            ]
            if spears:
                return spears[0], "spear_cycle"

        # 5. Surrogate + ICM + PoolTracker Expectimax Paid-Cycle Gate
        if free_first:
            non_3star = [c for c in affordable if not (4 <= state.copies.get(c.name, 0) < 7)] or affordable
            best_free = max(non_3star, key=lambda c: (c.cost, self._score_new_card(c, state)))
            return best_free, "cycle"

        mod = self._modifier(state)
        live_opp = self._live_scout_opp_emb(state)
        if (base_p is None or live_opp is None) and ecfg.enable_icm_tempo:
            if self.surrogate is not None and self.surrogate.ready:
                # Always evaluate tempo strength `base_p` against live scouted enemy
                # board (if present) or calibrated post-deploy `meta_bank[round_num]`
                # (`opp_emb=None`), never stale pre-deploy `pool_tracker` boards!
                r_id = self._surrogate_ruler_id()
                ex_traits = getattr(state, "extra_traits", None)
                n_eq = len(getattr(state, "equipped_items", ()) or ())
                n_dum = int(getattr(state, "num_dummies", 0))
                u_kos = int(getattr(state, "undead_kos", 0))
                if ecfg.enable_surrogate_lineup:
                    best_field = select_optimal_field(
                        state.copies,
                        state,
                        self._team_cap(state),
                        self.surrogate,
                        round_num=state.round_num,
                        ruler_type=r_id,
                        rounds_lost=state.loss_bonuses,
                        extra_traits=ex_traits,
                        num_equipments=n_eq,
                        num_dummies=n_dum,
                        undead_kos=u_kos,
                        opp_emb=live_opp,
                        two_pass=False,
                        exact_subset_limit=28,
                        margin_weight=ecfg.lineup_margin_w,
                    )
                    base_emb = encode_team(
                        best_field,
                        ruler_type=r_id,
                        rounds_lost=state.loss_bonuses,
                        extra_traits=ex_traits,
                        num_equipments=n_eq,
                        num_dummies=n_dum,
                        undead_kos=u_kos,
                    )
                else:
                    base_emb = self._encode_state_board(state.copies, state)
                p_arr, _ = self.surrogate.evaluate_boards_vs_meta(
                    base_emb[None, :], round_num=state.round_num, opp_emb=live_opp
                )
                base_p = float(p_arr[0])
            else:
                base_p = 0.5

        # Lot 2 (Neal 03:55, 18:46): Ghost-round greedy econ hold
        # Against an eliminated player's frozen board in mid-game (R<=6), stop
        # bleeding -1 paid cycles when healthy & favored so we bank elixir for
        # the next live opponent (in R7+ keep rolling to outscale live rivals!).
        ghost_hp_ok = state.current_hp >= 5 or (state.current_hp >= 4 and base_p >= 0.65)
        if (
            ecfg.enable_ghost_econ_hold
            and getattr(state, "next_opp_is_ghost", False)
            and state.round_num <= 6
            and not getattr(state, "scout_threat_high", False)
            and ghost_hp_ok
            and mod.sell_next_round_elixir == 0
            and elixir < 18
            and base_p >= ecfg.ghost_hold_min_p
            and any(cnt >= 2 for cnt in state.copies.values())
        ):
            return None, f"ghost_econ_hold(p={base_p:.2f})"

        # Lot 2 (Neal 09:05): Ruler-adaptive mid-game macro tempo
        # - Spirit Empress alive in R3-R5 -> raise hold threshold & roll more aggressively
        #   so we punish her before she outscales ultra-late.
        # - Elixir Loong alive without Empress -> stay slightly greedier on early/mid holds.
        eff_strong_hold_p = ecfg.strong_board_hold_p
        eff_weak_roll_p = ecfg.weak_board_roll_p
        if ecfg.enable_ruler_macro_tempo:
            alive_rulers = getattr(state, "alive_opp_rulers", ()) or ()
            if "empress" in alive_rulers and 3 <= state.round_num <= 5:
                eff_strong_hold_p = min(0.84, eff_strong_hold_p + 0.08)
                eff_weak_roll_p = min(0.56, eff_weak_roll_p + 0.04)
            elif (
                "elixir_loong" in alive_rulers
                and "empress" not in alive_rulers
                and 3 <= state.round_num <= 4
            ):
                eff_strong_hold_p = max(0.62, eff_strong_hold_p - 0.04)

        stars_2plus_count = sum(1 for cnt in state.copies.values() if cnt >= 2)
        min_2stars_to_hold = min(3, max(2, state.round_num - 1))
        if (
            ecfg.enable_icm_tempo
            and not all_in
            and not getattr(state, "scout_threat_high", False)
            and mod.sell_next_round_elixir == 0
            and 3 <= state.round_num <= ecfg.strong_board_max_round
            and state.current_hp >= ecfg.strong_board_min_hp
            and elixir < 12
            and stars_2plus_count >= min_2stars_to_hold
        ):
            # Case A: Board ALREADY crushes the round meta -> stop bleeding -1 cycles!
            if base_p >= eff_strong_hold_p:
                return None, f"surrogate_strong_hold(p={base_p:.2f})"
            # Case B: Expectimax Cycle-vs-Hold: decent board + near-zero pool hit odds -> save!
            if (
                ecfg.low_odds_merge_prob > 0.0
                and base_p >= ecfg.low_odds_hold_p
                and tracker is not None
                and tracker.expected_shop_merge_prob(include_shop=True) < ecfg.low_odds_merge_prob
            ):
                return None, f"expectimax_low_odds_hold(p={base_p:.2f})"

        # Stockfish P4: Exact Depth 2-3 Bellman Optimal Stopping (ROLL vs HOLD) via V_phi(s)
        bellman_roll_boost = False
        if (
            ecfg.enable_bellman_stopping
            and self.bellman is not None
            and self.bellman.ready
            and tracker is not None
            and mod.sell_next_round_elixir == 0
            and ecfg.bellman_min_round <= state.round_num <= ecfg.bellman_max_round
            and elixir >= 3
        ):
            bell = self.bellman.evaluate_stop_vs_roll(
                state.copies,
                elixir=elixir,
                state=state,
                tracker=tracker,
                team_cap=self._team_cap(state),
                ruler_id=getattr(self.ruler, "id", "royale_king"),
                base_p=base_p,
                depth=ecfg.bellman_depth,
                roll_cost=1,
                hold_margin=ecfg.bellman_hold_margin,
            )
            if (
                not bell["should_roll"]
                and not all_in
                and not getattr(state, "scout_threat_high", False)
                and state.current_hp >= ecfg.strong_board_min_hp
                and elixir < 14
                and stars_2plus_count >= min_2stars_to_hold
            ):
                return None, f"bellman_hold(ev={bell['roll_ev']:+.2f},hit={bell['hit_prob']:.2f})"
            if bell["should_roll"] and bell["roll_ev"] >= ecfg.bellman_extra_roll_ev:
                bellman_roll_boost = True

        # Weak board, ICM bubble, or positive Bellman roll EV -> grant extra rolls!
        weak_bonus = (
            ecfg.extra_weak_cycles
            if (
                ecfg.enable_icm_tempo
                and ecfg.extra_weak_cycles > 0
                and state.round_num >= 3
                and (
                    base_p <= eff_weak_roll_p
                    or (icm is not None and icm.bubble_survival)
                    or bellman_roll_boost
                )
            )
            else 0
        )
        if weak_bonus > 0:
            saved_cyc = state.round_cycle_buys
            state.round_cycle_buys = max(0, saved_cyc - weak_bonus)
            try:
                safe_cards = [c for c in cards if not self._is_dead_chase(c.name, state, tracker)]
                if safe_cards:
                    act_c, act_t = super(TurnSearchPlanner, self).choose_action(safe_cards, elixir, state)
                    if act_c is not None:
                        return act_c, act_t
                unblock_c, unblock_t = self._unblock_owned_cycle(cards, elixir, state)
                if unblock_c is not None:
                    return unblock_c, unblock_t
                return (None, "dead_copy_blocked") if not safe_cards else (None, act_t)
            finally:
                state.round_cycle_buys = saved_cyc

        safe_cards = [c for c in cards if not self._is_dead_chase(c.name, state, tracker)]
        if safe_cards:
            act_c, act_t = super(TurnSearchPlanner, self).choose_action(safe_cards, elixir, state)
            if act_c is not None:
                return act_c, act_t
        else:
            act_t = "dead_copy_blocked"
        unblock_c, unblock_t = self._unblock_owned_cycle(cards, elixir, state)
        if unblock_c is not None:
            return unblock_c, unblock_t
        return None, act_t

    def _wanted_unaffordable_card(self, cards, elixir, state, pool_tracker=None):
        """Extend sell-to-fund with high-surrogate-impact unaffordable carries."""
        base_wanted = super()._wanted_unaffordable_card(
            cards, elixir, state, pool_tracker=pool_tracker
        )
        if base_wanted is not None or not self.expectimax_config.enable_surrogate_sell_fund:
            return base_wanted
        if elixir is None or self.is_controlled_loss_phase(state, elixir):
            return None
        unaff = [
            c for c in cards
            if self._effective_cost(c, state) > elixir
            and (self._effective_cost(c, state) - elixir) <= 3
            and _TIER_OF.get(c.name) != "D"
        ]
        if not unaff:
            return None
        _, deltas = self._batch_card_deltas(unaff, state)
        best_c, best_dp = None, self.expectimax_config.min_sell_fund_dp
        for c in unaff:
            dp = deltas.get(c.name, (0.0, 0.0))[0]
            if dp > best_dp:
                best_dp = dp
                best_c = c
        return best_c
