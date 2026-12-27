"""
Stockfish P5/v2 — On-Policy Symmetric Self-Play + Human Field League Trainer.

Upgraded for Season 12 v2 + Field League:
1. **Multi-Environment On-Policy Collection (Parallel 4-Core)**:
   - **Symmetric 4-Player 5-Ruler Self-Play** (`sim/tournament_lab.py` with
     `scouting_mode='fair_symmetric'` and Rust FastFight v2 `ABILITY_TIME` active)
     across ALL 5 rulers (`royale_king`, `barbarian_king`, `empress`,
     `elixir_loong`, `goblin_queen`) and ALL 21 Season 12 modifiers (`none` +
     all 20 `SEASON_12_MODIFIERS`).
   - **Human Field League** (`FieldLobbyEnv` strictly on `split='dev'` — zero
     leakage into `split='check'` holdout — with `MT_LAST_LOOK=1`, all 5 rulers,
     all 21 modifiers) to directly cure pure self-play bias!
   - Powered by the newly promoted Step 3 `combat_surrogate.npz` (`--surrogate-path`)
     so `V_phi(s)` and `pi_theta(a | s)` are 100% co-adapted to v2 combat probabilities!
2. **On-Policy Value Network `V_phi(s)` (`models/tournament_value_net.npz`)**:
   - Trained with joint placement cross-entropy + trophy MSE + counterfactual
     monotonicity hinge regularization (`3* >> 3-copy`, `rich >> broke`,
     `strong board >> weak board`).
3. **Neural Policy Network `pi_theta(a | s)` (`models/policy_net.npz`)**:
   - Trained via Advantage-Weighted Regression (AWR) weighted by
     `A(s, a) = R_final - V_phi(s)` with `2.5x` emphasis on competing multi-merge
     decisions where `ExpectimaxPlanner` queries `PolicyNet` in live play.

Usage:
    python ml/train_p5_selfplay.py --lobbies 600 --field-matches 600 --fastfight
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
import random
import sys
import time

# Prevent BLAS thread oversubscription inside parallel collection workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.modifiers import SEASON_12_MODIFIERS
from config.strategy_weights import CHAMPION_WEIGHTS
from config.target_comp import _TIER_OF
from config.unit_costs import is_free_cycle_troop, unit_costs
from core.combat_surrogate import DEFAULT_SURROGATE_PATH, NeuralCombatSurrogate, encode_team
from core.expectimax_planner import DEFAULT_EXPECTIMAX_CONFIG, ExpectimaxPlanner
from core.icm import icm_placement_probs
from core.placement_solver import last_look_optimize
from core.policy_net import (
    DEFAULT_POLICY_NET_PATH,
    POLICY_FEAT_DIM,
    PolicyNet,
    encode_action_features,
)
from core.tournament_value_net import (
    DEFAULT_VALUE_NET_PATH,
    MAX_FEAT_Z,
    MIN_FEAT_STD,
    TROPHY_VEC,
    TournamentValueNet,
    VALUE_FEAT_DIM,
    encode_tournament_state,
)
from core.turn_tree_solver import DEFAULT_TURN_TREE_CONFIG
from sim.field_env import DEFAULT_FIELD_PATH, FieldLobbyEnv
from sim.psro_league import ALL_5_RULERS, make_expectimax_spec
from sim.tournament_lab import OpponentArchetype, play_symmetric_4player_lobby

ALL_21_MODIFIERS = ("none",) + tuple(SEASON_12_MODIFIERS)


def _approx_board_power(p):
    pwr = 0.0
    for cnt in p.units.values():
        if cnt <= 0:
            continue
        st = 4 if cnt >= 8 else (3 if cnt >= 4 else (2 if cnt >= 2 else 1))
        pwr += float(st * st)
    return max(1.0, pwr)


def _approx_rival_board_power(board_rows):
    pwr = 0.0
    for entry in board_rows or ():
        st = max(1, min(4, int(entry[3] or 1)))
        pwr += float(st * st)
    return max(1.0, pwr)


def _legal_action_candidates(cards, elixir, copies, active_troops):
    """Build the compact list of legal candidate `(card, tag)` options + `STOP` in a shop."""
    cands = []
    for c in cards:
        if c.cost > elixir:
            continue
        cur = copies.get(c.name, 0)
        if is_free_cycle_troop(c.name):
            tag = "spear_merge" if cur in (1, 3) else "spear_cycle"
        elif cur in (1, 3, 7) or c.is_merge:
            tag = "merge_sell" if _TIER_OF.get(c.name) == "D" else "merge"
        elif cur > 0:
            tag = "merge"
        else:
            tag = "synergy" if len(active_troops) < 6 else "cycle"
        cands.append((c, tag))
    cands.append((None, "stop"))
    return cands


def _surr_ruler(r_type: str) -> str:
    if r_type == "spirit_empress":
        return "empress"
    return r_type if r_type in ("royale_king", "barbarian_king", "empress") else "royale_king"


def _last_look_fn(sp, opp, mod, ll_seed):
    return last_look_optimize(
        sp, opp, match_modifier=mod, seed=ll_seed, quick_seeds=2, verify_seeds=4, max_moves=1
    )


def _compute_pool_uncontested_ratio(copies, tracker, round_num: int, alive_opps: int) -> float:
    """Compute exact Bayesian pool uncontested ratio for hero's 2-3 copy carries."""
    if tracker is None or not copies:
        return 0.5
    try:
        post_rem = tracker.bayesian_remaining_map(
            round_num=round_num, alive_opponents=max(1, alive_opps), include_shop=True
        )
    except Exception:
        return 0.5
    ratios = []
    for nm, cnt in copies.items():
        if cnt in (2, 3) and _TIER_OF.get(nm) != "D":
            base_c = 8.0 if unit_costs.get(nm, 3) == 2 else (6.0 if unit_costs.get(nm, 3) == 3 else 4.0)
            ratios.append(min(1.0, float(post_rem.get(nm, 0.0)) / max(1.0, base_c - float(cnt))))
    return float(sum(ratios) / len(ratios)) if ratios else 0.5


def _collect_rk_selfplay_worker(args):
    """Stockfish v3 worker: 100% Royale King TurnTreeSolver trajectories vs multi-ruler lobbies."""
    match_indices, base_seed, use_fastfight, surrogate_path, value_net_path = args
    surrogate = NeuralCombatSurrogate(surrogate_path)
    v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src = [], [], [], [], [], []
    p_groups = []
    other_rulers = ("barbarian_king", "empress", "elixir_loong", "goblin_queen")

    for m_idx in match_indices:
        seed = base_seed + m_idx
        rng = random.Random(seed * 97 + 13)
        mod = ALL_21_MODIFIERS[m_idx % len(ALL_21_MODIFIERS)]

        # Seat 0 is ALWAYS Royale King hero; Seats 1-3 are varied multi-ruler lobbies
        # (including ~35% Royale King TurnTree mirrors for strong self-play competition!)
        opp_rulers = [rng.choice(other_rulers) for _ in range(3)]
        if rng.random() < 0.35:
            opp_rulers[0] = "royale_king"
        seat_rulers = ["royale_king"] + opp_rulers

        seat_specs = []
        for s_i, r_type in enumerate(seat_rulers):
            if r_type == "royale_king":
                if s_i == 0 and rng.random() < 0.50:
                    tt_cfg = replace(
                        DEFAULT_TURN_TREE_CONFIG,
                        explore_temp=rng.choice((0.40, 0.75, 1.10)),
                        w_vphi=rng.choice((0.50, 0.90, 1.20)),
                        roll_urgency_boost=rng.choice((0.65, 1.20, 1.60)),
                        w_4trait_active=rng.choice((1.80, 2.80, 3.60)),
                    )
                else:
                    exp_t = rng.choice((0.0, 0.0, 0.35)) if s_i == 0 else rng.choice((0.0, 0.25))
                    tt_cfg = replace(DEFAULT_TURN_TREE_CONFIG, explore_temp=exp_t)
                ec_s = replace(
                    DEFAULT_EXPECTIMAX_CONFIG,
                    enable_turn_tree_solver=True,
                    turn_tree_config=tt_cfg,
                    enable_policy_prior=False,
                )
                def _mk_rk(_w, _ec=ec_s, _sd=seed * 31 + s_i, _vn=value_net_path):
                    pl_obj = ExpectimaxPlanner(
                        None, None, ruler_id="royale_king", weights=_w,
                        expectimax_config=_ec, surrogate=surrogate, value_net_path=_vn,
                    )
                    if pl_obj.turn_tree is not None:
                        pl_obj.turn_tree._rng = random.Random(_sd)
                    return pl_obj
                seat_specs.append(
                    OpponentArchetype(
                        name=f"rk_v3_s{s_i}",
                        ruler_type="royale_king",
                        weights=CHAMPION_WEIGHTS,
                        planner_factory=_mk_rk,
                    )
                )
            else:
                ec_o = replace(
                    DEFAULT_EXPECTIMAX_CONFIG,
                    enable_markov_icm=True,
                    enable_bellman_stopping=True,
                    enable_policy_prior=False,
                )
                seat_specs.append(make_expectimax_spec(f"opp_s{s_i}_{r_type}", r_type, CHAMPION_WEIGHTS, ec_o, surrogate))

        pending_v = []
        pending_p = []
        cur_surr_p = {}
        cur_pwrs = {}

        def _snap(rnd, players, match_mod, is_post):
            alive = [pl for pl in players if pl.alive]
            hps_all = [pl.state.current_hp if pl.alive else 0 for pl in players]
            pwrs = {pl.seat: _approx_board_power(pl) for pl in alive}
            surr_p = {}
            if surrogate.ready and alive:
                embs, seats_e = [], []
                for pl in alive:
                    if pl.ruler_type != "royale_king":
                        continue
                    fld = pl.select_field()
                    if fld:
                        embs.append(
                            encode_team(
                                fld,
                                ruler_type="royale_king",
                                rounds_lost=pl.rounds_lost,
                                extra_traits=pl.mods["extra_traits"],
                                num_equipments=len(pl.mods["equipments"]),
                                num_dummies=pl.mods["num_dummies"],
                                undead_kos=pl.mods["undead_kos"],
                            )
                        )
                        seats_e.append(pl.seat)
                if embs:
                    p_arr, _ = surrogate.evaluate_boards_vs_meta(np.stack(embs, axis=0), round_num=rnd)
                    for s_i, pv in zip(seats_e, p_arr):
                        surr_p[s_i] = float(pv)
            cur_surr_p.clear()
            cur_surr_p.update(surr_p)
            cur_pwrs.clear()
            cur_pwrs.update(pwrs)

            alive_opps = max(1, len(alive) - 1)
            for pl in alive:
                if pl.ruler_type != "royale_king":
                    continue
                opp_pwrs = [pwrs[o.seat] for o in alive if o.seat != pl.seat]
                avg_opp = sum(opp_pwrs) / len(opp_pwrs) if opp_pwrs else pwrs[pl.seat]
                ratio = pwrs[pl.seat] / max(1.0, avg_opp)
                pt = getattr(pl.planner, "pool_tracker", None)
                pool_ok = _compute_pool_uncontested_ratio(pl.units, pt, rnd, alive_opps)
                vec = encode_tournament_state(
                    round_num=rnd,
                    team_cap=pl.team_cap(),
                    hp=pl.state.current_hp,
                    lobby_hps=hps_all,
                    elixir=pl.elixir,
                    copies=pl.units,
                    ruler_id="royale_king",
                    loss_bonuses=pl.rounds_lost,
                    quest_tier=pl.quests_claimed,
                    num_equipments=len(pl.mods["equipments"]),
                    num_dummies=pl.mods["num_dummies"],
                    extra_traits=pl.mods["extra_traits"],
                    has_extra_team_size=pl.state.has_extra_team_size,
                    next_opp_is_ghost=bool(getattr(pl.state, "next_opp_is_ghost", False)),
                    board_win_prob=surr_p.get(pl.seat, 0.5),
                    avg_opp_power_ratio=ratio,
                    modifier=match_mod,
                    is_post_deploy=is_post,
                    pool_uncontested_ratio=pool_ok,
                )
                icm = icm_placement_probs(hps_all, pl.seat)
                pending_v.append((pl.seat, vec, icm))

        def _on_pre(rnd, players, match_mod):
            if rnd >= 2:
                _snap(rnd, players, match_mod, is_post=False)

        def _on_post(rnd, players, match_mod):
            _snap(rnd, players, match_mod, is_post=True)

        def _on_action(pl, cards, choice, tag, match_mod):
            if pl.ruler_type != "royale_king" or pl.state.round_num < 2 or pl.elixir < 2 or not cards:
                return
            active = pl.state.active_troops()
            cands = _legal_action_candidates(cards, pl.elixir, pl.units, active)
            if len(cands) < 2:
                return
            if choice is None:
                chosen_idx = len(cands) - 1
            else:
                chosen_idx = next(
                    (idx for idx, (c, _) in enumerate(cands) if c is not None and c.name == choice.name),
                    None,
                )
                if chosen_idx is None:
                    return
                cands[chosen_idx] = (choice, tag)

            hps_all = getattr(pl.state, "_all_hps", None) or [pl.state.current_hp, 8, 8, 8]
            my_p = _approx_board_power(pl)
            opp_ps = [v for k, v in cur_pwrs.items() if k != pl.seat]
            ratio = my_p / max(1.0, (sum(opp_ps) / len(opp_ps)) if opp_ps else my_p)
            pt = getattr(pl.planner, "pool_tracker", None)
            alive_opps = max(1, sum(1 for h in hps_all if h > 0) - 1)
            pool_ok = _compute_pool_uncontested_ratio(pl.units, pt, pl.state.round_num, alive_opps)
            s_vec = encode_tournament_state(
                round_num=pl.state.round_num,
                team_cap=pl.team_cap(),
                hp=pl.state.current_hp,
                lobby_hps=hps_all,
                elixir=pl.elixir,
                copies=pl.units,
                ruler_id="royale_king",
                loss_bonuses=pl.rounds_lost,
                quest_tier=pl.quests_claimed,
                num_equipments=len(pl.mods["equipments"]),
                num_dummies=pl.mods["num_dummies"],
                extra_traits=pl.mods["extra_traits"],
                has_extra_team_size=pl.state.has_extra_team_size,
                next_opp_is_ghost=bool(getattr(pl.state, "next_opp_is_ghost", False)),
                board_win_prob=cur_surr_p.get(pl.seat, 0.5),
                avg_opp_power_ratio=ratio,
                modifier=match_mod,
                is_post_deploy=False,
                pool_uncontested_ratio=pool_ok,
            )
            carries = pl.state.carry_troops()
            a_vecs = [
                encode_action_features(
                    card=c,
                    tag=tg,
                    copies=pl.units,
                    elixir=pl.elixir,
                    active_troops=active,
                    carry_troops=carries,
                    pool_draw_prob=pt.draw_prob(c.name) if (pt is not None and c is not None) else 0.0,
                )
                for c, tg in cands
            ]
            n_merges = sum(1 for c, tg in cands if c is not None and tg == "merge")
            pending_p.append((pl.seat, s_vec, a_vecs, chosen_idx, n_merges >= 2))

        res = play_symmetric_4player_lobby(
            seed,
            seat_specs,
            match_modifier=mod,
            use_fastfight=use_fastfight,
            pre_deploy_callback=_on_pre,
            round_callback=_on_post,
            action_callback=_on_action,
        )
        seat_places = res["seat_places"]
        seat_trophies = res["seat_trophies"]
        for seat, vec, icm in pending_v:
            v_X.append(vec)
            v_y.append(seat_places[seat] - 1)
            v_mid.append(m_idx)
            v_icm_ev.append(float(icm["ev"]))
            v_icm_t2.append(float(icm["p_top2"]))
            v_src.append(0)
        for seat, s_vec, a_vecs, chosen_idx, is_mm in pending_p:
            p_groups.append((m_idx, s_vec, a_vecs, chosen_idx, float(seat_trophies[seat]), is_mm, 0))

    return (v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src, p_groups)


def _collect_rk_field_worker(args):
    """Stockfish v3 worker: 100% Royale King TurnTreeSolver trajectories in FieldLobbyEnv (`dev` split)."""
    match_indices, base_seed, mid_offset, surrogate_path, value_net_path, field_path, use_last_look = args
    surrogate = NeuralCombatSurrogate(surrogate_path)
    v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src = [], [], [], [], [], []
    p_groups = []

    for f_i in match_indices:
        seed = base_seed + f_i
        m_uid = mid_offset + f_i
        rng = random.Random(seed * 131 + 29)
        mod = ALL_21_MODIFIERS[f_i % len(ALL_21_MODIFIERS)]
        if rng.random() < 0.50:
            tt_cfg = replace(
                DEFAULT_TURN_TREE_CONFIG,
                explore_temp=rng.choice((0.40, 0.75, 1.10)),
                w_vphi=rng.choice((0.50, 0.90, 1.20)),
                roll_urgency_boost=rng.choice((0.65, 1.20, 1.60)),
                w_4trait_active=rng.choice((1.80, 2.80, 3.60)),
            )
        else:
            tt_cfg = replace(DEFAULT_TURN_TREE_CONFIG, explore_temp=rng.choice((0.0, 0.0, 0.35)))
        ec_h = replace(
            DEFAULT_EXPECTIMAX_CONFIG,
            enable_turn_tree_solver=True,
            turn_tree_config=tt_cfg,
            enable_policy_prior=False,
        )

        def _hero_factory(rid, _ec=ec_h, _sd=seed * 41 + 7, _vn=value_net_path):
            pl_obj = ExpectimaxPlanner(
                None, None, ruler_id=rid, weights=CHAMPION_WEIGHTS,
                expectimax_config=_ec, surrogate=surrogate, value_net_path=_vn,
            )
            if pl_obj.turn_tree is not None:
                pl_obj.turn_tree._rng = random.Random(_sd)
            return pl_obj

        pending_v = []
        pending_p = []
        cur_p = [0.5]
        cur_opp_avg = [1.0]

        def _snap_hero(rnd, hero, rivals, match_mod, is_post):
            hps_all = [hero.state.current_hp if hero.alive else 0] + [rv.hp if rv.alive else 0 for rv in rivals]
            my_p = _approx_board_power(hero)
            opp_ps = [_approx_rival_board_power(rv.board) for rv in rivals if rv.alive and rv.board]
            avg_opp = sum(opp_ps) / len(opp_ps) if opp_ps else my_p
            cur_opp_avg[0] = avg_opp
            ratio = my_p / max(1.0, avg_opp)

            pv = 0.5
            if surrogate.ready:
                fld = hero.select_field()
                if fld:
                    emb = encode_team(
                        fld,
                        ruler_type="royale_king",
                        rounds_lost=hero.rounds_lost,
                        extra_traits=hero.mods["extra_traits"],
                        num_equipments=len(hero.mods["equipments"]),
                        num_dummies=hero.mods["num_dummies"],
                        undead_kos=hero.mods["undead_kos"],
                    )
                    p_arr, _ = surrogate.evaluate_boards_vs_meta(emb[None, :], round_num=rnd)
                    pv = float(p_arr[0])
            cur_p[0] = pv

            pt = getattr(hero.planner, "pool_tracker", None)
            alive_opps = max(1, sum(1 for rv in rivals if rv.alive))
            pool_ok = _compute_pool_uncontested_ratio(hero.units, pt, rnd, alive_opps)
            vec = encode_tournament_state(
                round_num=rnd,
                team_cap=hero.team_cap(),
                hp=hero.state.current_hp,
                lobby_hps=hps_all,
                elixir=hero.elixir,
                copies=hero.units,
                ruler_id="royale_king",
                loss_bonuses=hero.rounds_lost,
                quest_tier=hero.quests_claimed,
                num_equipments=len(hero.mods["equipments"]),
                num_dummies=hero.mods["num_dummies"],
                extra_traits=hero.mods["extra_traits"],
                has_extra_team_size=hero.state.has_extra_team_size,
                next_opp_is_ghost=bool(getattr(hero.state, "next_opp_is_ghost", False)),
                board_win_prob=pv,
                avg_opp_power_ratio=ratio,
                modifier=match_mod,
                is_post_deploy=is_post,
                pool_uncontested_ratio=pool_ok,
            )
            icm = icm_placement_probs(hps_all, 0)
            pending_v.append((vec, icm))

        def _on_pre(rnd, hero, rivals, match_mod):
            if rnd >= 2:
                _snap_hero(rnd, hero, rivals, match_mod, is_post=False)

        def _on_post(rnd, hero, rivals, match_mod):
            _snap_hero(rnd, hero, rivals, match_mod, is_post=True)

        def _on_action(hero, cards, choice, tag, match_mod):
            if hero.state.round_num < 2 or hero.elixir < 2 or not cards:
                return
            active = hero.state.active_troops()
            cands = _legal_action_candidates(cards, hero.elixir, hero.units, active)
            if len(cands) < 2:
                return
            if choice is None:
                chosen_idx = len(cands) - 1
            else:
                chosen_idx = next(
                    (idx for idx, (c, _) in enumerate(cands) if c is not None and c.name == choice.name),
                    None,
                )
                if chosen_idx is None:
                    return
                cands[chosen_idx] = (choice, tag)

            hps_all = getattr(hero.state, "_all_hps", None) or [hero.state.current_hp, 8, 8, 8]
            ratio = _approx_board_power(hero) / max(1.0, cur_opp_avg[0])
            pt = getattr(hero.planner, "pool_tracker", None)
            alive_opps = max(1, sum(1 for h in hps_all if h > 0) - 1)
            pool_ok = _compute_pool_uncontested_ratio(hero.units, pt, hero.state.round_num, alive_opps)
            s_vec = encode_tournament_state(
                round_num=hero.state.round_num,
                team_cap=hero.team_cap(),
                hp=hero.state.current_hp,
                lobby_hps=hps_all,
                elixir=hero.elixir,
                copies=hero.units,
                ruler_id="royale_king",
                loss_bonuses=hero.rounds_lost,
                quest_tier=hero.quests_claimed,
                num_equipments=len(hero.mods["equipments"]),
                num_dummies=hero.mods["num_dummies"],
                extra_traits=hero.mods["extra_traits"],
                has_extra_team_size=hero.state.has_extra_team_size,
                next_opp_is_ghost=bool(getattr(hero.state, "next_opp_is_ghost", False)),
                board_win_prob=cur_p[0],
                avg_opp_power_ratio=ratio,
                modifier=match_mod,
                is_post_deploy=False,
                pool_uncontested_ratio=pool_ok,
            )
            carries = hero.state.carry_troops()
            a_vecs = [
                encode_action_features(
                    card=c,
                    tag=tg,
                    copies=hero.units,
                    elixir=hero.elixir,
                    active_troops=active,
                    carry_troops=carries,
                    pool_draw_prob=pt.draw_prob(c.name) if (pt is not None and c is not None) else 0.0,
                )
                for c, tg in cands
            ]
            n_merges = sum(1 for c, tg in cands if c is not None and tg == "merge")
            pending_p.append((s_vec, a_vecs, chosen_idx, n_merges >= 2))

        out = FieldLobbyEnv(
            seed=seed,
            hero_ruler="royale_king",
            planner_factory=_hero_factory,
            weights=CHAMPION_WEIGHTS,
            match_modifier=mod,
            split="dev",  # STRICTLY dev split -> ZERO leakage into check holdout!
            path=str(field_path),
            execution_noise=True,
            scout_noise=True,
            use_last_look=bool(use_last_look),
            last_look_fn=_last_look_fn if use_last_look else None,
            pre_deploy_callback=_on_pre,
            round_callback=_on_post,
            action_callback=_on_action,
        ).run_match()

        place = int(out["place"])
        trophies = float(out["trophies"])
        for vec, icm in pending_v:
            v_X.append(vec)
            v_y.append(place - 1)
            v_mid.append(m_uid)
            v_icm_ev.append(float(icm["ev"]))
            v_icm_t2.append(float(icm["p_top2"]))
            v_src.append(1)
        for s_vec, a_vecs, chosen_idx, is_mm in pending_p:
            p_groups.append((m_uid, s_vec, a_vecs, chosen_idx, trophies, is_mm, 1))

    return (v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src, p_groups)


def _collect_selfplay_worker(args):
    """Worker collecting symmetric 4-player 5-ruler v2 self-play trajectories."""
    match_indices, base_seed, use_fastfight, surrogate_path = args
    surrogate = NeuralCombatSurrogate(surrogate_path)
    v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src = [], [], [], [], [], []
    p_groups = []

    for m_idx in match_indices:
        seed = base_seed + m_idx
        rng = random.Random(seed * 97 + 13)
        mod = ALL_21_MODIFIERS[m_idx % len(ALL_21_MODIFIERS)]

        seat_rulers = [ALL_5_RULERS[(m_idx + s_i) % len(ALL_5_RULERS)] for s_i in range(4)]
        rng.shuffle(seat_rulers)
        seat_specs = []
        for s_i, r_type in enumerate(seat_rulers):
            res_exp = rng.choice((0, 1, 2, 3, 4))
            cyc_exp = rng.choice((2, 3, 5, 7))
            rk_l = 1 if (r_type == "royale_king" and rng.random() < 0.75) else 0
            w_s = replace(
                CHAMPION_WEIGHTS,
                rk_loss_rounds=rk_l,
                mid_game_reserve=res_exp,
                max_cycle_buys=cyc_exp,
            )
            use_bell = rng.random() < 0.65
            h_margin = rng.choice((-0.20, 0.0, 0.15, 0.30))
            ec_s = replace(
                DEFAULT_EXPECTIMAX_CONFIG,
                enable_markov_icm=True,
                enable_bellman_stopping=use_bell,
                bellman_depth=1,
                bellman_hold_margin=h_margin,
                enable_policy_prior=False,
            )
            seat_specs.append(make_expectimax_spec(f"p5v2_s{s_i}_{r_type}", r_type, w_s, ec_s, surrogate))

        pending_v = []
        pending_p = []
        cur_surr_p = {}
        cur_pwrs = {}

        def _snap(rnd, players, match_mod, is_post):
            alive = [pl for pl in players if pl.alive]
            hps_all = [pl.state.current_hp if pl.alive else 0 for pl in players]
            pwrs = {pl.seat: _approx_board_power(pl) for pl in alive}
            surr_p = {}
            if surrogate.ready and alive:
                embs, seats_e = [], []
                for pl in alive:
                    fld = pl.select_field()
                    if fld:
                        embs.append(
                            encode_team(
                                fld,
                                ruler_type=_surr_ruler(pl.ruler_type),
                                rounds_lost=pl.rounds_lost,
                                extra_traits=pl.mods["extra_traits"],
                                num_equipments=len(pl.mods["equipments"]),
                                num_dummies=pl.mods["num_dummies"],
                                undead_kos=pl.mods["undead_kos"],
                            )
                        )
                        seats_e.append(pl.seat)
                if embs:
                    p_arr, _ = surrogate.evaluate_boards_vs_meta(np.stack(embs, axis=0), round_num=rnd)
                    for s_i, pv in zip(seats_e, p_arr):
                        surr_p[s_i] = float(pv)
            cur_surr_p.clear()
            cur_surr_p.update(surr_p)
            cur_pwrs.clear()
            cur_pwrs.update(pwrs)

            for pl in alive:
                opp_pwrs = [pwrs[o.seat] for o in alive if o.seat != pl.seat]
                avg_opp = sum(opp_pwrs) / len(opp_pwrs) if opp_pwrs else pwrs[pl.seat]
                ratio = pwrs[pl.seat] / max(1.0, avg_opp)
                vec = encode_tournament_state(
                    round_num=rnd,
                    team_cap=pl.team_cap(),
                    hp=pl.state.current_hp,
                    lobby_hps=hps_all,
                    elixir=pl.elixir,
                    copies=pl.units,
                    ruler_id=pl.ruler_type,
                    loss_bonuses=pl.rounds_lost,
                    quest_tier=pl.quests_claimed,
                    num_equipments=len(pl.mods["equipments"]),
                    num_dummies=pl.mods["num_dummies"],
                    extra_traits=pl.mods["extra_traits"],
                    has_extra_team_size=pl.state.has_extra_team_size,
                    next_opp_is_ghost=bool(getattr(pl.state, "next_opp_is_ghost", False)),
                    board_win_prob=surr_p.get(pl.seat, 0.5),
                    avg_opp_power_ratio=ratio,
                    modifier=match_mod,
                    is_post_deploy=is_post,
                )
                icm = icm_placement_probs(hps_all, pl.seat)
                pending_v.append((pl.seat, vec, icm))

        def _on_pre(rnd, players, match_mod):
            if rnd >= 2:
                _snap(rnd, players, match_mod, is_post=False)

        def _on_post(rnd, players, match_mod):
            _snap(rnd, players, match_mod, is_post=True)

        def _on_action(pl, cards, choice, tag, match_mod):
            if pl.state.round_num < 2 or pl.elixir < 2 or not cards:
                return
            active = pl.state.active_troops()
            cands = _legal_action_candidates(cards, pl.elixir, pl.units, active)
            if len(cands) < 2:
                return
            if choice is None:
                chosen_idx = len(cands) - 1
            else:
                chosen_idx = next(
                    (idx for idx, (c, _) in enumerate(cands) if c is not None and c.name == choice.name),
                    None,
                )
                if chosen_idx is None:
                    return
                cands[chosen_idx] = (choice, tag)

            hps_all = getattr(pl.state, "_all_hps", None) or [pl.state.current_hp, 8, 8, 8]
            my_p = _approx_board_power(pl)
            opp_ps = [v for k, v in cur_pwrs.items() if k != pl.seat]
            ratio = my_p / max(1.0, (sum(opp_ps) / len(opp_ps)) if opp_ps else my_p)
            s_vec = encode_tournament_state(
                round_num=pl.state.round_num,
                team_cap=pl.team_cap(),
                hp=pl.state.current_hp,
                lobby_hps=hps_all,
                elixir=pl.elixir,
                copies=pl.units,
                ruler_id=pl.ruler_type,
                loss_bonuses=pl.rounds_lost,
                quest_tier=pl.quests_claimed,
                num_equipments=len(pl.mods["equipments"]),
                num_dummies=pl.mods["num_dummies"],
                extra_traits=pl.mods["extra_traits"],
                has_extra_team_size=pl.state.has_extra_team_size,
                next_opp_is_ghost=bool(getattr(pl.state, "next_opp_is_ghost", False)),
                board_win_prob=cur_surr_p.get(pl.seat, 0.5),
                avg_opp_power_ratio=ratio,
                modifier=match_mod,
                is_post_deploy=False,
            )
            carries = pl.state.carry_troops()
            pt = getattr(pl.planner, "pool_tracker", None)
            a_vecs = [
                encode_action_features(
                    card=c,
                    tag=tg,
                    copies=pl.units,
                    elixir=pl.elixir,
                    active_troops=active,
                    carry_troops=carries,
                    pool_draw_prob=pt.draw_prob(c.name) if (pt is not None and c is not None) else 0.0,
                )
                for c, tg in cands
            ]
            n_merges = sum(1 for c, tg in cands if c is not None and tg == "merge")
            pending_p.append((pl.seat, s_vec, a_vecs, chosen_idx, n_merges >= 2))

        res = play_symmetric_4player_lobby(
            seed,
            seat_specs,
            match_modifier=mod,
            use_fastfight=use_fastfight,
            pre_deploy_callback=_on_pre,
            round_callback=_on_post,
            action_callback=_on_action,
        )
        seat_places = res["seat_places"]
        seat_trophies = res["seat_trophies"]
        for seat, vec, icm in pending_v:
            v_X.append(vec)
            v_y.append(seat_places[seat] - 1)
            v_mid.append(m_idx)
            v_icm_ev.append(float(icm["ev"]))
            v_icm_t2.append(float(icm["p_top2"]))
            v_src.append(0)
        for seat, s_vec, a_vecs, chosen_idx, is_mm in pending_p:
            p_groups.append((m_idx, s_vec, a_vecs, chosen_idx, float(seat_trophies[seat]), is_mm, 0))

    return (v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src, p_groups)


def _collect_field_worker(args):
    """Worker collecting on-policy 5-ruler v2 trajectories inside FieldLobbyEnv (`dev` split + Last Look)."""
    match_indices, base_seed, mid_offset, surrogate_path, field_path, use_last_look = args
    surrogate = NeuralCombatSurrogate(surrogate_path)
    v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src = [], [], [], [], [], []
    p_groups = []

    for f_i in match_indices:
        seed = base_seed + f_i
        m_uid = mid_offset + f_i
        rng = random.Random(seed * 131 + 29)
        r_type = ALL_5_RULERS[f_i % len(ALL_5_RULERS)]
        mod = ALL_21_MODIFIERS[f_i % len(ALL_21_MODIFIERS)]

        res_exp = rng.choice((0, 1, 2, 3))
        cyc_exp = rng.choice((3, 4, 5, 7))
        rk_l = 1 if (r_type == "royale_king" and rng.random() < 0.75) else 0
        w_h = replace(
            CHAMPION_WEIGHTS,
            rk_loss_rounds=rk_l,
            mid_game_reserve=res_exp,
            max_cycle_buys=cyc_exp,
        )
        use_bell = rng.random() < 0.65
        h_margin = rng.choice((-0.20, 0.0, 0.15, 0.30))
        ec_h = replace(
            DEFAULT_EXPECTIMAX_CONFIG,
            enable_markov_icm=True,
            enable_bellman_stopping=use_bell,
            bellman_depth=1,
            bellman_hold_margin=h_margin,
            enable_policy_prior=False,
        )

        def _hero_factory(rid, _w=w_h, _ec=ec_h):
            return ExpectimaxPlanner(
                None, None, ruler_id=rid, weights=_w, expectimax_config=_ec, surrogate=surrogate
            )

        pending_v = []
        pending_p = []
        cur_p = [0.5]
        cur_opp_avg = [1.0]

        def _snap_hero(rnd, hero, rivals, match_mod, is_post):
            hps_all = [hero.state.current_hp if hero.alive else 0] + [rv.hp if rv.alive else 0 for rv in rivals]
            my_p = _approx_board_power(hero)
            opp_ps = [_approx_rival_board_power(rv.board) for rv in rivals if rv.alive and rv.board]
            avg_opp = sum(opp_ps) / len(opp_ps) if opp_ps else my_p
            cur_opp_avg[0] = avg_opp
            ratio = my_p / max(1.0, avg_opp)

            pv = 0.5
            if surrogate.ready:
                fld = hero.select_field()
                if fld:
                    emb = encode_team(
                        fld,
                        ruler_type=_surr_ruler(hero.ruler_type),
                        rounds_lost=hero.rounds_lost,
                        extra_traits=hero.mods["extra_traits"],
                        num_equipments=len(hero.mods["equipments"]),
                        num_dummies=hero.mods["num_dummies"],
                        undead_kos=hero.mods["undead_kos"],
                    )
                    p_arr, _ = surrogate.evaluate_boards_vs_meta(emb[None, :], round_num=rnd)
                    pv = float(p_arr[0])
            cur_p[0] = pv

            vec = encode_tournament_state(
                round_num=rnd,
                team_cap=hero.team_cap(),
                hp=hero.state.current_hp,
                lobby_hps=hps_all,
                elixir=hero.elixir,
                copies=hero.units,
                ruler_id=hero.ruler_type,
                loss_bonuses=hero.rounds_lost,
                quest_tier=hero.quests_claimed,
                num_equipments=len(hero.mods["equipments"]),
                num_dummies=hero.mods["num_dummies"],
                extra_traits=hero.mods["extra_traits"],
                has_extra_team_size=hero.state.has_extra_team_size,
                next_opp_is_ghost=bool(getattr(hero.state, "next_opp_is_ghost", False)),
                board_win_prob=pv,
                avg_opp_power_ratio=ratio,
                modifier=match_mod,
                is_post_deploy=is_post,
            )
            icm = icm_placement_probs(hps_all, 0)
            pending_v.append((vec, icm))

        def _on_pre(rnd, hero, rivals, match_mod):
            if rnd >= 2:
                _snap_hero(rnd, hero, rivals, match_mod, is_post=False)

        def _on_post(rnd, hero, rivals, match_mod):
            _snap_hero(rnd, hero, rivals, match_mod, is_post=True)

        def _on_action(hero, cards, choice, tag, match_mod):
            if hero.state.round_num < 2 or hero.elixir < 2 or not cards:
                return
            active = hero.state.active_troops()
            cands = _legal_action_candidates(cards, hero.elixir, hero.units, active)
            if len(cands) < 2:
                return
            if choice is None:
                chosen_idx = len(cands) - 1
            else:
                chosen_idx = next(
                    (idx for idx, (c, _) in enumerate(cands) if c is not None and c.name == choice.name),
                    None,
                )
                if chosen_idx is None:
                    return
                cands[chosen_idx] = (choice, tag)

            hps_all = getattr(hero.state, "_all_hps", None) or [hero.state.current_hp, 8, 8, 8]
            ratio = _approx_board_power(hero) / max(1.0, cur_opp_avg[0])
            s_vec = encode_tournament_state(
                round_num=hero.state.round_num,
                team_cap=hero.team_cap(),
                hp=hero.state.current_hp,
                lobby_hps=hps_all,
                elixir=hero.elixir,
                copies=hero.units,
                ruler_id=hero.ruler_type,
                loss_bonuses=hero.rounds_lost,
                quest_tier=hero.quests_claimed,
                num_equipments=len(hero.mods["equipments"]),
                num_dummies=hero.mods["num_dummies"],
                extra_traits=hero.mods["extra_traits"],
                has_extra_team_size=hero.state.has_extra_team_size,
                next_opp_is_ghost=bool(getattr(hero.state, "next_opp_is_ghost", False)),
                board_win_prob=cur_p[0],
                avg_opp_power_ratio=ratio,
                modifier=match_mod,
                is_post_deploy=False,
            )
            carries = hero.state.carry_troops()
            pt = getattr(hero.planner, "pool_tracker", None)
            a_vecs = [
                encode_action_features(
                    card=c,
                    tag=tg,
                    copies=hero.units,
                    elixir=hero.elixir,
                    active_troops=active,
                    carry_troops=carries,
                    pool_draw_prob=pt.draw_prob(c.name) if (pt is not None and c is not None) else 0.0,
                )
                for c, tg in cands
            ]
            n_merges = sum(1 for c, tg in cands if c is not None and tg == "merge")
            pending_p.append((s_vec, a_vecs, chosen_idx, n_merges >= 2))

        out = FieldLobbyEnv(
            seed=seed,
            hero_ruler=r_type,
            planner_factory=_hero_factory,
            weights=w_h,
            match_modifier=mod,
            split="dev",  # STRICTLY dev split -> zero leakage into check holdout!
            path=str(field_path),
            use_last_look=bool(use_last_look),
            last_look_fn=_last_look_fn if use_last_look else None,
            pre_deploy_callback=_on_pre,
            round_callback=_on_post,
            action_callback=_on_action,
        ).run_match()

        place = int(out["place"])
        trophies = float(out["trophies"])
        for vec, icm in pending_v:
            v_X.append(vec)
            v_y.append(place - 1)
            v_mid.append(m_uid)
            v_icm_ev.append(float(icm["ev"]))
            v_icm_t2.append(float(icm["p_top2"]))
            v_src.append(1)
        for s_vec, a_vecs, chosen_idx, is_mm in pending_p:
            p_groups.append((m_uid, s_vec, a_vecs, chosen_idx, trophies, is_mm, 1))

    return (v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src, p_groups)


def collect_symmetric_onpolicy_data(
    num_lobbies=600,
    num_field_matches=600,
    base_seed=75000,
    use_fastfight=True,
    surrogate_path=DEFAULT_SURROGATE_PATH,
    field_path=str(DEFAULT_FIELD_PATH),
    use_last_look=True,
    workers=4,
    royale_king_focus=False,
    value_net_path=DEFAULT_VALUE_NET_PATH,
):
    """Collect parallel on-policy v2/v3 trajectories from Self-Play + Field (`dev`)."""
    t0 = time.perf_counter()
    n_w = max(1, min(int(workers), os.cpu_count() or 2))

    v_X, v_y, v_mid, v_icm_ev, v_icm_t2, v_src = [], [], [], [], [], []
    p_groups = []

    if num_lobbies > 0:
        sp_chunks = [list(range(i, num_lobbies, n_w)) for i in range(n_w)]
        sp_chunks = [c for c in sp_chunks if c]
        with ProcessPoolExecutor(max_workers=len(sp_chunks)) as ex:
            if royale_king_focus:
                parts = list(
                    ex.map(
                        _collect_rk_selfplay_worker,
                        [(ch, base_seed, use_fastfight, surrogate_path, value_net_path) for ch in sp_chunks],
                    )
                )
            else:
                parts = list(
                    ex.map(
                        _collect_selfplay_worker,
                        [(ch, base_seed, use_fastfight, surrogate_path) for ch in sp_chunks],
                    )
                )
        for p in parts:
            v_X.extend(p[0])
            v_y.extend(p[1])
            v_mid.extend(p[2])
            v_icm_ev.extend(p[3])
            v_icm_t2.extend(p[4])
            v_src.extend(p[5])
            p_groups.extend(p[6])

    n_sp_v = len(v_X)
    n_sp_p = len(p_groups)

    if num_field_matches > 0 and os.path.isfile(field_path):
        f_chunks = [list(range(i, num_field_matches, n_w)) for i in range(n_w)]
        f_chunks = [c for c in f_chunks if c]
        with ProcessPoolExecutor(max_workers=len(f_chunks)) as ex:
            if royale_king_focus:
                parts = list(
                    ex.map(
                        _collect_rk_field_worker,
                        [
                            (ch, base_seed + 500000, num_lobbies, surrogate_path, value_net_path, field_path, use_last_look)
                            for ch in f_chunks
                        ],
                    )
                )
            else:
                parts = list(
                    ex.map(
                        _collect_field_worker,
                        [
                            (ch, base_seed + 500000, num_lobbies, surrogate_path, field_path, use_last_look)
                            for ch in f_chunks
                        ],
                    )
                )
        for p in parts:
            v_X.extend(p[0])
            v_y.extend(p[1])
            v_mid.extend(p[2])
            v_icm_ev.extend(p[3])
            v_icm_t2.extend(p[4])
            v_src.extend(p[5])
            p_groups.extend(p[6])

    dt = time.perf_counter() - t0
    tag_m = "RK-v3" if royale_king_focus else "P5-v2"
    print(
        f"[{tag_m}] Collected {len(v_X):,} value states (SP={n_sp_v:,}, Field_dev={len(v_X)-n_sp_v:,}) "
        f"& {len(p_groups):,} policy decisions (SP={n_sp_p:,}, Field_dev={len(p_groups)-n_sp_p:,}) "
        f"from {num_lobbies} SP lobbies + {num_field_matches} Field matches in {dt:.1f}s",
        flush=True,
    )
    return (
        np.stack(v_X, axis=0).astype(np.float32),
        np.array(v_y, dtype=np.int64),
        np.array(v_mid, dtype=np.int64),
        np.array(v_icm_ev, dtype=np.float32),
        np.array(v_icm_t2, dtype=np.float32),
        np.array(v_src, dtype=np.int64),
        p_groups,
    )


def train_p5_models(
    num_lobbies=600,
    num_field_matches=600,
    base_seed=75000,
    v_epochs=32,
    p_epochs=28,
    use_fastfight=True,
    surrogate_path=DEFAULT_SURROGATE_PATH,
    field_path=str(DEFAULT_FIELD_PATH),
    use_last_look=True,
    workers=4,
    value_out=DEFAULT_VALUE_NET_PATH,
    policy_out=DEFAULT_POLICY_NET_PATH,
    prev_value_path=DEFAULT_VALUE_NET_PATH,
    promote_value_only_if_better=False,
    field_sample_weight=2.0,
    royale_king_focus=False,
    save_data_path=None,
    load_data_path=None,
):
    import pickle
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    if load_data_path and os.path.isfile(load_data_path):
        with open(load_data_path, "rb") as f:
            cached = pickle.load(f)
        X, y, mids, icm_ev, icm_t2, srcs, p_groups = (
            cached["X"], cached["y"], cached["mids"], cached["icm_ev"],
            cached["icm_t2"], cached["srcs"], cached["p_groups"],
        )
        num_lobbies = int(cached.get("num_lobbies", num_lobbies))
        num_field_matches = int(cached.get("num_field_matches", num_field_matches))
        print(f"[CACHE] Loaded {len(X):,} states & {len(p_groups):,} policy decisions from {load_data_path}", flush=True)
    else:
        X, y, mids, icm_ev, icm_t2, srcs, p_groups = collect_symmetric_onpolicy_data(
            num_lobbies=num_lobbies,
            num_field_matches=num_field_matches,
            base_seed=base_seed,
            use_fastfight=use_fastfight,
            surrogate_path=surrogate_path,
            field_path=field_path,
            use_last_look=use_last_look,
            workers=workers,
            royale_king_focus=royale_king_focus,
            value_net_path=prev_value_path,
        )
        if save_data_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_data_path)), exist_ok=True)
            with open(save_data_path, "wb") as f:
                pickle.dump({
                    "X": X, "y": y, "mids": mids, "icm_ev": icm_ev,
                    "icm_t2": icm_t2, "srcs": srcs, "p_groups": p_groups,
                    "num_lobbies": num_lobbies, "num_field_matches": num_field_matches,
                }, f)
            print(f"[CACHE] Saved dataset -> {save_data_path}", flush=True)

    # Split cleanly by match ID inside BOTH sources (82% train / 18% holdout)
    sp_val_cut = int(round(num_lobbies * 0.82))
    fl_val_cut = num_lobbies + int(round(num_field_matches * 0.82))
    tr_m = ((srcs == 0) & (mids < sp_val_cut)) | ((srcs == 1) & (mids < fl_val_cut))
    va_m = ~tr_m

    X_tr, y_tr, src_tr = X[tr_m], y[tr_m], srcs[tr_m]
    X_va, y_va, src_va = X[va_m], y[va_m], srcs[va_m]
    icm_ev_va, icm_t2_va = icm_ev[va_m], icm_t2[va_m]
    true_tr_va = TROPHY_VEC[y_va]
    y_top2_va = (y_va <= 1).astype(np.float32)

    # Sample weights balance Self-Play (4 seats/lobby) vs Field (1 hero/match)
    w_tr_v = np.where(src_tr == 1, float(field_sample_weight), 1.0).astype(np.float32)
    w_tr_v /= max(1e-6, float(w_tr_v.mean()))

    prev_net = TournamentValueNet.load(prev_value_path)
    prev_rmse = 1e9
    if prev_net.ready:
        _, prev_ev, prev_t2 = prev_net.predict_batch(X_va)
        prev_rmse = float(np.sqrt(np.mean((prev_ev - true_tr_va) ** 2)))
        prev_corr = float(np.corrcoef(prev_ev, true_tr_va)[0, 1])
        prev_acc = float(np.mean((prev_t2 >= 0.5) == (y_top2_va >= 0.5)))
        prev_brier = float(np.mean((prev_t2 - y_top2_va) ** 2))
    else:
        prev_corr = prev_acc = prev_brier = 0.0

    # --- 1. Train On-Policy V_phi(s) with Counterfactual Monotonicity Regularization ---
    feat_mean = X_tr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_tr.std(axis=0).astype(np.float32), MIN_FEAT_STD)
    X_tr_n = np.clip((X_tr - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z)
    X_va_n = np.clip((X_va - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z)

    cf_lo, cf_hi, cf_mg = [], [], []
    cf_cap_lo, cf_cap_hi, cf_cap_min, cf_cap_max = [], [], [], []
    cf_rng = random.Random(5500)
    sample_rosters = (
        ("musketeer", "knight", "valkyrie", "archer", "pekka"),
        ("goblin", "knight", "archer", "firecracker", "mega_knight"),
        ("dark_prince", "bandit", "magic_archer", "princess", "giant"),
        ("valkyrie", "bomber", "archer_queen", "skeleton_king", "dart_goblin"),
        ("archer", "valkyrie", "giant", "knight", "musketeer"),
        ("goblin", "firecracker", "bomber", "knight", "dark_prince"),
    )
    for _ in range(200):
        rnd = cf_rng.choice((3, 4, 5, 6))
        cap = min(6, rnd + 1)
        hp = cf_rng.choice((3, 5, 6, 8))
        hps = [hp, cf_rng.randint(3, 9), cf_rng.randint(3, 9), cf_rng.choice((0, 4, 6))]
        r_id = "royale_king" if royale_king_focus else cf_rng.choice(ALL_5_RULERS)
        rost = cf_rng.choice(sample_rosters)
        elx = cf_rng.randint(4, 12)
        base_p = cf_rng.uniform(0.35, 0.88)
        # Pair A: completing an instant 3* (3 -> 4 copies) MUST beat staying at 3 copies
        c_3 = {rost[0]: 3, rost[1]: cf_rng.choice((2, 3)), rost[2]: cf_rng.choice((1, 2)), rost[3]: cf_rng.choice((1, 2)), rost[4]: 2}
        c_4 = dict(c_3, **{rost[0]: 4})
        s_a_lo = encode_tournament_state(
            round_num=rnd, team_cap=cap, hp=hp, lobby_hps=hps, elixir=max(0, elx - 1),
            copies=c_3, ruler_id=r_id, board_win_prob=base_p, avg_opp_power_ratio=1.0, is_post_deploy=True,
            pool_uncontested_ratio=0.5,
        )
        s_a_hi = encode_tournament_state(
            round_num=rnd, team_cap=cap, hp=hp, lobby_hps=hps, elixir=max(0, elx - 2),
            copies=c_4, ruler_id=r_id, board_win_prob=min(0.99, base_p + 0.08), avg_opp_power_ratio=1.35, is_post_deploy=True,
            pool_uncontested_ratio=0.6,
        )
        if royale_king_focus:
            cf_cap_lo.append(s_a_lo)
            cf_cap_hi.append(s_a_hi)
            cf_cap_min.append(3.0)
            cf_cap_max.append(5.5)
        else:
            cf_lo.append(s_a_lo)
            cf_hi.append(s_a_hi)
            cf_mg.append(2.5)
        # Pair B: higher pre-deploy elixir (+10 elx) — restricted to R2-R4 healthy in RK v3
        rnd_b = cf_rng.choice((2, 3, 4)) if royale_king_focus else rnd
        hp_b = cf_rng.choice((5, 7, 8)) if royale_king_focus else hp
        cap_b = min(6, rnd_b + 1)
        c_eq = {rost[0]: 2, rost[1]: 2, rost[2]: 2, rost[3]: 1, rost[4]: 1}
        cf_lo.append(encode_tournament_state(
            round_num=rnd_b, team_cap=cap_b, hp=hp_b, lobby_hps=[hp_b, 6, 6, 5], elixir=2,
            copies=c_eq, ruler_id=r_id, board_win_prob=base_p, avg_opp_power_ratio=1.0, is_post_deploy=False,
        ))
        cf_hi.append(encode_tournament_state(
            round_num=rnd_b, team_cap=cap_b, hp=hp_b, lobby_hps=[hp_b, 6, 6, 5], elixir=12,
            copies=c_eq, ruler_id=r_id, board_win_prob=base_p, avg_opp_power_ratio=1.0, is_post_deploy=False,
        ))
        cf_mg.append(2.0 if royale_king_focus else 2.5)
        # Pair C: stronger board (2*/3* high P_win) MUST beat weak 1* board at equal HP & elixir
        c_wk = {rost[0]: 1, rost[1]: 1, rost[2]: 1, rost[3]: 1}
        c_st = {rost[0]: 4, rost[1]: 2, rost[2]: 2, rost[3]: 2, rost[4]: 2}
        cf_lo.append(encode_tournament_state(
            round_num=rnd, team_cap=cap, hp=hp, lobby_hps=hps, elixir=elx,
            copies=c_wk, ruler_id=r_id, board_win_prob=0.22, avg_opp_power_ratio=0.55, is_post_deploy=True,
        ))
        cf_hi.append(encode_tournament_state(
            round_num=rnd, team_cap=cap, hp=hp, lobby_hps=hps, elixir=elx,
            copies=c_st, ruler_id=r_id, board_win_prob=0.80, avg_opp_power_ratio=1.40, is_post_deploy=True,
        ))
        cf_mg.append(8.0)
        if royale_king_focus:
            # Pair D: S12 4/4 strong trait > random 2-soup (bounded in [+3.0, +5.5])
            c_soup = {"bomber": 2, "goblin": 2, "archer": 2, "princess": 2, "witch": 2, "bandit": 2}
            c_4tr = cf_rng.choice((
                {"knight": 2, "giant": 2, "mega_knight": 2, "boss_bandit": 2, "musketeer": 2, "valkyrie": 2},
                {"archer": 2, "valkyrie": 2, "giant": 2, "archer_queen": 2, "knight": 2, "musketeer": 2},
            ))
            cf_cap_lo.append(encode_tournament_state(
                round_num=5, team_cap=6, hp=hp, lobby_hps=hps, elixir=3,
                copies=c_soup, ruler_id="royale_king", board_win_prob=0.45, avg_opp_power_ratio=0.95, is_post_deploy=True,
            ))
            cf_cap_hi.append(encode_tournament_state(
                round_num=5, team_cap=6, hp=hp, lobby_hps=hps, elixir=3,
                copies=c_4tr, ruler_id="royale_king", board_win_prob=0.76, avg_opp_power_ratio=1.25, is_post_deploy=True,
            ))
            cf_cap_min.append(3.0)
            cf_cap_max.append(5.5)
            # Pair E (anti-hoarding!): late R5-R7 spending elixir into two 3* > hoarding 10 elx at 0 3*
            rnd_e = cf_rng.choice((5, 6, 7))
            hp_e = cf_rng.choice((2, 3, 4, 5))
            c_hoard = {rost[0]: 2, rost[1]: 2, rost[2]: 2, rost[3]: 2, rost[4]: 2}
            c_spent = {rost[0]: 4, rost[1]: 4, rost[2]: 2, rost[3]: 2, rost[4]: 2}
            cf_lo.append(encode_tournament_state(
                round_num=rnd_e, team_cap=6, hp=hp_e, lobby_hps=[hp_e, 5, 4, 0], elixir=10,
                copies=c_hoard, ruler_id="royale_king", board_win_prob=0.44, avg_opp_power_ratio=0.90, is_post_deploy=True,
            ))
            cf_hi.append(encode_tournament_state(
                round_num=rnd_e, team_cap=6, hp=hp_e, lobby_hps=[hp_e, 5, 4, 0], elixir=1,
                copies=c_spent, ruler_id="royale_king", board_win_prob=0.78, avg_opp_power_ratio=1.35, is_post_deploy=True,
            ))
            cf_mg.append(5.0)
            # Pair F (causal 2* upgrade & anti-Tier-C-bias!): upgrading ANY 1*->2* (incl. archer/goblin) in [+1.0, +3.0]
            rnd_f = cf_rng.choice((2, 3, 4, 5))
            cap_f = min(6, rnd_f + 1)
            elx_f = cf_rng.randint(2, 8)
            c_1s = {rost[0]: 1, rost[1]: 2, rost[2]: 1, rost[3]: cf_rng.choice((1, 2))}
            c_2s = dict(c_1s, **{rost[0]: 2})
            cf_cap_lo.append(encode_tournament_state(
                round_num=rnd_f, team_cap=cap_f, hp=hp, lobby_hps=hps, elixir=elx_f,
                copies=c_1s, ruler_id="royale_king", board_win_prob=base_p, avg_opp_power_ratio=0.95, is_post_deploy=True,
            ))
            cf_cap_hi.append(encode_tournament_state(
                round_num=rnd_f, team_cap=cap_f, hp=hp, lobby_hps=hps, elixir=max(0, elx_f - 1),
                copies=c_2s, ruler_id="royale_king", board_win_prob=min(0.98, base_p + 0.11), avg_opp_power_ratio=1.12, is_post_deploy=True,
            ))
            cf_cap_min.append(1.0)
            cf_cap_max.append(3.0)
            # Pair B_bd (bidirectional post-deploy elixir slope bounds: zero inversion, zero hoarding!)
            rnd_c = cf_rng.choice((2, 3, 4, 5, 6, 7))
            cap_c = min(6, rnd_c + 1)
            elx_c = cf_rng.randint(1, 10)
            cf_cap_lo.append(encode_tournament_state(
                round_num=rnd_c, team_cap=cap_c, hp=hp, lobby_hps=hps, elixir=elx_c,
                copies=c_eq, ruler_id="royale_king", board_win_prob=base_p, avg_opp_power_ratio=1.0, is_post_deploy=True,
            ))
            cf_cap_hi.append(encode_tournament_state(
                round_num=rnd_c, team_cap=cap_c, hp=hp, lobby_hps=hps, elixir=elx_c + 2,
                copies=c_eq, ruler_id="royale_king", board_win_prob=base_p, avg_opp_power_ratio=1.0, is_post_deploy=True,
            ))
            cf_cap_min.append(0.60 if rnd_c <= 4 else 0.20)
            cf_cap_max.append(1.20 if rnd_c <= 4 else 0.55)

    CF_lo_t = torch.from_numpy(np.clip((np.stack(cf_lo, axis=0) - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z))
    CF_hi_t = torch.from_numpy(np.clip((np.stack(cf_hi, axis=0) - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z))
    CF_mg_t = torch.tensor(cf_mg, dtype=torch.float32)
    has_cap = len(cf_cap_lo) > 0
    if has_cap:
        CF_clo_t = torch.from_numpy(np.clip((np.stack(cf_cap_lo, axis=0) - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z))
        CF_chi_t = torch.from_numpy(np.clip((np.stack(cf_cap_hi, axis=0) - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z))
        CF_cmin_t = torch.tensor(cf_cap_min, dtype=torch.float32)
        CF_cmax_t = torch.tensor(cf_cap_max, dtype=torch.float32)

    use_kl_anchor = bool(royale_king_focus and prev_net.ready)
    kl_alpha = 0.30 if use_kl_anchor else 0.0
    prev_p_tr = prev_net.predict_batch(X_tr)[0].astype(np.float32) if use_kl_anchor else np.full((len(X_tr), 4), 0.25, dtype=np.float32)

    torch.manual_seed(72 if royale_king_focus else 55)
    v_model = nn.Sequential(
        nn.Linear(VALUE_FEAT_DIM, 128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )
    opt_v = torch.optim.AdamW(v_model.parameters(), lr=1.3e-3, weight_decay=3.0e-3)
    sch_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=v_epochs)
    tr_t = torch.from_numpy(TROPHY_VEC)

    v_dl = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr_n),
            torch.from_numpy(y_tr),
            torch.from_numpy(w_tr_v),
            torch.from_numpy(prev_p_tr),
        ),
        batch_size=256,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va_n)
    y_va_t = torch.from_numpy(y_va)
    best_v_ce = 1e9
    best_v_state = None
    for ep in range(1, v_epochs + 1):
        v_model.train()
        for xb, yb, wb, pb_a in v_dl:
            opt_v.zero_grad()
            logits = v_model(xb)
            log_p = torch.log_softmax(logits, dim=-1)
            probs = torch.exp(log_p)
            ev = probs @ tr_t
            ce_per = nn.functional.cross_entropy(logits, yb, reduction="none")
            mse_per = (ev - tr_t[yb]) ** 2
            if use_kl_anchor:
                kl_per = -torch.sum(pb_a * log_p, dim=-1)
                loss_data = torch.mean(((1.0 - kl_alpha) * (ce_per + 0.0015 * mse_per) + kl_alpha * kl_per) * wb)
            else:
                loss_data = torch.mean((ce_per + 0.0015 * mse_per) * wb)
            ev_lo = torch.softmax(v_model(CF_lo_t), dim=-1) @ tr_t
            ev_hi = torch.softmax(v_model(CF_hi_t), dim=-1) @ tr_t
            loss_mono = 0.08 * torch.mean(torch.relu(CF_mg_t - (ev_hi - ev_lo)) ** 2)
            if has_cap:
                de_c = (torch.softmax(v_model(CF_chi_t), dim=-1) - torch.softmax(v_model(CF_clo_t), dim=-1)) @ tr_t
                loss_mono = loss_mono + 0.08 * torch.mean(torch.relu(CF_cmin_t - de_c) ** 2 + torch.relu(de_c - CF_cmax_t) ** 2)
            loss = loss_data + loss_mono
            loss.backward()
            opt_v.step()
        sch_v.step()
        v_model.eval()
        with torch.no_grad():
            v_ce = float(nn.functional.cross_entropy(v_model(X_va_t), y_va_t).item())
            ev_lo_v = torch.softmax(v_model(CF_lo_t), dim=-1) @ tr_t
            ev_hi_v = torch.softmax(v_model(CF_hi_t), dim=-1) @ tr_t
            mono_pen = float(torch.mean(torch.relu(CF_mg_t - (ev_hi_v - ev_lo_v))).item())
            if has_cap:
                de_cv = (torch.softmax(v_model(CF_chi_t), dim=-1) - torch.softmax(v_model(CF_clo_t), dim=-1)) @ tr_t
                mono_pen += float(torch.mean(torch.relu(CF_cmin_t - de_cv) + torch.relu(de_cv - CF_cmax_t)).item())
            score_val = v_ce + 0.12 * mono_pen
            if score_val < best_v_ce:
                best_v_ce = score_val
                best_v_state = {k: v.cpu().clone() for k, v in v_model.state_dict().items()}

    v_model.load_state_dict(best_v_state)
    v_weights = {
        "W1": v_model[0].weight.detach().numpy().T.astype(np.float32),
        "b1": v_model[0].bias.detach().numpy().astype(np.float32),
        "W2": v_model[3].weight.detach().numpy().T.astype(np.float32),
        "b2": v_model[3].bias.detach().numpy().astype(np.float32),
        "W3": v_model[5].weight.detach().numpy().T.astype(np.float32),
        "b3": v_model[5].bias.detach().numpy().astype(np.float32),
    }
    new_vnet = TournamentValueNet(weights=v_weights, mean=feat_mean, std=feat_std)
    _, new_ev, new_t2 = new_vnet.predict_batch(X_va)
    new_rmse = float(np.sqrt(np.mean((new_ev - true_tr_va) ** 2)))
    new_corr = float(np.corrcoef(new_ev, true_tr_va)[0, 1])
    new_acc = float(np.mean((new_t2 >= 0.5) == (y_top2_va >= 0.5)))
    new_brier = float(np.mean((new_t2 - y_top2_va) ** 2))

    icm_rmse = float(np.sqrt(np.mean((icm_ev_va - true_tr_va) ** 2)))
    icm_corr = float(np.corrcoef(icm_ev_va, true_tr_va)[0, 1])
    icm_acc = float(np.mean((icm_t2_va >= 0.5) == (y_top2_va >= 0.5)))
    icm_brier = float(np.mean((icm_t2_va - y_top2_va) ** 2))

    print("=" * 84)
    print(f"[P5-v2-VALUE] Holdout ({len(X_va):,} states: SP={int((src_va==0).sum()):,}, Field_dev={int((src_va==1).sum()):,}):")
    print(f"  Pure-HP ICM     | RMSE={icm_rmse:5.2f} | r={icm_corr:.3f} | Top2 Acc={100*icm_acc:5.1f}% | Brier={icm_brier:.4f}")
    if prev_net.ready:
        print(f"  V_phi^(prev)    | RMSE={prev_rmse:5.2f} | r={prev_corr:.3f} | Top2 Acc={100*prev_acc:5.1f}% | Brier={prev_brier:.4f}")
    print(f"  V_phi^(v2) NEW  | RMSE={new_rmse:5.2f} | r={new_corr:.3f} | Top2 Acc={100*new_acc:5.1f}% | Brier={new_brier:.4f}")
    for tag_s, m_s in (("SelfPlay_val", src_va == 0), ("Field_dev_val", src_va == 1)):
        if np.any(m_s):
            rn = float(np.sqrt(np.mean((new_ev[m_s] - true_tr_va[m_s]) ** 2)))
            an = float(np.mean((new_t2[m_s] >= 0.5) == (y_top2_va[m_s] >= 0.5)))
            rp = float(np.sqrt(np.mean((prev_ev[m_s] - true_tr_va[m_s]) ** 2))) if prev_net.ready else 0.0
            ap = float(np.mean((prev_t2[m_s] >= 0.5) == (y_top2_va[m_s] >= 0.5))) if prev_net.ready else 0.0
            print(f"    {tag_s:14s} | prev RMSE={rp:5.2f} Acc={100*ap:5.1f}% -> NEW RMSE={rn:5.2f} Acc={100*an:5.1f}%")

    c3_chk = {"musketeer": 3, "knight": 3, "valkyrie": 1, "archer": 1, "pekka": 2}
    c4_chk = dict(c3_chk, musketeer=4)
    s3_chk = encode_tournament_state(
        round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 6, 5], elixir=7,
        copies=c3_chk, ruler_id="royale_king", board_win_prob=0.92, avg_opp_power_ratio=1.0, is_post_deploy=True,
    )
    s4_chk = encode_tournament_state(
        round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 6, 5], elixir=6,
        copies=c4_chk, ruler_id="royale_king", board_win_prob=0.98, avg_opp_power_ratio=1.35, is_post_deploy=True,
    )
    mono_delta_new = new_vnet.evaluate(s4_chk)["expected_trophies"] - new_vnet.evaluate(s3_chk)["expected_trophies"]
    mono_delta_prev = (
        prev_net.evaluate(s4_chk)["expected_trophies"] - prev_net.evaluate(s3_chk)["expected_trophies"]
        if prev_net.ready else -99.0
    )
    print(f"  Causal 3* check | prev_delta={mono_delta_prev:+.2f} | new_delta={mono_delta_new:+.2f}")

    promoted_v = (
        (not promote_value_only_if_better)
        or (mono_delta_new >= 1.5 and (new_rmse <= prev_rmse or mono_delta_prev < 1.5))
    )
    active_vnet = new_vnet if promoted_v else prev_net
    if promoted_v:
        new_vnet.save(value_out)
        print(f"[P5-v2-VALUE] Saved V_phi^(v2) -> {value_out} (RMSE {prev_rmse:.2f} -> {new_rmse:.2f})")
    else:
        print(f"[P5-v2-VALUE] Kept previous V_phi (RMSE {prev_rmse:.2f} < {new_rmse:.2f})")

    # --- 2. Train Neural Policy Network pi_theta(a | s) via AWR (Self-Play + Field) ---
    max_k = 4
    p_tr_X, p_tr_M, p_tr_y, p_tr_w = [], [], [], []
    p_va_X, p_va_M, p_va_y, p_va_w = [], [], [], []

    if p_groups:
        all_s = np.stack([g[1] for g in p_groups], axis=0)
        _, all_v_base, _ = active_vnet.predict_batch(all_s)
    else:
        all_v_base = np.zeros((0,), dtype=np.float32)

    for (m_idx, s_vec, a_vecs, ch_idx, r_final, is_mm, src_id), v_base in zip(p_groups, all_v_base):
        k = min(max_k, len(a_vecs))
        if ch_idx >= k or k < 2:
            continue
        adv = float(r_final) - float(v_base)
        awr_w = float(np.exp(np.clip(adv / 20.0, -1.2, 2.0)))
        if is_mm:
            awr_w *= 4.0  # focus capacity on competing multi-merge decisions queried live in ExpectimaxPlanner
        if src_id == 1:
            awr_w *= float(field_sample_weight)
        mat = np.zeros((max_k, POLICY_FEAT_DIM), dtype=np.float32)
        msk = np.zeros((max_k,), dtype=np.float32)
        for j in range(k):
            mat[j, :VALUE_FEAT_DIM] = s_vec
            mat[j, VALUE_FEAT_DIM:] = a_vecs[j]
            msk[j] = 1.0
        is_train = (src_id == 0 and m_idx < sp_val_cut) or (src_id == 1 and m_idx < fl_val_cut)
        if is_train:
            p_tr_X.append(mat)
            p_tr_M.append(msk)
            p_tr_y.append(ch_idx)
            p_tr_w.append(awr_w)
        else:
            p_va_X.append(mat)
            p_va_M.append(msk)
            p_va_y.append(ch_idx)
            p_va_w.append(awr_w)

    Xp_tr = np.stack(p_tr_X, axis=0)
    Mp_tr = np.stack(p_tr_M, axis=0)
    yp_tr = np.array(p_tr_y, dtype=np.int64)
    wp_tr = np.array(p_tr_w, dtype=np.float32)
    wp_tr /= max(1e-6, float(wp_tr.mean()))

    Xp_va = np.stack(p_va_X, axis=0)
    Mp_va = np.stack(p_va_M, axis=0)
    yp_va = np.array(p_va_y, dtype=np.int64)
    wp_va = np.array(p_va_w, dtype=np.float32)

    valid_flat = Xp_tr[Mp_tr > 0.5]
    p_mean = valid_flat.mean(axis=0).astype(np.float32)
    p_std = np.maximum(valid_flat.std(axis=0).astype(np.float32), MIN_FEAT_STD)
    Xp_tr_n = np.clip((Xp_tr - p_mean) / p_std, -MAX_FEAT_Z, MAX_FEAT_Z)
    Xp_va_n = np.clip((Xp_va - p_mean) / p_std, -MAX_FEAT_Z, MAX_FEAT_Z)

    torch.manual_seed(99)
    p_model = nn.Sequential(
        nn.Linear(POLICY_FEAT_DIM, 128),
        nn.ReLU(),
        nn.Dropout(0.10),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )
    opt_p = torch.optim.AdamW(p_model.parameters(), lr=1.5e-3, weight_decay=5e-4)
    sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=p_epochs)
    p_dl = DataLoader(
        TensorDataset(
            torch.from_numpy(Xp_tr_n),
            torch.from_numpy(Mp_tr),
            torch.from_numpy(yp_tr),
            torch.from_numpy(wp_tr),
        ),
        batch_size=256,
        shuffle=True,
    )
    Xp_va_t = torch.from_numpy(Xp_va_n)
    Mp_va_t = torch.from_numpy(Mp_va)
    yp_va_t = torch.from_numpy(yp_va)
    wp_va_t = torch.from_numpy(wp_va / max(1e-6, float(wp_va.mean())))

    best_p_loss = 1e9
    best_p_state = None
    for ep in range(1, p_epochs + 1):
        p_model.train()
        for xb, mb, yb, wb in p_dl:
            opt_p.zero_grad()
            logits = p_model(xb).squeeze(-1)
            logits = logits.masked_fill(mb < 0.5, -1e4)
            per_ex = nn.functional.cross_entropy(logits, yb, reduction="none")
            loss = torch.mean(per_ex * wb)
            loss.backward()
            opt_p.step()
        sch_p.step()
        p_model.eval()
        with torch.no_grad():
            vl = p_model(Xp_va_t).squeeze(-1).masked_fill(Mp_va_t < 0.5, -1e4)
            v_loss = float(torch.mean(nn.functional.cross_entropy(vl, yp_va_t, reduction="none") * wp_va_t).item())
            if v_loss < best_p_loss:
                best_p_loss = v_loss
                best_p_state = {k: v.cpu().clone() for k, v in p_model.state_dict().items()}

    p_model.load_state_dict(best_p_state)
    p_model.eval()
    with torch.no_grad():
        vl = p_model(Xp_va_t).squeeze(-1).masked_fill(Mp_va_t < 0.5, -1e4)
        preds = vl.argmax(dim=-1).numpy()
        top1_acc = float(np.mean(preds == yp_va))
        win_mask = wp_va > float(np.median(wp_va))
        top1_win_acc = float(np.mean(preds[win_mask] == yp_va[win_mask]))

    p_weights = {
        "W1": p_model[0].weight.detach().numpy().T.astype(np.float32),
        "b1": p_model[0].bias.detach().numpy().astype(np.float32),
        "W2": p_model[3].weight.detach().numpy().T.astype(np.float32),
        "b2": p_model[3].bias.detach().numpy().astype(np.float32),
        "W3": p_model[5].weight.detach().numpy().T.astype(np.float32),
        "b3": p_model[5].bias.detach().numpy().astype(np.float32),
    }
    pnet = PolicyNet(weights=p_weights, mean=p_mean, std=p_std)
    pnet.save(policy_out)

    t_lat = time.perf_counter()
    _ = pnet.score_batch(Xp_va[:200, 0, :])
    lat_us = (time.perf_counter() - t_lat) * 1e6 / 200.0

    print(
        f"[P5-v2-POLICY] Saved {policy_out} ({os.path.getsize(policy_out)/1024:.1f} KB, {lat_us:.1f} us/action)"
    )
    print(
        f"               Holdout ({len(yp_va):,} decisions): AWR_CE={best_p_loss:.4f} | "
        f"Top1 Acc={100*top1_acc:.1f}% | High-Adv Top1 Acc={100*top1_win_acc:.1f}%"
    )
    print("=" * 84)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stockfish P5/v2 Symmetric Self-Play + Field Value & Policy Trainer")
    ap.add_argument("--lobbies", type=int, default=600)
    ap.add_argument("--field-matches", type=int, default=600)
    ap.add_argument("--base-seed", type=int, default=75000)
    ap.add_argument("--v-epochs", type=int, default=32)
    ap.add_argument("--p-epochs", type=int, default=28)
    ap.add_argument("--fastfight", action="store_true", default=True)
    ap.add_argument("--no-fastfight", dest="fastfight", action="store_false")
    ap.add_argument("--no-last-look", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--surrogate-path", default=DEFAULT_SURROGATE_PATH)
    ap.add_argument("--field-path", default=str(DEFAULT_FIELD_PATH))
    ap.add_argument("--field-sample-weight", type=float, default=2.0)
    ap.add_argument("--value-out", default=DEFAULT_VALUE_NET_PATH)
    ap.add_argument("--policy-out", default=DEFAULT_POLICY_NET_PATH)
    ap.add_argument("--prev-value-path", default=DEFAULT_VALUE_NET_PATH)
    ap.add_argument("--promote-only-if-better", action="store_true")
    ap.add_argument("--royale-king-v3", action="store_true", help="100% Royale King TurnTreeSolver on-policy training")
    ap.add_argument("--save-data", default=None, help="Optional path to cache collected trajectories")
    ap.add_argument("--load-data", default=None, help="Optional path to load cached trajectories")
    args = ap.parse_args()
    sys.exit(
        train_p5_models(
            num_lobbies=args.lobbies,
            num_field_matches=args.field_matches,
            base_seed=args.base_seed,
            v_epochs=args.v_epochs,
            p_epochs=args.p_epochs,
            use_fastfight=args.fastfight,
            surrogate_path=args.surrogate_path,
            field_path=args.field_path,
            use_last_look=not args.no_last_look,
            workers=args.workers,
            value_out=args.value_out,
            policy_out=args.policy_out,
            prev_value_path=args.prev_value_path,
            promote_value_only_if_better=args.promote_only_if_better,
            field_sample_weight=args.field_sample_weight,
            royale_king_focus=args.royale_king_v3,
            save_data_path=args.save_data,
            load_data_path=args.load_data,
        )
    )
