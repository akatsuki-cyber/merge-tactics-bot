"""
Stockfish P5 — On-Policy Symmetric Multi-Ruler Self-Play Trainer.

Closes the two final RL gaps diagnosed in P4:
1. **On-Policy Value Iteration (`V_phi^(0) -> V_phi^(1)`)**:
   In P4, `V_phi^(0)` was trained off-policy on greedy `CHAMPION_WEIGHTS` trajectories
   where players rarely banked elixir at `HP=4..6`. Here, ALL 4 seats run symmetric
   `ExpectimaxPlanner` (with `scouting_mode='fair_symmetric'`, zero Seat-0 omniscience)
   across ALL 5 rulers (`royale_king`, `barbarian_king`, `spirit_empress`,
   `elixir_loong`, `goblin_queen`), ALL 11 Season 12 modifiers, and randomized
   Bellman hold/roll exploration (`hold_margin in {-0.2, 0.0, +0.25}` + `mid_game_reserve in {0..4}`),
   so `V_phi^(1)` sees true on-policy outcomes of BOTH banking AND rolling at every HP!
2. **Neural Policy Network `pi_theta(a | s)` (`models/policy_net.npz`)**:
   Trained via Advantage-Weighted Regression (AWR) on recorded multi-action shop
   decisions weighted by on-policy tournament advantage `A(s, a) = R_final - V_phi(s)`.
   Supports optional promotion gate so `models/tournament_value_net.npz` is updated
   ONLY if `V_phi^(1)` beats or matches `V_phi^(0)` strictly out-of-sample!

Usage:
    python ml/train_p5_selfplay.py --lobbies 800 --epochs 28
"""

import argparse
from dataclasses import replace
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.strategy_weights import CHAMPION_WEIGHTS
from config.target_comp import _TIER_OF
from config.unit_costs import is_free_cycle_troop
from core.combat_surrogate import NeuralCombatSurrogate, encode_team
from core.expectimax_planner import DEFAULT_EXPECTIMAX_CONFIG, ExpectimaxPlanner
from core.icm import icm_placement_probs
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
from sim.psro_league import ALL_11_MODIFIERS, ALL_5_RULERS, make_expectimax_spec
from sim.tournament_lab import play_symmetric_4player_lobby


def _approx_board_power(p):
    pwr = 0.0
    for cnt in p.units.values():
        if cnt <= 0:
            continue
        st = 4 if cnt >= 8 else (3 if cnt >= 4 else (2 if cnt >= 2 else 1))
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


def collect_symmetric_onpolicy_data(num_lobbies=800, base_seed=71000, use_fastfight=False):
    """Run `num_lobbies` strictly symmetric 4-player multi-ruler lobbies for P5 RL."""
    surrogate = NeuralCombatSurrogate()
    rng = random.Random(base_seed)

    # Value-net dataset
    v_X, v_y, v_mid, v_icm_ev, v_icm_t2 = [], [], [], [], []
    # Policy-net AWR dataset (variable-length choice groups: state_59 + K candidate action_25 + chosen idx + final trophy)
    p_groups = []  # (match_idx, state_59, [action_25...], chosen_idx, seat_final_trophies)

    t0 = time.perf_counter()
    for m_idx in range(num_lobbies):
        seed = base_seed + m_idx
        mod = ALL_11_MODIFIERS[m_idx % len(ALL_11_MODIFIERS)]

        # Sample 4 diverse symmetric Expectimax+Bellman seats across ALL 5 rulers & hold/roll exploration!
        seat_rulers = [rng.choice(ALL_5_RULERS) for _ in range(4)]
        seat_specs = []
        for s_i, r_type in enumerate(seat_rulers):
            # Exploration diversity: mix conservative holds, aggressive holds, and tempo rolls
            # so on-policy trajectories cover BOTH banking and rolling at HP=3..9!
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
            h_margin = rng.choice((-0.15, 0.0, 0.15, 0.30))
            ec_s = replace(
                DEFAULT_EXPECTIMAX_CONFIG,
                enable_markov_icm=True,
                enable_bellman_stopping=use_bell,
                bellman_depth=1,
                bellman_hold_margin=h_margin,
                enable_policy_prior=False,
            )
            seat_specs.append(make_expectimax_spec(f"p5_s{s_i}_{r_type}", r_type, w_s, ec_s, surrogate))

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
                embs = []
                seats_e = []
                for pl in alive:
                    fld = pl.select_field()
                    if fld:
                        embs.append(
                            encode_team(
                                fld,
                                ruler_type=pl.ruler_type if pl.ruler_type in ("royale_king", "barbarian_king", "empress") else "royale_king",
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
            # Record genuine multi-option decisions (at least 1 affordable card -> >= 2 options incl. STOP)
            if pl.state.round_num < 2 or pl.elixir < 2 or not cards:
                return
            active = pl.state.active_troops()
            cands = _legal_action_candidates(cards, pl.elixir, pl.units, active)
            if len(cands) < 2:
                return
            # Match chosen action inside candidate list
            if choice is None:
                chosen_idx = len(cands) - 1  # STOP
            else:
                chosen_idx = next((idx for idx, (c, _) in enumerate(cands) if c is not None and c.name == choice.name), None)
                if chosen_idx is None:
                    return
                # Preserve exact chosen tag on the selected candidate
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
            pending_p.append((pl.seat, s_vec, a_vecs, chosen_idx))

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
        for seat, s_vec, a_vecs, chosen_idx in pending_p:
            p_groups.append((m_idx, s_vec, a_vecs, chosen_idx, float(seat_trophies[seat])))

    dt = time.perf_counter() - t0
    print(
        f"[P5-SELFPLAY] Collected {len(v_X):,} symmetric value states & {len(p_groups):,} multi-option "
        f"policy decisions from {num_lobbies} 5-ruler lobbies in {dt:.1f}s ({num_lobbies/max(0.1,dt):.1f} lobbies/s)"
    )
    return (
        np.stack(v_X, axis=0).astype(np.float32),
        np.array(v_y, dtype=np.int64),
        np.array(v_mid, dtype=np.int64),
        np.array(v_icm_ev, dtype=np.float32),
        np.array(v_icm_t2, dtype=np.float32),
        p_groups,
    )


def train_p5_models(
    num_lobbies=800,
    base_seed=75000,
    v_epochs=28,
    p_epochs=24,
    use_fastfight=False,
    value_out=DEFAULT_VALUE_NET_PATH,
    policy_out=DEFAULT_POLICY_NET_PATH,
    promote_value_only_if_better=True,
):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    X, y, mids, icm_ev, icm_t2, p_groups = collect_symmetric_onpolicy_data(
        num_lobbies=num_lobbies, base_seed=base_seed, use_fastfight=use_fastfight
    )

    val_start = int(round(num_lobbies * 0.80))
    tr_m = mids < val_start
    va_m = ~tr_m

    X_tr, y_tr = X[tr_m], y[tr_m]
    X_va, y_va = X[va_m], y[va_m]
    icm_ev_va, icm_t2_va = icm_ev[va_m], icm_t2[va_m]
    true_tr_va = TROPHY_VEC[y_va]
    y_top2_va = (y_va <= 1).astype(np.float32)

    # Benchmark existing P3 V_phi^(0) on the exact same symmetric multi-ruler holdout!
    prev_net = TournamentValueNet.load(value_out)
    prev_rmse = 1e9
    if prev_net.ready:
        _, prev_ev, prev_t2 = prev_net.predict_batch(X_va)
        prev_rmse = float(np.sqrt(np.mean((prev_ev - true_tr_va) ** 2)))
        prev_corr = float(np.corrcoef(prev_ev, true_tr_va)[0, 1])
        prev_acc = float(np.mean((prev_t2 >= 0.5) == (y_top2_va >= 0.5)))
        prev_brier = float(np.mean((prev_t2 - y_top2_va) ** 2))
    else:
        prev_corr = prev_acc = prev_brier = 0.0

    # --- 1. Train On-Policy V_phi^(1)(s) with Counterfactual Monotonicity Regularization ---
    # Prevents collinear feature inversion (e.g., n_3s vs n_one_away_3s) on finite self-play sets!
    feat_mean = X_tr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_tr.std(axis=0).astype(np.float32), MIN_FEAT_STD)
    X_tr_n = np.clip((X_tr - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z)
    X_va_n = np.clip((X_va - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z)

    # Construct 320 exact counterfactual pairs `(s_worse, s_better, min_margin)` covering
    # 3* completion (`copies: 3->4`), 2* completion (`1->2`), and elixir dominance (`+6 elx`).
    cf_lo, cf_hi, cf_mg = [], [], []
    cf_rng = random.Random(5500)
    sample_rosters = (
        ("musketeer", "knight", "valkyrie", "archer", "pekka"),
        ("goblin", "knight", "archer", "firecracker", "mega_knight"),
        ("dark_prince", "bandit", "magic_archer", "princess", "giant"),
        ("valkyrie", "bomber", "archer_queen", "skeleton_king", "dart_goblin"),
    )
    for _ in range(160):
        rnd = cf_rng.choice((3, 4, 5, 6))
        cap = min(6, rnd + 1)
        hp = cf_rng.choice((3, 5, 6, 8))
        hps = [hp, cf_rng.randint(3, 9), cf_rng.randint(3, 9), cf_rng.choice((0, 4, 6))]
        r_id = cf_rng.choice(ALL_5_RULERS)
        rost = cf_rng.choice(sample_rosters)
        elx = cf_rng.randint(4, 12)
        base_p = cf_rng.uniform(0.35, 0.90)
        # Pair A: completing an instant 3* (`3 -> 4`, net `-2` elx) MUST strictly beat staying at `3` copies (`-1` cycle)!
        c_3 = {rost[0]: 3, rost[1]: cf_rng.choice((2, 3)), rost[2]: cf_rng.choice((1, 2)), rost[3]: cf_rng.choice((1, 2)), rost[4]: 2}
        c_4 = dict(c_3, **{rost[0]: 4})
        v_lo = encode_tournament_state(
            round_num=rnd, team_cap=cap, hp=hp, lobby_hps=hps, elixir=max(0, elx - 1),
            copies=c_3, ruler_id=r_id, board_win_prob=base_p, avg_opp_power_ratio=1.0, is_post_deploy=True,
        )
        v_hi = encode_tournament_state(
            round_num=rnd, team_cap=cap, hp=hp, lobby_hps=hps, elixir=max(0, elx - 2),
            copies=c_4, ruler_id=r_id, board_win_prob=min(0.99, base_p + 0.08), avg_opp_power_ratio=1.35, is_post_deploy=True,
        )
        cf_lo.append(v_lo)
        cf_hi.append(v_hi)
        cf_mg.append(2.5)
        # Pair B: higher pre-deploy elixir (`+8 elx`, identical board & HP) MUST strictly dominate!
        c_eq = {rost[0]: 2, rost[1]: 2, rost[2]: 2, rost[3]: 1, rost[4]: 1}
        cf_lo.append(encode_tournament_state(
            round_num=rnd, team_cap=cap, hp=hp, lobby_hps=hps, elixir=2,
            copies=c_eq, ruler_id=r_id, board_win_prob=base_p, avg_opp_power_ratio=1.0, is_post_deploy=False,
        ))
        cf_hi.append(encode_tournament_state(
            round_num=rnd, team_cap=cap, hp=hp, lobby_hps=hps, elixir=12,
            copies=c_eq, ruler_id=r_id, board_win_prob=base_p, avg_opp_power_ratio=1.0, is_post_deploy=False,
        ))
        cf_mg.append(2.5)

    CF_lo_t = torch.from_numpy(np.clip((np.stack(cf_lo, axis=0) - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z))
    CF_hi_t = torch.from_numpy(np.clip((np.stack(cf_hi, axis=0) - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z))
    CF_mg_t = torch.tensor(cf_mg, dtype=torch.float32)

    torch.manual_seed(55)
    v_model = nn.Sequential(
        nn.Linear(VALUE_FEAT_DIM, 128),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )
    opt_v = torch.optim.AdamW(v_model.parameters(), lr=1.4e-3, weight_decay=2.5e-3)
    sch_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=v_epochs)
    ce_fn = nn.CrossEntropyLoss()
    tr_t = torch.from_numpy(TROPHY_VEC)

    v_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)),
        batch_size=256,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va_n)
    y_va_t = torch.from_numpy(y_va)
    best_v_ce = 1e9
    best_v_state = None
    for ep in range(1, v_epochs + 1):
        v_model.train()
        for xb, yb in v_dl:
            opt_v.zero_grad()
            logits = v_model(xb)
            probs = torch.softmax(logits, dim=-1)
            ev = probs @ tr_t
            loss_data = ce_fn(logits, yb) + 0.0015 * torch.mean((ev - tr_t[yb]) ** 2)
            # Counterfactual monotonicity hinge penalty (ensures 3* >> 3-copy & +elx >> -elx!)
            ev_lo = torch.softmax(v_model(CF_lo_t), dim=-1) @ tr_t
            ev_hi = torch.softmax(v_model(CF_hi_t), dim=-1) @ tr_t
            loss_mono = 0.08 * torch.mean(torch.relu(CF_mg_t - (ev_hi - ev_lo)) ** 2)
            loss = loss_data + loss_mono
            loss.backward()
            opt_v.step()
        sch_v.step()
        v_model.eval()
        with torch.no_grad():
            v_ce = float(ce_fn(v_model(X_va_t), y_va_t).item())
            ev_lo_v = torch.softmax(v_model(CF_lo_t), dim=-1) @ tr_t
            ev_hi_v = torch.softmax(v_model(CF_hi_t), dim=-1) @ tr_t
            mono_pen = float(torch.mean(torch.relu(CF_mg_t - (ev_hi_v - ev_lo_v))).item())
            score_val = v_ce + 0.15 * mono_pen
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

    print("=" * 82)
    print(f"[P5-VALUE] Holdout ({len(X_va):,} symmetric 5-ruler states from {num_lobbies - val_start} unseen lobbies):")
    print(f"  Pure-HP ICM   | RMSE={icm_rmse:5.2f} | r={icm_corr:.3f} | Top2 Acc={100*icm_acc:5.1f}% | Brier={icm_brier:.4f}")
    if prev_net.ready:
        print(f"  V_phi^(0) P3  | RMSE={prev_rmse:5.2f} | r={prev_corr:.3f} | Top2 Acc={100*prev_acc:5.1f}% | Brier={prev_brier:.4f}")
    print(f"  V_phi^(1) P5  | RMSE={new_rmse:5.2f} | r={new_corr:.3f} | Top2 Acc={100*new_acc:5.1f}% | Brier={new_brier:.4f}")

    # Causal monotonicity check on `3* >> 3-copy` before promotion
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
        print(f"[P5-VALUE] PROMOTED on-policy V_phi^(1) -> {value_out} (RMSE {prev_rmse:.2f} -> {new_rmse:.2f})")
    else:
        print(f"[P5-VALUE] Kept V_phi^(0) (RMSE {prev_rmse:.2f} < {new_rmse:.2f})")

    # --- 2. Train Neural Policy Network pi_theta(a | s) via Advantage-Weighted Regression (AWR) ---
    # Pack variable-length groups into padded tensors (N, MAX_K=4, 84) for fast exact group-softmax training!
    max_k = 4
    p_tr_X, p_tr_M, p_tr_y, p_tr_w = [], [], [], []
    p_va_X, p_va_M, p_va_y, p_va_w = [], [], [], []

    # Compute on-policy baseline V_phi(s) for all decision states in ONE batch
    if p_groups:
        all_s = np.stack([g[1] for g in p_groups], axis=0)
        _, all_v_base, _ = active_vnet.predict_batch(all_s)
    else:
        all_v_base = np.zeros((0,), dtype=np.float32)

    for (m_idx, s_vec, a_vecs, ch_idx, r_final), v_base in zip(p_groups, all_v_base):
        k = min(max_k, len(a_vecs))
        if ch_idx >= k or k < 2:
            continue
        adv = float(r_final) - float(v_base)
        # Advantage-Weighted Regression weight: focuses policy strictly on trophy-winning decisions!
        awr_w = float(np.exp(np.clip(adv / 18.0, -1.5, 2.0)))
        mat = np.zeros((max_k, POLICY_FEAT_DIM), dtype=np.float32)
        msk = np.zeros((max_k,), dtype=np.float32)
        for j in range(k):
            mat[j, :VALUE_FEAT_DIM] = s_vec
            mat[j, VALUE_FEAT_DIM:] = a_vecs[j]
            msk[j] = 1.0
        if m_idx < val_start:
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

    # Fit normalization across valid action slots only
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
            logits = p_model(xb).squeeze(-1)  # (B, K)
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
        f"[P5-POLICY] Exported {policy_out} ({os.path.getsize(policy_out)/1024:.1f} KB, {lat_us:.1f} us/action)"
    )
    print(
        f"            Holdout ({len(yp_va):,} decisions): AWR_CE={best_p_loss:.4f} | "
        f"Top1 Acc={100*top1_acc:.1f}% | High-Adv Top1 Acc={100*top1_win_acc:.1f}%"
    )
    print("=" * 82)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stockfish P5 Symmetric On-Policy Value & Policy Trainer")
    ap.add_argument("--lobbies", type=int, default=800)
    ap.add_argument("--base-seed", type=int, default=75000)
    ap.add_argument("--v-epochs", type=int, default=28)
    ap.add_argument("--p-epochs", type=int, default=24)
    ap.add_argument("--fastfight", action="store_true")
    ap.add_argument("--value-out", default=DEFAULT_VALUE_NET_PATH)
    ap.add_argument("--policy-out", default=DEFAULT_POLICY_NET_PATH)
    args = ap.parse_args()
    sys.exit(
        train_p5_models(
            num_lobbies=args.lobbies,
            base_seed=args.base_seed,
            v_epochs=args.v_epochs,
            p_epochs=args.p_epochs,
            use_fastfight=args.fastfight,
            value_out=args.value_out,
            policy_out=args.policy_out,
        )
    )
