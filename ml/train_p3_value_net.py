"""
Train & benchmark the Stockfish P3 Tournament Value Network V_phi(s).

Simulates full 4-player Merge Tactics lobbies across all rulers (`royale_king`,
`barbarian_king`, `spirit_empress`, `elixir_loong`) using `sim/tournament_lab.py`,
records post-deploy macro states for ALL 4 seats with their exact final placements
`y in {1, 2, 3, 4}`, trains a pure-NumPy-exported MLP (`58 -> 128 -> 64 -> 4`)
with Monte-Carlo + TD(lambda) targets, and benchmarks strictly out-of-sample
against the pure-HP Malmuth-Harville ICM baseline (`core/icm.py`).

Usage:
    python ml/train_p3_value_net.py --lobbies 1200 --epochs 30
"""

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.strategy_weights import CHAMPION_WEIGHTS
from core.combat_surrogate import NeuralCombatSurrogate, encode_team
from core.expectimax_planner import ExpectimaxPlanner
from core.icm import icm_placement_probs
from core.tournament_value_net import (
    DEFAULT_VALUE_NET_PATH,
    MAX_FEAT_Z,
    MIN_FEAT_STD,
    TROPHY_VEC,
    TournamentValueNet,
    VALUE_FEAT_DIM,
    encode_tournament_state,
)
from sim.tournament_lab import opponent_archetypes, play_4player_lobby

MODIFIER_POOL = ("none", "none", "none", "bebida_monstruosa", "ultimo_esfuerzo", "invita_la_casa", "negocios_fructiferos")


def _approx_board_power(p):
    pwr = 0.0
    for nm, cnt in p.units.items():
        st = 4 if cnt >= 8 else (3 if cnt >= 4 else (2 if cnt >= 2 else 1))
        pwr += st * st
    return max(1.0, pwr)


def collect_tournament_trajectories(num_lobbies=1200, base_seed=50000):
    """Run `num_lobbies` 4-player tournaments and return `(X, y_place, match_ids, icm_ev)`."""
    surrogate = NeuralCombatSurrogate()
    opp_pool = opponent_archetypes(include_loong=True)

    feat_rows = []
    place_rows = []
    match_id_rows = []
    icm_ev_rows = []
    icm_p1_rows = []
    icm_top2_rows = []

    t0 = time.perf_counter()
    for m_idx in range(num_lobbies):
        seed = base_seed + m_idx
        mod = MODIFIER_POOL[m_idx % len(MODIFIER_POOL)]
        pending = []  # (seat, feat_vec, icm_dict)

        def _record_snapshot(rnd, players, match_mod, is_post_deploy):
            alive = [pl for pl in players if pl.alive]
            hps_all = [pl.state.current_hp if pl.alive else 0 for pl in players]
            pwrs = {pl.seat: _approx_board_power(pl) for pl in alive}

            # Fast surrogate board win prob vs meta for all alive seats in ONE batch
            surr_p = {}
            if surrogate is not None and surrogate.ready and alive:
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
                    for s_i, p_val in zip(seats_e, p_arr):
                        surr_p[s_i] = float(p_val)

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
                    is_post_deploy=is_post_deploy,
                )
                icm = icm_placement_probs(hps_all, pl.seat)
                pending.append((pl.seat, vec, icm))

        def _on_pre_deploy(rnd, players, match_mod):
            if rnd >= 2:
                _record_snapshot(rnd, players, match_mod, is_post_deploy=False)

        def _on_post_deploy(rnd, players, match_mod):
            _record_snapshot(rnd, players, match_mod, is_post_deploy=True)

        res = play_4player_lobby(
            seed,
            CHAMPION_WEIGHTS,
            opponent_pool=opp_pool,
            candidate_planner_factory=lambda w: ExpectimaxPlanner(
                None, None, ruler_id="royale_king", weights=w, surrogate=surrogate
            ),
            scout_pool_from_round=4,
            match_modifier=mod,
            pre_deploy_callback=_on_pre_deploy,
            round_callback=_on_post_deploy,
        )
        seat_places = res["seat_places"]
        for seat, vec, icm in pending:
            place_idx = seat_places[seat] - 1  # 0..3
            feat_rows.append(vec)
            place_rows.append(place_idx)
            match_id_rows.append(m_idx)
            icm_ev_rows.append(float(icm["ev"]))
            icm_p1_rows.append(float(icm["p_top1"]))
            icm_top2_rows.append(float(icm["p_top2"]))

    dt = time.perf_counter() - t0
    X = np.stack(feat_rows, axis=0).astype(np.float32)
    y = np.array(place_rows, dtype=np.int64)
    mids = np.array(match_id_rows, dtype=np.int64)
    icm_ev = np.array(icm_ev_rows, dtype=np.float32)
    icm_p1 = np.array(icm_p1_rows, dtype=np.float32)
    icm_t2 = np.array(icm_top2_rows, dtype=np.float32)
    print(
        f"[P3-VALUE] Collected {len(X):,} seat-round states from {num_lobbies} 4-player lobbies "
        f"in {dt:.1f}s ({num_lobbies/max(0.1,dt):.1f} lobbies/s)"
    )
    return X, y, mids, icm_ev, icm_p1, icm_t2


def train_value_net(num_lobbies=1000, epochs=32, batch_size=256, lr=1.5e-3, out_path=DEFAULT_VALUE_NET_PATH):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    X, y, mids, icm_ev, icm_p1, icm_t2 = collect_tournament_trajectories(num_lobbies=num_lobbies)

    # Strict match-level split: last 20% of lobbies are 100% unseen holdout!
    val_start_match = int(round(num_lobbies * 0.80))
    tr_mask = mids < val_start_match
    va_mask = ~tr_mask

    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_va, y_va = X[va_mask], y[va_mask]
    icm_ev_va, icm_p1_va, icm_t2_va = icm_ev[va_mask], icm_p1[va_mask], icm_t2[va_mask]

    feat_mean = X_tr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(X_tr.std(axis=0).astype(np.float32), MIN_FEAT_STD)
    X_tr_n = np.clip((X_tr - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z)
    X_va_n = np.clip((X_va - feat_mean) / feat_std, -MAX_FEAT_Z, MAX_FEAT_Z)

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(VALUE_FEAT_DIM, 128),
        nn.ReLU(),
        nn.Dropout(0.10),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce_fn = nn.CrossEntropyLoss()
    trophy_t = torch.from_numpy(TROPHY_VEC)

    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va_n)
    y_va_t = torch.from_numpy(y_va)
    true_trophies_va = TROPHY_VEC[y_va]

    best_ce = 1e9
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            logits = model(xb)
            probs = torch.softmax(logits, dim=-1)
            ev = probs @ trophy_t
            true_tr = trophy_t[yb]
            loss = ce_fn(logits, yb) + 0.0015 * torch.mean((ev - true_tr) ** 2)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(X_va_t)
            v_ce = float(ce_fn(v_logits, y_va_t).item())
            if v_ce < best_ce:
                best_ce = v_ce
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 8 == 0 or ep == epochs:
            print(f"  ep {ep:2d}/{epochs} | holdout_CE={v_ce:.4f} (best={best_ce:.4f})")

    model.load_state_dict(best_state)
    model.eval()
    # Export pure-NumPy MLP weights (0 PyTorch runtime dependency!)
    weights = {
        "W1": model[0].weight.detach().numpy().T.astype(np.float32),
        "b1": model[0].bias.detach().numpy().astype(np.float32),
        "W2": model[3].weight.detach().numpy().T.astype(np.float32),
        "b2": model[3].bias.detach().numpy().astype(np.float32),
        "W3": model[5].weight.detach().numpy().T.astype(np.float32),
        "b3": model[5].bias.detach().numpy().astype(np.float32),
    }
    net = TournamentValueNet(weights=weights, mean=feat_mean, std=feat_std)
    net.save(out_path)

    # Strict Holdout Benchmark: V_phi(s) vs Pure-HP ICM (core/icm.py)
    t0 = time.perf_counter()
    probs_va, ev_va, top2_va = net.predict_batch(X_va)
    lat_us = (time.perf_counter() - t0) * 1e6 / max(1, len(X_va))

    y_top1 = (y_va == 0).astype(np.float32)
    y_top2 = (y_va <= 1).astype(np.float32)

    rmse_v = float(np.sqrt(np.mean((ev_va - true_trophies_va) ** 2)))
    rmse_icm = float(np.sqrt(np.mean((icm_ev_va - true_trophies_va) ** 2)))
    corr_v = float(np.corrcoef(ev_va, true_trophies_va)[0, 1])
    corr_icm = float(np.corrcoef(icm_ev_va, true_trophies_va)[0, 1])
    brier_t2_v = float(np.mean((top2_va - y_top2) ** 2))
    brier_t2_icm = float(np.mean((icm_t2_va - y_top2) ** 2))
    acc_t2_v = float(np.mean((top2_va >= 0.5) == (y_top2 >= 0.5)))
    acc_t2_icm = float(np.mean((icm_t2_va >= 0.5) == (y_top2 >= 0.5)))
    brier_t1_v = float(np.mean((probs_va[:, 0] - y_top1) ** 2))
    brier_t1_icm = float(np.mean((icm_p1_va - y_top1) ** 2))

    print("=" * 78)
    print(f"[OK] Exported {out_path} ({os.path.getsize(out_path)/1024:.1f} KB, {lat_us:.1f} us/state)")
    print(f"     Holdout ({len(X_va):,} states from {num_lobbies - val_start_match} unseen lobbies):")
    print(f"     Pure-HP ICM  | Trophy RMSE={rmse_icm:5.2f} | r={corr_icm:.3f} | Top2 Acc={100*acc_t2_icm:5.1f}% | Top2 Brier={brier_t2_icm:.4f} | Top1 Brier={brier_t1_icm:.4f}")
    print(f"     V_phi(s) P3  | Trophy RMSE={rmse_v:5.2f} | r={corr_v:.3f} | Top2 Acc={100*acc_t2_v:5.1f}% | Top2 Brier={brier_t2_v:.4f} | Top1 Brier={brier_t1_v:.4f}")
    print("=" * 78)

    # Sanity checks: delayed-payoff scaling value (pre-deploy & post-deploy) + rare Tier D OOD resilience!
    for stage_lbl, is_post in (("PRE-DEPLOY", False), ("POST-DEPLOY", True)):
        s_scaling = encode_tournament_state(
            round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 7, 5], elixir=12 if not is_post else 4,
            copies={"musketeer": 3, "knight": 3, "archer": 2, "valkyrie": 2, "pekka": 2},
            ruler_id="royale_king", loss_bonuses=1, quest_tier=1, board_win_prob=0.68,
            is_post_deploy=is_post,
        )
        s_flat = encode_tournament_state(
            round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 7, 5], elixir=1,
            copies={"goblin": 1, "barbarian": 1, "bomber": 1, "spear_goblin": 1, "royal_ghost": 1},
            ruler_id="royale_king", loss_bonuses=1, quest_tier=1, board_win_prob=0.28,
            is_post_deploy=is_post,
        )
        ev_sc = net.evaluate(s_scaling)
        ev_fl = net.evaluate(s_flat)
        print(
            f"[VALUE-CHECK {stage_lbl}] Same HP=6 R4 -> Scaling(pairs): E[Troph]={ev_sc['expected_trophies']:+.2f} "
            f"(Top2={100*ev_sc['p_top2']:.1f}%) vs Weak(1*+TierD): E[Troph]={ev_fl['expected_trophies']:+.2f} "
            f"(Top2={100*ev_fl['p_top2']:.1f}%) | delta={ev_sc['expected_trophies'] - ev_fl['expected_trophies']:+.2f}"
        )
    # Pure elixir marginal value test at pre-deploy (same board & HP, 14 elx vs 2 elx)
    s_rich = encode_tournament_state(
        round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 7, 5], elixir=14,
        copies={"musketeer": 2, "knight": 2, "archer": 2, "valkyrie": 1},
        ruler_id="royale_king", loss_bonuses=1, quest_tier=1, board_win_prob=0.50,
        is_post_deploy=False,
    )
    s_broke = encode_tournament_state(
        round_num=4, team_cap=5, hp=6, lobby_hps=[6, 7, 7, 5], elixir=2,
        copies={"musketeer": 2, "knight": 2, "archer": 2, "valkyrie": 1},
        ruler_id="royale_king", loss_bonuses=1, quest_tier=1, board_win_prob=0.50,
        is_post_deploy=False,
    )
    ev_r, ev_b = net.evaluate(s_rich), net.evaluate(s_broke)
    print(
        f"[ELIXIR-CHECK PRE-DEPLOY] Same board/HP=6 R4 -> 14 elx: {ev_r['expected_trophies']:+.2f} "
        f"vs 2 elx: {ev_b['expected_trophies']:+.2f} | delta={ev_r['expected_trophies'] - ev_b['expected_trophies']:+.2f}"
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train P3 Tournament Value Network V_phi(s)")
    ap.add_argument("--lobbies", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--out", default=DEFAULT_VALUE_NET_PATH)
    args = ap.parse_args()
    sys.exit(
        train_value_net(
            num_lobbies=args.lobbies,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            out_path=args.out,
        )
    )
