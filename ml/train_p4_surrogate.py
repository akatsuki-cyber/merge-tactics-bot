"""
Train the sub-millisecond Neural Combat Surrogate (`models/combat_surrogate.npz`)
on real Season 12 battles generated directly by `sim/tournament_lab.py`.

Zero PyTorch dependency: uses fast vectorized NumPy mini-batch AdamW with GELU
hidden layers (`120 -> 128 -> 64 -> 2`), symmetry augmentation `(A,B)` + `(B,A)`,
and extracts an 8-prototype meta opponent bank per round (R1..R8) for instant
single-board strength evaluation during Expectimax tree search!

Usage:
    python ml/train_p4_surrogate.py --lobbies 1200 --epochs 28
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.strategy_weights import ACTIVE_WEIGHTS, BASELINE_WEIGHTS
from core.combat_surrogate import (
    DEFAULT_SURROGATE_PATH,
    MATCHUP_FEAT_DIM,
    NeuralCombatSurrogate,
    TEAM_FEAT_DIM,
    build_matchup_features,
    encode_team,
)
from core.turn_search import TurnSearchPlanner
from sim.tournament_lab import (
    STARTING_TROOPS,
    SharedPool,
    SimPlayer,
    _grant_round_income,
    _run_deploy_turn,
    _seed_for,
    _select_opponents,
    simulate_battle,
)


def _collect_chunk(args):
    """Simulate a slice of 4-player lobbies and record `(emb_a, emb_b, y_win, y_margin, round)`."""
    start_seed, count = args
    emb_a_list = []
    emb_b_list = []
    y_win_list = []
    y_margin_list = []
    round_list = []

    for seed in range(start_seed, start_seed + count):
        shop_rng = random.Random(_seed_for(seed, 0x510F))
        pairing_rng = random.Random(_seed_for(seed, 0xA1A1))
        starter_rng = random.Random(_seed_for(seed, 0x57A7))
        opponents = _select_opponents(seed, BASELINE_WEIGHTS, None)
        q_rngs = [random.Random(_seed_for(seed, 0x0E57, i)) for i in range(4)]
        pool = SharedPool(shop_rng)

        cand = SimPlayer(
            0,
            "Candidate_RK",
            "royale_king",
            TurnSearchPlanner(None, None, ruler_id="royale_king", weights=ACTIVE_WEIGHTS),
            elixir=5,
        )
        players = [cand] + [
            SimPlayer(
                seat,
                prof.name,
                prof.ruler_type,
                TurnSearchPlanner(
                    None,
                    None,
                    ruler_id="standard" if prof.ruler_type in ("barbarian_king", "empress") else "royale_king",
                    weights=prof.weights,
                ),
                elixir=5,
            )
            for seat, prof in enumerate(opponents, start=1)
        ]

        for p in players:
            st = starter_rng.choice(STARTING_TROOPS)
            pool.take(st)
            p.units[st] = 1
            p.shop = pool.draw_shop(p.unlocked_personal)

        round_num = 1
        while sum(1 for p in players if p.alive) > 1 and round_num <= 12:
            alive = [p for p in players if p.alive]
            for p in alive:
                if round_num > 1:
                    p.state.next_round()
                    _grant_round_income(p)
                _run_deploy_turn(p, pool, q_rngs[p.seat])

            pairing_rng.shuffle(alive)
            pairings = []
            for i in range(0, len(alive) - 1, 2):
                pairings.append((alive[i], alive[i + 1], False))
            if len(alive) % 2 == 1:
                pairings.append((alive[-1], pairing_rng.choice(alive[:-1]), True))

            for pidx, (pa, pb, pb_ghost) in enumerate(pairings):
                fa = pa.select_field()
                fb = pb.select_field()
                ea = encode_team(
                    fa,
                    ruler_type=pa.ruler_type,
                    rounds_lost=pa.rounds_lost,
                    extra_traits=pa.mods["extra_traits"],
                    num_equipments=len(pa.mods["equipments"]),
                    num_dummies=pa.mods["num_dummies"],
                    undead_kos=pa.mods["undead_kos"],
                )
                eb = encode_team(
                    fb,
                    ruler_type=pb.ruler_type,
                    rounds_lost=pb.rounds_lost,
                    extra_traits=pb.mods["extra_traits"],
                    num_equipments=len(pb.mods["equipments"]),
                    num_dummies=pb.mods["num_dummies"],
                    undead_kos=pb.mods["undead_kos"],
                )
                winner, surv, gob_a, gob_b, kos_a, kos_b = simulate_battle(
                    fa, pa.mods, pa.ruler_type, pa.rounds_lost,
                    fb, pb.mods, pb.ruler_type, pb.rounds_lost,
                    random.Random(_seed_for(seed, 0xBA771E, round_num, pidx)),
                )
                if winner != "draw":
                    win_a = 1.0 if winner == "A" else 0.0
                    margin_a = float(surv) if winner == "A" else -float(surv)
                    emb_a_list.append(ea)
                    emb_b_list.append(eb)
                    y_win_list.append(win_a)
                    y_margin_list.append(margin_a)
                    round_list.append(round_num)

                pa.elixir += gob_a
                pa.mods["undead_kos"] += kos_a
                if not pb_ghost:
                    pb.elixir += gob_b
                    pb.mods["undead_kos"] += kos_b
                if winner == "A":
                    if not pb_ghost:
                        pb.rounds_lost += 1
                        dmg = min(6, 1 + surv)
                        if pb.state.current_hp - dmg <= 0:
                            pb.alive = False
                            pb.state.current_hp = 0
                            for un, uc in pb.units.items():
                                pool.release(un, uc)
                        else:
                            pb.state.current_hp -= dmg
                            if pb.ruler_type == "royale_king":
                                pb.elixir += random.Random(
                                    _seed_for(seed, 0xC0FF, round_num, pb.seat)
                                ).randint(4, 8)
                elif winner == "B":
                    pa.rounds_lost += 1
                    dmg = min(6, 1 + surv)
                    if pa.state.current_hp - dmg <= 0:
                        pa.alive = False
                        pa.state.current_hp = 0
                        for un, uc in pa.units.items():
                            pool.release(un, uc)
                    else:
                        pa.state.current_hp -= dmg
                        if pa.ruler_type == "royale_king":
                            pa.elixir += random.Random(
                                _seed_for(seed, 0xC0FF, round_num, pa.seat)
                            ).randint(4, 8)
            round_num += 1

    return (
        np.asarray(emb_a_list, dtype=np.float32),
        np.asarray(emb_b_list, dtype=np.float32),
        np.asarray(y_win_list, dtype=np.float32),
        np.asarray(y_margin_list, dtype=np.float32),
        np.asarray(round_list, dtype=np.int32),
    )


def _gelu_and_grad(x):
    c = 0.7978845608
    inner = c * (x + 0.044715 * x * x * x)
    th = np.tanh(inner)
    y = 0.5 * x * (1.0 + th)
    sech2 = 1.0 - th * th
    dy = 0.5 * (1.0 + th) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x)
    return y, dy


def _kmeans_prototypes(vecs, k=8, seed=42, return_weights=False):
    """Select `k` real discrete exemplar opponent boards (k-medoids snapped from k-means++).

    Unlike raw Euclidean k-means centroids (which average sparse discrete boards into
    non-physical dense fractional vectors off the training manifold), snapping each
    cluster to its nearest real exemplar guarantees every prototype is a genuine
    valid board, paired with its empirical cluster frequency weight.
    """
    n = vecs.shape[0]
    if n <= k:
        w = np.full(n, 1.0 / max(1, n), dtype=np.float32)
        return (vecs.copy().astype(np.float32), w) if return_weights else vecs.copy().astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(0, n))]
    for _ in range(1, k):
        centers = vecs[idx]
        d2 = np.min(((vecs[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1), axis=1)
        probs = d2 / max(1e-12, float(d2.sum()))
        idx.append(int(rng.choice(n, p=probs)))
    centers = vecs[idx].copy()
    assign = np.zeros(n, dtype=np.int64)
    for _ in range(12):
        d2 = ((vecs[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        assign = np.argmin(d2, axis=1)
        for j in range(k):
            mask = assign == j
            if np.any(mask):
                centers[j] = vecs[mask].mean(axis=0)
    # Snap each cluster center to its nearest real discrete exemplar board (on-manifold medoid)
    medoids = np.empty_like(centers, dtype=np.float32)
    weights = np.zeros(k, dtype=np.float32)
    for j in range(k):
        mask = assign == j
        if np.any(mask):
            members = vecs[mask]
            best_i = int(np.argmin(((members - centers[j]) ** 2).sum(axis=1)))
            medoids[j] = members[best_i]
            weights[j] = float(members.shape[0])
        else:
            best_i = int(np.argmin(((vecs - centers[j]) ** 2).sum(axis=1)))
            medoids[j] = vecs[best_i]
            weights[j] = 1.0
    weights /= max(1e-12, float(weights.sum()))
    return (medoids, weights) if return_weights else medoids


def train_surrogate(
    lobbies=1200,
    start_seed=10000,
    epochs=28,
    h1=128,
    h2=64,
    batch_size=512,
    lr=2.5e-3,
    weight_decay=1e-4,
    out_path=DEFAULT_SURROGATE_PATH,
):
    t0 = time.perf_counter()
    workers = min(4, max(1, os.cpu_count() or 2))
    chunk = max(25, lobbies // (workers * 2))
    tasks = []
    cur = start_seed
    rem = lobbies
    while rem > 0:
        n = min(chunk, rem)
        tasks.append((cur, n))
        cur += n
        rem -= n

    print(f"[P4] Generating battles from {lobbies} lobbies on {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_collect_chunk, tasks))

    ea = np.concatenate([p[0] for p in parts], axis=0)
    eb = np.concatenate([p[1] for p in parts], axis=0)
    yw = np.concatenate([p[2] for p in parts], axis=0)
    ym = np.concatenate([p[3] for p in parts], axis=0)
    rnd = np.concatenate([p[4] for p in parts], axis=0)
    n_raw = len(yw)
    print(f"[P4] Collected {n_raw:,} unique battles in {time.perf_counter()-t0:.1f}s")

    # Train/val split BEFORE symmetry augmentation (zero leakage between (A,B) and (B,A)!)
    rng = np.random.default_rng(12345)
    perm = rng.permutation(n_raw)
    split = int(n_raw * 0.85)
    tr_idx, va_idx = perm[:split], perm[split:]

    # Build round-indexed meta opponent bank from training set (real discrete medoids + weights!)
    meta_bank = {}
    meta_weights = {}
    for r in range(1, 9):
        mask = rnd[tr_idx] == r
        if np.sum(mask) >= 16:
            pool_r = np.concatenate([ea[tr_idx][mask], eb[tr_idx][mask]], axis=0)
            meds, mw = _kmeans_prototypes(pool_r, k=8, seed=100 + r, return_weights=True)
            meta_bank[r] = meds
            meta_weights[r] = mw

    # Symmetry augmentation on training set: add both (A, B, y) and (B, A, 1-y)
    X_tr = np.concatenate(
        [
            build_matchup_features(ea[tr_idx], eb[tr_idx]),
            build_matchup_features(eb[tr_idx], ea[tr_idx]),
        ],
        axis=0,
    )
    yw_tr = np.concatenate([yw[tr_idx], 1.0 - yw[tr_idx]], axis=0)
    ym_tr = np.concatenate([ym[tr_idx], -ym[tr_idx]], axis=0)

    x_mean = X_tr.mean(axis=0).astype(np.float32)
    x_std = np.maximum(X_tr.std(axis=0), 1e-3).astype(np.float32)
    X_tr_n = ((X_tr - x_mean) / x_std).astype(np.float32)

    ea_va, eb_va = ea[va_idx], eb[va_idx]
    yw_va, ym_va = yw[va_idx], ym[va_idx]

    # Xavier/He initialization for (120 -> h1 -> h2 -> 2)
    W1 = (rng.standard_normal((MATCHUP_FEAT_DIM, h1)) * np.sqrt(2.0 / MATCHUP_FEAT_DIM)).astype(np.float32)
    b1 = np.zeros(h1, dtype=np.float32)
    W2 = (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32)
    b2 = np.zeros(h2, dtype=np.float32)
    W3 = (rng.standard_normal((h2, 2)) * np.sqrt(1.0 / h2)).astype(np.float32)
    b3 = np.zeros(2, dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    step = 0
    n_tr = X_tr_n.shape[0]
    best_brier = 999.0
    best_acc = 0.0
    best_weights = None

    print(f"[P4] Training MLP ({MATCHUP_FEAT_DIM}->{h1}->{h2}->2) on {n_tr:,} symmetric samples...")
    t_tr = time.perf_counter()
    for ep in range(1, epochs + 1):
        # Cosine LR decay
        lr_cur = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(1, epochs))))
        order = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = order[start : start + batch_size]
            xb = X_tr_n[idx]
            ywb = yw_tr[idx]
            ymb = ym_tr[idx]
            bs = float(len(idx))

            # Forward
            z1 = xb @ W1 + b1
            a1, da1 = _gelu_and_grad(z1)
            z2 = a1 @ W2 + b2
            a2, da2 = _gelu_and_grad(z2)
            out = a2 @ W3 + b3

            logits = np.clip(out[:, 0], -20.0, 20.0)
            p_win = 1.0 / (1.0 + np.exp(-logits))
            pred_m = out[:, 1]

            # Joint loss: BCE(win) + 0.08 * Huber/MSE(margin)
            d_out = np.empty_like(out)
            d_out[:, 0] = (p_win - ywb) / bs
            d_out[:, 1] = 0.08 * np.clip(pred_m - ymb, -2.5, 2.5) / bs

            # Backprop
            gW3 = a2.T @ d_out + weight_decay * W3
            gb3 = d_out.sum(axis=0)
            da2_loss = (d_out @ W3.T) * da2
            gW2 = a1.T @ da2_loss + weight_decay * W2
            gb2 = da2_loss.sum(axis=0)
            da1_loss = (da2_loss @ W2.T) * da1
            gW1 = xb.T @ da1_loss + weight_decay * W1
            gb1 = da1_loss.sum(axis=0)

            step += 1
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            bc1 = 1.0 - 0.9 ** step
            bc2 = 1.0 - 0.999 ** step
            for i, (p, g) in enumerate(zip(params, grads)):
                m_adam[i] = 0.9 * m_adam[i] + 0.1 * g
                v_adam[i] = 0.999 * v_adam[i] + 0.001 * (g * g)
                p -= lr_cur * (m_adam[i] / bc1) / (np.sqrt(v_adam[i] / bc2) + 1e-8)

        # Holdout validation (symmetrized)
        surr = NeuralCombatSurrogate(weights_path=None)
        surr.W1, surr.b1, surr.W2, surr.b2, surr.W3, surr.b3 = W1, b1, W2, b2, W3, b3
        surr.x_mean, surr.x_std = x_mean, x_std
        surr.ready = True
        p_va, m_va = surr.predict_batch(ea_va, eb_va)
        acc = float(((p_va >= 0.5).astype(np.float32) == yw_va).mean())
        brier = float(((p_va - yw_va) ** 2).mean())
        mae_m = float(np.abs(m_va - ym_va).mean())
        if brier < best_brier:
            best_brier = brier
            best_acc = acc
            best_weights = [p.copy() for p in params]
        if ep % 4 == 0 or ep == epochs:
            print(
                f"  epoch {ep:2d}/{epochs} | val_acc={acc*100:.2f}% (best={best_acc*100:.2f}%) "
                f"| brier={brier:.4f} (best={best_brier:.4f}) | margin_MAE={mae_m:.3f}"
            )

    surr = NeuralCombatSurrogate(weights_path=None)
    surr.W1, surr.b1, surr.W2, surr.b2, surr.W3, surr.b3 = best_weights
    surr.x_mean, surr.x_std = x_mean, x_std
    surr.meta_bank = meta_bank
    surr.meta_weights = meta_weights
    surr.ready = True
    surr.save(out_path)

    # Benchmark inference speed & symmetry bias
    p_ab, _ = surr.predict_batch(ea_va[:500], eb_va[:500])
    p_ba, _ = surr.predict_batch(eb_va[:500], ea_va[:500])
    sym_err = float(np.max(np.abs((p_ab + p_ba) - 1.0)))

    t_b0 = time.perf_counter()
    for _ in range(200):
        surr.evaluate_boards_vs_meta(ea_va[:16], round_num=4)
    dt_batch16 = (time.perf_counter() - t_b0) * 1000.0 / 200.0

    t_b1 = time.perf_counter()
    for _ in range(1000):
        surr.predict_duel(ea_va[0], eb_va[0])
    dt_single = (time.perf_counter() - t_b1) * 1000.0 / 1000.0

    size_kb = os.path.getsize(out_path) / 1024.0
    print("=" * 72)
    print(f"[OK] Saved {out_path} ({size_kb:.1f} KB) in {time.perf_counter()-t_tr:.1f}s")
    print(f"     Holdout W/L accuracy : {best_acc*100:.2f}% (n={len(yw_va):,} unseen duels)")
    print(f"     Max symmetry bias    : {sym_err:.2e} (exact 0.0)")
    print(f"     Latency (1 duel)     : {dt_single:.3f} ms")
    print(f"     Latency (16 boards vs 8 meta = 128 duels): {dt_batch16:.3f} ms")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Train P4 Neural Combat Surrogate")
    parser.add_argument("--lobbies", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--h1", type=int, default=160)
    parser.add_argument("--h2", type=int, default=80)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--out", default=DEFAULT_SURROGATE_PATH)
    args = parser.parse_args()
    train_surrogate(
        lobbies=args.lobbies,
        epochs=args.epochs,
        h1=args.h1,
        h2=args.h2,
        weight_decay=args.weight_decay,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
