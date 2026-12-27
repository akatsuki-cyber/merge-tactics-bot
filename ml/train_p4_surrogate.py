"""
Train the sub-millisecond Neural Combat Surrogate (`models/combat_surrogate.npz`)
on Season 12 v2 Rust FastFight battles (`sim/bin/fastfight.exe` with `ABILITY_TIME`
active), all S12 combat modifiers, multi-ruler Tournament Lab rosters, AND real
human Field boards (`dev` split of `data/reference/field_s12.json`).

Zero PyTorch runtime dependency: trains a symmetry-guaranteed 2-layer GELU MLP
(`207 -> H1 -> H2 -> 2`) via vectorized NumPy mini-batch AdamW with multi-seed
soft targets and extracts an on-manifold k-medoids meta opponent bank per round
(R1..R8) blending v2 Tournament boards + real human Field boards!

Usage:
    python ml/train_p4_surrogate.py --lobbies 500 --field-duels 24000 --epochs 32 --out scratch/combat_v2.npz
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

from config.modifiers import SEASON_12_MODIFIERS
from config.strategy_weights import CHAMPION_WEIGHTS
from config.unit_costs import unit_costs
from core.combat_surrogate import (
    DEFAULT_SURROGATE_PATH,
    MATCHUP_FEAT_DIM,
    NeuralCombatSurrogate,
    TEAM_FEAT_DIM,
    build_matchup_features,
    encode_team,
)
from core.expectimax_planner import ExpectimaxPlanner
from sim.fastfight_bridge import get_default_engine
from sim.field_env import (
    DEFAULT_FIELD_PATH,
    SUPPORTED_RULERS,
    _board_to_team_spec,
    load_field_bank,
    split_field_sessions,
)
from sim.psro_league import make_expectimax_spec
from sim.tournament_lab import play_symmetric_4player_lobby

COMBAT_MODS_V2 = (
    "none",
    "none",
    "none",
    "none",
    "none",
    "none",
    "none",
    "bebida_monstruosa",
    "ultimo_esfuerzo",
    "cursed_tile",
    "invisibility_tile",
    "trait_dummy",
    "tile_training",
)
ALL_21_MODS = ("none",) + tuple(SEASON_12_MODIFIERS)
ALL_TROOPS = tuple(sorted(unit_costs.keys()))


def _surr_ruler(r: str) -> str:
    if r == "spirit_empress":
        return "empress"
    return r if r in ("royale_king", "barbarian_king", "empress") else "royale_king"


def _spec_to_emb(spec: dict) -> np.ndarray:
    units = [
        (u["name"], int(u.get("star", 1)))
        for u in (spec.get("units") or ())
        if u["name"] in unit_costs
    ]
    return encode_team(
        units,
        ruler_type=_surr_ruler(str(spec.get("ruler") or "royale_king")),
        rounds_lost=int(spec.get("rounds_lost") or 0),
        extra_traits=spec.get("extra_traits") or None,
        num_equipments=len(spec.get("items") or ()),
        num_dummies=int(spec.get("num_dummies") or 0),
        undead_kos=int(spec.get("undead_kos") or 0),
    )


def _player_to_spec(p) -> dict:
    fld = p.select_field()
    return {
        "units": [{"name": nm, "star": int(st)} for nm, st in fld],
        "items": list(p.mods["equipments"]),
        "extra_traits": dict(p.mods["extra_traits"]),
        "ruler": p.ruler_type,
        "rounds_lost": int(p.rounds_lost),
        "undead_kos": int(p.mods["undead_kos"]),
        "num_dummies": int(p.mods["num_dummies"]),
    }


def _collect_tournament_chunk(args):
    """Run multi-ruler v2 FastFight lobbies and collect real round boards + v2 matchups."""
    start_seed, count, seeds_per_duel = args
    eng = get_default_engine()
    rng = random.Random(start_seed * 37 + 11)

    ea_list, eb_list, yw_list, ym_list, rnd_list = [], [], [], [], []
    rosters_by_round = {r: [] for r in range(1, 9)}

    for idx in range(count):
        seed = start_seed + idx
        mod = ALL_21_MODS[idx % len(ALL_21_MODS)]
        seat_rulers = [SUPPORTED_RULERS[(idx + s_i) % len(SUPPORTED_RULERS)] for s_i in range(4)]
        seat_specs = [
            make_expectimax_spec(f"p4v2_s{s_i}_{r_t}", r_t, CHAMPION_WEIGHTS)
            for s_i, r_t in enumerate(seat_rulers)
        ]
        captured_pairs = []

        def _on_round(rnd, players, match_mod):
            alive = [p for p in players if p.alive]
            r_key = min(8, max(1, int(rnd)))
            specs = []
            for p in alive:
                sp = _player_to_spec(p)
                if sp["units"]:
                    specs.append(sp)
                    if len(rosters_by_round[r_key]) < 500:
                        rosters_by_round[r_key].append(sp)
            # Capture all distinct round pairs among alive seats
            for i in range(len(specs)):
                for j in range(i + 1, len(specs)):
                    captured_pairs.append((r_key, match_mod, specs[i], specs[j]))

        play_symmetric_4player_lobby(
            seed=seed,
            seat_specs=seat_specs,
            match_modifier=mod,
            use_fastfight=True,
            round_callback=_on_round,
        )

        if not captured_pairs:
            continue
        k_s = max(1, int(seeds_per_duel))
        reqs = []
        for p_i, (r_key, m_mod, sa, sb) in enumerate(captured_pairs):
            eff_mod = m_mod if m_mod in COMBAT_MODS_V2 else rng.choice(COMBAT_MODS_V2)
            base_s = seed * 1000 + p_i * 17
            for k in range(k_s):
                reqs.append({"team_a": sa, "team_b": sb, "modifier": eff_mod, "seed": base_s + k * 997})

        outs = eng.simulate_batch(reqs)
        inv_k = 1.0 / float(k_s)
        for p_i, (r_key, _, sa, sb) in enumerate(captured_pairs):
            sub = outs[p_i * k_s : (p_i + 1) * k_s]
            w_avg = sum(1.0 if o["winner"] == "A" else (0.5 if o["winner"] == "draw" else 0.0) for o in sub) * inv_k
            m_avg = sum(
                float(o["survivors_a"]) if o["winner"] == "A" else (-float(o["survivors_b"]) if o["winner"] == "B" else 0.0)
                for o in sub
            ) * inv_k
            ea_list.append(_spec_to_emb(sa))
            eb_list.append(_spec_to_emb(sb))
            yw_list.append(w_avg)
            ym_list.append(m_avg)
            rnd_list.append(r_key)

    return (
        np.asarray(ea_list, dtype=np.float32),
        np.asarray(eb_list, dtype=np.float32),
        np.asarray(yw_list, dtype=np.float32),
        np.asarray(ym_list, dtype=np.float32),
        np.asarray(rnd_list, dtype=np.int32),
        rosters_by_round,
    )


def _sample_synth_spec(rng, rnd):
    cap = min(7, max(2, rnd + 1))
    n_u = rng.randint(max(2, cap - 1), cap)
    chosen = rng.sample(ALL_TROOPS, n_u)
    units = []
    for nm in chosen:
        u = rng.random()
        if rnd <= 2:
            st = 2 if u < 0.30 else 1
        elif rnd <= 4:
            st = 3 if u < 0.16 else (2 if u < 0.68 else 1)
        else:
            st = 4 if u < 0.05 else (3 if u < 0.40 else (2 if u < 0.88 else 1))
        units.append({"name": nm, "star": st})
    ruler = rng.choice(SUPPORTED_RULERS)
    return {
        "units": units,
        "items": [["pekka_sword", 0]] if (rnd >= 3 and rng.random() < 0.35) else [],
        "extra_traits": {},
        "ruler": ruler,
        "rounds_lost": rng.randint(0, min(4, rnd)),
        "undead_kos": rng.randint(0, 14) if rnd >= 3 else 0,
        "num_dummies": 1 if (rnd >= 3 and rng.random() < 0.16) else 0,
    }


def _collect_field_and_cross_duels(
    tourney_rosters_by_round,
    n_field_duels=24000,
    n_synth_duels=10000,
    seeds_per_duel=3,
    seed=42424,
    field_path=str(DEFAULT_FIELD_PATH),
):
    """Generate Rust FastFight v2 battles on real `dev` Field boards + Tournament-vs-Field + Synthetic."""
    rng = random.Random(seed)
    eng = get_default_engine()
    dev_sessions, _ = split_field_sessions(field_path)
    bank = load_field_bank(field_path)["rows"]
    field_by_r = {r: [] for r in range(1, 9)}
    for row in bank:
        if row["session"] in dev_sessions:
            r = min(8, max(1, int(row["round"])))
            field_by_r[r].append(row)

    def _draw_field_spec(r_num):
        row = rng.choice(field_by_r[r_num])
        ruler = rng.choice(SUPPORTED_RULERS)
        sp = _board_to_team_spec(row["board"], ruler=ruler, rounds_lost=rng.randint(0, min(4, r_num)), card_level=16)
        sp["undead_kos"] = rng.randint(0, 14) if r_num >= 3 else 0
        return sp

    pairs = []
    # 1. Field-vs-Field (55%) + Tournament-vs-Field cross-domain (45%)
    for i in range(n_field_duels):
        r = rng.randint(1, 8)
        r_b = max(1, min(8, r + rng.choice((-1, 0, 0, 0, 1))))
        if i % 10 < 5 or not tourney_rosters_by_round.get(r):
            sa = _draw_field_spec(r)
            sb = _draw_field_spec(r_b)
        else:
            sa = rng.choice(tourney_rosters_by_round[r])
            sb = _draw_field_spec(r_b)
        pairs.append((r, rng.choice(COMBAT_MODS_V2), sa, sb))

    # 2. Diverse synthetic compositions for edge cases (4*, 6-traits, odd caps)
    for i in range(n_synth_duels):
        r = rng.randint(1, 8)
        r_b = max(1, min(8, r + rng.choice((-1, 0, 0, 1))))
        sa = _sample_synth_spec(rng, r)
        sb = _sample_synth_spec(rng, r_b) if (i % 2 == 0) else _draw_field_spec(r_b)
        pairs.append((r, rng.choice(COMBAT_MODS_V2), sa, sb))

    k_s = max(1, int(seeds_per_duel))
    reqs = []
    for idx, (_, mod, sa, sb) in enumerate(pairs):
        b_s = seed * 1000 + idx * 31
        for k in range(k_s):
            reqs.append({"team_a": sa, "team_b": sb, "modifier": mod, "seed": b_s + k * 7919})

    t0 = time.perf_counter()
    outs = []
    for start in range(0, len(reqs), 5000):
        outs.extend(eng.simulate_batch(reqs[start : start + 5000]))
    dt = time.perf_counter() - t0
    print(
        f"[P4-v2] Simulated {len(reqs):,} Field+Cross+Synth battles [{eng.backend}] "
        f"in {dt:.2f}s ({len(reqs)/max(1e-3,dt):.0f} battles/s)"
    )

    ea_list, eb_list, yw_list, ym_list, rnd_list = [], [], [], [], []
    inv_k = 1.0 / float(k_s)
    for idx, (r, _, sa, sb) in enumerate(pairs):
        sub = outs[idx * k_s : (idx + 1) * k_s]
        w_avg = sum(1.0 if o["winner"] == "A" else (0.5 if o["winner"] == "draw" else 0.0) for o in sub) * inv_k
        m_avg = sum(
            float(o["survivors_a"]) if o["winner"] == "A" else (-float(o["survivors_b"]) if o["winner"] == "B" else 0.0)
            for o in sub
        ) * inv_k
        ea_list.append(_spec_to_emb(sa))
        eb_list.append(_spec_to_emb(sb))
        yw_list.append(w_avg)
        ym_list.append(m_avg)
        rnd_list.append(r)

    # Build unbiased `dev` Field board embeddings per round (full dev distribution, no top-tail bias)
    field_embs_by_round = {}
    for r in range(1, 9):
        embs_r = []
        for row in field_by_r[r]:
            sp = _board_to_team_spec(row["board"], ruler=row.get("ruler") or "royale_king", rounds_lost=0, card_level=16)
            if sp["units"]:
                embs_r.append(_spec_to_emb(sp))
        if embs_r:
            field_embs_by_round[r] = np.stack(embs_r, axis=0)

    return (
        np.asarray(ea_list, dtype=np.float32),
        np.asarray(eb_list, dtype=np.float32),
        np.asarray(yw_list, dtype=np.float32),
        np.asarray(ym_list, dtype=np.float32),
        np.asarray(rnd_list, dtype=np.int32),
        field_embs_by_round,
    )


def _gelu_and_grad(x):
    c = 0.7978845608
    inner = c * (x + 0.044715 * x * x * x)
    th = np.tanh(inner)
    y = 0.5 * x * (1.0 + th)
    sech2 = 1.0 - th * th
    dy = 0.5 * (1.0 + th) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x)
    return y, dy


def _quantile_medoids(vecs, k=10, return_weights=False):
    """Select `k` quantile-stratified real discrete boards with zero L2 norm shrinkage.

    Stratifies along Lanchester combat power (`vecs[:, 15]`) and snaps each stratum
    to the real exemplar matching aggregate features `[:40]` tightly and unit IDs
    `[40:]` softly, preserving exact round strength calibration (`P_win ~ 0.50`).
    """
    n = vecs.shape[0]
    if n <= k:
        w = np.full(n, 1.0 / max(1, n), dtype=np.float32)
        return (vecs.copy().astype(np.float32), w) if return_weights else vecs.copy().astype(np.float32)
    order = np.argsort(vecs[:, 15])
    strata = np.array_split(order, k)
    medoids = np.empty((k, vecs.shape[1]), dtype=np.float32)
    weights = np.zeros(k, dtype=np.float32)
    for j, st_idx in enumerate(strata):
        members = vecs[st_idx]
        mu = members.mean(axis=0)
        d2 = (
            ((members[:, :40] - mu[:40]) ** 2).sum(axis=1)
            + 0.15 * ((members[:, 40:] - mu[40:]) ** 2).sum(axis=1)
        )
        medoids[j] = members[int(np.argmin(d2))]
        weights[j] = float(len(st_idx))
    weights /= max(1e-12, float(weights.sum()))
    return (medoids, weights) if return_weights else medoids


def _kmeans_prototypes(vecs, k=8, seed=42, return_weights=False):
    """Select `k` real discrete exemplar opponent boards (k-medoids snapped from k-means++)."""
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
    lobbies=480,
    field_duels=24000,
    synth_duels=10000,
    seeds_per_duel=3,
    start_seed=12000,
    epochs=32,
    h1=160,
    h2=80,
    batch_size=512,
    lr=2.5e-3,
    weight_decay=5e-4,
    meta_k=10,
    meta_field_share=0.25,
    field_path=str(DEFAULT_FIELD_PATH),
    out_path=DEFAULT_SURROGATE_PATH,
):
    t0 = time.perf_counter()
    workers = min(4, max(1, os.cpu_count() or 2))
    chunk = max(20, lobbies // (workers * 2))
    tasks = []
    cur = start_seed
    rem = lobbies
    while rem > 0:
        n = min(chunk, rem)
        tasks.append((cur, n, seeds_per_duel))
        cur += n
        rem -= n

    print(f"[P4-v2] Collecting multi-ruler v2 FastFight lobbies ({lobbies} lobbies on {workers} workers)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_collect_tournament_chunk, tasks))

    ea_t = np.concatenate([p[0] for p in parts if len(p[0])], axis=0)
    eb_t = np.concatenate([p[1] for p in parts if len(p[1])], axis=0)
    yw_t = np.concatenate([p[2] for p in parts if len(p[2])], axis=0)
    ym_t = np.concatenate([p[3] for p in parts if len(p[3])], axis=0)
    rnd_t = np.concatenate([p[4] for p in parts if len(p[4])], axis=0)

    tourney_rosters = {r: [] for r in range(1, 9)}
    for p in parts:
        for r, lst in p[5].items():
            tourney_rosters[r].extend(lst)
    print(f"[P4-v2] Collected {len(yw_t):,} Tournament v2 duels in {time.perf_counter()-t0:.1f}s")

    ea_f, eb_f, yw_f, ym_f, rnd_f, field_embs_by_r = _collect_field_and_cross_duels(
        tourney_rosters,
        n_field_duels=field_duels,
        n_synth_duels=synth_duels,
        seeds_per_duel=seeds_per_duel,
        field_path=field_path,
    )

    ea = np.concatenate([ea_t, ea_f], axis=0)
    eb = np.concatenate([eb_t, eb_f], axis=0)
    yw = np.concatenate([yw_t, yw_f], axis=0)
    ym = np.concatenate([ym_t, ym_f], axis=0)
    rnd = np.concatenate([rnd_t, rnd_f], axis=0)
    n_raw = len(yw)
    print(f"[P4-v2] Total dataset: {n_raw:,} multi-seed v2 matchups (Tournament={len(yw_t):,}, Field+Cross+Synth={len(yw_f):,})")

    # Train/val split BEFORE symmetry augmentation (zero leakage between (A,B) and (B,A)!)
    rng = np.random.default_rng(12345)
    perm = rng.permutation(n_raw)
    split = int(n_raw * 0.88)
    tr_idx, va_idx = perm[:split], perm[split:]

    # Build round-indexed meta opponent bank blending v2 Tournament boards (75%) + real dev Field boards (25%)
    # via unbiased quantile-stratified medoids (prevents R5-R8 power inflation & L2 shrinkage).
    meta_bank = {}
    meta_weights = {}
    k_field = int(round(meta_k * float(meta_field_share)))
    k_tourn = max(1, meta_k - k_field)
    for r in range(1, 9):
        t_mask = rnd_t == r
        t_pool = (
            np.concatenate([ea_t[t_mask], eb_t[t_mask]], axis=0)
            if np.sum(t_mask) >= 8
            else np.empty((0, TEAM_FEAT_DIM), dtype=np.float32)
        )
        f_pool = field_embs_by_r.get(r, np.empty((0, TEAM_FEAT_DIM), dtype=np.float32))
        if len(t_pool) >= 4 and len(f_pool) >= 4 and k_field > 0:
            mt, wt = _quantile_medoids(t_pool, k=k_tourn, return_weights=True)
            mf, wf = _quantile_medoids(f_pool, k=k_field, return_weights=True)
            meds = np.concatenate([mt, mf], axis=0)
            mw = np.concatenate([wt * (1.0 - meta_field_share), wf * meta_field_share], axis=0)
            mw /= max(1e-12, float(mw.sum()))
            meta_bank[r] = meds
            meta_weights[r] = mw
        elif len(t_pool) >= 4 or len(f_pool) >= 4:
            pool_r = t_pool if len(t_pool) >= len(f_pool) else f_pool
            meds, mw = _quantile_medoids(pool_r, k=meta_k, return_weights=True)
            meta_bank[r] = meds
            meta_weights[r] = mw

    # Symmetry augmentation on training set: (A, B, y) and (B, A, 1-y)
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

    print(f"[P4-v2] Training MLP ({MATCHUP_FEAT_DIM}->{h1}->{h2}->2) on {n_tr:,} symmetric samples...")
    t_tr = time.perf_counter()
    for ep in range(1, epochs + 1):
        lr_cur = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(1, epochs))))
        order = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = order[start : start + batch_size]
            xb = X_tr_n[idx]
            ywb = yw_tr[idx]
            ymb = ym_tr[idx]
            bs = float(len(idx))

            z1 = xb @ W1 + b1
            a1, da1 = _gelu_and_grad(z1)
            z2 = a1 @ W2 + b2
            a2, da2 = _gelu_and_grad(z2)
            out = a2 @ W3 + b3

            logits = np.clip(out[:, 0], -20.0, 20.0)
            p_win = 1.0 / (1.0 + np.exp(-logits))
            pred_m = out[:, 1]

            d_out = np.empty_like(out)
            d_out[:, 0] = (p_win - ywb) / bs
            d_out[:, 1] = 0.08 * np.clip(pred_m - ymb, -2.5, 2.5) / bs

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

        surr = NeuralCombatSurrogate(weights_path=None)
        surr.W1, surr.b1, surr.W2, surr.b2, surr.W3, surr.b3 = W1, b1, W2, b2, W3, b3
        surr.x_mean, surr.x_std = x_mean, x_std
        surr.ready = True
        p_va, m_va = surr.predict_batch(ea_va, eb_va)
        dec = yw_va != 0.5
        acc = float(((p_va[dec] >= 0.5).astype(np.float32) == (yw_va[dec] > 0.5).astype(np.float32)).mean())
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
    print(f"     Holdout W/L accuracy : {best_acc*100:.2f}% | Brier={best_brier:.4f} (n={len(yw_va):,})")
    print(f"     Meta bank rounds     : {sorted(meta_bank.keys())} (k={meta_k}, field_share={meta_field_share:.2f})")
    print(f"     Max symmetry bias    : {sym_err:.2e} (exact 0.0)")
    print(f"     Latency (1 duel)     : {dt_single:.3f} ms")
    print(f"     Latency (16 vs meta) : {dt_batch16:.3f} ms")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Train P4/v2 Neural Combat Surrogate on Rust FastFight v2 + Field")
    parser.add_argument("--lobbies", type=int, default=480)
    parser.add_argument("--field-duels", type=int, default=24000)
    parser.add_argument("--synth-duels", type=int, default=10000)
    parser.add_argument("--seeds-per-duel", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--h1", type=int, default=160)
    parser.add_argument("--h2", type=int, default=80)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--meta-k", type=int, default=10)
    parser.add_argument("--meta-field-share", type=float, default=0.25)
    parser.add_argument("--field-path", default=str(DEFAULT_FIELD_PATH))
    parser.add_argument("--out", default=DEFAULT_SURROGATE_PATH)
    args = parser.parse_args()
    train_surrogate(
        lobbies=args.lobbies,
        field_duels=args.field_duels,
        synth_duels=args.synth_duels,
        seeds_per_duel=args.seeds_per_duel,
        epochs=args.epochs,
        h1=args.h1,
        h2=args.h2,
        weight_decay=args.weight_decay,
        meta_k=args.meta_k,
        meta_field_share=args.meta_field_share,
        field_path=args.field_path,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
