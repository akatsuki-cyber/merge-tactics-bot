"""
Train & export the Stockfish P3/v2 Spatial 2D Set-Transformer Combat Surrogate to ONNX.

Upgraded for Season 12 v2 combat fidelity:
- Simulates battles on the Rust v2 2D Hex engine (`sim/bin/fastfight.exe` with
  `ABILITY_TIME` active, falling back transparently to `sim/combat_2d.py`).
- Covers ALL Season 12 combat modifiers (`none`, `bebida_monstruosa`,
  `ultimo_esfuerzo`, `cursed_tile`, `invisibility_tile`, `trait_dummy`,
  `tile_training`).
- Mixes diverse synthetic compositions (including paired spatial-contrast layouts)
  with real human boards sampled STRICTLY from the `dev` split of
  `data/reference/field_s12.json` (zero leakage into `check` holdout!).
- Uses multi-seed combat averaging per matchup (`--seeds-per-battle`) to slash
  combat-RNG label noise, plus exact `(A <-> B)` mirror symmetry augmentation.

Usage:
    python ml/train_p3_spatial_surrogate.py --battles 20000 --epochs 30 --out scratch/spatial_v2.onnx
"""

import argparse
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.unit_costs import unit_costs
from config.unit_roles import troop_role
from core.spatial_surrogate import (
    DEFAULT_SPATIAL_MODEL,
    EQUIPMENT_ORDER,
    GLOBAL_FEAT_DIM,
    MAX_UNITS,
    NUM_DMG_BINS,
    RULER_ORDER,
    SpatialCombatSurrogate,
    UNIT_FEAT_DIM,
    encode_matchup_spatial,
    signed_damage_to_bin,
)
from sim.fastfight_bridge import get_default_engine
from sim.field_env import (
    DEFAULT_FIELD_PATH,
    _board_to_team_spec,
    load_field_bank,
    split_field_sessions,
)

ALL_TROOPS = tuple(sorted(unit_costs.keys()))
COMBAT_MODS = (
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


def _sample_random_team(rng, round_num, perturb_layout=False):
    cap = min(7, max(2, round_num + 1))
    n_units = rng.randint(max(2, cap - 1), cap)
    chosen = rng.sample(ALL_TROOPS, n_units)

    units = []
    used_pos = set()
    for nm in chosen:
        u = rng.random()
        if round_num <= 2:
            st = 2 if u < 0.30 else 1
        elif round_num <= 4:
            st = 3 if u < 0.14 else (2 if u < 0.68 else 1)
        else:
            st = 4 if u < 0.04 else (3 if u < 0.38 else (2 if u < 0.88 else 1))

        role = troop_role(nm)
        if perturb_layout and rng.random() < 0.55:
            r_choices = [0, 1, 2, 3]
        elif role == "front":
            r_choices = [0, 0, 0, 1]
        elif role == "mid":
            r_choices = [1, 1, 0, 2]
        else:
            r_choices = [3, 3, 2, 3]

        placed = None
        for _ in range(12):
            rr = rng.choice(r_choices)
            cc = rng.randint(0, 4)
            if (rr, cc) not in used_pos:
                used_pos.add((rr, cc))
                placed = (rr, cc)
                break
        if placed is None:
            for rr in range(4):
                for cc in range(5):
                    if (rr, cc) not in used_pos:
                        used_pos.add((rr, cc))
                        placed = (rr, cc)
                        break
                if placed is not None:
                    break
        units.append({"name": nm, "star": st, "row": placed[0], "col": placed[1]})

    items = []
    n_items = 0 if round_num <= 1 else (1 if rng.random() < 0.45 else (2 if (round_num >= 5 and rng.random() < 0.25) else 0))
    for _ in range(n_items):
        eq = rng.choice(EQUIPMENT_ORDER)
        b_idx = rng.randrange(len(units))
        items.append([eq, b_idx])

    num_dummies = 1 if (round_num >= 3 and rng.random() < 0.18) else 0
    ruler = rng.choice(RULER_ORDER)
    rounds_lost = rng.randint(0, min(4, round_num)) if ruler == "barbarian_king" else rng.randint(0, 2)
    undead_kos = rng.randint(0, 16) if round_num >= 3 else 0

    return {
        "units": units,
        "items": items,
        "extra_traits": {},
        "ruler": ruler,
        "rounds_lost": rounds_lost,
        "undead_kos": undead_kos,
        "num_dummies": num_dummies,
    }


def _invert_team_rows(team_spec):
    """Flip every unit's row (`r -> 3 - r`) to create an explicit spatial contrast pair."""
    flipped_units = [
        {**u, "row": 3 - int(u["row"])} if u.get("row") is not None else dict(u)
        for u in team_spec["units"]
    ]
    return {**team_spec, "units": flipped_units}


def _load_dev_field_by_round(field_path=str(DEFAULT_FIELD_PATH)):
    """Load real human boards strictly from the `dev` split (never touching `check` holdout)."""
    if not field_path or not os.path.isfile(field_path):
        return {}
    dev_sessions, _ = split_field_sessions(field_path)
    bank = load_field_bank(field_path)["rows"]
    by_r = {}
    for row in bank:
        if row["session"] in dev_sessions:
            r = min(8, max(1, int(row["round"])))
            by_r.setdefault(r, []).append(row)
    return by_r


def _sample_field_team(rng, field_by_r, round_num):
    r_key = min(field_by_r.keys(), key=lambda x: abs(x - round_num))
    row = rng.choice(field_by_r[r_key])
    ruler = rng.choice(RULER_ORDER)
    rounds_lost = rng.randint(0, min(4, round_num)) if ruler == "barbarian_king" else rng.randint(0, 2)
    spec = _board_to_team_spec(row["board"], ruler=ruler, rounds_lost=rounds_lost, card_level=16)
    spec["undead_kos"] = rng.randint(0, 14) if round_num >= 3 else 0
    # Keep recorded items; occasionally bind 1 random S12 item on R3+ if none recorded
    if not spec["items"] and round_num >= 3 and spec["units"] and rng.random() < 0.25:
        spec["items"].append([rng.choice(EQUIPMENT_ORDER), rng.randrange(len(spec["units"]))])
    return spec


def generate_spatial_dataset(
    num_battles=20000,
    seed=2026,
    field_ratio=0.50,
    seeds_per_battle=2,
    field_path=str(DEFAULT_FIELD_PATH),
):
    """Simulate `num_battles` 2D Hex v2 battles (with multi-seed averaging) + mirror symmetry.

    Mixes:
    - `field_ratio` matchups drawn from real human `dev` Field boards (Field-vs-Field &
      Field-vs-Synthetic, including row-inverted spatial-contrast Field pairs),
    - `1 - field_ratio` diverse synthetic compositions (including 25% paired normal vs
      row-inverted spatial contrast pairs) across all 7 v2 combat modifiers.
    """
    rng = random.Random(seed)
    engine = get_default_engine()
    field_by_r = _load_dev_field_by_round(field_path) if field_ratio > 0.0 else {}
    has_field = bool(field_by_r)
    k_seeds = max(1, int(seeds_per_battle))
    t0 = time.perf_counter()

    matchups = []
    i = 0
    while len(matchups) < num_battles:
        use_field = has_field and (rng.random() < field_ratio)
        rnd = rng.randint(1, 8 if use_field else 7)
        mod = rng.choice(COMBAT_MODS)

        if i % 4 == 0 and len(matchups) + 2 <= num_battles:
            if use_field:
                ta = _sample_field_team(rng, field_by_r, rnd)
                tb = _sample_field_team(rng, field_by_r, rnd) if rng.random() < 0.70 else _sample_random_team(rng, min(7, rnd))
            else:
                ta = _sample_random_team(rng, rnd, perturb_layout=False)
                tb = _sample_random_team(rng, rnd, perturb_layout=False)
            b_seed = seed * 100000 + len(matchups) * k_seeds + 1
            matchups.append({"team_a": ta, "team_b": tb, "modifier": mod, "seed": b_seed})
            matchups.append({"team_a": _invert_team_rows(ta), "team_b": tb, "modifier": mod, "seed": b_seed})
        else:
            if use_field:
                ta = _sample_field_team(rng, field_by_r, rnd)
                rnd_b = max(1, min(8, rnd + rng.choice((-1, 0, 0, 0, 1))))
                tb = (
                    _sample_field_team(rng, field_by_r, rnd_b)
                    if rng.random() < 0.65
                    else _sample_random_team(rng, min(7, rnd_b), perturb_layout=(i % 3 == 0))
                )
            else:
                perturb = (i % 3 == 0)
                ta = _sample_random_team(rng, rnd, perturb_layout=perturb)
                rnd_b = max(1, min(7, rnd + rng.choice((-1, 0, 0, 0, 1))))
                tb = _sample_random_team(rng, rnd_b, perturb_layout=perturb)
            b_seed = seed * 100000 + len(matchups) * k_seeds + 1
            matchups.append({"team_a": ta, "team_b": tb, "modifier": mod, "seed": b_seed})
        i += 1

    # Simulate all `num_battles * k_seeds` battles in batched Rust FastFight v2 calls
    sim_reqs = []
    for m in matchups:
        for s_off in range(k_seeds):
            sim_reqs.append({
                "team_a": m["team_a"],
                "team_b": m["team_b"],
                "modifier": m["modifier"],
                "seed": m["seed"] + s_off * 7919,
            })

    outs = []
    chunk_sz = 4000
    for start in range(0, len(sim_reqs), chunk_sz):
        outs.extend(engine.simulate_batch(sim_reqs[start : start + chunk_sz]))
    dt = time.perf_counter() - t0
    print(
        f"[P3-SPATIAL-v2] Simulated {len(sim_reqs):,} 2D Hex v2 battles "
        f"({num_battles:,} matchups x {k_seeds} seeds) [{engine.backend}] "
        f"in {dt:.2f}s ({len(sim_reqs)/max(1e-3,dt):.0f} battles/s)"
    )

    n_tot = num_battles * 2
    X_ta = np.zeros((n_tot, MAX_UNITS, UNIT_FEAT_DIM), dtype=np.float32)
    X_ma = np.zeros((n_tot, MAX_UNITS), dtype=np.float32)
    X_tb = np.zeros((n_tot, MAX_UNITS, UNIT_FEAT_DIM), dtype=np.float32)
    X_mb = np.zeros((n_tot, MAX_UNITS), dtype=np.float32)
    X_g = np.zeros((n_tot, GLOBAL_FEAT_DIM), dtype=np.float32)
    y_win = np.zeros((n_tot,), dtype=np.float32)
    y_dmg_dist = np.zeros((n_tot, NUM_DMG_BINS), dtype=np.float32)
    y_gob = np.zeros((n_tot, 2), dtype=np.float32)

    inv_k = 1.0 / float(k_seeds)
    for m_i, b in enumerate(matchups):
        sub_outs = outs[m_i * k_seeds : (m_i + 1) * k_seeds]
        w_sum = 0.0
        ga_sum = 0.0
        gb_sum = 0.0
        dist_ab = np.zeros((NUM_DMG_BINS,), dtype=np.float32)
        dist_ba = np.zeros((NUM_DMG_BINS,), dtype=np.float32)
        for o in sub_outs:
            w_sum += 1.0 if o["winner"] == "A" else (0.5 if o["winner"] == "draw" else 0.0)
            dist_ab[signed_damage_to_bin(o["damage_to_a"], o["damage_to_b"])] += inv_k
            dist_ba[signed_damage_to_bin(o["damage_to_b"], o["damage_to_a"])] += inv_k
            ga_sum += float(o["goblin_elixir_a"])
            gb_sum += float(o["goblin_elixir_b"])

        ta, ma, tb, mb, g = encode_matchup_spatial(b["team_a"], b["team_b"], b["modifier"])
        idx0 = 2 * m_i
        X_ta[idx0], X_ma[idx0], X_tb[idx0], X_mb[idx0], X_g[idx0] = ta, ma, tb, mb, g
        y_win[idx0] = w_sum * inv_k
        y_dmg_dist[idx0] = dist_ab
        y_gob[idx0] = (ga_sum * inv_k, gb_sum * inv_k)

        ta2, ma2, tb2, mb2, g2 = encode_matchup_spatial(b["team_b"], b["team_a"], b["modifier"])
        idx1 = 2 * m_i + 1
        X_ta[idx1], X_ma[idx1], X_tb[idx1], X_mb[idx1], X_g[idx1] = ta2, ma2, tb2, mb2, g2
        y_win[idx1] = 1.0 - y_win[idx0]
        y_dmg_dist[idx1] = dist_ba
        y_gob[idx1] = (gb_sum * inv_k, ga_sum * inv_k)

    return (X_ta, X_ma, X_tb, X_mb, X_g), (y_win, y_dmg_dist, y_gob)


def build_torch_model(d_model=64, n_heads=4):
    import torch
    import torch.nn as nn

    class _ManualMHA(nn.Module):
        """ONNX-clean multi-head scaled dot-product attention (pure matmul + softmax)."""

        def __init__(self, d_model, n_heads):
            super().__init__()
            assert d_model % n_heads == 0
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.scale = float(self.d_head) ** -0.5
            self.wq = nn.Linear(d_model, d_model)
            self.wk = nn.Linear(d_model, d_model)
            self.wv = nn.Linear(d_model, d_model)
            self.wo = nn.Linear(d_model, d_model)

        def forward(self, q, k, v, k_mask):
            B, Lq, D = q.shape
            Lk = k.shape[1]
            qh = self.wq(q).view(B, Lq, self.n_heads, self.d_head).transpose(1, 2)
            kh = self.wk(k).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
            vh = self.wv(v).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
            scores = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
            pad_bias = (1.0 - k_mask).unsqueeze(1).unsqueeze(2) * -1e4
            attn = torch.softmax(scores + pad_bias, dim=-1)
            out = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(B, Lq, D)
            return self.wo(out)

    class _SpatialSetTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.unit_enc = nn.Sequential(
                nn.Linear(UNIT_FEAT_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.self_attn = _ManualMHA(d_model, n_heads)
            self.norm_self = nn.LayerNorm(d_model)
            self.cross_attn = _ManualMHA(d_model, n_heads)
            self.norm_cross = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )
            self.norm_ffn = nn.LayerNorm(d_model)

            in_head = d_model * 2 * 4 + GLOBAL_FEAT_DIM
            self.trunk = nn.Sequential(
                nn.Linear(in_head, 160),
                nn.LayerNorm(160),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(160, 80),
                nn.GELU(),
            )
            self.win_head = nn.Linear(80, 1)
            self.dmg_head = nn.Linear(80, NUM_DMG_BINS)
            self.gob_head = nn.Linear(80, 2)

        @staticmethod
        def _masked_pool(h, mask):
            m = mask.unsqueeze(-1)
            denom = m.sum(dim=1).clamp(min=1.0)
            mean_p = (h * m).sum(dim=1) / denom
            max_p = (h + (1.0 - m) * -1e4).max(dim=1).values
            return torch.cat([mean_p, max_p], dim=-1)

        def forward(self, team_a, mask_a, team_b, mask_b, globals_vec):
            ha = self.unit_enc(team_a)
            hb = self.unit_enc(team_b)

            ha = self.norm_self(ha + self.self_attn(ha, ha, ha, mask_a))
            hb = self.norm_self(hb + self.self_attn(hb, hb, hb, mask_b))

            ha_c = self.norm_cross(ha + self.cross_attn(ha, hb, hb, mask_b))
            hb_c = self.norm_cross(hb + self.cross_attn(hb, ha, ha, mask_a))

            ha_f = self.norm_ffn(ha_c + self.ffn(ha_c))
            hb_f = self.norm_ffn(hb_c + self.ffn(hb_c))

            pa = self._masked_pool(ha_f, mask_a)
            pb = self._masked_pool(hb_f, mask_b)
            feat = torch.cat([pa, pb, pa - pb, pa * pb, globals_vec], dim=-1)
            z = self.trunk(feat)
            return self.win_head(z), self.dmg_head(z), self.gob_head(z)

    return _SpatialSetTransformer()


def train_spatial_surrogate(
    num_battles=20000,
    epochs=28,
    batch_size=256,
    lr=1.8e-3,
    d_model=64,
    field_ratio=0.50,
    seeds_per_battle=2,
    field_path=str(DEFAULT_FIELD_PATH),
    out_path=DEFAULT_SPATIAL_MODEL,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    (X_ta, X_ma, X_tb, X_mb, X_g), (y_win, y_dmg_dist, y_gob) = generate_spatial_dataset(
        num_battles=num_battles,
        field_ratio=field_ratio,
        seeds_per_battle=seeds_per_battle,
        field_path=field_path,
    )

    # Split cleanly by battle pair (so a battle and its mirror NEVER cross train/val!)
    n_pairs = num_battles
    n_val_pairs = max(200, int(round(n_pairs * 0.12)))
    split = (n_pairs - n_val_pairs) * 2

    def _mk_loader(sl, shuffle):
        ds = TensorDataset(
            torch.from_numpy(X_ta[sl]),
            torch.from_numpy(X_ma[sl]),
            torch.from_numpy(X_tb[sl]),
            torch.from_numpy(X_mb[sl]),
            torch.from_numpy(X_g[sl]),
            torch.from_numpy(y_win[sl]),
            torch.from_numpy(y_dmg_dist[sl]),
            torch.from_numpy(y_gob[sl]),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_dl = _mk_loader(slice(0, split), shuffle=True)
    val_dl = _mk_loader(slice(split, None), shuffle=False)

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_torch_model(d_model=d_model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[P3-SPATIAL-v2] Model params: {n_params:,} | Train={split:,} / Val={len(y_win) - split:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss()

    best_loss = 1e9
    best_state = None
    best_metrics = None
    bins_t = torch.arange(-7, 8, dtype=torch.float32, device=device)

    for ep in range(1, epochs + 1):
        model.train()
        for ta, ma, tb, mb, g, yw, yd, yg in train_dl:
            ta, ma, tb, mb, g = ta.to(device), ma.to(device), tb.to(device), mb.to(device), g.to(device)
            yw, yd, yg = yw.to(device), yd.to(device), yg.to(device)
            opt.zero_grad()
            wl, dl, gp = model(ta, ma, tb, mb, g)
            # Soft cross-entropy with mild label smoothing (0.03) over multi-seed empirical damage PMF
            yd_smooth = 0.97 * yd + (0.03 / NUM_DMG_BINS)
            dmg_ce = -(yd_smooth * F.log_softmax(dl, dim=-1)).sum(dim=-1).mean()
            loss = bce(wl.squeeze(-1), yw) + 0.40 * dmg_ce + 0.08 * huber(gp, yg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        val_loss = 0.0
        n_v = 0
        ok = 0
        n_dec = 0
        brier_sum = 0.0
        dmg_mae_sum = 0.0
        with torch.no_grad():
            for ta, ma, tb, mb, g, yw, yd, yg in val_dl:
                ta, ma, tb, mb, g = ta.to(device), ma.to(device), tb.to(device), mb.to(device), g.to(device)
                yw, yd, yg = yw.to(device), yd.to(device), yg.to(device)
                wl, dl, gp = model(ta, ma, tb, mb, g)
                bs = yw.shape[0]
                dmg_ce = -(yd * F.log_softmax(dl, dim=-1)).sum(dim=-1).mean()
                loss = bce(wl.squeeze(-1), yw) + 0.40 * dmg_ce + 0.08 * huber(gp, yg)
                val_loss += float(loss.item()) * bs
                probs = torch.sigmoid(wl.squeeze(-1))
                dec = (yw != 0.5)
                if dec.any():
                    ok += int(((probs[dec] >= 0.5).float() == (yw[dec] > 0.5).float()).sum().item())
                    n_dec += int(dec.sum().item())
                brier_sum += float(((probs - yw) ** 2).sum().item())
                exp_d = (torch.softmax(dl, dim=-1) * bins_t).sum(dim=-1)
                true_d = (yd * bins_t).sum(dim=-1)
                dmg_mae_sum += float((exp_d - true_d).abs().sum().item())
                n_v += bs
        avg_vl = val_loss / max(1, n_v)
        acc = ok / max(1, n_dec)
        brier = brier_sum / max(1, n_v)
        dmae = dmg_mae_sum / max(1, n_v)
        if avg_vl < best_loss:
            best_loss = avg_vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = (acc, brier, dmae, avg_vl)
        if ep % 5 == 0 or ep == epochs:
            print(
                f"  ep {ep:2d}/{epochs} | val_acc={100*acc:5.2f}% | "
                f"brier={brier:.4f} | signed_dmg_MAE={dmae:.2f} PV | loss={avg_vl:.4f}"
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    model.load_state_dict(best_state)
    model.to("cpu").eval()
    d_ta = torch.zeros(2, MAX_UNITS, UNIT_FEAT_DIM)
    d_ma = torch.ones(2, MAX_UNITS)
    d_tb = torch.zeros(2, MAX_UNITS, UNIT_FEAT_DIM)
    d_mb = torch.ones(2, MAX_UNITS)
    d_g = torch.zeros(2, GLOBAL_FEAT_DIM)
    export_kw = dict(
        input_names=["team_a", "mask_a", "team_b", "mask_b", "globals"],
        output_names=["win_logit", "dmg_logits", "gob_pred"],
        dynamic_axes={
            "team_a": {0: "batch"},
            "mask_a": {0: "batch"},
            "team_b": {0: "batch"},
            "mask_b": {0: "batch"},
            "globals": {0: "batch"},
            "win_logit": {0: "batch"},
            "dmg_logits": {0: "batch"},
            "gob_pred": {0: "batch"},
        },
        opset_version=14,
    )
    try:
        torch.onnx.export(model, (d_ta, d_ma, d_tb, d_mb, d_g), out_path, dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(model, (d_ta, d_ma, d_tb, d_mb, d_g), out_path, **export_kw)

    surr = SpatialCombatSurrogate(out_path)
    good_a = {
        "units": [
            {"name": "knight", "star": 2, "row": 0, "col": 1},
            {"name": "giant", "star": 2, "row": 0, "col": 3},
            {"name": "musketeer", "star": 2, "row": 3, "col": 0},
            {"name": "magic_archer", "star": 2, "row": 3, "col": 4},
        ],
    }
    bad_a = {
        "units": [
            {"name": "knight", "star": 2, "row": 3, "col": 1},
            {"name": "giant", "star": 2, "row": 3, "col": 3},
            {"name": "musketeer", "star": 2, "row": 0, "col": 0},
            {"name": "magic_archer", "star": 2, "row": 0, "col": 4},
        ],
    }
    opp_b = {
        "units": [
            {"name": "valkyrie", "star": 2, "row": 0, "col": 1},
            {"name": "pekka", "star": 2, "row": 0, "col": 3},
            {"name": "princess", "star": 2, "row": 3, "col": 0},
            {"name": "firecracker", "star": 2, "row": 3, "col": 4},
        ],
    }
    t0 = time.perf_counter()
    for _ in range(25):
        out_pair = surr.predict_batch([{"team_a": good_a, "team_b": opp_b}, {"team_a": bad_a, "team_b": opp_b}])
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

    acc, brier, dmae, _ = best_metrics
    print(
        f"[OK] Exported {out_path} ({os.path.getsize(out_path)/1024:.1f} KB) | "
        f"val_acc={100*acc:.2f}% | brier={brier:.4f} | dmg_MAE={dmae:.2f} PV | "
        f"batch2_latency={lat_ms:.2f} ms"
    )
    print(
        f"[GEOM-CHECK] Optimal layout P(win)={out_pair[0]['win_prob']:.3f} vs "
        f"Inverted carry-on-frontline P(win)={out_pair[1]['win_prob']:.3f} "
        f"(delta={out_pair[0]['win_prob'] - out_pair[1]['win_prob']:+.3f})"
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train P3/v2 Spatial 2D Set-Transformer Combat Surrogate")
    ap.add_argument("--battles", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--field-ratio", type=float, default=0.50)
    ap.add_argument("--seeds-per-battle", type=int, default=2)
    ap.add_argument("--field-path", default=str(DEFAULT_FIELD_PATH))
    ap.add_argument("--out", default=DEFAULT_SPATIAL_MODEL)
    args = ap.parse_args()
    sys.exit(
        train_spatial_surrogate(
            num_battles=args.battles,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            d_model=args.d_model,
            field_ratio=args.field_ratio,
            seeds_per_battle=args.seeds_per_battle,
            field_path=args.field_path,
            out_path=args.out,
        )
    )
