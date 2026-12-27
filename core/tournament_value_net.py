"""
Tournament Value Network V_phi(s) (Stockfish P3 — Pure NumPy Runtime `< 0.05 ms`).

Predicts the full 4-player final placement distribution `(P(#1), P(#2), P(#3), P(#4))`
and expected tournament trophy equity:

    V_phi(s) = 30 * P(#1) + 15 * P(#2) - 10 * P(#3) - 25 * P(#4)

Unlike single-combat win probability `P_win(t)` (which penalizes delayed-payoff
decisions such as holding 2* pairs toward 3*, banking elixir, or Royale King
quest acceleration) and unlike pure-HP ICM (which ignores board strength, pairs,
economy, and traits), `TournamentValueNet` evaluates the complete macro state
at any round `t` for any ruler.
"""

import logging
import os

import numpy as np

from config.target_comp import _TIER_OF
from config.traits import TROOP_TRAITS, trait_counts
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from core.icm import icm_placement_probs

logger = logging.getLogger(__name__)

DEFAULT_VALUE_NET_PATH = os.path.join("models", "tournament_value_net.npz")
TROPHY_VEC = np.array([30.0, 15.0, -10.0, -25.0], dtype=np.float32)

TRAIT_ORDER = tuple(sorted({tr for trs in TROOP_TRAITS.values() for tr in trs}))  # 12 traits
RULER_ORDER = ("royale_king", "barbarian_king", "spirit_empress", "elixir_loong", "goblin_queen")
RULER_IDX = {r: i for i, r in enumerate(RULER_ORDER)}
RULER_IDX["empress"] = RULER_IDX["spirit_empress"]
_STRONG_4TRAITS = frozenset({"tank", "warrior", "ace", "clan", "noble", "forest", "superstar"})

# Legacy 59 dims + 8 Stockfish v3 Royale King & S12 macro features = 67 dims
LEGACY_VALUE_FEAT_DIM = 37 + len(TRAIT_ORDER) + len(RULER_ORDER) + 5  # 59
VALUE_FEAT_DIM = LEGACY_VALUE_FEAT_DIM + 8  # 67
MIN_FEAT_STD = 0.10
MAX_FEAT_Z = 4.0


def encode_tournament_state(
    *,
    round_num: int,
    team_cap: int,
    hp: int,
    lobby_hps,
    elixir: int,
    copies: dict,
    ruler_id: str = "royale_king",
    loss_bonuses: int = 0,
    quest_tier: int = 0,
    num_equipments: int = 0,
    num_dummies: int = 0,
    extra_traits: dict = None,
    has_extra_team_size: bool = False,
    next_opp_is_ghost: bool = False,
    board_win_prob: float = 0.5,
    avg_opp_power_ratio: float = 1.0,
    modifier: str = "none",
    is_post_deploy: bool = True,
    pool_uncontested_ratio: float = 0.5,
) -> np.ndarray:
    """Encode complete macro tournament state into a `VALUE_FEAT_DIM`-dim float32 vector."""
    vec = np.zeros((VALUE_FEAT_DIM,), dtype=np.float32)

    rnd = max(1, int(round_num))
    cap = max(2, int(team_cap))
    my_hp = max(0, int(hp))
    hps = [max(0, int(x)) for x in (lobby_hps or [my_hp, 10, 10, 10])]
    while len(hps) < 4:
        hps.append(0)
    hps = hps[:4]
    alive_hps = sorted([h for h in hps if h > 0], reverse=True)
    alive_count = len(alive_hps)
    leader_hp = alive_hps[0] if alive_hps else my_hp
    lowest_alive_hp = alive_hps[-1] if alive_hps else my_hp
    hp_rank = 1 + sum(1 for h in alive_hps if h > my_hp)

    # Pure-HP ICM baseline anchor (Malmuth-Harville)
    try:
        my_idx = hps.index(my_hp) if my_hp in hps else 0
        icm_ev = float(icm_placement_probs(hps, my_idx)["ev"])
    except Exception:
        icm_ev = 0.0

    # Roster decomposition: distinct troops, stars, scaling pairs, bench sell value
    copies_clean = {k: int(v) for k, v in (copies or {}).items() if int(v) > 0}
    n_distinct = len(copies_clean)
    n_1s = n_2s = n_3s = n_4s = 0
    n_pairs_2s = 0  # troops with 1 copy (1 away from 2*)
    n_pairs_3s = 0  # troops with 2-3 copies (building toward 3*)
    n_one_away_3s = 0  # troops with 3 copies (1 away from 3*!)
    total_copies = 0
    total_sell_val = 0
    total_star_pwr = 0.0
    tier_counts = {"S": 0, "A": 0, "B": 0, "C": 0, "D": 0}

    for nm, cnt in copies_clean.items():
        total_copies += cnt
        st = 4 if cnt >= 8 else (3 if cnt >= 4 else (2 if cnt >= 2 else 1))
        if st == 4:
            n_4s += 1
        elif st == 3:
            n_3s += 1
        elif st == 2:
            n_2s += 1
        else:
            n_1s += 1
        if cnt == 1:
            n_pairs_2s += 1
        elif cnt == 2:
            n_pairs_3s += 1
        elif cnt == 3:
            n_pairs_3s += 1
            n_one_away_3s += 1
        total_sell_val += sell_value(nm, star=st)
        total_star_pwr += (st * st) * (0.7 + 0.15 * unit_costs.get(nm, 3))
        t_lbl = _TIER_OF.get(nm, "B")
        if t_lbl in tier_counts:
            tier_counts[t_lbl] += st

    # Traits
    tc = trait_counts(list(copies_clean.keys()))
    if ruler_id == "barbarian_king":
        tc["clan"] = tc.get("clan", 0) + 1
    for tr, ex in (extra_traits or {}).items():
        tc[tr] = tc.get(tr, 0) + int(ex)
    active_syns = sum((3 if v >= 6 else (2 if v >= 4 else (1 if v >= 2 else 0))) for v in tc.values())
    max_trait = max(tc.values(), default=0)

    # Fill 36 scalar features
    vec[0] = min(1.0, rnd / 8.0)
    vec[1] = cap / 7.0
    vec[2] = 1.0 if rnd >= 5 else 0.0
    vec[3] = alive_count / 4.0
    vec[4] = 1.0 if next_opp_is_ghost else 0.0
    vec[5] = my_hp / 10.0
    vec[6] = (my_hp / 10.0) ** 2
    vec[7] = 1.0 if my_hp <= 3 else 0.0
    vec[8] = hp_rank / 4.0
    vec[9] = (my_hp - leader_hp) / 10.0
    vec[10] = (my_hp - lowest_alive_hp) / 10.0
    vec[11] = icm_ev / 30.0
    for j in range(4):
        vec[12 + j] = (alive_hps[j] / 10.0) if j < len(alive_hps) else 0.0
    vec[16] = min(1.5, float(elixir) / 20.0)
    vec[17] = min(1.5, float(total_sell_val) / 30.0)
    vec[18] = min(1.5, float(elixir + total_sell_val) / 40.0)  # net liquid wealth!
    vec[19] = min(1.0, float(loss_bonuses) / 5.0)
    vec[20] = min(1.0, float(quest_tier) / 3.0)
    vec[21] = 1.0 if has_extra_team_size else 0.0
    vec[22] = min(1.0, float(num_equipments) / 3.0)
    vec[23] = min(1.0, float(num_dummies) / 2.0)
    vec[24] = min(1.5, n_distinct / 7.0)
    vec[25] = min(1.0, n_1s / 6.0)
    vec[26] = min(1.0, n_2s / 6.0)
    vec[27] = min(1.0, n_3s / 4.0)
    vec[28] = min(1.0, n_4s / 2.0)
    vec[29] = min(1.0, n_pairs_2s / 5.0)
    vec[30] = min(1.0, n_pairs_3s / 4.0)
    vec[31] = min(1.0, n_one_away_3s / 3.0)
    vec[32] = min(1.5, total_star_pwr / 60.0)
    vec[33] = min(1.0, active_syns / 10.0)
    vec[34] = float(np.clip(board_win_prob, 0.0, 1.0))
    vec[35] = float(np.clip(avg_opp_power_ratio, 0.2, 2.5)) / 2.5
    vec[36] = 1.0 if is_post_deploy else 0.0

    # 12 trait counts
    base_tr = 37
    for i, tr in enumerate(TRAIT_ORDER):
        vec[base_tr + i] = min(1.0, tc.get(tr, 0) / 6.0)

    # 5 ruler one-hot
    base_r = base_tr + len(TRAIT_ORDER)  # 48
    vec[base_r + RULER_IDX.get(str(ruler_id or "royale_king"), 0)] = 1.0

    # 5 tier star-weighted counts
    base_t = base_r + len(RULER_ORDER)  # 54
    for i, lbl in enumerate(("S", "A", "B", "C", "D")):
        vec[base_t + i] = min(1.0, tier_counts[lbl] / 12.0)

    # Stockfish v3 Royale King & S12 enriched features (indices 59..66)
    base_v3 = LEGACY_VALUE_FEAT_DIM
    n_4trait_active = sum(1 for v in tc.values() if v >= 4)
    n_3of4_strong = sum(1 for tr, v in tc.items() if tr in _STRONG_4TRAITS and v == 3)
    n_one_away_4s = sum(1 for cnt in copies_clean.values() if cnt == 7)
    n_2s_deep = sum(1 for nm, cnt in copies_clean.items() if 2 <= cnt < 4 and unit_costs.get(nm, 3) <= 3)
    deep_2s_ratio = float(n_2s_deep) / float(max(1, n_2s))
    has_spear_atm = 1.0 if any(is_free_cycle_troop(nm) and cnt == 1 for nm, cnt in copies_clean.items()) else 0.0
    slots_used = sum(bin(cnt).count("1") for cnt in copies_clean.values())
    bench_util = min(1.2, float(slots_used) / float(max(1, cap + 5)))
    is_rk = 1.0 if str(ruler_id or "royale_king") == "royale_king" else 0.0
    rk_loss_budget = (max(0.0, float(my_hp - 1)) / 9.0) * is_rk

    vec[base_v3 + 0] = min(1.0, float(n_4trait_active) / 2.0)
    vec[base_v3 + 1] = min(1.0, float(n_3of4_strong) / 2.0)
    vec[base_v3 + 2] = min(1.0, float(n_one_away_4s) / 2.0)
    vec[base_v3 + 3] = deep_2s_ratio
    vec[base_v3 + 4] = has_spear_atm
    vec[base_v3 + 5] = bench_util
    vec[base_v3 + 6] = rk_loss_budget
    vec[base_v3 + 7] = float(np.clip(pool_uncontested_ratio, 0.0, 1.0))

    return vec


def _softmax(x):
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


class TournamentValueNet:
    """Pure-NumPy MLP predicting `(P(#1), P(#2), P(#3), P(#4))` and `E[Trophies]` in `< 0.05 ms`."""

    def __init__(self, weights=None, mean=None, std=None):
        self.weights = weights  # dict: W1, b1, W2, b2, W3, b3
        self.mean = mean
        self.std = std

    @property
    def ready(self):
        return self.weights is not None

    @classmethod
    def load(cls, path=DEFAULT_VALUE_NET_PATH):
        if not path or not os.path.isfile(path):
            return cls()
        try:
            data = np.load(path)
            w = {k: data[k].astype(np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
            mean = data["feat_mean"].astype(np.float32)
            std = np.maximum(data["feat_std"].astype(np.float32), MIN_FEAT_STD)
            return cls(weights=w, mean=mean, std=std)
        except Exception as e:
            logger.warning(f"[P3] Failed to load TournamentValueNet {path}: {e}")
            return cls()

    def save(self, path=DEFAULT_VALUE_NET_PATH):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(
            path,
            feat_mean=self.mean.astype(np.float32),
            feat_std=self.std.astype(np.float32),
            **{k: v.astype(np.float32) for k, v in self.weights.items()},
        )

    def predict_batch(self, x_batch: np.ndarray):
        """Return `(place_probs[N, 4], expected_trophies[N], top2_prob[N])`."""
        if not self.ready:
            n = x_batch.shape[0]
            p = np.full((n, 4), 0.25, dtype=np.float32)
            return p, np.zeros((n,), dtype=np.float32), np.full((n,), 0.5, dtype=np.float32)
        xf = x_batch.astype(np.float32)
        exp_dim = self.mean.shape[0]
        if xf.shape[1] > exp_dim:
            xf = xf[:, :exp_dim]
        elif xf.shape[1] < exp_dim:
            pad = np.zeros((xf.shape[0], exp_dim - xf.shape[1]), dtype=np.float32)
            xf = np.concatenate([xf, pad], axis=1)
        x = np.clip((xf - self.mean) / self.std, -MAX_FEAT_Z, MAX_FEAT_Z)
        h1 = np.maximum(0.0, x @ self.weights["W1"] + self.weights["b1"])
        h2 = np.maximum(0.0, h1 @ self.weights["W2"] + self.weights["b2"])
        logits = h2 @ self.weights["W3"] + self.weights["b3"]
        probs = _softmax(logits)
        ev = probs @ TROPHY_VEC
        top2 = probs[:, 0] + probs[:, 1]
        return probs, ev, top2

    def evaluate(self, state_vec: np.ndarray):
        probs, ev, top2 = self.predict_batch(state_vec[None, :])
        p = probs[0]
        return {
            "p_place": [float(p[0]), float(p[1]), float(p[2]), float(p[3])],
            "p_top1": float(p[0]),
            "p_top2": float(top2[0]),
            "expected_trophies": float(ev[0]),
        }
