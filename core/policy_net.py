"""
Stockfish P5 — Neural Policy Network pi_theta(a | s) (Pure NumPy `< 5 us` Runtime).

Scores every legal shop decision `(card, tag)` alongside `STOP` (hold/bank elixir)
using the full `59`-dim macro state encoding (`encode_tournament_state`, covering
all 5 rulers, lobby HPs, ICM, pairs, liquid wealth, traits, tiers) concatenated
with a `25`-dim structured action encoding (`POLICY_FEAT_DIM = 84`):

    f_theta(s, a) -> scalar preference logit
    pi_theta(a | s) = softmax_a( f_theta(s, a) / temperature )

Trained via Advantage-Weighted Regression (AWR) from strictly symmetric 4-player
multi-ruler self-play trajectories (`ml/train_p5_selfplay.py`), where each action
is weighted by its on-policy tournament trophy advantage `A(s, a) = R - V_phi(s)`.
"""

import logging
import os

import numpy as np

from config.target_comp import _TIER_OF
from config.traits import shared_traits_with, thresholds_completed
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from core.tournament_value_net import MAX_FEAT_Z, MIN_FEAT_STD, VALUE_FEAT_DIM

logger = logging.getLogger(__name__)

DEFAULT_POLICY_NET_PATH = os.path.join("models", "policy_net.npz")

ACTION_TAGS = (
    "merge",
    "spear_merge",
    "merge_sell",
    "synergy",
    "plan_new",
    "spear_cycle",
    "cycle",
    "denial",
    "stop",
)
ACTION_TAG_IDX = {t: i for i, t in enumerate(ACTION_TAGS)}  # 9 action categories
ACTION_FEAT_DIM = len(ACTION_TAGS) + 16  # 9 + 16 = 25 dims
POLICY_FEAT_DIM = VALUE_FEAT_DIM + ACTION_FEAT_DIM  # 59 + 25 = 84 dims


def encode_action_features(
    *,
    card=None,
    tag="stop",
    copies=None,
    elixir=0,
    effective_cost=None,
    active_troops=None,
    carry_troops=None,
    pool_draw_prob=0.0,
    delta_v_phi=0.0,
    bellman_roll_ev=0.0,
) -> np.ndarray:
    """Encode a candidate shop action `(card, tag)` or `STOP` into `ACTION_FEAT_DIM = 25` floats."""
    v = np.zeros((ACTION_FEAT_DIM,), dtype=np.float32)
    t_norm = str(tag or "stop").lower()
    if card is None or t_norm.startswith(("stop", "hold", "saving", "bellman_hold", "ghost_econ", "surrogate_strong", "nothing")):
        t_key = "stop"
    elif t_norm in ACTION_TAG_IDX:
        t_key = t_norm
    else:
        t_key = "cycle"
    v[ACTION_TAG_IDX[t_key]] = 1.0

    base = len(ACTION_TAGS)  # 9
    if card is None or t_key == "stop":
        v[base + 14] = float(np.clip(delta_v_phi / 10.0, -2.0, 2.0))
        v[base + 15] = float(np.clip(bellman_roll_ev / 5.0, -2.0, 2.0))
        return v

    copies_map = copies or {}
    name = card.name
    cost = float(getattr(card, "cost", unit_costs.get(name, 3)))
    eff_c = float(cost if effective_cost is None else effective_cost)
    cur = int(copies_map.get(name, 0))
    nxt = cur + 1
    nxt_star = 4 if nxt >= 8 else (3 if nxt >= 4 else (2 if nxt >= 2 else 1))
    is_merge = bool(getattr(card, "is_merge", False)) or (cur in (1, 3, 7))
    active = list(active_troops) if active_troops is not None else [k for k, cnt in copies_map.items() if cnt > 0]
    carries = list(carry_troops) if carry_troops is not None else [k for k, cnt in copies_map.items() if cnt >= 2]
    syn_comp = thresholds_completed(active, name) if cur == 0 else 0
    shared_c = shared_traits_with(carries, name)
    tier_lbl = _TIER_OF.get(name, "B")
    tier_val = {"S": 1.0, "A": 0.75, "B": 0.50, "C": 0.25, "D": 0.0}.get(tier_lbl, 0.50)

    # Net elixir change (accounting for merge refund + immediate cycle cashout)
    net_elx = -eff_c
    if cur in (1, 3, 7):
        net_elx += 1.0
    if t_key in ("cycle", "spear_cycle", "spear_merge", "merge_sell"):
        net_elx += float(sell_value(name, star=nxt_star))

    v[base + 0] = cost / 5.0
    v[base + 1] = eff_c / 5.0
    v[base + 2] = float(np.clip((elixir + net_elx) / 15.0, 0.0, 1.5))
    v[base + 3] = float(np.clip(net_elx / 5.0, -1.5, 1.5))
    v[base + 4] = 1.0 if is_merge else 0.0
    v[base + 5] = min(1.0, cur / 7.0)
    v[base + 6] = nxt_star / 4.0
    v[base + 7] = 1.0 if cur == 3 else 0.0  # instant 3*!
    v[base + 8] = 1.0 if cur == 1 else 0.0  # instant 2*!
    v[base + 9] = 1.0 if cur == 2 else 0.0  # 3rd copy builder
    v[base + 10] = tier_val
    v[base + 11] = min(1.0, syn_comp / 2.0)
    v[base + 12] = min(1.0, shared_c / 3.0)
    v[base + 13] = float(np.clip(pool_draw_prob, 0.0, 1.0))
    v[base + 14] = float(np.clip(delta_v_phi / 10.0, -2.0, 2.0))
    v[base + 15] = float(np.clip(bellman_roll_ev / 5.0, -2.0, 2.0))
    return v


def _softmax_1d(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


class PolicyNet:
    """Pure-NumPy MLP scoring `(state_59, action_25) -> logit` in `< 5 us`."""

    def __init__(self, weights=None, mean=None, std=None):
        self.weights = weights  # dict: W1, b1, W2, b2, W3, b3
        self.mean = mean
        self.std = std

    @property
    def ready(self):
        return self.weights is not None

    @classmethod
    def load(cls, path=DEFAULT_POLICY_NET_PATH):
        if not path or not os.path.isfile(path):
            return cls()
        try:
            data = np.load(path)
            w = {k: data[k].astype(np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
            mean = data["feat_mean"].astype(np.float32)
            std = np.maximum(data["feat_std"].astype(np.float32), MIN_FEAT_STD)
            return cls(weights=w, mean=mean, std=std)
        except Exception as e:
            logger.warning(f"[P5] Failed to load PolicyNet {path}: {e}")
            return cls()

    def save(self, path=DEFAULT_POLICY_NET_PATH):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(
            path,
            feat_mean=self.mean.astype(np.float32),
            feat_std=self.std.astype(np.float32),
            **{k: v.astype(np.float32) for k, v in self.weights.items()},
        )

    def score_batch(self, x_batch: np.ndarray) -> np.ndarray:
        """Return scalar action preference logits `(N,)` for batch `(N, POLICY_FEAT_DIM)`."""
        if not self.ready:
            return np.zeros((x_batch.shape[0],), dtype=np.float32)
        xf = x_batch.astype(np.float32)
        exp_dim = self.mean.shape[0]
        if xf.shape[1] > exp_dim:
            # Gracefully align legacy 59+25=84 checkpoints when state_vec has 67 dims!
            s_exp = exp_dim - ACTION_FEAT_DIM
            if s_exp > 0 and xf.shape[1] >= ACTION_FEAT_DIM:
                xf = np.concatenate([xf[:, :s_exp], xf[:, -ACTION_FEAT_DIM:]], axis=1)
            else:
                xf = xf[:, :exp_dim]
        elif xf.shape[1] < exp_dim:
            pad = np.zeros((xf.shape[0], exp_dim - xf.shape[1]), dtype=np.float32)
            xf = np.concatenate([xf, pad], axis=1)
        x = np.clip((xf - self.mean) / self.std, -MAX_FEAT_Z, MAX_FEAT_Z)
        h1 = np.maximum(0.0, x @ self.weights["W1"] + self.weights["b1"])
        h2 = np.maximum(0.0, h1 @ self.weights["W2"] + self.weights["b2"])
        logits = (h2 @ self.weights["W3"] + self.weights["b3"]).reshape(-1)
        return logits

    def action_distribution(self, state_vec: np.ndarray, action_vecs, temperature: float = 1.0):
        """Return `(probs[K], logits[K])` over `K` legal candidate actions in one batch."""
        if not action_vecs:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        k = len(action_vecs)
        s_rep = np.repeat(state_vec[None, :].astype(np.float32), k, axis=0)
        a_mat = np.stack(action_vecs, axis=0).astype(np.float32)
        x = np.concatenate([s_rep, a_mat], axis=1)
        logits = self.score_batch(x)
        t = max(0.05, float(temperature))
        probs = _softmax_1d(logits / t)
        return probs, logits


_POLICY_NET_CACHE = {}


def get_shared_policy_net(path=DEFAULT_POLICY_NET_PATH) -> PolicyNet:
    key = path or "__none__"
    inst = _POLICY_NET_CACHE.get(key)
    if inst is None:
        inst = PolicyNet.load(path)
        _POLICY_NET_CACHE[key] = inst
    return inst
