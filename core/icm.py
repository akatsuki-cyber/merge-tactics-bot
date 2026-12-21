"""
4-Player Tournament Equity (ICM) engine for Merge Tactics (P4 — Stockfish).

Merge Tactics trophy payouts are sharply non-linear:
    #1 -> +30   #2 -> +15   #3 -> -10   #4 -> -25

The +15 vs -10 cliff between #2 and #3 (25-trophy swing!) dominates optimal
risk management:
- When 3-4 players are alive and both we and another player are low HP (<= 4),
  the marginal trophy value of winning the next round (`delta_icm`) spikes to
  +18..+28 trophies -> go aggressive All-In to survive onto Top 2!
- When we have a comfortable HP cushion (>= 7) while 2 opponents are near KO,
  losing one round barely dents Top-2 equity (`delta_icm` ~ +5..+8) -> stay
  greedy to cap a 3* board for #1 (+30)!
"""

from dataclasses import dataclass
import math

TROPHY_PAYOUTS = (30.0, 15.0, -10.0, -25.0)


@dataclass(frozen=True)
class ICMAnalysis:
    """Exact 4-player tournament equity and next-round urgency metrics."""

    alive_count: int
    self_hp: int
    equity_now: float
    equity_if_win: float
    equity_if_loss: float
    marginal_swing: float  # equity_if_win - equity_if_loss (trophies)
    ko_risk: float         # probability of elimination on a loss [0..1]
    urgency: float         # normalized combat urgency multiplier [0.65 .. 1.65]
    bubble_survival: bool  # True when securing Top 2 dominates greedy scaling


def _expected_trophies_alive(hps, self_idx=0):
    """Exact Malmuth-Harville ICM trophy expectation over surviving players.

    Uses survival-power weights `w_i = hp_i ** 1.35` (calibrated so low-HP
    players face steeper elimination probability than linear chip ICM).
    Eliminated players (`hp <= 0`) occupy the bottom payout slots.
    """
    n_total = len(hps)
    alive = [(i, max(0.0, float(h))) for i, h in enumerate(hps) if h > 0]
    if not alive:
        return TROPHY_PAYOUTS[-1]
    if self_idx not in {i for i, _ in alive}:
        # Already eliminated: assign worst available dead slot
        return TROPHY_PAYOUTS[min(3, len(alive))]
    if len(alive) == 1:
        return TROPHY_PAYOUTS[0]

    # Top `k` payouts belong to the `k` currently alive players
    payouts = TROPHY_PAYOUTS[: len(alive)]
    weights = [h ** 1.35 for _, h in alive]
    pos_self = next(k for k, (idx, _) in enumerate(alive) if idx == self_idx)

    # Exact recursive Malmuth-Harville over <= 4 players (at most 24 permutations -> < 15 us!)
    def _mh_equity(rem_indices, rem_weights, depth):
        total_w = sum(rem_weights)
        if total_w <= 0.0:
            return payouts[depth]
        if len(rem_indices) == 1:
            return payouts[depth] if rem_indices[0] == pos_self else 0.0
        ev = 0.0
        for j, idx in enumerate(rem_indices):
            p = rem_weights[j] / total_w
            if idx == pos_self:
                ev += p * payouts[depth]
            elif depth + 1 < len(payouts):
                sub_idx = rem_indices[:j] + rem_indices[j + 1 :]
                sub_w = rem_weights[:j] + rem_weights[j + 1 :]
                ev += p * _mh_equity(sub_idx, sub_w, depth + 1)
        return ev

    return _mh_equity(list(range(len(alive))), weights, 0)


def analyze_icm(all_hps, self_idx=0, round_num=4):
    """Compute exact 4-player ICM equity & next-round combat urgency.

    Args:
        all_hps: sequence of up to 4 player HPs (0 = eliminated).
                 If None or < 2 entries, synthesizes a neutral 4-player lobby.
        self_idx: index of our player in `all_hps` (default 0).
        round_num: current round (scales expected battle damage).
    """
    if not all_hps or len(all_hps) < 2:
        hps = [10, 10, 10, 10]
        self_idx = 0
    else:
        hps = [max(0, int(h)) for h in all_hps[:4]]
        while len(hps) < 4:
            hps.append(0)
        self_idx = max(0, min(3, int(self_idx)))

    self_hp = hps[self_idx]
    alive_count = sum(1 for h in hps if h > 0)
    if self_hp <= 0 or alive_count <= 1:
        eq = TROPHY_PAYOUTS[0] if self_hp > 0 else TROPHY_PAYOUTS[-1]
        return ICMAnalysis(
            alive_count=alive_count,
            self_hp=self_hp,
            equity_now=eq,
            equity_if_win=eq,
            equity_if_loss=eq,
            marginal_swing=0.0,
            ko_risk=0.0,
            urgency=1.0,
            bubble_survival=False,
        )

    # Expected HP damage on a round loss scales with round (R1-2: ~2.5, R3-4: ~3.5, R5+: ~4.5)
    exp_dmg = 2.5 if round_num <= 2 else (3.5 if round_num <= 4 else 4.5)
    opp_indices = [i for i in range(4) if i != self_idx and hps[i] > 0]

    eq_now = _expected_trophies_alive(hps, self_idx=self_idx)

    # Scenario A: We WIN next round -> average over which alive opponent takes damage
    # (plus other pairing also deals damage to one loser when 4 alive)
    win_evs = []
    for opp in opp_indices:
        h_win = list(hps)
        h_win[opp] = max(0.0, h_win[opp] - exp_dmg)
        if len(opp_indices) >= 3:
            # Other two opponents fight each other -> reduce weakest slightly in expectation
            others = [o for o in opp_indices if o != opp]
            for o in others:
                h_win[o] = max(0.0, h_win[o] - 0.5 * exp_dmg)
        win_evs.append(_expected_trophies_alive(h_win, self_idx=self_idx))
    eq_win = sum(win_evs) / len(win_evs)

    # Scenario B: We LOSE next round -> we take `exp_dmg` (may be eliminated!)
    h_loss = list(hps)
    h_loss[self_idx] = max(0.0, h_loss[self_idx] - exp_dmg)
    if len(opp_indices) >= 3:
        others = sorted(opp_indices, key=lambda o: h_loss[o])
        h_loss[others[0]] = max(0.0, h_loss[others[0]] - 0.5 * exp_dmg)
    eq_loss = _expected_trophies_alive(h_loss, self_idx=self_idx)

    swing = max(0.0, eq_win - eq_loss)
    # Smooth KO risk curve around `exp_dmg`
    ko_risk = 1.0 / (1.0 + math.exp((self_hp - exp_dmg) * 1.15))

    # Normalize marginal swing around a baseline ~11-trophy swing -> [0.70 .. 1.65]
    raw_urg = 0.75 + (swing / 22.0) + 0.35 * ko_risk
    urgency = max(0.70, min(1.65, raw_urg))

    low_opps = sum(1 for o in opp_indices if hps[o] <= 4)
    bubble_survival = (
        alive_count >= 3
        and self_hp <= 4
        and (low_opps >= 1 or swing >= 14.0)
    )

    return ICMAnalysis(
        alive_count=alive_count,
        self_hp=self_hp,
        equity_now=eq_now,
        equity_if_win=eq_win,
        equity_if_loss=eq_loss,
        marginal_swing=swing,
        ko_risk=ko_risk,
        urgency=urgency,
        bubble_survival=bubble_survival,
    )
