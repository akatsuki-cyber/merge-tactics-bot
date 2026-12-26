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


def icm_placement_probs(hps, self_idx=0):
    """Exact Malmuth-Harville placement probabilities `(P(#1)..P(#4))` + `ev` + `p_top2`."""
    alive = [(i, max(0.0, float(h))) for i, h in enumerate(hps or ()) if h > 0]
    probs = [0.0, 0.0, 0.0, 0.0]
    if not alive:
        probs[3] = 1.0
        return {"p_place": probs, "p_top1": 0.0, "p_top2": 0.0, "ev": TROPHY_PAYOUTS[3]}
    alive_ids = {i for i, _ in alive}
    if self_idx not in alive_ids:
        slot = min(3, len(alive))
        probs[slot] = 1.0
        return {
            "p_place": probs,
            "p_top1": probs[0],
            "p_top2": probs[0] + probs[1],
            "ev": TROPHY_PAYOUTS[slot],
        }
    if len(alive) == 1:
        probs[0] = 1.0
        return {"p_place": probs, "p_top1": 1.0, "p_top2": 1.0, "ev": TROPHY_PAYOUTS[0]}

    weights = [h ** 1.35 for _, h in alive]
    pos_self = next(k for k, (idx, _) in enumerate(alive) if idx == self_idx)

    def _mh_probs(rem_indices, rem_weights, depth, mult):
        total_w = sum(rem_weights)
        if total_w <= 0.0 or len(rem_indices) == 1:
            if pos_self in rem_indices:
                probs[min(3, depth)] += mult
            return
        for j, idx in enumerate(rem_indices):
            p = rem_weights[j] / total_w
            if idx == pos_self:
                probs[min(3, depth)] += mult * p
            else:
                sub_idx = rem_indices[:j] + rem_indices[j + 1 :]
                sub_w = rem_weights[:j] + rem_weights[j + 1 :]
                _mh_probs(sub_idx, sub_w, depth + 1, mult * p)

    _mh_probs(list(range(len(alive))), weights, 0, 1.0)
    ev = sum(probs[k] * TROPHY_PAYOUTS[k] for k in range(4))
    return {
        "p_place": probs,
        "p_top1": probs[0],
        "p_top2": probs[0] + probs[1],
        "ev": ev,
    }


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


# ---------------------------------------------------------------------------
# Stockfish P4 — Exact Markovian 4-Player ICM (Ghost Rounds + Negative HP Overflow)
# ---------------------------------------------------------------------------

def _strength_mh_equity(hps_pos, strengths, self_idx, already_dead_count):
    """Strength-weighted Malmuth-Harville continuation equity over surviving players."""
    alive = [
        (i, max(0.0, float(hps_pos[i])), max(0.25, float(strengths[i])))
        for i in range(len(hps_pos))
        if hps_pos[i] > 0
    ]
    n_alive = len(alive)
    if n_alive == 0:
        return TROPHY_PAYOUTS[min(3, already_dead_count)]
    pos_self = next((k for k, (idx, _, _) in enumerate(alive) if idx == self_idx), None)
    if pos_self is None:
        return TROPHY_PAYOUTS[min(3, n_alive)]
    if n_alive == 1:
        return TROPHY_PAYOUTS[0]

    # Top `n_alive` payouts belong to the surviving players
    payouts = TROPHY_PAYOUTS[:n_alive]
    weights = [(h ** 1.35) * (s ** 0.85) for _, h, s in alive]

    def _mh(rem_idx, rem_w, depth):
        tw = sum(rem_w)
        if tw <= 0.0:
            return payouts[depth]
        if len(rem_idx) == 1:
            return payouts[depth] if rem_idx[0] == pos_self else 0.0
        ev = 0.0
        for j, idx in enumerate(rem_idx):
            p = rem_w[j] / tw
            if idx == pos_self:
                ev += p * payouts[depth]
            elif depth + 1 < len(payouts):
                ev += p * _mh(rem_idx[:j] + rem_idx[j + 1 :], rem_w[:j] + rem_w[j + 1 :], depth + 1)
        return ev

    return _mh(list(range(n_alive)), weights, 0)


def _evaluate_post_round_state(signed_hps, was_alive_mask, strengths, self_idx):
    """Evaluate exact equity after 1 combat round, resolving simultaneous KOs via negative HP overflow.

    Official Merge Tactics tie-breaker: when >= 2 players drop to `<= 0` HP on the
    exact same round, the player with the HIGHER (less negative) HP finishes ahead
    (e.g., `-1 HP` takes #2 (+15) while `-3 HP` takes #3 (-10) — a 25-trophy swing!).
    """
    survivors = [i for i in range(4) if was_alive_mask[i] and signed_hps[i] > 0]
    newly_dead = [i for i in range(4) if was_alive_mask[i] and signed_hps[i] <= 0]
    already_dead = sum(1 for a in was_alive_mask if not a)

    if self_idx in newly_dead:
        # Newly dead players occupy placement slots `len(survivors) .. len(survivors) + len(newly_dead) - 1`
        # ordered by descending signed HP (less negative = better placement!).
        my_hp = signed_hps[self_idx]
        strictly_better = sum(1 for i in newly_dead if signed_hps[i] > my_hp)
        tied = sum(1 for i in newly_dead if signed_hps[i] == my_hp)
        base_slot = len(survivors) + strictly_better
        # Exact average over tied slots when negative HP is identical
        slots = [min(3, base_slot + k) for k in range(max(1, tied))]
        return sum(TROPHY_PAYOUTS[s] for s in slots) / len(slots)

    if self_idx not in survivors:
        return TROPHY_PAYOUTS[min(3, 4 - already_dead)]

    # Self survived!
    hps_pos = [signed_hps[i] if i in survivors else 0 for i in range(4)]
    return _strength_mh_equity(hps_pos, strengths, self_idx, already_dead + len(newly_dead))


def _default_round_dmg_pmf(round_num):
    """Compact parametric loss-damage PMF `[(dmg_int, prob), ...]` by round."""
    if round_num <= 2:
        return ((2, 0.50), (3, 0.40), (4, 0.10))
    if round_num <= 4:
        return ((2, 0.20), (3, 0.35), (4, 0.30), (5, 0.15))
    return ((2, 0.10), (3, 0.25), (4, 0.30), (5, 0.20), (6, 0.15))


def _win_prob_from_strength(sa, sb):
    sa_c = max(0.20, float(sa))
    sb_c = max(0.20, float(sb))
    return sa_c / (sa_c + sb_c)


def markov_icm_ev_from_dmg_dist(
    all_hps,
    self_idx=0,
    dmg_probs_15=None,
    round_num=4,
    strengths=None,
    next_opp_is_ghost=False,
    known_opp_idx=None,
):
    """Exact 1-step Markovian expected tournament trophies from a 15-bin damage PMF `[-7..+7]`.

    Directly connects `SpatialCombatSurrogate`'s 15-class signed damage output
    (`bin k -> signed_dmg = k - 7`, where `> 0` deals damage to opponent, `< 0`
    deals damage to us) to 4-player tournament equity with Ghost Round asymmetry
    and simultaneous-KO negative-HP overflow tie-breaking!
    """
    hps = [max(0, int(h)) for h in (all_hps or [10, 10, 10, 10])[:4]]
    while len(hps) < 4:
        hps.append(0)
    self_idx = max(0, min(3, int(self_idx)))
    str_vec = [1.0, 1.0, 1.0, 1.0]
    if strengths is not None:
        for i in range(min(4, len(strengths))):
            str_vec[i] = max(0.25, float(strengths[i]))

    was_alive = [h > 0 for h in hps]
    alive_ids = [i for i in range(4) if was_alive[i]]
    if not was_alive[self_idx]:
        return TROPHY_PAYOUTS[min(3, len(alive_ids))]
    if len(alive_ids) <= 1:
        return TROPHY_PAYOUTS[0]

    # Normalize 15-bin damage PMF (bin idx 0..14 -> signed dmg -7..+7)
    if dmg_probs_15 is None or len(dmg_probs_15) != 15:
        # Build neutral 50/50 PMF from parametric round damage
        pmf = _default_round_dmg_pmf(round_num)
        self_outcomes = [(-d, 0.5 * p) for d, p in pmf] + [(d, 0.5 * p) for d, p in pmf]
    else:
        tot = float(sum(max(0.0, float(x)) for x in dmg_probs_15))
        if tot <= 1e-9:
            pmf = _default_round_dmg_pmf(round_num)
            self_outcomes = [(-d, 0.5 * p) for d, p in pmf] + [(d, 0.5 * p) for d, p in pmf]
        else:
            self_outcomes = [
                (k - 7, float(dmg_probs_15[k]) / tot)
                for k in range(15)
                if float(dmg_probs_15[k]) > 1e-6
            ]

    opp_ids = [i for i in alive_ids if i != self_idx]
    other_dmg_pmf = _default_round_dmg_pmf(round_num)
    # Use 2-point compressed PMF for the OTHER table to keep exact O(1) latency (< 0.2 ms)
    other_low = int(round(sum(d * p for d, p in other_dmg_pmf) - 1.0))
    other_high = int(round(sum(d * p for d, p in other_dmg_pmf) + 1.0))
    other_compact = ((max(1, other_low), 0.55), (max(2, other_high), 0.45))

    def _ev_for_pairing(opp_idx, is_ghost, other_pair):
        ev = 0.0
        if other_pair is None:
            # 2-player 1v1: only our fight happens
            for sd, ps in self_outcomes:
                sh = list(hps)
                if sd < 0:
                    sh[self_idx] -= (-sd)
                elif sd > 0 and not is_ghost and opp_idx is not None:
                    sh[opp_idx] -= sd
                ev += ps * _evaluate_post_round_state(sh, was_alive, str_vec, self_idx)
            return ev

        oa, ob, other_is_ghost = other_pair
        p_oa_win = _win_prob_from_strength(str_vec[oa], str_vec[ob])
        # Joint outcomes of our match × other match
        other_events = []
        for od, pod in other_compact:
            # oa wins -> ob takes `od` only if ob is NOT a ghost
            other_events.append((ob if not other_is_ghost else None, od, p_oa_win * pod))
            # ob wins -> oa always takes `od` (oa is live!)
            other_events.append((oa, od, (1.0 - p_oa_win) * pod))

        for sd, ps in self_outcomes:
            for loser_o, od, po in other_events:
                sh = list(hps)
                if sd < 0:
                    sh[self_idx] -= (-sd)
                elif sd > 0 and not is_ghost and opp_idx is not None:
                    sh[opp_idx] -= sd
                if loser_o is not None:
                    sh[loser_o] -= od
                ev += ps * po * _evaluate_post_round_state(sh, was_alive, str_vec, self_idx)
        return ev

    # Enumerate exact pairings according to alive player count
    if len(alive_ids) == 2:
        return _ev_for_pairing(opp_ids[0], False, None)

    if len(alive_ids) == 3:
        o1, o2 = opp_ids[0], opp_ids[1]
        if next_opp_is_ghost:
            # We fight a ghost (takes 0 dmg on our win!); (o1, o2) fight each other live!
            return _ev_for_pairing(None, True, (o1, o2, False))
        # We fight one live opponent, the other opponent fights a ghost of one of the live pair
        if known_opp_idx in opp_ids:
            other_live = o2 if known_opp_idx == o1 else o1
            # Ghost is randomly copy of self or known_opp_idx -> approximate ghost strength by mean
            return _ev_for_pairing(known_opp_idx, False, (other_live, known_opp_idx, True))
        ev1 = _ev_for_pairing(o1, False, (o2, o1, True))
        ev2 = _ev_for_pairing(o2, False, (o1, o2, True))
        return 0.5 * (ev1 + ev2)

    # 4 alive players: 3 pairings (or 1 exact pairing if `known_opp_idx` specified)
    if known_opp_idx in opp_ids:
        rem = [o for o in opp_ids if o != known_opp_idx]
        return _ev_for_pairing(known_opp_idx, False, (rem[0], rem[1], False))
    total_ev = 0.0
    for opp in opp_ids:
        rem = [o for o in opp_ids if o != opp]
        total_ev += _ev_for_pairing(opp, False, (rem[0], rem[1], False))
    return total_ev / len(opp_ids)


def analyze_icm_markov(
    all_hps,
    self_idx=0,
    round_num=4,
    strengths=None,
    next_opp_is_ghost=False,
    self_dmg_probs=None,
    known_opp_idx=None,
):
    """Exact Stockfish P4 Markovian 4-player ICM analysis (Ghost Rounds + Negative HP Overflow).

    Strictly generalizes `analyze_icm()`:
    - On a Ghost Round (`next_opp_is_ghost=True`), winning deals `0` HP to live
      opponents while losing still risks KO — accurately reducing offensive
      marginal swing when healthy while keeping survival urgency high at low HP!
    - Resolves simultaneous KOs (`<= 0 HP`) via exact negative-HP overflow
      (`-1 HP` beats `-3 HP` = 25-trophy #2 vs #3 cliff!).
    - Integrates full 15-bin damage distribution when provided by `SpatialCombatSurrogate`.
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

    pmf = _default_round_dmg_pmf(round_num)
    # Build win-only & loss-only 15-bin conditional PMFs (or split `self_dmg_probs` if provided)
    win_pmf_15 = [0.0] * 15
    loss_pmf_15 = [0.0] * 15
    if self_dmg_probs is not None and len(self_dmg_probs) == 15:
        w_sum = sum(max(0.0, float(self_dmg_probs[k])) for k in range(8, 15))
        l_sum = sum(max(0.0, float(self_dmg_probs[k])) for k in range(0, 7))
        if w_sum > 1e-6:
            for k in range(8, 15):
                win_pmf_15[k] = max(0.0, float(self_dmg_probs[k])) / w_sum
        if l_sum > 1e-6:
            for k in range(0, 7):
                loss_pmf_15[k] = max(0.0, float(self_dmg_probs[k])) / l_sum
    if sum(win_pmf_15) <= 1e-6:
        for d, p in pmf:
            win_pmf_15[min(14, 7 + d)] += p
    if sum(loss_pmf_15) <= 1e-6:
        for d, p in pmf:
            loss_pmf_15[max(0, 7 - d)] += p

    eq_win = markov_icm_ev_from_dmg_dist(
        hps,
        self_idx=self_idx,
        dmg_probs_15=win_pmf_15,
        round_num=round_num,
        strengths=strengths,
        next_opp_is_ghost=next_opp_is_ghost,
        known_opp_idx=known_opp_idx,
    )
    eq_loss = markov_icm_ev_from_dmg_dist(
        hps,
        self_idx=self_idx,
        dmg_probs_15=loss_pmf_15,
        round_num=round_num,
        strengths=strengths,
        next_opp_is_ghost=next_opp_is_ghost,
        known_opp_idx=known_opp_idx,
    )
    if self_dmg_probs is not None and len(self_dmg_probs) == 15:
        eq_now = markov_icm_ev_from_dmg_dist(
            hps,
            self_idx=self_idx,
            dmg_probs_15=self_dmg_probs,
            round_num=round_num,
            strengths=strengths,
            next_opp_is_ghost=next_opp_is_ghost,
            known_opp_idx=known_opp_idx,
        )
    else:
        str_vec = [1.0, 1.0, 1.0, 1.0]
        if strengths is not None:
            for i in range(min(4, len(strengths))):
                str_vec[i] = max(0.25, float(strengths[i]))
        eq_now = _strength_mh_equity(hps, str_vec, self_idx, 4 - alive_count)

    swing = max(0.0, eq_win - eq_loss)
    # Exact probability of KO conditional on losing the round (`dmg >= self_hp`)
    ko_risk = sum(loss_pmf_15[k] for k in range(0, 7) if (7 - k) >= self_hp)
    # Blend exact discrete KO probability with smooth tail proximity so HP=4 vs 5 stays smooth
    exp_dmg = sum((7 - k) * loss_pmf_15[k] for k in range(0, 7))
    smooth_ko = 1.0 / (1.0 + math.exp((self_hp - exp_dmg) * 1.15))
    ko_risk = 0.60 * ko_risk + 0.40 * smooth_ko

    raw_urg = 0.75 + (swing / 22.0) + 0.35 * ko_risk
    urgency = max(0.70, min(1.65, raw_urg))

    opp_indices = [i for i in range(4) if i != self_idx and hps[i] > 0]
    low_opps = sum(1 for o in opp_indices if hps[o] <= 4)
    bubble_survival = (
        alive_count >= 3
        and self_hp <= 4
        and (low_opps >= 1 or swing >= 14.0 or ko_risk >= 0.45)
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
