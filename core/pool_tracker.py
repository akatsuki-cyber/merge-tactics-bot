"""
Exact shared-pool tracker and hypergeometric shop-odds calculator for Season 12.

Merge Tactics uses a finite shared troop pool across all 4 players. Knowing how
many copies remain lets the planner compute exact merge probabilities, expected
refresh value, and high-value denial (hate-draft) targets without any vision or
ADB dependency — usable both in live play and inside `sim/tournament_lab.py`.
"""

from dataclasses import dataclass, field
import math
import os

from config.target_comp import LOCKED_TROOPS, _TIER_OF
from config.traits import TROOP_TRAITS, thresholds_completed
from config.unit_costs import is_free_cycle_troop, unit_costs

# Researched Season 12 shared-pool counts per Elixir cost (aligned with sim/tournament_lab.py)
POOL_COPIES_BY_COST = {2: 8, 3: 6, 4: 4, 5: 4}
SHOP_SLOTS = 3
STAR_STEPS = (2, 4, 8)


def base_pool_count(troop):
    """Return the initial shared-pool copy count for `troop`."""
    cost = unit_costs.get(troop)
    if cost is None:
        return 0
    return POOL_COPIES_BY_COST.get(cost, 0)


def _hypergeom_at_least_one(total_cards, target_cards, draws):
    """Exact probability of drawing >= 1 target card in `draws` cards without replacement."""
    if total_cards <= 0 or target_cards <= 0 or draws <= 0:
        return 0.0
    if target_cards >= total_cards:
        return 1.0
    k = min(draws, total_cards)
    if total_cards - target_cards < k:
        return 1.0
    return 1.0 - math.comb(total_cards - target_cards, k) / math.comb(total_cards, k)


def _copies_needed_for_next_star(copies):
    """Number of extra copies required to reach the next star tier (or 0 if maxed)."""
    for step in STAR_STEPS:
        if copies < step:
            return step - copies
    return 0


@dataclass(frozen=True)
class MysteryShopEV:
    """Expected value breakdown of buying a Mystery Shop slot over the active catalog."""

    expected_cost: float
    expected_elixir_gain: float
    merge_hit_prob: float
    synergy_hit_prob: float
    expected_value: float


@dataclass
class DenialSignal:
    """Assessment of denying one shop copy against scouted opponents."""

    troop: str
    cost: int
    remaining_before: int
    remaining_after: int
    blocked_opponents: int
    denies_3star: bool
    denies_2star: bool
    score: float
    denies_4star: bool = False


@dataclass
class PoolTracker:
    """Tracks visible copies of every Season 12 troop across the 4-player lobby.

    Counts tracked without double-counting:
    - `own_copies`: copies currently owned on our board + bench.
    - `opponent_copies`: per-opponent latest scouted snapshot `{opp_id: {troop: count}}`.
    - `current_shop`: copies currently sitting face-up in our shop (excluded from
      the *unseen* draw deck, because a fresh draw cannot return them while open).
    - `unlocked_personal`: locked Season 12 troops unlocked during this match.
    """

    own_copies: dict = field(default_factory=dict)
    opponent_copies: dict = field(default_factory=dict)
    opponent_rounds: dict = field(default_factory=dict)
    eliminated_opponents: set = field(default_factory=set)
    current_shop: list = field(default_factory=list)
    unlocked_personal: set = field(default_factory=set)

    def reset(self):
        """Clear all match-scoped tracking state."""
        self.own_copies.clear()
        self.opponent_copies.clear()
        self.opponent_rounds.clear()
        self.eliminated_opponents.clear()
        self.current_shop.clear()
        self.unlocked_personal.clear()

    def update_own(self, copies):
        """Replace tracked copies owned by us (board + bench)."""
        self.own_copies = {k: int(v) for k, v in (copies or {}).items() if int(v) > 0}

    def update_shop(self, shop_names):
        """Replace the currently displayed shop cards."""
        self.current_shop = list(shop_names or ())

    def update_opponent(self, opponent_id, copies, round_num=None):
        """Replace the latest scouted troop-copy snapshot for one opponent."""
        if opponent_id in self.eliminated_opponents:
            self.eliminated_opponents.discard(opponent_id)
        self.opponent_copies[opponent_id] = {
            k: int(v) for k, v in (copies or {}).items() if int(v) > 0
        }
        if round_num is not None:
            self.opponent_rounds[opponent_id] = int(round_num)

    def eliminate_opponent(self, opponent_id):
        """Release all tracked copies held by an eliminated opponent back into the pool."""
        self.opponent_copies.pop(opponent_id, None)
        self.opponent_rounds.pop(opponent_id, None)
        self.eliminated_opponents.add(opponent_id)

    def prune_stale_opponents(self, current_round, max_age=2):
        """Drop opponent snapshots older than `max_age` rounds (units may have been sold)."""
        stale = [
            oid
            for oid, seen_r in self.opponent_rounds.items()
            if current_round - seen_r > max_age
        ]
        for oid in stale:
            self.opponent_copies.pop(oid, None)
            self.opponent_rounds.pop(oid, None)
        return stale

    def unlock_troop(self, troop):
        """Mark a previously locked Season 12 troop as available in the shop pool."""
        if troop:
            self.unlocked_personal.add(troop)

    def active_pool_troops(self):
        """Return all troops eligible to appear in our shop draws."""
        return [
            name
            for name in unit_costs
            if name not in LOCKED_TROOPS or name in self.unlocked_personal
        ]

    def known_copies(self, troop, include_shop=True):
        """Return total copies currently accounted for across lobby snapshots."""
        total = self.own_copies.get(troop, 0)
        for opp_map in self.opponent_copies.values():
            total += opp_map.get(troop, 0)
        if include_shop:
            total += sum(1 for n in self.current_shop if n == troop)
        return total

    def remaining(self, troop, include_shop=True):
        """Return unseen copies of `troop` remaining in the shared draw pool."""
        base = base_pool_count(troop)
        if base <= 0:
            return 0
        return max(0, base - self.known_copies(troop, include_shop=include_shop))

    def total_remaining(self, include_shop=True):
        """Return total unseen copies remaining across all eligible troops."""
        return sum(
            self.remaining(t, include_shop=include_shop)
            for t in self.active_pool_troops()
        )

    def draw_prob(self, troop, shop_slots=SHOP_SLOTS, include_shop=True):
        """Exact probability of seeing >= 1 copy of `troop` in the next fresh shop."""
        if troop not in self.active_pool_troops():
            return 0.0
        rem = self.remaining(troop, include_shop=include_shop)
        tot = self.total_remaining(include_shop=include_shop)
        return _hypergeom_at_least_one(tot, rem, shop_slots)

    def hit_prob_in_refreshes(
        self, troop, refreshes=1, shop_slots=SHOP_SLOTS, include_shop=True
    ):
        """Probability of seeing >= 1 copy of `troop` across `refreshes` fresh shops.

        Models successive fresh draws as independent trials with the current
        unseen pool odds (fast lower-risk approximation for intra-turn search).
        """
        if refreshes <= 0:
            return 0.0
        p = self.draw_prob(troop, shop_slots=shop_slots, include_shop=include_shop)
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return 1.0
        return 1.0 - (1.0 - p) ** refreshes

    def next_star_odds(self, troop, shop_slots=SHOP_SLOTS, include_shop=True):
        """Return feasibility and next-shop odds for upgrading `troop`.

        `feasible = rem >= needed` intentionally requires at least `needed` UNSEEN
        copies remaining (after accounting for `current_shop` when `include_shop=True`).
        OOS ablation on 500+ lobbies (P4.8) proved that relaxing this to `available >= needed`
        on scarce 4/5-cost troops (`base=4`, `owned=2`, 1 in shop -> 1 unseen) loses
        `-0.78 troph/m` because buying a 4/5-elixir 3rd copy to chase 1 remaining copy
        in a 4-player lobby ties up bench + elixir for negative EV.
        `available` (`rem + shop_copies`) is also exposed for exact diagnostics.
        """
        cur = self.own_copies.get(troop, 0)
        needed = _copies_needed_for_next_star(cur)
        rem = self.remaining(troop, include_shop=include_shop)
        shop_copies = (
            sum(1 for n in self.current_shop if n == troop) if include_shop else 0
        )
        available = rem + shop_copies
        if needed == 0:
            return {
                "troop": troop,
                "owned": cur,
                "needed": 0,
                "remaining": rem,
                "available": available,
                "feasible": False,
                "prob_one_copy": 0.0,
            }
        feasible = rem >= needed
        return {
            "troop": troop,
            "owned": cur,
            "needed": needed,
            "remaining": rem,
            "available": available,
            "feasible": feasible,
            "prob_one_copy": self.draw_prob(
                troop, shop_slots=shop_slots, include_shop=include_shop
            )
            if feasible
            else 0.0,
        }

    def expected_shop_merge_prob(
        self, target_troops=None, shop_slots=SHOP_SLOTS, include_shop=True
    ):
        """Exact probability that a fresh shop offers >= 1 instant merge copy.

        Counts every eligible troop where `own_copies[t] % 2 == 1` (1 copy -> 2*,
        3 copies -> 3*, 7 copies -> 4*) — optionally filtered to `target_troops`.
        """
        candidates = (
            set(target_troops)
            if target_troops is not None
            else set(self.own_copies.keys())
        )
        eligible = set(self.active_pool_troops())
        tot = self.total_remaining(include_shop=include_shop)
        hits = 0
        for troop in candidates:
            if troop not in eligible:
                continue
            if self.own_copies.get(troop, 0) % 2 == 1:
                hits += self.remaining(troop, include_shop=include_shop)
        return _hypergeom_at_least_one(tot, hits, shop_slots)

    def evaluate_denial(
        self,
        troop,
        extra_owned=0,
        is_1v1=None,
        round_num=None,
        enable_1v1_boost=None,
    ):
        """Score the denial (hate-draft) value of buying one copy of `troop`.

        Focuses on scarce high-cost troops (4/5 Elixir, only 4 copies in pool)
        and opponents holding odd-copy pairs (`1`, `2`, or `3` copies) where
        denying one copy blocks or exhausts their 2*/3*/4* spike.
        When `enable_1v1_boost=True` (or `MT_BELIEF_1V1_DENIAL=1`), scales
        denial urgency in 1v1 endgames (`1.8x`), late rounds R5+ (`1.25x`),
        and by opponent trait affinity (inspired by `mt_belief.py`).
        """
        cost = unit_costs.get(troop, 2)
        base = base_pool_count(troop)
        if base <= 0:
            return DenialSignal(troop, cost, 0, 0, 0, False, False, 0.0)

        opp_access_before = max(
            0,
            base
            - self.own_copies.get(troop, 0)
            - extra_owned
            - sum(m.get(troop, 0) for m in self.opponent_copies.values()),
        )
        opp_access_after = max(0, opp_access_before - 1)

        blocked = 0
        denies_4star = False
        denies_3star = False
        denies_2star = False
        score = 0.0

        if enable_1v1_boost is None:
            enable_1v1_boost = os.environ.get("MT_BELIEF_1V1_DENIAL", "0") == "1"

        for opp_map in self.opponent_copies.values():
            oc = opp_map.get(troop, 0)
            if oc <= 0:
                continue
            need = _copies_needed_for_next_star(oc)
            if need <= 0:
                continue
            if opp_access_before >= need and opp_access_after < need:
                blocked += 1
                if oc in (4, 5, 6, 7):
                    denies_4star = True
                    score += 9.5 + 1.5 * cost
                elif oc in (2, 3):
                    denies_3star = True
                    score += 8.0 + 1.5 * cost
                elif oc == 1:
                    denies_2star = True
                    score += 3.0 + 0.8 * cost
            elif oc >= 5 and opp_access_after <= 1:
                score += 2.5 + 0.5 * cost
            elif oc == 3 and opp_access_after <= 1:
                score += 2.0 + 0.5 * cost
            elif oc >= 2 and cost >= 4 and opp_access_after <= 1:
                score += 1.5 + 0.4 * cost

        if enable_1v1_boost and score > 0.0:
            eff_1v1 = bool(is_1v1) if is_1v1 is not None else (
                len(self.opponent_copies) == 1 and len(self.eliminated_opponents) >= 2
            )
            phase_mult = (1.8 if eff_1v1 else 1.0) * (
                1.25 if (round_num is not None and int(round_num) >= 5) else 1.0
            )
            # Trait-affinity multiplier when opponent already fields matching traits
            t_traits = TROOP_TRAITS.get(troop, ())
            max_match = 0
            for opp_map in self.opponent_copies.values():
                opp_trs = {tr for nm in opp_map for tr in TROOP_TRAITS.get(nm, ())}
                m = sum(1 for tr in t_traits if tr in opp_trs)
                if m > max_match:
                    max_match = m
            score *= phase_mult * (1.0 + 0.20 * max_match)

        return DenialSignal(
            troop=troop,
            cost=cost,
            remaining_before=opp_access_before,
            remaining_after=opp_access_after,
            blocked_opponents=blocked,
            denies_3star=denies_3star,
            denies_2star=denies_2star,
            score=score,
            denies_4star=denies_4star,
        )

    def uniform_shop_draw_prob(self, troop, shop_slots=SHOP_SLOTS, include_shop=True):
        """Empirical distinct-troop uniform shop draw probability `min(1, slots / N_avail)`.

        Reflects live recordings (arapchonok `mt_belief.py`, 3,371 shops) where the
        shop samples 3 distinct troops uniformly among those with >= 1 copy remaining.
        """
        active = self.active_pool_troops()
        if troop not in active or self.remaining(troop, include_shop=include_shop) <= 0:
            return 0.0
        n_avail = sum(1 for t in active if self.remaining(t, include_shop=include_shop) > 0)
        if n_avail <= 0 or shop_slots <= 0:
            return 0.0
        return min(1.0, float(shop_slots) / float(n_avail))

    def mystery_shop_ev(self, slot_cost=3, uniform_shop=True, include_shop=True) -> MysteryShopEV:
        """Compute expected value of buying a Mystery Shop slot over active catalog `A`."""
        active = self.active_pool_troops()
        owned_traits = {tr for nm, cnt in self.own_copies.items() if cnt > 0 for tr in TROOP_TRAITS.get(nm, ())}
        total_w = 0.0
        sum_cost = 0.0
        sum_merge = 0.0
        sum_syn = 0.0
        for tid in active:
            rem = float(self.remaining(tid, include_shop=include_shop))
            if rem <= 0.0:
                continue
            w = 1.0 if uniform_shop else rem
            total_w += w
            sum_cost += w * float(unit_costs.get(tid, 3))
            if self.own_copies.get(tid, 0) % 2 == 1:
                sum_merge += w
            if any(tr in owned_traits for tr in TROOP_TRAITS.get(tid, ())):
                sum_syn += w
        if total_w <= 0.0:
            return MysteryShopEV(0.0, 0.0, 0.0, 0.0, 0.0)
        inv = 1.0 / total_w
        exp_cost = sum_cost * inv
        exp_elx = exp_cost - float(slot_cost)
        merge_p = sum_merge * inv
        syn_p = sum_syn * inv
        ev = exp_elx * 3.0 + merge_p * 14.0 + syn_p * 6.0
        return MysteryShopEV(
            expected_cost=round(exp_cost, 3),
            expected_elixir_gain=round(exp_elx, 3),
            merge_hit_prob=round(merge_p, 4),
            synergy_hit_prob=round(syn_p, 4),
            expected_value=round(ev, 3),
        )

    def snapshot_summary(self):
        """Compact summary dictionary for telemetry or intra-turn search debugging."""
        return {
            "total_remaining": self.total_remaining(include_shop=True),
            "own_kinds": len(self.own_copies),
            "opponents_scouted": len(self.opponent_copies),
            "opponents_eliminated": len(self.eliminated_opponents),
            "merge_prob_next_shop": round(self.expected_shop_merge_prob(), 4),
        }

    # ------------------------------------------------------------------
    # Stockfish P4 — Bayesian Pool Estimation & Exact Grouped Chance Nodes
    # ------------------------------------------------------------------

    def bayesian_remaining_map(self, round_num=4, alive_opponents=3, include_shop=True):
        """Estimate posterior unseen copies `{troop: float}` accounting for unscouted opponents.

        When every surviving opponent is already scouted (`unscouted == 0`, e.g.,
        1v1 finale or full lobby scouting), returns the exact integer counts from
        `remaining()`. When `k > 0` opponents are unscouted (typical live play
        where only 1 of 3 opponents is visible per round), shrinks each troop's
        unseen count by the Bayesian expected holdings of those `k` hidden players
        weighted by pool availability and Season 12 tier demand.
        """
        active = self.active_pool_troops()
        obs = {t: float(self.remaining(t, include_shop=include_shop)) for t in active}
        n_scouted = sum(
            1 for oid in self.opponent_copies if oid not in self.eliminated_opponents
        )
        unscouted = max(0, int(alive_opponents) - n_scouted)
        if unscouted <= 0:
            return obs

        # Expected total copies held by one typical surviving opponent at `round_num`
        # (R1 ~2, R2 ~4.5, R3 ~7, R4 ~9.5, R5 ~11.5, R6+ ~13.5)
        rnd = max(1, int(round_num))
        exp_copies_per_opp = min(14.0, 1.5 + 2.0 * rnd)
        total_hidden_demand = unscouted * exp_copies_per_opp

        # Popularity prior by tier (players prefer S/A carries and rarely keep Tier D)
        tier_prior = {"S": 1.20, "A": 1.12, "B": 1.00, "C": 0.88, "D": 0.45}
        weights = {}
        w_sum = 0.0
        for t, rem in obs.items():
            if rem <= 0.0:
                weights[t] = 0.0
                continue
            w = rem * tier_prior.get(_TIER_OF.get(t, "B"), 1.0)
            weights[t] = w
            w_sum += w

        if w_sum <= 1e-6:
            return obs

        post = {}
        for t, rem in obs.items():
            if rem <= 0.0:
                post[t] = 0.0
                continue
            # Cap hidden subtraction at 65% of observed remaining so uncertainty stays smooth
            hidden_est = min(0.65 * rem, total_hidden_demand * (weights[t] / w_sum))
            post[t] = max(0.0, rem - hidden_est)
        return post

    def bayesian_remaining(self, troop, round_num=4, alive_opponents=3, include_shop=True):
        """Posterior expected unseen copies of `troop` in the shared draw pool."""
        return self.bayesian_remaining_map(
            round_num=round_num,
            alive_opponents=alive_opponents,
            include_shop=include_shop,
        ).get(troop, 0.0)

    def bayesian_draw_prob(
        self,
        troop,
        round_num=4,
        alive_opponents=3,
        shop_slots=SHOP_SLOTS,
        include_shop=True,
    ):
        """Continuous-hypergeometric probability of seeing >= 1 copy of `troop` in next shop."""
        post = self.bayesian_remaining_map(
            round_num=round_num,
            alive_opponents=alive_opponents,
            include_shop=include_shop,
        )
        rem = post.get(troop, 0.0)
        tot = sum(post.values())
        if tot <= 1e-6 or rem <= 1e-6 or shop_slots <= 0:
            return 0.0
        if rem >= tot:
            return 1.0
        k = min(int(shop_slots), int(math.floor(tot)))
        if k <= 0:
            return min(1.0, rem / tot)
        q = 1.0
        for j in range(k):
            num = tot - rem - j
            den = tot - j
            if num <= 0.0 or den <= 0.0:
                return 1.0
            q *= num / den
        return max(0.0, min(1.0, 1.0 - q))

    def grouped_chance_buckets(
        self,
        copies,
        elixir,
        round_num=4,
        alive_opponents=3,
        include_shop=True,
        max_buckets=8,
        shop_slots=SHOP_SLOTS,
        pending_sell=None,
    ):
        """Partition the next 3-card shop into exact disjoint priority chance buckets.

        Uses exact telescoping hypergeometric prefix probabilities:
            P(best hit = B_j) = q(W_{<j}) - q(W_{<=j}),  P(miss) = q(W_{<=k})
        so all bucket probabilities are strictly non-negative and sum identically
        to `1.0` with ZERO Monte Carlo variance.

        Returns list of dicts: `{"prob", "troop", "kind", "cost", "weight"}` ending
        with `{"prob": p_miss, "troop": None, "kind": "miss", "cost": 0, "weight": ...}`.
        """
        post = self.bayesian_remaining_map(
            round_num=round_num,
            alive_opponents=alive_opponents,
            include_shop=include_shop,
        )
        tot = sum(post.values())
        if tot <= 1e-6:
            return [{"prob": 1.0, "troop": None, "kind": "miss", "cost": 0, "weight": 0.0}]

        own = {k: int(v) for k, v in (copies or {}).items() if int(v) > 0}
        pend = set(pending_sell or ())
        active_names = [n for n in own if n not in pend and _TIER_OF.get(n) != "D"]

        # Ordered candidate buckets from highest to lowest tactical value
        raw_buckets = []  # (priority, troop, kind, cost, weight)
        used_troops = set()

        for nm, cnt in own.items():
            if nm in pend or _TIER_OF.get(nm) == "D":
                continue
            rem = post.get(nm, 0.0)
            cost = unit_costs.get(nm, 3)
            if rem <= 0.05 or cost > elixir:
                continue
            if cnt == 7:
                raw_buckets.append((0, -cost, nm, "instant_4s", cost, rem))
                used_troops.add(nm)
            elif cnt == 3:
                raw_buckets.append((1, -cost, nm, "instant_3s", cost, rem))
                used_troops.add(nm)
            elif is_free_cycle_troop(nm) and cnt == 1:
                raw_buckets.append((2, 0, nm, "spear_merge", cost, rem))
                used_troops.add(nm)
            elif cnt == 1:
                tier_rank = {"S": 0, "A": 1, "B": 2, "C": 3}.get(_TIER_OF.get(nm, "B"), 2)
                raw_buckets.append((3, tier_rank * 10 - cost, nm, "instant_2s", cost, rem))
                used_troops.add(nm)
            elif cnt == 2 and rem >= 1.5:
                tier_rank = {"S": 0, "A": 1, "B": 2, "C": 3}.get(_TIER_OF.get(nm, "B"), 2)
                raw_buckets.append((4, tier_rank * 10 - cost, nm, "build_3s", cost, rem))
                used_troops.add(nm)

        # Free Spear Goblin cycle bucket (+0 net elixir refresh)
        for nm, rem in post.items():
            if nm in used_troops or not is_free_cycle_troop(nm) or rem <= 0.05:
                continue
            cost = unit_costs.get(nm, 2)
            if cost <= elixir and own.get(nm, 0) < 4:
                raw_buckets.append((5, 0, nm, "spear_free", cost, rem))
                used_troops.add(nm)

        # Top synergy-completing new troops when roster is still growing
        if len(active_names) < 6:
            syn_cands = []
            for nm, rem in post.items():
                if nm in own or nm in used_troops or rem <= 0.25 or _TIER_OF.get(nm) == "D":
                    continue
                cost = unit_costs.get(nm, 3)
                if cost > elixir:
                    continue
                comp = thresholds_completed(active_names, nm)
                if comp > 0:
                    tier_b = {"S": 3, "A": 2, "B": 1, "C": 0}.get(_TIER_OF.get(nm, "B"), 0)
                    syn_cands.append((comp * 10 + tier_b, nm, cost, rem))
            syn_cands.sort(key=lambda x: -x[0])
            for _, nm, cost, rem in syn_cands[:2]:
                raw_buckets.append((6, -cost, nm, "synergy_new", cost, rem))
                used_troops.add(nm)

        raw_buckets.sort(key=lambda x: (x[0], x[1]))
        chosen = raw_buckets[: max(1, int(max_buckets) - 1)]

        k_draws = min(int(shop_slots), max(1, int(math.floor(tot))))

        def _q_zero(w_excl):
            if w_excl <= 0.0:
                return 1.0
            if w_excl >= tot:
                return 0.0
            q = 1.0
            for j in range(k_draws):
                num = tot - w_excl - j
                den = tot - j
                if num <= 0.0 or den <= 0.0:
                    return 0.0
                q *= num / den
            return max(0.0, min(1.0, q))

        buckets = []
        cum_w = 0.0
        q_prev = 1.0
        for _, _, nm, kind, cost, w in chosen:
            cum_w += w
            q_now = _q_zero(cum_w)
            prob = max(0.0, q_prev - q_now)
            q_prev = q_now
            if prob > 1e-6:
                buckets.append({
                    "prob": prob,
                    "troop": nm,
                    "kind": kind,
                    "cost": cost,
                    "weight": w,
                })

        p_miss = max(0.0, q_prev)
        buckets.append({
            "prob": p_miss,
            "troop": None,
            "kind": "miss",
            "cost": 0,
            "weight": max(0.0, tot - cum_w),
        })
        return buckets
