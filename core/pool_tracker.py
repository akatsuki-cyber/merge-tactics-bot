"""
Exact shared-pool tracker and hypergeometric shop-odds calculator for Season 12.

Merge Tactics uses a finite shared troop pool across all 4 players. Knowing how
many copies remain lets the planner compute exact merge probabilities, expected
refresh value, and high-value denial (hate-draft) targets without any vision or
ADB dependency — usable both in live play and inside `sim/tournament_lab.py`.
"""

from dataclasses import dataclass, field
import math

from config.target_comp import LOCKED_TROOPS
from config.unit_costs import unit_costs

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

    def evaluate_denial(self, troop, extra_owned=0):
        """Score the denial (hate-draft) value of buying one copy of `troop`.

        Focuses on scarce high-cost troops (4/5 Elixir, only 4 copies in pool)
        and opponents holding odd-copy pairs (`1`, `2`, or `3` copies) where
        denying one copy blocks or exhausts their 2*/3* spike.
        """
        cost = unit_costs.get(troop, 2)
        base = base_pool_count(troop)
        if base <= 0:
            return DenialSignal(troop, cost, 0, 0, 0, False, False, 0.0)

        # Buying from the open shop moves 1 copy from shop->own so unseen count
        # stays the same, while copies still available to *opponents* drops by 1
        # relative to leaving it in the pool (where it returns on rotation).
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

    def snapshot_summary(self):
        """Compact summary dictionary for telemetry or intra-turn search debugging."""
        return {
            "total_remaining": self.total_remaining(include_shop=True),
            "own_kinds": len(self.own_copies),
            "opponents_scouted": len(self.opponent_copies),
            "opponents_eliminated": len(self.eliminated_opponents),
            "merge_prob_next_shop": round(self.expected_shop_merge_prob(), 4),
        }
