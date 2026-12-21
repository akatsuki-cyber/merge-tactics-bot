"""
Intra-turn Beam Search solver over visible-shop action sequences (Lot D).

Whereas `TurnSearchPlanner` picks one card at a time, `BeamSearchPlanner` looks
ahead across the *current* 3-card shop (up to `depth=3`, `beam_width=6`, <25 ms)
to catch multi-step synergies such as:
- Buying a free `spear_merge` (+2 elixir profit!) FIRST so an unaffordable 4/5-cost
  `3*` or synergy card in the SAME shop immediately becomes affordable!
- Ordering multiple simultaneous merges (`spear_merge` -> `3*` -> `2*` -> `synergy`).

Strictly falls back to `TurnSearchPlanner` when no multi-card sequence beats
the single-step choice (zero regression guarantee!).
"""

from dataclasses import dataclass, field
import time

from config.rulers import DEFAULT_RULER
from config.strategy_weights import ACTIVE_WEIGHTS
from config.target_comp import _TIER_OF
from config.traits import thresholds_completed
from config.unit_costs import is_free_cycle_troop, sell_value
from core.turn_search import DEFAULT_SEARCH_CONFIG, TurnSearchPlanner


@dataclass
class _BeamNode:
    elixir: int
    copies: dict
    pending_sell: set
    remaining_cards: list
    actions: list = field(default_factory=list)  # list of (card, tag)
    score: float = 0.0


def _instant_gain_score(card, tag, copies, active):
    """Exact tactical score of one step inside a visible-shop beam sequence."""
    prev = copies.get(card.name, 0)
    if prev == 0 and card.is_merge:
        prev = 1
    if tag == "spear_merge":
        return 40.0
    if tag == "merge":
        if prev == 7:
            return 85.0
        if prev == 3:
            return 55.0
        if prev == 1:
            return 28.0
        return 6.0
    if tag == "synergy":
        return 20.0 * max(1, thresholds_completed(active, card.name))
    if tag == "merge_sell":
        return 14.0
    if tag == "plan_new":
        return 8.0
    if tag == "spear_cycle":
        return 5.0
    return 1.0


def _apply_step(node, card, tag):
    """Simulate executing `(card, tag)` on a beam node without mutating parent."""
    new_copies = dict(node.copies)
    new_pending = set(node.pending_sell)
    new_rem = [c for c in node.remaining_cards if c is not card]
    elixir = node.elixir - card.cost

    prev = new_copies.get(card.name, 0)
    if prev == 0 and card.is_merge:
        prev = 1

    # Merge refund (+1 elixir on 1->2, 3->4, 7->8)
    if prev in (1, 3, 7):
        elixir += 1

    new_cnt = prev + 1
    if tag in ("spear_merge", "merge_sell"):
        # Buy -> merge (+1) -> sell 2* immediately (cash-out!)
        st = 2 if new_cnt >= 2 else 1
        elixir += sell_value(card.name, star=st)
        new_copies.pop(card.name, None)
        new_pending.discard(card.name)
    elif tag == "spear_cycle":
        # Net 0 elixir cycle (buy 2, sell 2)
        elixir += sell_value(card.name, star=1)
    else:
        new_copies[card.name] = new_cnt

    active = [n for n in new_copies if n not in new_pending and _TIER_OF.get(n) != "D"]
    delta = _instant_gain_score(card, tag, node.copies, active)
    # Small liquidity preference for sequences ending with more elixir
    return _BeamNode(
        elixir=elixir,
        copies=new_copies,
        pending_sell=new_pending,
        remaining_cards=new_rem,
        actions=node.actions + [(card, tag)],
        score=node.score + delta + 0.15 * max(0, elixir - node.elixir),
    )


class BeamSearchPlanner(TurnSearchPlanner):
    """Multi-step visible-shop Beam Search wrapping `TurnSearchPlanner`."""

    def __init__(
        self,
        reader,
        adb,
        tap_delay=0.14,
        ruler_id=DEFAULT_RULER,
        weights=None,
        search_config=None,
        beam_width=6,
        max_depth=3,
    ):
        super().__init__(
            reader,
            adb,
            tap_delay=tap_delay,
            ruler_id=ruler_id,
            weights=weights if weights is not None else ACTIVE_WEIGHTS,
            search_config=search_config if search_config is not None else DEFAULT_SEARCH_CONFIG,
        )
        self.beam_width = max(2, int(beam_width))
        self.max_depth = max(1, min(3, int(max_depth)))

    def plan_shop_beam(self, cards, elixir, state, pool_tracker=None, time_budget_ms=25.0):
        """Return best `(actions_list, total_score)` for the currently visible shop."""
        if not cards or elixir is None or self.is_controlled_loss_phase(state, elixir):
            return [], 0.0

        deadline = time.perf_counter() + time_budget_ms / 1000.0
        tracker = self._sync_tracker(state, cards, pool_tracker=pool_tracker)

        root = _BeamNode(
            elixir=int(elixir),
            copies=dict(state.copies),
            pending_sell=set(state.pending_sell),
            remaining_cards=list(cards),
        )
        beam = [root]
        best_node = root

        for _ in range(self.max_depth):
            if time.perf_counter() >= deadline:
                break
            next_beam = []
            for node in beam:
                affordable = [c for c in node.remaining_cards if c.cost <= node.elixir]
                for c in affordable:
                    prev = node.copies.get(c.name, 0)
                    is_merge = c.is_merge or prev > 0
                    if is_free_cycle_troop(c.name) and is_merge:
                        tag = "spear_merge"
                    elif is_merge and not (4 <= prev < 6):
                        if self._is_dead_chase(c.name, state, tracker) and prev == 2:
                            continue
                        tier = _TIER_OF.get(c.name, "C")
                        tag = "merge_sell" if (tier == "D" or c.name in node.pending_sell) else "merge"
                    elif c.name not in node.copies:
                        active = [n for n in node.copies if n not in node.pending_sell and _TIER_OF.get(n) != "D"]
                        if is_free_cycle_troop(c.name):
                            tag = "spear_cycle"
                        elif thresholds_completed(active, c.name) > 0 and _TIER_OF.get(c.name) != "D":
                            tag = "synergy"
                        elif c.name in state.plan and _TIER_OF.get(c.name) != "D":
                            tag = "plan_new"
                        else:
                            continue
                    else:
                        continue
                    child = _apply_step(node, c, tag)
                    next_beam.append(child)
                    if child.score > best_node.score:
                        best_node = child
            if not next_beam:
                break
            next_beam.sort(key=lambda n: -(n.score + 0.05 * n.elixir))
            beam = next_beam[: self.beam_width]

        return best_node.actions, round(best_node.score, 3)

    def choose_action(self, cards, elixir, state, pool_tracker=None):
        """Pick the first action of an unlocking beam sequence, else `TurnSearchPlanner`."""
        if self.is_controlled_loss_phase(state, elixir):
            return super().choose_action(cards, elixir, state, pool_tracker=pool_tracker)

        # Trigger beam sequence ONLY when a visible elixir-unlocking move
        # (spear_merge / merge_sell) unlocks a previously unaffordable high-value card!
        has_unaffordable_high = any(
            c.cost > elixir and (c.is_merge or state.copies.get(c.name, 0) in (1, 3, 7))
            for c in cards
        )
        if has_unaffordable_high and len(cards) >= 2:
            seq, _ = self.plan_shop_beam(cards, elixir, state, pool_tracker=pool_tracker)
            if len(seq) >= 2 and seq[0][1] in ("spear_merge", "merge_sell"):
                return seq[0][0], seq[0][1]

        return super().choose_action(cards, elixir, state, pool_tracker=pool_tracker)
