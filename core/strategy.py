"""
Dynamic purchase, selling, synergy, and economy planner for Merge Tactics.

Core mechanics & strategy modelled after top Royale King gameplay:
- Live merge detection: shop cards carrying the game's green merge arrow
  (`card.is_merge`) or matching an owned troop merge immediately (+1 elixir
  refund) — even for starter, quest-reward, or Pandora bench troops.
- Spear Goblin economy engine: costs 2, sells for 2 at 1* (FREE shop cycle!)
  and sells for 5 at 2* (with +1 merge refund -> +2 pure elixir PROFIT!).
- Merge-to-Sell: buying an off-comp duplicate merges (+1 elixir) and selling
  the 2* returns (2c - 1) -> 0 net elixir for a FREE shop refresh (or profit
  when `Combinaciones copiosas` / Spear Goblin is active).
- Dynamic comp building (fusions + synergies > rigid 6-card straightjacket):
    * 2* and 3* troops anchor the composition.
    * Shop cards are scored dynamically by trait thresholds completed (2/4/6),
      shared traits with our 2*/3* carries, Season 12 tier, and initial plan.
    * Smart selling protects 2*/3* carries and active synergy holders, while
      allowing an isolated 1* bench troop (even from the initial plan!) to be
      sold to fund a merge or activate a 2/4/6 synergy. Never sacrifices a
      protected troop for a junk shop cycle.
- Royale King (Roi Royal) opening & pivot:
    * Rounds 1-2 controlled-loss opening (R1 strictly <=3 cost / at most 1 buy;
      bank elixir for Royal Commission +4..+8 and Ruler Quest 3/6/9 HP).
    * Permanent pivot lock (`state.pivoted = True`) once Round 3+, 2 loss
      bonuses, or >=12 elixir is reached — never reverts to saving mid-turn.
    * Animation-proof Royal Commission detection via round peak total elixir
      (current elixir + spent elixir in the round).
    * High-cost (4-elixir) shop unblock when sitting on rich elixir with no
      cheap cards in the shop.
"""

import logging
import os
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from config.board_layout import (
    BENCH_CELLS,
    ELIXIR_RECT,
    PANEL_CLOSE_TAP,
    PLAYER_HEX_ROWS,
    SELL_BUTTON,
    SELL_DROP_POINT,
    SELL_THRESHOLD,
    SHOP_CENTERS,
    SHOP_TILES,
)
from config.logging_config import make_match_id
from config.modifiers import get_modifier
from config.rulers import DEFAULT_RULER, get_ruler
from config.strategy_weights import ACTIVE_WEIGHTS, StrategyWeights
from config.target_comp import PLAN, TARGET_COMP, TIER_SCORE, _TIER_OF, target_rank
from config.traits import (
    THRESHOLDS,
    TROOP_TRAITS,
    shared_traits_with,
    synergies_broken_if_removed,
    threshold_value_completed,
    thresholds_completed,
    trait_counts,
)
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from config.unit_roles import troop_role
from core.board_manager import BoardManager
from core.state_grounding import reconcile_state_with_perception
from core.ui_wait import is_fast_transport, wait_for_frame

logger = logging.getLogger(__name__)

# Roster target size (matches standard 6 slots; late-game quest can raise to 7)
MAX_DISTINCT_TROOPS = len(PLAN)
STALL_REROLLS = 2
STAR_STEPS = (2, 4, 8)
# Minimum dynamic score for buying a brand-new troop when roster is not full
MIN_NEW_TROOP_SCORE = 3.0


@dataclass
class RunState:
    """Per-match economy, round, ruler, and dynamic roster state."""

    copies: dict = field(default_factory=dict)
    purchases: list = field(default_factory=list)
    stall: int = 0
    plan: list = field(default_factory=lambda: list(PLAN))
    # Round & ruler progression
    round_num: int = 1
    current_hp: int = 10
    loss_bonuses: int = 0
    pivoted: bool = False
    has_extra_team_size: bool = False
    last_round_end_elixir: int = None
    round_spent_elixir: int = 0
    round_peak_total_elixir: int = 0
    _loss_bonus_counted_this_round: bool = False
    round_buys: int = 0
    round_cycle_buys: int = 0
    round_sold_refund_elixir: int = 0
    # Troops bought specifically to cycle / merge-and-sell
    pending_sell: set = field(default_factory=set)
    # 1v1 surgical hate-draft holds protected from bench liquidation (exp_02)
    denial_holds: set = field(default_factory=set)
    # Excess 1*/2* duplicates of troops that are ALREADY 3* on board: safe to
    # sell from bench for free elixir without deleting the 3* from `copies`!
    excess_sell_bench: set = field(default_factory=set)
    # Guard so visual 3* sanity clamp runs at most once per troop per match
    clamped_3star_once: set = field(default_factory=set)
    # Persistent (row, col) -> troop name map updated by BoardManager
    board_map: dict = field(default_factory=dict)
    # Next-opponent scouting intel refreshed once per round
    scout_intel: dict = field(default_factory=dict)
    scout_threat_high: bool = False
    scouted_round: int = 0
    vs_dagger_duchess_r1: bool = False
    # Lot 2 (Neal 03:55, 09:05): ghost-round detection & alive lobby rulers
    next_opp_is_ghost: bool = False
    alive_opp_rulers: tuple = ()
    num_dummies: int = 0
    modifier: str = None
    # Claimed quest items (Equipment T1/T3 & Trait Emblems T2) waiting to be
    # dragged from the floating item tray onto a live board troop.
    pending_items: list = field(default_factory=list)
    equipped_items: list = field(default_factory=list)
    item_equip_attempts: dict = field(default_factory=dict)
    # Per-match telemetry counters for post-match summary
    total_sells: int = 0
    total_orbs: int = 0
    total_board_moves: int = 0
    final_place: int = None
    trophy_delta: int = None
    manual_locked_hexes: set = field(default_factory=set)
    rewards_taken: list = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    match_id: str = field(default_factory=make_match_id)
    round_start_hp: int = 10
    round_buys_list: list = field(default_factory=list)
    round_sells_list: list = field(default_factory=list)
    round_decision_trace: list = field(default_factory=list)

    def next_round(self):
        """Advance to the next round after a battle phase finishes."""
        self.round_num += 1
        self.round_start_hp = self.current_hp
        self.round_buys = 0
        self.round_cycle_buys = 0
        self.round_spent_elixir = 0
        self.round_sold_refund_elixir = 0
        self.round_peak_total_elixir = 0
        self._loss_bonus_counted_this_round = False
        self.round_buys_list = []
        self.round_sells_list = []
        self.round_decision_trace = []
        self.scout_intel = {}
        self.scout_threat_high = False
        self.next_opp_is_ghost = False
        self.manual_locked_hexes.clear()
        # Do not keep survived cycle cards trapped in pending_sell across rounds
        # (except free-cycle Spear Goblin < 3*, Tier D traps, and dead 5th copies above 3*!).
        self.pending_sell = {
            n for n in self.pending_sell
            if (is_free_cycle_troop(n) and self.copies.get(n, 0) < 4) or _TIER_OF.get(n) == "D"
        }

    def observe_hp(self, hp):
        """Update ruler HP from live top-bar vision and log exact loss & quest progress."""
        if hp is None or not (1 <= hp <= 10):
            return
        if hp < self.current_hp:
            lost = self.current_hp - hp
            total_lost = 10 - hp
            logger.info(
                f"[HP] {self.current_hp} -> {hp} HP (-{lost} | quest progress {total_lost}/9)"
            )
            self.current_hp = hp
            if self.round_num >= 2 and not self._loss_bonus_counted_this_round:
                self.loss_bonuses += 1
                self._loss_bonus_counted_this_round = True
                logger.info(
                    f"[RULER] round loss confirmed via HP drop (total losses={self.loss_bonuses})"
                )
        elif self.round_num == 1 and hp > self.current_hp:
            self.current_hp = hp

    def observe_elixir(self, current_elixir, loss_bonus_delta_min=7):
        """Track peak round elixir to reliably detect Royal Commission bonuses.

        Because the bot is fast enough to read frame 1 of deploy before the
        round-start + Royal Commission elixir animation finishes counting up,
        we evaluate `current_elixir + round_spent_elixir` on every observation
        during the round and credit at most one loss bonus per round.
        """
        if current_elixir is None:
            return
        # Subtract elixir refunded from in-round sells so selling bench units
        # never mimics a Royal Commission loss bonus (fixes M5 false loss_bonuses=5)!
        total = current_elixir + self.round_spent_elixir - self.round_sold_refund_elixir
        if total > self.round_peak_total_elixir:
            self.round_peak_total_elixir = total
        if (
            self.round_num >= 2
            and self.current_hp < 10
            and not self._loss_bonus_counted_this_round
            and self.last_round_end_elixir is not None
        ):
            delta = self.round_peak_total_elixir - self.last_round_end_elixir
            if delta >= loss_bonus_delta_min:
                self.loss_bonuses += 1
                self._loss_bonus_counted_this_round = True
                logger.info(
                    f"[RULER] Royal Commission detected (+{delta} elixir at R"
                    f"{self.round_num}, total loss bonuses={self.loss_bonuses})"
                )

    def buy(self, name, cost=0, is_cycle=False, from_merge_arrow=False):
        """Record a purchase; if `from_merge_arrow` on an untracked troop, seed 2 copies."""
        prev = self.copies.get(name, 0)
        if prev == 0 and from_merge_arrow:
            # Starter / quest / Pandora troop merged with this purchase -> now 2*!
            self.copies[name] = 2
        else:
            self.copies[name] = prev + 1
        self.purchases.append(name)
        self.stall = 0
        self.round_buys += 1
        self.round_spent_elixir += max(0, cost)
        if self.copies[name] >= 4:
            self.pending_sell.discard(name)
        elif is_cycle and prev < 2:
            self.round_cycle_buys += 1
            self.pending_sell.add(name)
        elif is_cycle:
            self.round_cycle_buys += 1
        return self.copies[name]

    def sold(self, name, keep_3star=False, sold_star=None):
        """Update tracked roster when a troop is sold.

        When `sold_star` is known (1..4), subtracts only the exact copies of that
        sold unit (`1*->1, 2*->2, 3*->4, 4*->8`) so selling a 1* bench copy never
        wipes a 2* board carry (`copies=3 -> 2`, never `3 -> 0`!).
        """
        cur = self.copies.get(name, 0)
        eff_s = sold_star if sold_star is not None else (self.star(name) if cur > 0 else 1)
        self.round_sold_refund_elixir += sell_value(name, star=eff_s)
        if keep_3star and cur >= 4:
            if sold_star is not None:
                dec = 8 if sold_star >= 4 else (4 if sold_star == 3 else (2 if sold_star == 2 else 1))
                self.copies[name] = max(4, cur - dec)
            else:
                self.copies[name] = 4
            self.excess_sell_bench.discard(name)
        elif sold_star is not None and cur > 0:
            dec = 8 if sold_star >= 4 else (4 if sold_star == 3 else (2 if sold_star == 2 else 1))
            rem = max(0, cur - dec)
            if rem == 0:
                self.copies.pop(name, None)
                self.pending_sell.discard(name)
                self.denial_holds.discard(name)
                self.excess_sell_bench.discard(name)
            else:
                self.copies[name] = rem
                self.pending_sell.discard(name)
                self.excess_sell_bench.discard(name)
        else:
            if name in self.copies:
                del self.copies[name]
            self.pending_sell.discard(name)
            self.denial_holds.discard(name)
            self.excess_sell_bench.discard(name)
        self.total_sells += 1
        # If the sold troop was carrying an equipped item (e.g. equipment_sword on
        # boss_bandit in R5), Merge Tactics returns that item to the floating tray
        # -> re-queue it so BoardManager immediately re-equips it on another carry!
        # Guard: if we only sold a 1* bench spare while a 2*/3* copy of `name`
        # still sits on the board, the board bearer still holds the item (do NOT re-queue!).
        still_has_board_bearer = (
            self.copies.get(name, 0) >= 2 and name in self.board_map.values()
        )
        if getattr(self, "equipped_items", None):
            remaining_eq = []
            for item_id, bearer in self.equipped_items:
                if bearer == name and not keep_3star and not still_has_board_bearer:
                    if item_id not in self.pending_items:
                        self.pending_items.append(item_id)
                        self.item_equip_attempts.pop(item_id, None)
                        logger.info(
                            f"[ITEM] bearer {name} sold -> re-queued {item_id} for live re-equip"
                        )
                else:
                    remaining_eq.append((item_id, bearer))
            self.equipped_items = remaining_eq

    def active_troops(self):
        """Distinct troops we intend to keep (excludes pending_sell and Tier D traps)."""
        return [
            name for name in self.copies
            if name not in self.pending_sell and _TIER_OF.get(name) != "D"
        ]

    def carry_troops(self):
        """Troops that have reached 2* or higher (core anchors of the comp)."""
        return [
            name for name in self.active_troops()
            if self.star(name) >= 2
        ]

    def effective_plan(self):
        """Dynamic comp core: static pre-game plan in R1-R2, then real board/carries in R3+.

        Prevents an off-comp pre-game plan unit (e.g. a bench Mega Knight while we
        built a Goblin/Blaster/Ranger board) from staying artificially protected.
        """
        if self.round_num <= 2:
            return set(self.plan)
        board_core = {
            nm for nm in self.board_map.values()
            if nm
            and nm != "trait_dummy"
            and nm not in self.pending_sell
            and _TIER_OF.get(nm) != "D"
        }
        carries = set(self.carry_troops())
        if len(board_core) >= 3 or len(carries) >= 3:
            return board_core | carries
        return set(self.plan) | board_core | carries

    def is_protected(self, name):
        """True if `name` is a 2*+ carry or holds an active 2/4/6 trait synergy.

        Tier D troops (e.g. Royal Ghost) are never protected comp pillars.
        An isolated 1* troop with 0 active synergies is NOT rigidly locked even
        if it appeared in the initial pre-game plan, so the bot can sell it to
        fund a merge or activate a stronger synergy.
        """
        if name in self.pending_sell or _TIER_OF.get(name) == "D":
            return False
        if self.star(name) >= 2:
            return True
        active = self.active_troops()
        if synergies_broken_if_removed(active, name) > 0:
            return True
        return False

    def plan_owned(self):
        """How many kinds of the initial plan the roster already holds."""
        return sum(1 for name in self.copies if name in self.plan)

    def star(self, name):
        copies = self.copies.get(name, 0)
        star = 1
        for step in STAR_STEPS:
            if copies >= step:
                star += 1
        return star

    def copies_to_next_star(self, name):
        copies = self.copies.get(name, 0)
        for step in STAR_STEPS:
            if copies < step:
                return step - copies
        return 0

    def report(self):
        if not self.copies:
            return "nothing bought yet"
        return ", ".join(
            f"{name} x{copies} ({self.star(name)}*)"
            for name, copies in sorted(self.copies.items())
        )

    def build_round_record(self, ruler_id="", board_actions=None, reason="", elixir_end=None):
        """Build a JSON-serializable per-round snapshot for logs/rounds.jsonl."""
        active = self.active_troops()
        counts = trait_counts(active)
        active_syns = [
            f"{t}({max(s for s in THRESHOLDS if c >= s)})"
            for t, c in sorted(counts.items())
            if c >= THRESHOLDS[0]
        ]
        board_map_json = {
            f"{r},{c}": name for (r, c), name in sorted(self.board_map.items())
        }
        return {
            "match_id": self.match_id,
            "ruler": ruler_id or "unknown",
            "round": self.round_num,
            "hp_start": self.round_start_hp,
            "loss_bonuses": self.loss_bonuses,
            "pivoted": bool(self.pivoted),
            "vs_dagger_duchess_r1": bool(self.vs_dagger_duchess_r1),
            "modifier": self.modifier,
            "elixir_peak": self.round_peak_total_elixir,
            "elixir_end": elixir_end if elixir_end is not None else self.last_round_end_elixir,
            "buys": list(self.round_buys_list),
            "sells": list(self.round_sells_list),
            "decision_trace": list(self.round_decision_trace),
            "board_actions": dict(board_actions or {}),
            "board_map": board_map_json,
            "copies": dict(sorted(self.copies.items())),
            "active_synergies": active_syns,
            "rewards_taken": list(self.rewards_taken),
            "scout_intel": dict(self.scout_intel or {}),
            "scout_threat_high": bool(self.scout_threat_high),
            "orbs_total": self.total_orbs,
            "reason": reason or "",
        }

    def match_summary(self, ruler_label=""):
        """Compact one-line telemetry summary for logs/matches.log."""
        elapsed = int(max(0, time.time() - self.started_at))
        active = self.active_troops()
        counts = trait_counts(active)
        active_syns = [
            f"{t}({max(s for s in THRESHOLDS if c >= s)})"
            for t, c in sorted(counts.items())
            if c >= THRESHOLDS[0]
        ]
        stars_2 = sum(1 for n in active if self.star(n) >= 2)
        stars_3 = sum(1 for n in active if self.star(n) >= 3)
        place_seg = f"place={self.final_place} | " if self.final_place in (1, 2, 3, 4) else ""
        troph_seg = f"trophies={self.trophy_delta:+d} | " if self.trophy_delta is not None else ""
        mod_seg = f"mod={self.modifier} | " if self.modifier else ""
        return (
            f"ruler={ruler_label or 'unknown'} | {place_seg}{troph_seg}{mod_seg}dur={elapsed}s | R{self.round_num} | "
            f"hp={self.current_hp}/10 | loss_bonuses={self.loss_bonuses} | "
            f"buys={len(self.purchases)} sells={self.total_sells} | "
            f"orbs={self.total_orbs} board_moves={self.total_board_moves} | "
            f"2*+={stars_2} 3*={stars_3} | syns={active_syns or 'none'} | "
            f"rewards={self.rewards_taken or 'none'} | roster: {self.report()}"
        )


class DeployPlanner:
    def __init__(
        self,
        reader,
        adb,
        tap_delay=0.14,
        ruler_id=DEFAULT_RULER,
        weights=None,
        dataset_collector=None,
    ):
        self.reader = reader
        self.adb = adb
        self.tap_delay = tap_delay
        self.ruler = get_ruler(ruler_id)
        self.weights = weights if weights is not None else ACTIVE_WEIGHTS
        self.dataset_collector = dataset_collector
        self.async_runner = None
        self.flight_recorder = None
        self.board_manager = (
            BoardManager(reader, adb, dataset_collector=dataset_collector)
            if adb is not None
            else None
        )

    def is_all_in(self, state):
        """True in low-HP survival mode, late-game frenzy, or high-threat scouted matchup."""
        return (
            state.current_hp <= self.weights.all_in_hp_threshold
            or state.round_num >= self.weights.late_game_round
            or state.scout_threat_high
        )

    def is_controlled_loss_phase(self, state, elixir):
        """True while Royale King should play light to farm early loss bonuses.

        Once `state.pivoted` flips True (past loss rounds, HP <= 7, loss bonus
        triggered, or elixir spike), it stays locked True for the entire match.
        """
        r = self.ruler
        w = self.weights
        loss_rounds = w.rk_loss_rounds if r.id == "royale_king" else r.controlled_loss_rounds
        if state.pivoted or loss_rounds <= 0:
            state.pivoted = True
            return False
        pivot_elix = w.rk_pivot_elixir if r.id == "royale_king" else r.pivot_elixir_trigger
        if (
            state.round_num > loss_rounds
            or state.vs_dagger_duchess_r1
            or state.loss_bonuses >= max(1, loss_rounds)
            or state.current_hp <= 7
            or (elixir is not None and elixir >= pivot_elix)
        ):
            state.pivoted = True
            logger.info(
                f"[RULER] Pivot locked at R{state.round_num} "
                f"(hp={state.current_hp}, elixir={elixir}, loss_bonuses={state.loss_bonuses})"
            )
            return False
        return True

    def _modifier(self, state):
        return get_modifier(getattr(state, "modifier", None))

    def _is_free_first_buy(self, state):
        return bool(self._modifier(state).first_buy_free_per_round and state.round_buys == 0)

    def _effective_cost(self, card, state):
        if self._is_free_first_buy(state):
            return 0
        return card.cost

    def _loss_phase_buy_cap(self, state):
        if state.round_num <= 1:
            return self.weights.rk_r1_max_buys if self.ruler.id == "royale_king" else self.ruler.loss_phase_max_buys_r1
        return self.ruler.loss_phase_max_buys_r2

    def should_deliberate_bench_r4(self, state, enemy_units_count, quests_claimed=1):
        """True if Royale King should tank R4 at 7 HP -> 1 HP for double-orb R5 spike (exp_05).

        Strict lethal guard: never tank unless `current_hp > 1 + enemy_units_count`
        (protects against 6-unit Elixir Loong / +1 team_size boards dealing 7 lethal dmg).
        """
        if not getattr(self.weights, "rk_enable_r4_double_orb_tank", False):
            return False
        if self.ruler.id != "royale_king":
            return False
        if state.round_num != 4 or state.current_hp != 7 or quests_claimed != 1:
            return False
        if enemy_units_count is None or enemy_units_count != 5:
            return False
        return state.current_hp > (1 + enemy_units_count)

    def _score_new_card(self, card, state, tracker=None):
        """Dynamic score of adding a brand-new troop to the current comp."""
        w = self.weights
        mod = self._modifier(state)
        active = state.active_troops()
        carries = state.carry_troops()
        m4 = getattr(w, "w_threshold_4_mult", 1.0)
        completed = (
            threshold_value_completed(active, card.name, mult_4=m4, mult_6=max(m4, 1.5))
            if m4 != 1.0
            else thresholds_completed(active, card.name)
        )
        # Barbarian King grants innate +1 Clan -> account for shifted Clan thresholds (1->2, 3->4, 5->6)!
        if (
            getattr(self.ruler, "id", "") == "barbarian_king"
            and card.name not in active
            and "clan" in TROOP_TRAITS.get(card.name, ())
        ):
            clan_now = trait_counts(active).get("clan", 0)
            # Without +1 innate, odd counts (1, 3, 5) scored a threshold; with +1 innate,
            # even counts (0, 2, 4) complete the real threshold (2, 4, 6) instead!
            if clan_now in (0, 2, 4):
                completed += m4 if clan_now == 2 else (max(m4, 1.5) if clan_now == 4 else 1.0)
            elif clan_now in (1, 3, 5):
                completed = max(0.0, completed - (m4 if clan_now == 3 else (max(m4, 1.5) if clan_now == 5 else 1.0)))
        carry_links = shared_traits_with(carries, card.name)
        board_links = shared_traits_with(active, card.name)
        if _TIER_OF.get(card.name) == "D":
            return -100.0
        tier_pts = TIER_SCORE.get(_TIER_OF.get(card.name, "C"), 0)
        in_plan = 1.0 if card.name in state.plan else 0.0
        goblin_econ = 0.0
        if (
            state.round_num <= 3
            and "goblin" in TROOP_TRAITS.get(card.name, ())
            and card.name not in active
            and trait_counts(active).get("goblin", 0) == 1
        ):
            goblin_econ = w.w_goblin_econ
        contest_adj = 0.0
        pen = getattr(w, "w_contested_trait_pen", 0.0)
        if pen > 0.0 and tracker is not None and 2 <= state.round_num <= 4 and tracker.opponent_copies:
            opp_trait_contest = {}
            for opp_map in tracker.opponent_copies.values():
                oc = trait_counts([u for u, cnt in opp_map.items() if cnt > 0])
                for tr, cnt in oc.items():
                    if cnt >= 2:
                        opp_trait_contest[tr] = opp_trait_contest.get(tr, 0) + 1
            card_traits = TROOP_TRAITS.get(card.name, ())
            for tr in card_traits:
                if opp_trait_contest.get(tr, 0) >= 2:
                    contest_adj -= pen
            # Pivot boost toward uncontested Noble when Tanks are heavily contested
            if opp_trait_contest.get("tank", 0) >= 2 and "noble" in card_traits and opp_trait_contest.get("noble", 0) < 2:
                contest_adj += 0.5 * pen
        cost_term = (
            1.2 * card.cost
            if self._is_free_first_buy(state) and mod.prefer_high_cost_free_buy
            else -w.w_cost_penalty * card.cost
        )
        return (
            w.w_threshold * completed
            + goblin_econ
            + contest_adj
            + w.w_carry_link * carry_links
            + w.w_board_link * board_links
            + w.w_plan * in_plan
            + w.w_tier * tier_pts
            + cost_term
        )

    def _team_cap(self, state):
        """Current arena team size cap respecting `+1 team_size` quest and Elixir Loong."""
        cap = min(6, state.round_num + 1) + (
            1 if getattr(state, "has_extra_team_size", False) else 0
        )
        if getattr(self.ruler, "id", "") == "elixir_loong":
            cap += 1
        return cap

    def _max_distinct_troops(self, state):
        """Dynamic distinct-troop cap respecting `+1 team_size` quests and Elixir Loong (cap 7)."""
        return max(MAX_DISTINCT_TROOPS, self._team_cap(state))

    def _is_merge_candidate(self, card, state):
        """True if buying `card` merges with a troop on board or bench."""
        return card.is_merge or (card.name in state.copies)

    def choose_action(self, cards, elixir, state):
        """Pick (ShopCard, tag) to buy, or (None, reason) to hold/save.

        Tags:
            'spear_merge' - Spear Goblin duplicate (merge +1, sell 2* for 5 -> +2 profit!)
            'merge'       - Core/carry/synergy troop merge (+1 elixir + star-up)
            'merge_sell'  - Off-comp duplicate (merge +1, sell 2* -> 0 net cost!)
            'synergy'     - New troop that immediately activates a 2/4/6 trait
            'plan_new'    - Strong high-score new troop building toward our comp
            'spear_cycle' - 1* Spear Goblin (buy 2, sell 2 -> FREE shop refresh!)
            'cycle'       - Cheap (or rich high-cost) shop-refresh purchase
        """
        mod = self._modifier(state)
        free_first = self._is_free_first_buy(state)
        affordable = [card for card in cards if self._effective_cost(card, state) <= elixir]
        if not affordable:
            return None, "nothing affordable"

        active = state.active_troops()

        # --- Mode A: Royale King controlled-loss opening (Rounds 1-2) ---
        if self.is_controlled_loss_phase(state, elixir):
            # Under `invita_la_casa` (First Free), NEVER waste the 0-elixir buy!
            # Grab the highest-cost card (4/5-cost): keep if strong/merge,
            # or tag as `cycle` so it sells immediately for +3/+4 pure free elixir!
            if free_first:
                spear_merges = [
                    c for c in affordable
                    if is_free_cycle_troop(c.name) and self._is_merge_candidate(c, state)
                ]
                if spear_merges:
                    return spear_merges[0], "spear_merge"
                merges_free = [c for c in affordable if self._is_merge_candidate(c, state)]
                if merges_free:
                    merges_free.sort(key=lambda c: (-c.cost, -self._score_new_card(c, state)))
                    return merges_free[0], "merge"
                best_free = max(affordable, key=lambda c: (c.cost, self._score_new_card(c, state)))
                if state.round_num == 1 and best_free.cost >= 4:
                    return best_free, "cycle"
                if best_free.name in state.plan or _TIER_OF.get(best_free.name) in ("S", "A"):
                    return best_free, "plan_new"
                return best_free, "cycle"
            # Free Spear Goblin merge is ALWAYS pure +2 elixir profit!
            spear_merges = [
                c for c in affordable
                if is_free_cycle_troop(c.name) and self._is_merge_candidate(c, state)
            ]
            if spear_merges:
                return spear_merges[0], "spear_merge"

            cap = self._loss_phase_buy_cap(state)
            if state.round_buys >= cap:
                return None, f"royale king R{state.round_num}: saving for loss bonus"

            # Cheap merge (<=3 cost, +1 elixir refund). On R1 skip frontline tank
            # merges so we don't accidentally win R1 and forfeit Royal Commission.
            cheap_merges = [
                c for c in affordable
                if self._is_merge_candidate(c, state)
                and c.cost <= 3
                and not (state.round_num == 1 and troop_role(c.name) == "front")
            ]
            if cheap_merges:
                cheap_merges.sort(key=lambda c: (c.cost, -self._score_new_card(c, state)))
                return cheap_merges[0], "merge"

            # Round 1: pick at most 1 solid unit up to rk_r1_max_cost (S/A/B tier
            # or free Spear Goblin) to control early HP loss.
            if state.round_num == 1:
                r1_cap_cost = (
                    self.weights.rk_r1_max_cost
                    if self.ruler.id == "royale_king"
                    else self.ruler.loss_phase_r1_max_cost
                )
                r1_picks = [
                    c for c in affordable
                    if c.cost <= r1_cap_cost
                    and (
                        c.name in state.plan
                        or _TIER_OF.get(c.name) in ("S", "A", "B")
                        or is_free_cycle_troop(c.name)
                    )
                ]
                if r1_picks:
                    r1_picks.sort(
                        key=lambda c: (
                            not is_free_cycle_troop(c.name),
                            -self._score_new_card(c, state),
                            c.cost,
                        )
                    )
                    pick = r1_picks[0]
                    tag = "spear_cycle" if is_free_cycle_troop(pick.name) else "plan_new"
                    return pick, tag
            else:
                # Round 2 (pre-pivot): keep elixir floor banked while grabbing 1 key unit
                r2_picks = [
                    c for c in affordable
                    if (
                        elixir - c.cost >= self.ruler.loss_phase_elixir_floor
                        or thresholds_completed(active, c.name) > 0
                    )
                    and (c.name in state.plan or thresholds_completed(active, c.name) > 0)
                ]
                if r2_picks:
                    r2_picks.sort(key=lambda c: (-self._score_new_card(c, state), c.cost))
                    pick = r2_picks[0]
                    tag = "synergy" if thresholds_completed(active, pick.name) > 0 else "plan_new"
                    return pick, tag

            return None, f"royale king R{state.round_num}: banking {elixir} elixir for loss bonus"

        # --- Mode B: Pivot / Snowball / Late-game phase ---
        # 0. ABSOLUTE #1 PRIORITY: Instant 3* spike (or optimal 4* on core board/plan carry only!)
        board_names = set(state.board_map.values())
        eff_plan = state.effective_plan()
        instant_3s = [
            c for c in affordable
            if _TIER_OF.get(c.name, "C") != "D"
            and (
                state.copies.get(c.name, 0) == 3
                or (
                    state.copies.get(c.name, 0) == 7
                    and (
                        c.name in board_names
                        or (not board_names and c.name in eff_plan)
                        or _TIER_OF.get(c.name) in ("S", "A")
                    )
                )
            )
        ]
        if instant_3s:
            instant_3s.sort(
                key=lambda c: (
                    not (c.name in board_names or c.name in eff_plan or state.is_protected(c.name)),
                    -self._score_new_card(c, state),
                    c.cost,
                )
            )
            return instant_3s[0], "merge"

        # 1. Spear Goblin MERGE (+1 merge + 5 sell = +2 pure elixir profit!)
        #    Cap at copies < 4 so an auto-deployed Spear Goblin never stacks to x6,
        #    and never refresh the shop ahead of a core board/plan 1*->2* upgrade!
        has_core_2star_merge = any(
            not is_free_cycle_troop(c.name)
            and _TIER_OF.get(c.name, "C") != "D"
            and self._is_merge_candidate(c, state)
            and state.copies.get(c.name, 0) == 1
            and (c.name in board_names or c.name in eff_plan)
            for c in affordable
        )
        spear_merges = [
            c for c in affordable
            if is_free_cycle_troop(c.name)
            and self._is_merge_candidate(c, state)
            and state.copies.get(c.name, 0) < 4
        ]
        if spear_merges and not has_core_2star_merge:
            return spear_merges[0], "spear_merge"

        # 2. All MERGES (both tracked owned troops AND green merge arrow `is_merge`!)
        #    Exclude already-3* troops at 4-5 copies WITHOUT a live merge arrow;
        #    NEVER block `c.is_merge` (proves real 3*/4* merge!) or 6-copy core carries!
        merges = [
            c for c in affordable
            if self._is_merge_candidate(c, state)
            and (
                not (4 <= state.copies.get(c.name, 0) < 7)
                or (
                    c.is_merge
                    and _TIER_OF.get(c.name, "C") in ("S", "A")
                    and (c.name in board_names or c.name in eff_plan)
                )
                or (
                    state.copies.get(c.name, 0) >= 6
                    and (
                        c.name in board_names
                        or c.name in eff_plan
                        or _TIER_OF.get(c.name) in ("S", "A")
                    )
                )
            )
        ]
        if merges:
            carries = state.carry_troops()
            # Separate core/keep merges from off-comp / Tier C-D merge-to-sell
            keep_merges = []
            for c in merges:
                tier = _TIER_OF.get(c.name, "C")
                # Tier D traps (e.g. Royal Ghost) are NEVER kept as comp pillars:
                # merge (+1) and immediately sell the 2* ONLY from 1 copy (never x3/x4!).
                if tier == "D":
                    continue
                already_2star = state.star(c.name) >= 2
                if c.name in state.pending_sell and not already_2star:
                    continue
                # Tier C 1* troop with 0 active synergy & no link to our 2*/3* carries:
                # merge (+1 elixir) then immediately sell the 2* for free cycling!
                # Never sell a unit that is already 2*+ (heading to 3* carry!).
                is_weak_isolated = (
                    self.weights.sell_weak_c_merges
                    and not already_2star
                    and tier == "C"
                    and not state.is_protected(c.name)
                    and shared_traits_with(carries, c.name) == 0
                    and len(active) >= 4
                )
                if is_weak_isolated:
                    continue
                max_distinct = self._max_distinct_troops(state)
                if (
                    already_2star
                    or state.is_protected(c.name)
                    or c.name in state.plan
                    or len(active) < max_distinct
                    or shared_traits_with(active, c.name) > 0
                    or tier in ("S", "A")
                ):
                    keep_merges.append(c)

            if keep_merges:
                chase_3 = self.weights.chase_3star_bonus
                keep_merges.sort(
                    key=lambda c: (
                        not (
                            (c.name in board_names or c.name in eff_plan)
                            if board_names
                            else state.is_protected(c.name)
                        ),
                        state.copies_to_next_star(c.name)
                        - (chase_3 if state.star(c.name) >= 2 else 0.0),
                        -self._score_new_card(c, state),
                        c.cost,
                    )
                )
                return keep_merges[0], "merge"

            # Off-comp / Tier C-D / pending_sell duplicate -> MERGE (+1) then SELL 2* (0 net cost!)
            safe_sell_merges = [
                c for c in merges
                if not (_TIER_OF.get(c.name, "C") == "D" and state.copies.get(c.name, 0) >= 2)
            ]
            if safe_sell_merges:
                safe_sell_merges.sort(key=lambda c: (c.cost, state.copies_to_next_star(c.name)))
                return safe_sell_merges[0], "merge_sell"

        # 3. Dynamic New Troop Selection (Synergies + Carry Links + Season Tier)
        new_cards = [c for c in affordable if c.name not in state.copies]
        scored = [
            (self._score_new_card(c, state), thresholds_completed(active, c.name), c)
            for c in new_cards
            if not is_free_cycle_troop(c.name)
        ]
        # 3a. Any card that immediately completes a 2/4/6 trait synergy!
        #     Allowed even at 6 kinds if we have an isolated 1* we can pivot out,
        #     but in R4+ with a full 6-unit comp skip off-plan Tier C 1* bench clutter
        #     unless it's in `state.plan`, Tier S/A/B, or hits a major synergy spike (`comp >= 2`).
        max_distinct = self._max_distinct_troops(state)
        late_full_comp = (state.round_num >= 4 and len(active) >= max_distinct)
        synergy_cards = [
            (sc, comp, c) for sc, comp, c in scored
            if comp > 0
            and _TIER_OF.get(c.name) != "D"
            and (
                not late_full_comp
                or c.name in state.plan
                or _TIER_OF.get(c.name) in ("S", "A", "B")
                or comp >= 2
            )
        ]
        if synergy_cards and (
            len(active) < max_distinct
            or any(not state.is_protected(n) for n in active)
        ):
            synergy_cards.sort(key=lambda x: (-x[1], -x[0], x[2].cost))
            return synergy_cards[0][2], "synergy"

        # 3b. Fill open roster slots (< max_distinct kinds) with the strongest synergistic troop
        if len(active) < max_distinct:
            viable = [
                (sc, c) for sc, _, c in scored
                if sc >= self.weights.min_new_score and (c.name in TARGET_COMP or sc >= 6.0)
            ]
            if viable:
                viable.sort(key=lambda x: (-x[0], x[1].cost))
                return viable[0][1], "plan_new"

        # 4. Free Spear Goblin shop cycle (costs 2, sells for 2 -> 0 net elixir!)
        #    Under `invita_la_casa`, do NOT waste the FREE buy on a 2-cost Spear
        #    when a 3/4/5-cost card is in the shop (+2..+4 free elixir on sell!).
        w = self.weights
        all_in = self.is_all_in(state)
        if self.ruler.enable_shop_cycling and not (
            free_first and any(c.cost >= 3 for c in affordable)
        ):
            spears = [
                c for c in affordable
                if is_free_cycle_troop(c.name) and state.copies.get(c.name, 0) < 4
            ]
            if spears:
                return spears[0], "spear_cycle"

        # 5. Active Shop Cycling (cheap <=3 first, OR 4-cost unblock when rich / All-In!)
        #    Under `invita_la_casa` (first buy free), NEVER pass on a 0-cost card!
        #    Under `negocios_fructiferos` (+1 elixir next round per sell), cycling
        #    any 1* troop has 0 net cost across two rounds -> roll aggressively!
        if free_first:
            non_3star = [c for c in affordable if not (4 <= state.copies.get(c.name, 0) < 7)] or affordable
            best_free = max(non_3star, key=lambda c: (c.cost, self._score_new_card(c, state)))
            return best_free, "cycle"

        cycle_cap = (
            w.max_cycle_buys
            + mod.extra_cycle_buys
            + (3 if all_in else 0)
            + (4 if (state.round_num >= 5 and elixir >= 8) else 0)
        )
        reserve = 0 if (all_in or mod.sell_next_round_elixir > 0) else w.mid_game_reserve
        if self.ruler.enable_shop_cycling and state.round_cycle_buys < cycle_cap:
            cheap = [
                c for c in affordable
                if c.cost <= 3 and c.name not in state.copies
            ]
            if cheap:
                non_d = [c for c in cheap if _TIER_OF.get(c.name) != "D"]
                pool = non_d or cheap
                cheapest = min(pool, key=lambda c: (c.cost, target_rank(c.name)))
                if elixir - cheapest.cost >= reserve:
                    return cheapest, "cycle"

            # Unblock dead all-4/5-cost shops when rich, All-In, OR under-fielded
            # (empty board slot: never sit on 7 elixir fighting 2v3 on R2/R3!).
            team_cap_est = self._team_cap(state)
            if state.current_hp <= w.all_in_hp_threshold or mod.sell_next_round_elixir > 0:
                rich_floor = 4
            elif len(active) < team_cap_est:
                rich_floor = min(w.rich_high_cost_mid, 5)
            elif state.round_num >= w.late_game_round:
                rich_floor = w.rich_high_cost_late
            else:
                rich_floor = w.rich_high_cost_mid

            if elixir >= rich_floor:
                hi_pool = [c for c in affordable if c.name not in state.copies]
                if hi_pool:
                    cheapest_hi = min(hi_pool, key=lambda c: (c.cost, target_rank(c.name)))
                    if (
                        cheapest_hi.cost <= 4
                        or all_in
                        or mod.sell_next_round_elixir > 0
                        or (state.round_num >= 2 and elixir >= 8)
                    ):
                        return cheapest_hi, "cycle"

        # Unblock late-game / 1v1 shops where every affordable card is already in
        # `state.copies` (e.g. already-3* or dead-chase 5-cost) instead of freezing
        # with 6-11 unspent elixir in R6-R8 finals!
        unblock_c, unblock_t = self._unblock_owned_cycle(cards, elixir, state)
        if unblock_c is not None:
            return unblock_c, unblock_t

        # Fallback stall reroll (still never cycle an existing 3* unit!)
        if state.stall >= STALL_REROLLS:
            safe_aff = [c for c in affordable if c.name not in state.copies] or affordable
            return min(safe_aff, key=lambda c: c.cost), "cycle"

        return None, self._save_reason(cards, elixir, state)

    def choose_battle_action(self, cards, elixir, state, bench_occupied_count=0):
        """Pick a strictly positive-EV shop buy during `Fase de batalla`, or `(None, reason)`.

        Live Match 2 (06:01) showed that Clash Royale allows buying from the shop
        while combat is running — refreshing the 3 shop cards before deploy starts
        and pulling contested copies out of the shared pool early.

        Strict safety guardrails:
        - Never buy when bench is full (`bench_occupied_count >= 5`).
        - During Royale King controlled-loss opening (R1-R2 pre-pivot), ONLY buy
          zero-cost `invita_la_casa` first buys or pure-profit `spear_merge` (+2).
        - Once pivoted, buy only:
            1. `spear_merge` (+2 pure elixir profit)
            2. Useful `merge` (core/owned/merge-arrow, non-Tier-D, skipping dead 5th/6th copies)
            3. High-value `synergy` / `plan_new` (only when `bench_occupied_count <= 3`)
            4. Free `spear_cycle` (`spear_goblin` costs 2, sells for 2 at deploy -> FREE refresh)
               when `bench_occupied_count <= 3`.
        """
        if elixir is None or not cards:
            return None, "no shop"
        if bench_occupied_count >= 5:
            return None, "bench full"

        free_first = self._is_free_first_buy(state)
        affordable = [c for c in cards if self._effective_cost(c, state) <= elixir]
        if not affordable:
            return None, "nothing affordable"

        # 1. Pure-profit Spear Goblin merge is ALWAYS positive EV (even pre-pivot)
        spear_merges = [
            c for c in affordable
            if is_free_cycle_troop(c.name)
            and self._is_merge_candidate(c, state)
            and state.copies.get(c.name, 0) < 4
        ]
        if spear_merges:
            return spear_merges[0], "spear_merge"

        # 2. Free first buy under `invita_la_casa` (0 elixir cost)
        if free_first:
            merges_free = [c for c in affordable if self._is_merge_candidate(c, state)]
            if merges_free:
                merges_free.sort(key=lambda c: (-c.cost, -self._score_new_card(c, state)))
                return merges_free[0], "merge"
            best_free = max(affordable, key=lambda c: (c.cost, self._score_new_card(c, state)))
            if best_free.name in state.effective_plan() or _TIER_OF.get(best_free.name) in ("S", "A"):
                return best_free, "plan_new"
            return best_free, "cycle"

        # 3. Never disrupt Royale King controlled-loss economy before pivot
        if not state.pivoted and self.is_controlled_loss_phase(state, elixir):
            return None, "pre-pivot battle hold"

        active = state.active_troops()
        board_names = set(state.board_map.values())
        eff_plan = state.effective_plan()

        # 4. Core / owned merges (pulls copies out of shared pool + refreshes shop early!)
        merges = [
            c for c in affordable
            if self._is_merge_candidate(c, state)
            and _TIER_OF.get(c.name, "C") != "D"
            and (
                not (4 <= state.copies.get(c.name, 0) < 7)
                or c.is_merge
                or (
                    state.copies.get(c.name, 0) >= 6
                    and (c.name in board_names or c.name in eff_plan or _TIER_OF.get(c.name) in ("S", "A"))
                )
            )
            and not (c.name in state.pending_sell and state.star(c.name) < 2)
        ]
        if merges:
            # Prefer instant 3*/4* spikes, then board/plan carries, then cheapest
            merges.sort(
                key=lambda c: (
                    0 if state.copies.get(c.name, 0) in (3, 7) else 1,
                    0 if (c.name in board_names or c.name in eff_plan or state.is_protected(c.name)) else 1,
                    state.copies_to_next_star(c.name),
                    -self._score_new_card(c, state),
                    c.cost,
                )
            )
            return merges[0], "merge"

        # Leave at least 2 bench slots free for merges before adding non-merge cards in battle.
        # In R4+ with a full 6-troop comp, do NOT buy speculative new 1* units during battle
        # (prevents buying back a 1* Mega Knight just liquidated by crowded-bench!).
        if bench_occupied_count <= 3:
            allow_new_1star = not (state.round_num >= 4 and len(active) >= MAX_DISTINCT_TROOPS)
            if allow_new_1star:
                new_cards = [
                    c for c in affordable
                    if c.name not in state.copies
                    and not is_free_cycle_troop(c.name)
                    and _TIER_OF.get(c.name, "C") != "D"
                ]
                # 5. Immediate 2/4/6 trait synergy completion
                syn_cards = [
                    (self._score_new_card(c, state), thresholds_completed(active, c.name), c)
                    for c in new_cards
                    if thresholds_completed(active, c.name) > 0
                ]
                if syn_cards and (
                    len(active) < MAX_DISTINCT_TROOPS
                    or any(not state.is_protected(n) for n in active)
                ):
                    syn_cards.sort(key=lambda x: (-x[1], -x[0], x[2].cost))
                    return syn_cards[0][2], "synergy"

                # 6. Open roster slot with strong plan/carry unit
                if len(active) < MAX_DISTINCT_TROOPS:
                    strong_new = [
                        (self._score_new_card(c, state), c)
                        for c in new_cards
                        if c.name in eff_plan or self._score_new_card(c, state) >= 8.0
                    ]
                    if strong_new:
                        strong_new.sort(key=lambda x: (-x[0], x[1].cost))
                        return strong_new[0][1], "plan_new"

            # 7. Free Spear Goblin shop refresh (buy 2, auto-sold for 2 next deploy!)
            spear_cycles = [
                c for c in affordable
                if is_free_cycle_troop(c.name) and c.name not in state.copies
            ]
            if spear_cycles and elixir >= 2:
                return spear_cycles[0], "spear_cycle"

        return None, "battle hold"

    def _unblock_owned_cycle(self, cards, elixir, state):
        """Buy-and-immediately-sell the cheapest affordable owned card to refresh a frozen late shop.

        Fixes M2 R6/R7/R8 where `roster full (6 kinds)` froze 6-11 elixir because every
        affordable shop slot was either an existing 3* (copies=4) or a dead-chase 5-cost.
        """
        if not self.ruler.enable_shop_cycling or elixir is None:
            return None, None
        # Only unblock genuine multi-card frozen shops with a full comp (or 1v1 / All-In):
        # never bypass single-card dead-chase or 3* Spear Goblin unit guards!
        if len(cards) < 2:
            return None, None
        all_in = self.is_all_in(state)
        is_1v1 = getattr(state, "_alive_count", None) == 2
        active = state.active_troops()
        if len(active) < MAX_DISTINCT_TROOPS and not (all_in or is_1v1):
            return None, None
        mod = self._modifier(state)
        if not (
            (state.round_num >= 6 and elixir >= 6)
            or ((all_in or is_1v1) and elixir >= 5)
            or (mod.sell_next_round_elixir > 0 and state.round_num >= 5 and elixir >= 5)
        ):
            return None, None
        w = self.weights
        cycle_cap = (
            w.max_cycle_buys
            + mod.extra_cycle_buys
            + (4 if (all_in or is_1v1) else 0)
            + (5 if (state.round_num >= 6 and elixir >= 6) else 0)
        )
        if state.round_cycle_buys >= cycle_cap:
            return None, None
        affordable = [c for c in cards if self._effective_cost(c, state) <= elixir]
        if not affordable:
            return None, None
        # Exclude any card that would trigger an actual star merge (1->2, 3->3*, 7->4*),
        # and avoid stacking a 3* Spear Goblin unless no other owned cycle exists.
        cands = [
            c for c in affordable
            if state.copies.get(c.name, 0) not in (1, 3, 7)
            and not (is_free_cycle_troop(c.name) and state.copies.get(c.name, 0) >= 4)
            and (
                c.cost <= 3
                or elixir >= c.cost + 1
                or all_in
                or is_1v1
                or mod.sell_next_round_elixir > 0
            )
        ]
        if not cands:
            return None, None
        # Prefer cheapest card (2-3 cost, or already-3* whose fast-swipe cleanly drops 5->4)
        best = min(
            cands,
            key=lambda c: (
                c.cost,
                0 if state.copies.get(c.name, 0) >= 4 else 1,
                target_rank(c.name),
            ),
        )
        reserve = 0 if (all_in or is_1v1 or mod.sell_next_round_elixir > 0) else 1
        if elixir - self._effective_cost(best, state) < reserve and best.cost > 3:
            return None, None
        return best, "cycle"

    def choose(self, cards, elixir, state):
        """Backward-compatible wrapper returning only the chosen ShopCard or None."""
        card, _ = self.choose_action(cards, elixir, state)
        return card

    def _wanted_unaffordable_card(self, cards, elixir, state):
        """Return a high-value unaffordable merge or synergy card worth selling bench units for."""
        if elixir is None or self.is_controlled_loss_phase(state, elixir):
            return None
        active = state.active_troops()
        eff_plan = state.effective_plan()
        late_full_comp = (state.round_num >= 4 and len(active) >= MAX_DISTINCT_TROOPS)
        wanted = []
        for c in cards:
            eff_cost = self._effective_cost(c, state)
            if eff_cost <= elixir or (eff_cost - elixir) > 5:
                continue
            if _TIER_OF.get(c.name) == "D":
                continue
            cur_cnt = state.copies.get(c.name, 0)
            if cur_cnt >= 4 and cur_cnt != 7 and not c.is_merge:
                continue
            is_m = self._is_merge_candidate(c, state)
            if is_m and c.name in state.pending_sell and state.star(c.name) < 2:
                continue
            is_3star = (cur_cnt in (3, 7))
            comp = thresholds_completed(active, c.name)
            synergy_ok = (
                comp > 0
                and (
                    not late_full_comp
                    or c.name in state.plan
                    or _TIER_OF.get(c.name) in ("S", "A", "B")
                    or comp >= 2
                )
            )
            if is_m or synergy_ok or (c.name in eff_plan and len(active) < MAX_DISTINCT_TROOPS):
                # Instant 3* carry (copies == 3) ALWAYS takes priority -1!
                tier_pri = -1 if is_3star else (0 if is_m else (1 if synergy_ok else 2))
                priority = (
                    tier_pri,
                    eff_cost - elixir,
                    -self._score_new_card(c, state),
                )
                wanted.append((priority, c))
        if not wanted:
            return None
        wanted.sort(key=lambda x: x[0])
        return wanted[0][1]

    def play(self, screen, state, max_buys=16, dry_run=False, orb_collector=None):
        """Play one deploy pass: collect orbs, read shop, buy/merge/sell dynamically."""
        if orb_collector is not None and screen is not None and not dry_run:
            orb_collector(screen)

        elixir = self._read_elixir(screen)
        if elixir is None and not dry_run:
            for _ in range(8):
                time.sleep(0.35)
                fresh = self.adb.screenshot()
                if fresh is not None:
                    screen = fresh
                    if orb_collector is not None:
                        orb_collector(screen)
                    elixir = self._read_elixir(screen)
                if elixir is not None:
                    break

        if elixir is not None and not dry_run:
            state.observe_elixir(elixir, self.ruler.loss_bonus_delta_min)
        if screen is not None and not dry_run and self.reader is not None:
            # Round 1 anti-Dagger-Duchess check: NEVER intentionally lose R1
            # against Dagger Duchess, or she completes her fast-win quest for free!
            if state.round_num == 1 and not state.vs_dagger_duchess_r1 and not state.pivoted:
                opp_ruler = self.reader.next_opponent_ruler(screen)
                if opp_ruler == "dagger_duchess":
                    state.vs_dagger_duchess_r1 = True
                    state.pivoted = True
                    logger.info(
                        "[RULER] DAGGER DUCHESS detected as R1 opponent! "
                        "Cancelling controlled-loss -> full R1 tempo to deny her quest!"
                    )
            hp = self.reader.player_hp(screen)
            if hp is not None:
                prev_all_in = self.is_all_in(state)
                state.observe_hp(hp)
                if not prev_all_in and self.is_all_in(state):
                    logger.info(
                        f"[RULER] ALL-IN SURVIVAL MODE triggered at {hp} HP (reserve=0)!"
                    )

        units_before = self.reader.own_units(screen)
        # Zero-tap ONNX grounding at start of deploy: ONLY run once the match is
        # visibly loaded (`elixir is not None` and `units_before > 0`) so a R1
        # loading screen NEVER injects hallucinated phantom troops into `state.copies`!
        perception = getattr(self.reader, "perception", None)
        if (
            not dry_run
            and screen is not None
            and elixir is not None
            and units_before > 0
            and perception is not None
            and perception.enabled
            and hasattr(self.reader, "board_units")
        ):
            b_det = self.reader.board_units(screen)
            bn_det = self.reader.bench_units_detected(screen)
            if b_det or bn_det:
                perceived_own = perception.perceive_own(screen, self.reader)
                reconcile_state_with_perception(
                    state,
                    perceived_own,
                    total_board_detected=len(b_det),
                    total_bench_detected=len(bn_det),
                )
        bought = []
        sold = []
        reason = "done"
        protected_bench_slots = set()
        empty_bench_slots = set()
        liquidation_sells_this_pass = 0
        cycle_sells_this_pass = 0
        funding_sells_by_card = {}
        funding_aborted_cards = set()
        sell_stalled = False
        ignored_taps = 0
        mid_pass_optimized = False
        board_deploy_full = False
        is_1v1 = getattr(state, "_alive_count", None) == 2
        bought_keepers_this_pass = set()
        pass_start = time.time()
        cached_cards = None

        max_iters = max(max_buys * 2, 32)
        for _ in range(max_iters):
            if len(bought) >= max_buys:
                break
            if screen is None or elixir is None:
                reason = "no_elixir"
                break
            if not dry_run and self.reader.phase(screen) != "deploy":
                reason = "battle_started"
                break
            # Grab any newly spawned elixir/gold orb immediately (<1ms OpenCV scan)
            # and refresh elixir right away so orb elixir fuels the very next buy!
            if orb_collector is not None and not dry_run:
                orbs_hit = orb_collector(screen)
                if orbs_hit:
                    time.sleep(0.12)
                    fresh_orb = self.adb.screenshot()
                    if fresh_orb is not None and self.reader.phase(fresh_orb) == "deploy":
                        screen = fresh_orb
                        e_orb = self._read_elixir(screen)
                        if e_orb is not None:
                            elixir = e_orb

            state.observe_elixir(elixir, self.ruler.loss_bonus_delta_min)

            if cached_cards is not None:
                cards, cached_cards = cached_cards, None
            else:
                cards = self.reader.shop_cards(screen)
            if not cards and not dry_run:
                # If a lingering troop info panel is covering the shop strip (e.g.
                # after a reconnect or stray tap), close it before retrying!
                if (
                    screen is not None
                    and hasattr(self.reader, "identify_unit")
                    and self.reader.identify_unit(screen) is not None
                ):
                    self.adb.tap(*PANEL_CLOSE_TAP)
                for _ in range(2):
                    time.sleep(0.20)
                    fresh = self.adb.screenshot()
                    cards = self.reader.shop_cards(fresh)
                    if cards:
                        screen = fresh
                        break
            if not cards:
                reason = "no_cards"
                logger.info("[SHOP] no shop cards recognised, will retry")
                break

            choice, tag = self.choose_action(cards, elixir, state)
            if len(state.round_decision_trace) < 40:
                state.round_decision_trace.append({
                    "shop": [[c.name, int(c.cost), bool(c.is_merge)] for c in cards],
                    "elixir": int(elixir) if elixir is not None else None,
                    "choice": choice.name if choice is not None else None,
                    "tag": tag,
                    "copies": dict(state.copies),
                })
            rec_fr = getattr(self, "flight_recorder", None)
            if (
                rec_fr is not None
                and not dry_run
                and elixir is not None
                and tag not in ("merge", "spear_merge")
            ):
                missed_arrow = next(
                    (
                        c for c in cards
                        if c.is_merge
                        and _TIER_OF.get(c.name, "C") != "D"
                        and not is_free_cycle_troop(c.name)
                        and self._effective_cost(c, state) <= elixir
                        and (choice is None or choice.name != c.name)
                    ),
                    None,
                )
                if missed_arrow is not None:
                    rec_fr.record_anomaly_frame(
                        screen,
                        state,
                        "skipped_green_arrow",
                        f"skipped {missed_arrow.name}({missed_arrow.cost}) for {choice.name if choice else None} [{tag}] (elx={elixir})",
                        reader=self.reader,
                    )

            # Use the exact bottom cyan deploy timer bar (works across 20s R1 and
            # 40s R6!) to stop paid cycling ONLY in the last ~20% (~5-7s) so we
            # never leave elixir unspent early AND still preserve BoardManager time.
            if not dry_run and choice is not None:
                t_ratio = self.reader.deploy_time_ratio(screen)
                if t_ratio is not None:
                    if is_1v1 and elixir >= 6:
                        cycle_cutoff = 0.08
                    elif state.round_num >= 5 and elixir >= 10:
                        cycle_cutoff = 0.11
                    else:
                        cycle_cutoff = 0.16
                    if tag == "cycle" and t_ratio < cycle_cutoff:
                        reason = "time_budget_for_board"
                        logger.info(
                            f"[SHOP] R{state.round_num} stopping paid cycle at "
                            f"{t_ratio*100:.0f}% timer left to preserve board-swap time"
                        )
                        break
                    # Only cut the shop at t_ratio < 0.13 when a REAL board gain exists
                    # (open_slots > 0 or max(bench_star) > min(board_star)), and NEVER cut
                    # at 0.13 when the board is already full of 2*/3* with >= 8 elixir left!
                    is_instant_3s = (state.copies.get(choice.name, 0) in (3, 7))
                    if t_ratio < 0.13 and not is_instant_3s:
                        bench_u = self.reader.bench_units_detected(screen)
                        max_bench_star = max((u.star for u in bench_u), default=0)
                        if max_bench_star >= 2:
                            board_u = self.reader.board_units(screen)
                            team_cap = self._team_cap(state)
                            visual_cap = team_cap + getattr(state, "num_dummies", 0)
                            open_slots = (
                                0
                                if getattr(state, "_board_deploy_full_round", 0) == state.round_num
                                else max(0, visual_cap - len(board_u))
                            )
                            min_board_star = min((u.star for u in board_u), default=0)
                            has_real_board_gain = (
                                open_slots > 0 or max_bench_star > min_board_star
                            )
                            board_full_strong_rich = (
                                open_slots == 0
                                and min_board_star >= 2
                                and elixir >= 8
                            )
                            should_cut = has_real_board_gain and (
                                not board_full_strong_rich
                                or (max_bench_star >= 3 and t_ratio < 0.06)
                            )
                            if should_cut:
                                reason = "time_budget_for_board"
                                logger.info(
                                    f"[SHOP] R{state.round_num} stopping buys at {t_ratio*100:.0f}% "
                                    f"timer left to swap {max_bench_star}* bench carry onto board!"
                                )
                                break
                    # Never abandon an instant 3* merge even in the final 3%!
                    if t_ratio < 0.03 and not is_instant_3s:
                        reason = "time_budget_for_board"
                        logger.info(
                            f"[SHOP] R{state.round_num} stopping buys at "
                            f"{t_ratio*100:.0f}% timer left"
                        )
                        break
                elif tag == "cycle" and (time.time() - pass_start) >= 20.0:
                    reason = "time_budget_for_board"
                    break

            # Single fast retry if <3 cards were read and nothing chosen yet
            if choice is None and len(cards) < 3 and not dry_run:
                time.sleep(0.25)
                fresh = self.adb.screenshot()
                more = self.reader.shop_cards(fresh)
                if len(more) > len(cards):
                    screen, cards = fresh, more
                    choice, tag = self.choose_action(cards, elixir, state)
                    if len(state.round_decision_trace) < 40:
                        state.round_decision_trace.append({
                            "shop": [[c.name, int(c.cost), bool(c.is_merge)] for c in cards],
                            "elixir": int(elixir) if elixir is not None else None,
                            "choice": choice.name if choice is not None else None,
                            "tag": tag,
                            "copies": dict(state.copies),
                            "retry": True,
                        })

            # Proactive & PREEMPTIVE selling to fund an unaffordable 2*/3* merge
            # BEFORE buying a low-priority card (cycle/synergy/plan_new) that would
            # refresh the shop and permanently destroy our 2*/3* upgrade!
            if not dry_run and self.ruler.enable_active_selling:
                wanted = self._wanted_unaffordable_card(cards, elixir, state)
                if wanted is not None and wanted.name not in funding_aborted_cards:
                    wanted_eff_cost = self._effective_cost(wanted, state)
                    deficit = wanted_eff_cost - elixir
                    cur_w_cnt = state.copies.get(wanted.name, 0)
                    is_instant_3star = (cur_w_cnt in (3, 7))
                    is_wanted_merge = self._is_merge_candidate(wanted, state)
                    is_instant_merge = is_instant_3star or wanted.is_merge or cur_w_cnt == 1
                    choice_is_instant_3s = (
                        choice is not None and state.copies.get(choice.name, 0) in (3, 7)
                    )
                    preempt_choice = (
                        choice is None
                        or (is_instant_3star and not choice_is_instant_3s)
                        or (
                            is_instant_merge
                            and tag in ("cycle", "spear_cycle", "merge_sell", "plan_new", "synergy")
                        )
                        or (
                            is_wanted_merge
                            and tag in ("cycle", "spear_cycle", "merge_sell")
                        )
                    )
                    allow_2s_fund = (
                        is_instant_3star or (is_instant_merge and state.round_num >= 4)
                    )
                    # Upper-bound bench refund check: never liquidate bench units if
                    # even the realistic sellable refund (excluding `wanted.name` itself!)
                    # cannot reach `wanted_eff_cost` (prevents M1 R2 selling dark_prince +2
                    # at elixir=0 for an unreachable 5-cost skeleton_king!).
                    bench_det_fund = (
                        self.reader.bench_units_detected(screen)
                        if (screen is not None and hasattr(self.reader, "bench_units_detected"))
                        else []
                    )
                    occ_fund = (
                        self.reader.occupied_bench_slots(screen)
                        if (screen is not None and hasattr(self.reader, "occupied_bench_slots"))
                        else []
                    )
                    board_names_f = set(state.board_map.values())
                    excl_f = (
                        {wanted.name}
                        if is_instant_3star
                        else ({wanted.name} | bought_keepers_this_pass)
                    )
                    wanted_on_bench_slots = (
                        1 if (state.copies.get(wanted.name, 0) > 0 and wanted.name not in board_names_f) else 0
                    )
                    if bench_det_fund:
                        has_2s_sellable = (
                            allow_2s_fund
                            or bool(state.pending_sell)
                            or bool(state.excess_sell_bench)
                            or any(cnt >= 4 for cnt in state.copies.values())
                            or any(is_free_cycle_troop(n) and cnt >= 2 for n, cnt in state.copies.items())
                        )
                        slot_caps = sorted(
                            (
                                0
                                if u.star >= 3
                                else (7 if allow_2s_fund else (3 if u.star == 1 else (5 if has_2s_sellable else 0)))
                                for u in bench_det_fund
                                if u.slot_idx not in empty_bench_slots
                            ),
                            reverse=True,
                        )
                        if wanted_on_bench_slots and slot_caps:
                            slot_caps = slot_caps[1:]
                        max_refund = sum(slot_caps)
                    else:
                        n_sell_slots = max(
                            0,
                            len([i for i in occ_fund if i not in empty_bench_slots]) - wanted_on_bench_slots,
                        )
                        max_refund = n_sell_slots * (7 if allow_2s_fund else 3)
                    # Also cap by actual sellable off-board roster refund when board_map is populated
                    if state.copies and (board_names_f or not bench_det_fund):
                        roster_refund = 0
                        for rn, rcnt in state.copies.items():
                            if rn in excl_f:
                                continue
                            if is_free_cycle_troop(rn) and rcnt < 4:
                                roster_refund += sell_value(rn, star=min(2, state.star(rn)))
                            elif rn not in board_names_f:
                                st_r = state.star(rn)
                                if st_r == 1:
                                    roster_refund += sell_value(rn, star=1)
                                elif st_r == 2 and (allow_2s_fund or rn in state.pending_sell):
                                    roster_refund += sell_value(rn, star=2)
                            elif rcnt in (3, 5) or (rcnt >= 4 and rn in state.excess_sell_bench):
                                roster_refund += sell_value(rn, star=1)
                        if roster_refund > 0 or (board_names_f and len(bench_det_fund) <= 2):
                            max_refund = min(max_refund, roster_refund)
                    card_fund_sells = funding_sells_by_card.get(wanted.name, 0)
                    fund_cap = 8 if is_instant_3star else 6
                    if (
                        preempt_choice
                        and deficit > 0
                        and max_refund >= deficit
                        and card_fund_sells < 3
                        and liquidation_sells_this_pass < fund_cap
                    ):
                        shop_names = {c.name for c in cards}
                        elix_before_fund = elixir
                        sold_name = self._sell_bench_unit(
                            screen,
                            state,
                            protected_slots=protected_bench_slots,
                            empty_slots=empty_bench_slots,
                            avoid_names=shop_names | {wanted.name},
                            exclude_names=(
                                {wanted.name}
                                if is_instant_3star
                                else ({wanted.name} | bought_keepers_this_pass)
                            ),
                            allow_isolated_plan=True,
                            allow_any_1star=(is_instant_3star or is_wanted_merge),
                            allow_3rd_copy=is_instant_3star,
                            allow_2star_overflow=allow_2s_fund,
                        )
                        if sold_name:
                            liquidation_sells_this_pass += 1
                            funding_sells_by_card[wanted.name] = card_fund_sells + 1
                            logger.info(
                                f"[SELL] funding {'3* ' if is_instant_3star else ''}"
                                f"{'merge ' if is_wanted_merge else ''}{wanted.name} "
                                f"(cost={wanted_eff_cost}, elixir={elixir}): sold {sold_name}"
                            )
                            sold.append(sold_name)
                            screen = self.adb.screenshot()
                            e_after = self._read_elixir(screen)
                            elixir = (
                                e_after
                                if e_after is not None
                                else (elixir + sell_value(sold_name))
                            )
                            if elixir <= elix_before_fund:
                                funding_aborted_cards.add(wanted.name)
                                sell_stalled = True
                            continue
                        funding_aborted_cards.add(wanted.name)

            if choice is None:
                # Cash out any pending_sell units (e.g. Spear Goblin / cycle junk /
                # Tier D traps) whenever we can't afford an immediate merge on them!
                if (
                    not dry_run
                    and not sell_stalled
                    and self.ruler.enable_active_selling
                    and state.pending_sell
                    and liquidation_sells_this_pass < 6
                ):
                    affordable_shop = {c.name for c in cards if c.cost <= elixir}
                    cashout_targets = {n for n in state.pending_sell if n not in affordable_shop}
                    if cashout_targets:
                        elix_pre_cash = elixir
                        liquidation_sells_this_pass += 1
                        sold_name = self._sell_bench_unit(
                            screen,
                            state,
                            protected_slots=protected_bench_slots,
                            empty_slots=empty_bench_slots,
                            prefer_names=cashout_targets,
                            only_preferred=True,
                        )
                        if sold_name:
                            sold.append(sold_name)
                            screen = self.adb.screenshot()
                            e_after = self._read_elixir(screen)
                            elixir = (
                                e_after
                                if e_after is not None
                                else (elixir + sell_value(sold_name))
                            )
                            if elixir <= elix_pre_cash:
                                sell_stalled = True
                            continue

                # Proactive bench liquidation (R3+ / R4+ / All-In):
                # Never sit idle with 2-4 useless 1* units rotting on the bench!
                # Separate budget from cycle cash-outs; in R4+ with >=3 bench units,
                # liquidate up to elixir <= 8 so we convert dead bench warmers into 3* rolls!
                if (
                    not dry_run
                    and not sell_stalled
                    and self.ruler.enable_active_selling
                    and state.round_num >= 3
                    and liquidation_sells_this_pass < 8
                ):
                    occ_now = self.reader.occupied_bench_slots(screen) if screen is not None else []
                    min_bench_needed = 2 if (is_1v1 or state.round_num >= 4 or self.is_all_in(state)) else 3
                    if is_1v1 and len(occ_now) >= 3:
                        elix_liq_cap = 10
                    elif state.round_num >= 4 and len(occ_now) >= 3:
                        elix_liq_cap = 8
                    else:
                        elix_liq_cap = 5
                    if len(occ_now) >= min_bench_needed and elixir <= elix_liq_cap:
                        t_ratio = self.reader.deploy_time_ratio(screen)
                        if t_ratio is None or t_ratio >= (0.15 if is_1v1 else 0.22):
                            shop_names = {c.name for c in cards}
                            liq_pref = set()
                            if hasattr(self, "choose_bench_liquidation"):
                                team_cap_now = self._team_cap(state)
                                liq_target = self.choose_bench_liquidation(
                                    state.copies, state, cards, elixir, team_cap=team_cap_now
                                )
                                if liq_target:
                                    liq_pref.add(liq_target)
                            elix_pre_liq = elixir
                            liquidation_sells_this_pass += 1
                            sold_name = self._sell_bench_unit(
                                screen,
                                state,
                                protected_slots=protected_bench_slots,
                                empty_slots=empty_bench_slots,
                                prefer_names=liq_pref or None,
                                avoid_names=shop_names,
                                exclude_names=bought_keepers_this_pass,
                                only_preferred=False,
                                allow_isolated_plan=True,
                                allow_any_1star=(len(occ_now) >= 3 or self.is_all_in(state) or is_1v1),
                                allow_3rd_copy=False,
                                allow_2star_overflow=(
                                    (state.round_num >= 4 and len(occ_now) >= 4 and elixir <= 6)
                                    or (is_1v1 and len(occ_now) >= 4 and elixir <= 8)
                                ),
                            )
                            if sold_name:
                                tag_src = "P4 surrogate" if sold_name in liq_pref else "crowded-bench"
                                logger.info(
                                    f"[SELL] {tag_src} bench liquidation ({len(occ_now)}/5 bench): "
                                    f"{sold_name} -> funding rolls & freeing slot"
                                )
                                sold.append(sold_name)
                                screen = self.adb.screenshot()
                                if orb_collector is not None and screen is not None:
                                    orb_collector(screen)
                                e_after = self._read_elixir(screen)
                                elixir = (
                                    e_after
                                    if e_after is not None
                                    else (elixir + sell_value(sold_name))
                                )
                                if elixir <= elix_pre_liq:
                                    sell_stalled = True
                                continue

                if not bought and not self.is_controlled_loss_phase(state, elixir):
                    state.stall += 1
                reason = tag
                logger.info(
                    f"[SHOP] R{state.round_num} saving {elixir} elixir ({reason}) | "
                    f"shop {[(c.name, c.cost, 'M' if c.is_merge else '') for c in cards]}"
                )
                break

            eff_cost = self._effective_cost(choice, state)
            logger.info(
                f"[BUY] R{state.round_num} [{tag}] {choice.name} ({eff_cost}"
                f"{'/FREE' if eff_cost == 0 and choice.cost > 0 else ''})"
                f"{' [ARROW]' if choice.is_merge else ''} -> {state.star(choice.name)}*"
            )
            if dry_run:
                is_cyc = tag in ("cycle", "spear_cycle", "merge_sell", "spear_merge")
                state.buy(
                    choice.name,
                    cost=eff_cost,
                    is_cycle=is_cyc,
                    from_merge_arrow=choice.is_merge,
                )
                bought.append(choice.name)
                elixir = max(0, elixir - eff_cost)
                continue

            elixir_before = elixir
            occ_before = set(self.reader.occupied_bench_slots(screen))
            # PRE-TAP FULL-BENCH GUARD: never waste 1-2s tapping a shop card when all 5
            # bench slots are visibly occupied and the purchase needs a free bench slot!
            cur_choice_copies = state.copies.get(choice.name, 0)
            needs_bench_slot = (
                cur_choice_copies not in (1, 3, 7)
                and not (choice.is_merge and cur_choice_copies in (0, 1, 3, 7))
            )
            if (
                screen is not None
                and len(occ_before) >= len(BENCH_CELLS)
                and needs_bench_slot
            ):
                team_cap_now = self._team_cap(state)
                visual_board_cap = team_cap_now + max(
                    0, int(getattr(state, "num_dummies", 0))
                )
                freed_pre_tap = False
                if (
                    not board_deploy_full
                    and self.board_manager is not None
                    and hasattr(self.reader, "board_units")
                    and len(self.reader.board_units(screen)) < visual_board_cap
                ):
                    quick_act = self.board_manager.optimize(
                        screen, state, allow_deploy=True, budget=1.6
                    )
                    if quick_act.get("deploys", 0) > 0:
                        state.total_board_moves += sum(quick_act.values())
                        screen = self.adb.screenshot()
                        e_dep = self._read_elixir(screen)
                        elixir = e_dep if e_dep is not None else elixir
                        empty_bench_slots.clear()
                        protected_bench_slots.clear()
                        occ_post_dep = (
                            self.reader.occupied_bench_slots(screen)
                            if screen is not None
                            else []
                        )
                        if len(occ_post_dep) < len(occ_before):
                            freed_pre_tap = True
                        else:
                            # Bench is STILL 5/5 -> arena bounce-back proved board is full!
                            board_deploy_full = True
                            state._board_deploy_full_round = state.round_num
                    else:
                        board_deploy_full = True
                        state._board_deploy_full_round = state.round_num
                if not freed_pre_tap and self.ruler.enable_active_selling:
                    is_high_pre = tag in ("merge", "spear_merge", "merge_sell", "synergy")
                    # Bug #3 fix: when bench is 5/5 full in R3+ (or All-In / low HP), allow
                    # freeing an isolated 1* bench unit so we NEVER stall at
                    # "bench full (all bench units protected)" with unspent elixir!
                    allow_1s_pre = (
                        is_high_pre
                        or elixir >= 6
                        or state.round_num >= 3
                        or self.is_all_in(state)
                        or state.current_hp <= 5
                        or is_1v1
                    )
                    allow_2s_pre = (
                        (state.round_num >= 5 and elixir >= 10)
                        or (is_1v1 and elixir >= 6)
                    )
                    shop_names_pre = {c.name for c in cards}
                    victim_pref_pre = set()
                    if hasattr(self, "choose_sell_victim"):
                        board_names_pre = set(state.board_map.values())
                        cand_pre = [
                            n for n, cnt in state.copies.items()
                            if (
                                cnt == 1
                                or (cnt == 3 and n in board_names_pre)
                                or cnt >= 4
                            )
                            and n != choice.name
                            and n not in shop_names_pre
                        ]
                        if not cand_pre and allow_2s_pre:
                            cand_pre = [
                                n for n, cnt in state.copies.items()
                                if cnt in (2, 3)
                                and n not in board_names_pre
                                and n != choice.name
                                and n not in shop_names_pre
                            ]
                        if cand_pre:
                            best_vp = self.choose_sell_victim(
                                cand_pre,
                                state.copies,
                                state,
                                team_cap=team_cap_now,
                            )
                            if best_vp:
                                victim_pref_pre.add(best_vp)
                    logger.info(
                        f"[SHOP] pre-tap bench full (5/5) before [{tag}] {choice.name}; "
                        f"freeing slot first"
                    )
                    empty_bench_slots.clear()
                    sold_pre = self._sell_bench_unit(
                        screen,
                        state,
                        protected_slots=protected_bench_slots,
                        empty_slots=empty_bench_slots,
                        prefer_names=victim_pref_pre or None,
                        avoid_names=shop_names_pre,
                        exclude_names={choice.name},
                        allow_isolated_plan=True,
                        allow_any_1star=allow_1s_pre,
                        allow_3rd_copy=True,
                        allow_2star_overflow=allow_2s_pre,
                        allow_any_bench=False,
                    )
                    if sold_pre:
                        sold.append(sold_pre)
                        screen = self.adb.screenshot()
                        if orb_collector is not None and screen is not None:
                            orb_collector(screen)
                        e_pre = self._read_elixir(screen)
                        elixir = e_pre if e_pre is not None else elixir
                        freed_pre_tap = True
                if freed_pre_tap:
                    elixir_before = elixir
                    occ_before = set(self.reader.occupied_bench_slots(screen))
                else:
                    reason = "bench full (all bench units protected)"
                    logger.info(f"[SHOP] {reason}, skipping tap on {choice.name}")
                    break

            bench_2star_before = {
                bu.slot_idx
                for bu in self.reader.bench_units_detected(screen)
                if bu.slot_idx is not None and bu.star >= 2
            } if screen is not None else set()
            before_buy_screen = screen
            slot_idx = SHOP_CENTERS.index(choice.center) if choice.center in SHOP_CENTERS else None
            buy_ev = None
            if is_fast_transport(self.adb):
                t_tap = time.monotonic()
                self.adb.tap(*choice.center)

                def _buy_settled(f):
                    if f is None:
                        return False
                    if self.reader.phase(f) != "deploy":
                        return ("phase", None)
                    r = self._read_elixir(f)
                    vis_changed = self._shop_refreshed(before_buy_screen, f, slot_idx=slot_idx)
                    if eff_cost == 0:
                        if vis_changed is True:
                            return ("free_ok", r)
                        if r is not None and r != elixir_before:
                            return ("elixir", r)
                        if set(self.reader.occupied_bench_slots(f)) != occ_before:
                            return ("free_ok", r)
                        if vis_changed is None:
                            cur_shop = self.reader.shop_cards(f)
                            if cur_shop and not any(
                                c.name == choice.name and c.cost == choice.cost for c in cur_shop
                            ):
                                return ("free_ok", r)
                        return False
                    if r is not None and r != elixir_before:
                        # Lock A: on real video frames, NEVER return while the old shop
                        # cards are still drawn — wait until the shop tiles visually flip!
                        if vis_changed is False:
                            return False
                        return ("elixir", r)
                    return False

                screen, buy_ev = wait_for_frame(
                    self.adb,
                    _buy_settled,
                    timeout_s=0.65 if is_1v1 else 0.80,
                    poll_s=0.04,
                    min_wait_s=0.06 if is_1v1 else 0.09,
                    after_ts=t_tap,
                )
                # Wait briefly for the card-flip animation to stop moving so SIFT
                # reads crisp, fully rendered new shop cards (prevents stale/half-flip reads).
                if (
                    isinstance(screen, np.ndarray)
                    and buy_ev
                    and buy_ev[0] in ("elixir", "free_ok")
                ):
                    prev_box = [screen]

                    def _shop_stable(f):
                        if f is None or not isinstance(f, np.ndarray):
                            return True
                        mad = self._shop_strip_mad(prev_box[0], f)
                        prev_box[0] = f
                        return mad is None or mad < 5.0

                    stable_screen, _ = wait_for_frame(
                        self.adb,
                        _shop_stable,
                        timeout_s=0.14 if is_1v1 else 0.22,
                        poll_s=0.04,
                        min_wait_s=0.03 if is_1v1 else 0.04,
                    )
                    if stable_screen is not None:
                        screen = stable_screen
                read = (
                    self._read_elixir(screen)
                    if isinstance(screen, np.ndarray)
                    else (
                        buy_ev[1]
                        if (buy_ev and buy_ev[0] in ("elixir", "free_ok") and buy_ev[1] is not None)
                        else self._read_elixir(screen)
                    )
                )
            else:
                # Single combined ADB roundtrip (tap + wait + gzip-1 screencap): ~250ms faster!
                screen = self.adb.tap_and_screenshot(*choice.center, wait_s=self.tap_delay)
                read = self._read_elixir(screen)
            if read is not None:
                state.observe_elixir(read, self.ruler.loss_bonus_delta_min)

            # Live self-check for `invita_la_casa`: if buy #1 actually deducted full
            # card cost (e.g. visual mis-match on an unseen modifier), clear it immediately!
            if (
                state.modifier == "invita_la_casa"
                and eff_cost == 0
                and choice.cost >= 2
                and read is not None
                and (elixir_before - read) == choice.cost
            ):
                logger.warning(
                    f"[MOD] invita_la_casa mismatch: buy #1 {choice.name} charged full cost "
                    f"({elixir_before}->{read}); clearing modifier for safety"
                )
                state.modifier = None
                eff_cost = choice.cost

            # VIS-04 Hole 1: Never credit a phantom buy if combat started mid-tap or
            # elixir became unreadable on a non-free purchase!
            if not dry_run and buy_ev and buy_ev[0] == "phase":
                reason = "battle_started"
                break
            if (
                not dry_run
                and read is None
                and not (eff_cost == 0 and buy_ev and buy_ev[0] == "free_ok")
            ):
                logger.warning(
                    f"[SHOP] elixir unreadable after tapping [{tag}] {choice.name}; "
                    f"aborting unconfirmed buy (VIS-04 guard)"
                )
                reason = "no_elixir"
                break

            # VIS-04 Hole 2 (Bug #8 fix): If an orb or Royal Commission increased elixir
            # mid-tap (`read > elixir_before`), verify the shop actually refreshed (and the
            # card isn't still sitting unbought) before crediting `state.buy()`!
            if (
                not dry_run
                and eff_cost > 0
                and read is not None
                and read > elixir_before
            ):
                fresh_cards_inc = self.reader.shop_cards(screen)
                still_same_slot = any(
                    c.name == choice.name
                    and c.cost == choice.cost
                    and (c.center == choice.center or not choice.center)
                    for c in fresh_cards_inc
                )
                shop_flipped_inc = self._shop_refreshed(
                    before_buy_screen, screen, slot_idx=slot_idx
                )
                if (
                    (still_same_slot or shop_flipped_inc is False)
                    and set(self.reader.occupied_bench_slots(screen)) == occ_before
                ):
                    logger.info(
                        f"[SHOP] elixir rose mid-tap ({elixir_before}->{read}) while "
                        f"{choice.name} stayed in shop; skipping unconfirmed buy"
                    )
                    elixir = read
                    continue

            # Check if buy failed due to full bench vs slow UI / ignored tap.
            if (
                read is not None
                and read == elixir_before
                and not (eff_cost == 0 and buy_ev and buy_ev[0] == "free_ok")
            ):
                still_offered = any(
                    c.name == choice.name
                    and c.cost == choice.cost
                    and (c.center == choice.center or not choice.center)
                    for c in self.reader.shop_cards(screen)
                )
                if still_offered and not is_fast_transport(self.adb):
                    # Under ADB, re-read once after a short settle so a slow UI/elixir
                    # animation on Android never triggers a false abort or double-buy.
                    time.sleep(0.25)
                    settle_screen = self.adb.screenshot()
                    if settle_screen is not None:
                        screen = settle_screen
                        read = self._read_elixir(screen)
                        if read is not None:
                            state.observe_elixir(read, self.ruler.loss_bonus_delta_min)
                        still_offered = any(
                            c.name == choice.name
                            and c.cost == choice.cost
                            and (c.center == choice.center or not choice.center)
                            for c in self.reader.shop_cards(screen)
                        )
                # Lock B (anti-phantom double-buy guard): if elixir did NOT change on a
                # paid buy (including paid merges whose eff_cost strictly exceeds the
                # merge refund under the active ruler/quest!) AND the card vanished AND
                # bench slots did not change, the tap landed mid-refresh on a stale shop!
                merge_refund = (
                    1
                    + (1 if getattr(self.ruler, "id", "") == "spirit_empress" else 0)
                    + (1 if "merge_elixir" in getattr(state, "rewards_taken", ()) else 0)
                )
                if (
                    eff_cost > 0
                    and read is not None
                    and read == elixir_before
                    and not still_offered
                    and not (choice.is_merge and eff_cost <= merge_refund)
                    and set(self.reader.occupied_bench_slots(screen)) == occ_before
                ):
                    logger.info(
                        f"[SHOP] stale-shop guard: elixir unchanged ({read}) while "
                        f"{choice.name} vanished; skipping phantom buy"
                    )
                    elixir = read
                    continue
                if read is not None and read == elixir_before and still_offered:
                    occ_after = self.reader.occupied_bench_slots(screen)
                    if len(occ_after) < len(BENCH_CELLS):
                        # Bench is NOT full -> tap was dropped/swallowed by a
                        # transition (e.g. post-scout/quest/round start). Retry once!
                        logger.info(
                            f"[SHOP] tap not registered on [{tag}] {choice.name} "
                            f"(bench {len(occ_after)}/{len(BENCH_CELLS)}), retrying once"
                        )
                        if is_fast_transport(self.adb):
                            t_retry = time.monotonic()
                            self.adb.tap(*choice.center)
                            screen, buy_ev = wait_for_frame(
                                self.adb,
                                _buy_settled,
                                timeout_s=0.65,
                                poll_s=0.04,
                                min_wait_s=0.08,
                                after_ts=t_retry,
                            )
                            if buy_ev and buy_ev[0] == "phase":
                                reason = "battle_started"
                                break
                            read = (
                                buy_ev[1]
                                if (buy_ev and buy_ev[0] == "elixir")
                                else self._read_elixir(screen)
                            )
                        else:
                            screen = self.adb.tap_and_screenshot(*choice.center, wait_s=0.24)
                            read = self._read_elixir(screen)
                        if read is None:
                            reason = "no_elixir"
                            break
                        state.observe_elixir(read, self.ruler.loss_bonus_delta_min)
                        retry_cards = self.reader.shop_cards(screen)
                        retry_same_slot = any(
                            c.name == choice.name
                            and c.cost == choice.cost
                            and (c.center == choice.center or not choice.center)
                            for c in retry_cards
                        )
                        retry_bench_unchanged = (
                            set(self.reader.occupied_bench_slots(screen)) == occ_before
                        )
                        # Bug #8 fix: re-apply BOTH elixir-rose AND stale-shop guards
                        # after tap retry so a phantom buy is NEVER credited into `state.copies`!
                        if (
                            eff_cost > 0
                            and read > elixir_before
                            and retry_bench_unchanged
                            and (
                                retry_same_slot
                                or self._shop_refreshed(
                                    before_buy_screen, screen, slot_idx=slot_idx
                                )
                                is False
                            )
                        ):
                            logger.info(
                                f"[SHOP] elixir rose mid-retry ({elixir_before}->{read}) while "
                                f"{choice.name} stayed unbought; skipping phantom buy"
                            )
                            elixir = read
                            continue
                        if (
                            eff_cost > 0
                            and read == elixir_before
                            and not retry_same_slot
                            and not (choice.is_merge and eff_cost <= merge_refund)
                            and retry_bench_unchanged
                        ):
                            logger.info(
                                f"[SHOP] stale-shop guard (post-retry): elixir unchanged ({read}) "
                                f"while {choice.name} vanished; skipping phantom buy"
                            )
                            elixir = read
                            continue
                        still_offered = (read == elixir_before and retry_same_slot)
                        if still_offered:
                            occ_after = self.reader.occupied_bench_slots(screen)
                            if len(occ_after) < len(BENCH_CELLS):
                                ignored_taps += 1
                                logger.warning(
                                    f"[SHOP] tap ignored twice on [{tag}] {choice.name} "
                                    f"(bench {len(occ_after)}/{len(BENCH_CELLS)}); deferring pass"
                                )
                                reason = "tap_ignored"
                                break

                    if read is not None and read == elixir_before and still_offered:
                        team_cap_now = self._team_cap(state)
                        visual_board_cap = team_cap_now + max(
                            0, int(getattr(state, "num_dummies", 0))
                        )
                        # First: if the arena itself has an open slot (e.g. a merge just
                        # freed a hex -> 5v6 on R9, accounting for active Trait Dummies!),
                        # deploy a bench unit onto the board immediately: fixes under-fielding
                        # AND frees a bench slot!
                        if (
                            not board_deploy_full
                            and self.board_manager is not None
                            and hasattr(self.reader, "board_units")
                            and len(self.reader.board_units(screen)) < visual_board_cap
                        ):
                            quick_act = self.board_manager.optimize(
                                screen, state, allow_deploy=True, budget=1.8
                            )
                            if quick_act.get("deploys", 0) > 0:
                                state.total_board_moves += sum(quick_act.values())
                                screen = self.adb.screenshot()
                                e_dep = self._read_elixir(screen)
                                elixir = e_dep if e_dep is not None else elixir
                                empty_bench_slots.clear()
                                protected_bench_slots.clear()
                                occ_post_dep2 = (
                                    self.reader.occupied_bench_slots(screen)
                                    if screen is not None
                                    else []
                                )
                                if len(occ_post_dep2) < len(occ_after):
                                    reason = "bench full"
                                    continue
                                board_deploy_full = True
                                state._board_deploy_full_round = state.round_num
                            else:
                                board_deploy_full = True
                                state._board_deploy_full_round = state.round_num

                        is_junk_buy = tag in ("cycle", "spear_cycle")
                        is_high_value = tag in ("merge", "spear_merge", "merge_sell", "synergy")
                        allow_1star_sacrifice = (
                            is_high_value
                            or elixir >= 6
                            or state.round_num >= 3
                            or self.is_all_in(state)
                            or state.current_hp <= 5
                            or is_1v1
                        )
                        allow_2star_overflow = (
                            (state.round_num >= 5 and elixir >= 10)
                            or (is_1v1 and elixir >= 6)
                        )
                        logger.info(
                            f"[SHOP] bench full while buying [{tag}] {choice.name}; "
                            f"looking for {'off-comp' if is_junk_buy else 'unprotected/1*'} bench unit"
                        )
                        empty_bench_slots.clear()
                        shop_names = {c.name for c in cards}
                        victim_pref = set()
                        if hasattr(self, "choose_sell_victim"):
                            board_names_cur = set(state.board_map.values())
                            cand_1s = [
                                n for n, cnt in state.copies.items()
                                if (
                                    cnt == 1
                                    or (cnt == 3 and n in board_names_cur)
                                    or cnt >= 4
                                )
                                and n != choice.name
                                and n not in shop_names
                            ]
                            if not cand_1s and allow_2star_overflow:
                                cand_1s = [
                                    n for n, cnt in state.copies.items()
                                    if cnt in (2, 3)
                                    and n not in board_names_cur
                                    and n != choice.name
                                    and n not in shop_names
                                ]
                            if cand_1s:
                                best_v = self.choose_sell_victim(
                                    cand_1s,
                                    state.copies,
                                    state,
                                    team_cap=team_cap_now,
                                )
                                if best_v:
                                    victim_pref.add(best_v)
                        sold_name = self._sell_bench_unit(
                            screen,
                            state,
                            protected_slots=protected_bench_slots,
                            empty_slots=empty_bench_slots,
                            prefer_names=victim_pref or None,
                            avoid_names=shop_names,
                            exclude_names={choice.name},
                            allow_isolated_plan=(
                                not is_junk_buy
                                or elixir >= 6
                                or state.round_num >= 3
                                or self.is_all_in(state)
                                or state.current_hp <= 5
                            ),
                            allow_any_1star=allow_1star_sacrifice,
                            allow_3rd_copy=True,
                            allow_2star_overflow=allow_2star_overflow,
                            allow_any_bench=False,
                        )
                        if sold_name:
                            sold.append(sold_name)
                            screen = self.adb.screenshot()
                            if orb_collector is not None and screen is not None:
                                orb_collector(screen)
                            e_bf = self._read_elixir(screen)
                            elixir = e_bf if e_bf is not None else elixir
                            reason = "bench full"
                            continue
                        reason = "bench full (all bench units protected)"
                        logger.info(f"[SHOP] {reason}, keeping current roster")
                        break

            is_cyc = tag in ("cycle", "spear_cycle", "merge_sell", "spear_merge")
            if not is_cyc:
                bought_keepers_this_pass.add(choice.name)
            new_copies = state.buy(
                choice.name,
                cost=eff_cost,
                is_cycle=is_cyc,
                from_merge_arrow=choice.is_merge,
            )
            # Live visual 3* sanity check (at most once per troop per match):
            # wait reactively for the gold 3* merge animation to settle before clamping!
            # Compare against `expected_3stars` (count of `copies >= 4`), not just
            # `any(star >= 3)`, so phantom 3* copies are ALSO caught when >=1 real 3*
            # is already on board (M5 R4-R6 fix)!
            if (
                not dry_run
                and new_copies == 4
                and choice.name not in state.clamped_3star_once
                and screen is not None
                and hasattr(self.reader, "board_units")
            ):
                expected_3stars = sum(1 for cnt in state.copies.values() if cnt >= 4)
                vis_units = list(self.reader.board_units(screen)) + list(
                    self.reader.bench_units_detected(screen)
                )
                vis_3_after = sum(1 for u in vis_units if u.star >= 3)
                if vis_units and vis_3_after < expected_3stars:
                    def _saw_expected_3stars(f):
                        if f is None:
                            return False
                        units_now = list(self.reader.board_units(f)) + list(
                            self.reader.bench_units_detected(f)
                        )
                        return sum(1 for u in units_now if u.star >= 3) >= expected_3stars

                    post_merge, saw_3 = wait_for_frame(
                        self.adb,
                        _saw_expected_3stars,
                        timeout_s=0.95,
                        poll_s=0.06,
                        min_wait_s=0.12,
                        fallback_sleep_s=0.35,
                    )
                    check_f = post_merge if post_merge is not None else screen
                    if post_merge is not None:
                        vis_units = list(self.reader.board_units(post_merge)) + list(
                            self.reader.bench_units_detected(post_merge)
                        )
                        vis_3_after = sum(1 for u in vis_units if u.star >= 3)
                    # Bug #8 fix: do NOT falsely clamp a real 3* if `choice.name` sits
                    # on a mapped board hex whose health bar is transiently occluded
                    # while its hex is still visually non-empty!
                    det_hex_3 = {
                        (u.row, u.col)
                        for u in (self.reader.board_units(check_f) if check_f is not None else ())
                        if u.row is not None
                    }
                    occluded_choice = (
                        check_f is not None
                        and hasattr(self.reader, "is_hex_empty")
                        and any(
                            nm == choice.name
                            and pos not in det_hex_3
                            and not self.reader.is_hex_empty(check_f, pos[0], pos[1])
                            for pos, nm in state.board_map.items()
                        )
                    )
                    if not saw_3 and not occluded_choice and vis_units and vis_3_after < expected_3stars:
                        state.copies[choice.name] = 3
                        state.clamped_3star_once.add(choice.name)
                        logger.info(
                            f"[SHOP] 3* verify: visual 3* count {vis_3_after} < expected "
                            f"{expected_3stars} after buying {choice.name}, "
                            f"clamping copies 4->3 so real 3* is never missed"
                        )
                        rec_cl = getattr(self, "flight_recorder", None)
                        if rec_cl is not None:
                            rec_cl.record_anomaly_frame(
                                post_merge if post_merge is not None else screen,
                                state,
                                "star3_clamp",
                                f"{choice.name} clamped 4->3 (vis={vis_3_after} < exp={expected_3stars})",
                                reader=self.reader,
                            )
            bought.append(choice.name)
            empty_bench_slots.clear()
            funding_aborted_cards.clear()
            sell_stalled = False
            if tag in ("merge", "spear_merge", "merge_sell") or choice.is_merge:
                protected_bench_slots.clear()
                # Merging two board units can free a board hex -> re-allow deploy check
                board_deploy_full = False
                state._board_deploy_full_round = 0
            elixir = read if read is not None else max(0, elixir_before - eff_cost)

            # Immediate cash-out for cycle/merge_sell units so bench stays lean
            # and refunded elixir fuels more rolls in the same turn:
            # - spear_merge / merge_sell / high-cost cycle (4-5 cost)
            # - ANY cheap `cycle` buy when bench already has >= 3 occupied slots
            #   (or in R5+/All-In!) so dead cycle junk never chokes the bench!
            # - spear_cycle (1* Spear Goblin) unless another Spear popped in shop
            # Under low-latency scrcpy, wait briefly for a newly bought cycle/sell
            # troop to physically land on its wooden bench plank before fast-swipe.
            # Under low-latency scrcpy, wait briefly for a newly bought 1* cycle
            # troop to physically land on its wooden bench plank before fast-swipe.
            # (Do NOT wait on merge_sell / spear_merge: merges reuse an existing slot!)
            if (
                is_fast_transport(self.adb)
                and screen is not None
                and tag in ("cycle", "spear_cycle")
                and not (set(self.reader.occupied_bench_slots(screen)) - occ_before)
            ):
                landed_screen, _ = wait_for_frame(
                    self.adb,
                    lambda f: bool(set(self.reader.occupied_bench_slots(f)) - occ_before)
                    if f is not None
                    else False,
                    timeout_s=0.35,
                    poll_s=0.04,
                    min_wait_s=0.04,
                )
                if landed_screen is not None:
                    screen = landed_screen

            mod = self._modifier(state)
            bench_occ_after = self.reader.occupied_bench_slots(screen) if screen is not None else []
            new_slots_after_buy = set(bench_occ_after) - occ_before
            if new_slots_after_buy:
                protected_bench_slots.difference_update(new_slots_after_buy)
            bench_crowded = len(bench_occ_after) >= (2 if is_1v1 else 3)
            # Spear Goblin scaling profit (Season 12):
            #   2* = sell 5 (+2 profit, +1.00/copy)
            #   3* = sell 11 (+6 profit, +1.50/copy — 50% more profit per copy!)
            # NEVER cash out the 3rd copy 1* (`new_copies == 3`, 1 copy from 3*!) or a
            # newly formed 3* (`new_copies == 4`), and hold 2* (`new_copies == 2`) to
            # fish for 3* when another Spear is in shop or we have elixir & bench room!
            cashout_spear_merge = False
            if tag == "spear_merge":
                another_spear_after = False
                if new_copies in (2, 3) and screen is not None:
                    refreshed_sm = self.reader.shop_cards(screen)
                    cached_cards = refreshed_sm
                    another_spear_after = any(
                        is_free_cycle_troop(c.name) for c in refreshed_sm
                    )
                if new_copies == 2:
                    can_fish_3star = (
                        another_spear_after
                        or (
                            state.round_num <= 3
                            and elixir >= 6
                            and len(bench_occ_after) <= 2
                            and not self.is_all_in(state)
                        )
                    )
                    cashout_spear_merge = not can_fish_3star
                elif new_copies == 3:
                    # 1 copy away from 3* (sell=11, +6 profit!): keep 2*+1* whenever we
                    # have rolling elixir (>=3) or another Spear is visible; only cash out
                    # the 1* copy when starved (<=2 elixir) or bench is full (5/5).
                    hold_for_3star = another_spear_after or (
                        elixir >= 3 and len(bench_occ_after) < 5
                    )
                    cashout_spear_merge = not hold_for_3star
                elif new_copies == 4:
                    cashout_spear_merge = False
                else:
                    cashout_spear_merge = True

            should_cashout_now = (
                cashout_spear_merge
                or tag == "merge_sell"
                or (
                    tag == "cycle"
                    and (
                        choice.cost >= 4
                        or eff_cost == 0
                        or mod.immediate_sell_all_cycles
                        or bench_crowded
                        or self.is_all_in(state)
                        or is_1v1
                        or state.round_num >= 5
                    )
                )
            )
            if tag == "spear_cycle" and screen is not None:
                refreshed = self.reader.shop_cards(screen)
                cached_cards = refreshed
                another_spear = any(is_free_cycle_troop(c.name) for c in refreshed)
                should_cashout_now = not another_spear

            if (
                should_cashout_now
                and self.ruler.enable_active_selling
                and cycle_sells_this_pass < 10
                and (screen is None or self.reader.phase(screen) == "deploy")
            ):
                cycle_sells_this_pass += 1
                sold_name = None
                # TURBO SWIPE-SELL (~0.45s vs ~1.8s!):
                # 1. New cycle card -> populated ONE exact new bench slot
                # 2. merge_sell / spear_merge -> upgraded ONE exact bench slot to 2*!
                new_slots = new_slots_after_buy
                fast_slot = None
                fast_sold_star = None
                if len(new_slots) == 1 and tag in ("cycle", "spear_cycle", "merge_sell", "spear_merge"):
                    fast_slot = next(iter(new_slots))
                    fast_sold_star = 1 if (new_copies in (1, 3) or new_copies >= 5) else 2
                elif (
                    tag in ("merge_sell", "spear_merge")
                    and new_copies < 4
                    and screen is not None
                ):
                    bench_2star_after = {
                        bu.slot_idx
                        for bu in self.reader.bench_units_detected(screen)
                        if bu.slot_idx is not None and bu.star == 2
                    }
                    upgraded = bench_2star_after - bench_2star_before
                    if len(upgraded) == 1:
                        fast_slot = next(iter(upgraded))
                        fast_sold_star = 2
                if fast_slot is not None:
                    ns = fast_slot
                    sx, sy = BENCH_CELLS[ns]
                    elix_pre_sell = elixir

                    def _do_fast_swipe():
                        if is_fast_transport(self.adb):
                            t_sw = time.monotonic()
                            dur = 190 if is_1v1 else 210
                            if hasattr(self.adb, "_ctrl_swipe"):
                                self.adb.swipe(
                                    sx, sy - 20, *SELL_DROP_POINT, duration_ms=dur, profile="fast_sell"
                                )
                            else:
                                self.adb.swipe(
                                    sx, sy - 20, *SELL_DROP_POINT, duration_ms=(240 if is_1v1 else 300)
                                )

                            def _swipe_sold(f):
                                if f is None:
                                    return False
                                if self.reader.phase(f) != "deploy":
                                    return ("phase", None)
                                e = self._read_elixir(f)
                                if e is not None and e > elix_pre_sell:
                                    return ("sold", e)
                                return False

                            af_sw, sw_ev = wait_for_frame(
                                self.adb,
                                _swipe_sold,
                                timeout_s=0.72,
                                poll_s=0.04,
                                min_wait_s=0.10,
                                after_ts=t_sw,
                            )
                            ep = (
                                sw_ev[1]
                                if (sw_ev and sw_ev[0] == "sold")
                                else self._read_elixir(af_sw)
                            )
                            return af_sw, ep
                        af_sw = self.adb.swipe_and_screenshot(
                            sx, sy - 20, *SELL_DROP_POINT, duration_ms=280, wait_s=0.18
                        )
                        return af_sw, self._read_elixir(af_sw)

                    # Selling a bench unit NEVER refreshes the 3 shop cards: overlap
                    # reading the already-flipped shop on the background thread while
                    # the device animates the 300ms fast-swipe (~80-120ms saved/sell)!
                    prefetched_shop = None
                    if (
                        self.async_runner is not None
                        and cached_cards is None
                        and screen is not None
                    ):
                        pre_swipe_img = screen
                        (after_swipe, elix_post), prefetched_shop = (
                            self.async_runner.run_overlapped(
                                _do_fast_swipe,
                                lambda: self.reader.shop_cards(pre_swipe_img),
                            )
                        )
                    else:
                        after_swipe, elix_post = _do_fast_swipe()

                    if elix_post is not None and elix_post > elix_pre_sell:
                        logger.info(
                            f"[SELL] fast-swipe sold {choice.name} from bench[{ns}] "
                            f"({elix_pre_sell}->{elix_post} elixir)"
                        )
                        keep_3s_sw = state.copies.get(choice.name, 0) >= 4
                        state.sold(choice.name, keep_3star=keep_3s_sw, sold_star=fast_sold_star)
                        sold_name = choice.name
                        sold.append(sold_name)
                        screen = after_swipe
                        elixir = elix_post
                        next_cached = prefetched_shop if prefetched_shop else cached_cards
                        if next_cached and state.copies.get(choice.name, 0) == 0:
                            # Strip stale pre-sell merge arrow on the unit we just sold
                            next_cached = [
                                replace(c, is_merge=False)
                                if (c.name == choice.name and c.is_merge)
                                else c
                                for c in next_cached
                            ]
                        cached_cards = next_cached
                        empty_bench_slots.add(ns)
                        protected_bench_slots.discard(ns)

                if sold_name is None:
                    if fast_slot is not None and not dry_run:
                        time.sleep(0.10)
                        fresh_post_sw = self.adb.screenshot()
                        if fresh_post_sw is not None:
                            screen = fresh_post_sw
                    sold_name = self._sell_bench_unit(
                        screen,
                        state,
                        protected_slots=protected_bench_slots,
                        empty_slots=empty_bench_slots,
                        prefer_names={choice.name},
                        only_preferred=True,
                    )
                    if sold_name is None and tag in ("spear_merge", "merge_sell", "cycle", "spear_cycle"):
                        # If Spear Goblin / merge_sell / cycle auto-deployed onto an open
                        # board hex, cash it out directly from its verified board hex!
                        sold_name = self._sell_board_pending(screen, state, {choice.name})
                    if sold_name:
                        sold.append(sold_name)
                        screen = self.adb.screenshot()
                        e_after = self._read_elixir(screen)
                        elixir = (
                            e_after
                            if e_after is not None
                            else (elixir + sell_value(sold_name))
                        )
                        cached_cards = None

            # Mid-pass bench<->board comparison (1v1 / R5+): when a major 2*/3*
            # upgrade just landed or bench is crowded (>=4) mid-burst, run a fast
            # board_manager pass right away to upgrade the board & free bench space!
            if (
                not dry_run
                and not mid_pass_optimized
                and self.board_manager is not None
                and screen is not None
                and hasattr(self.reader, "board_units")
                and hasattr(self.reader, "is_hex_empty")
                and hasattr(self.reader, "bench_units_detected")
                and (is_1v1 or state.round_num >= 5)
                and (
                    (new_copies in (2, 4) and choice.name not in state.pending_sell)
                    or (len(bought) >= 3 and len(self.reader.occupied_bench_slots(screen)) >= 4)
                )
            ):
                t_mid = self.reader.deploy_time_ratio(screen)
                if t_mid is None or t_mid >= 0.28:
                    mid_pass_optimized = True
                    mid_act = self.board_manager.optimize(
                        screen, state, allow_deploy=True, budget=(1.6 if is_1v1 else 1.8)
                    )
                    if sum(mid_act.values()) > 0:
                        state.total_board_moves += sum(mid_act.values())
                        screen = self.adb.screenshot()
                        e_mid = self._read_elixir(screen)
                        if e_mid is not None:
                            elixir = e_mid
                        cached_cards = None
                        empty_bench_slots.clear()
                        protected_bench_slots.clear()

        if elixir is not None:
            state.last_round_end_elixir = elixir

        # Sweep any late-appearing modifier orbs right before board optimization
        if orb_collector is not None and screen is not None and not dry_run:
            orb_collector(screen)

        # Optimize board vs bench lineup ONLY while still in deploy phase!
        board_actions = None
        if (
            not dry_run
            and self.board_manager is not None
            and screen is not None
            and reason not in ("battle_started", "no_cards", "tap_ignored")
            and self.reader.phase(screen) == "deploy"
        ):
            allow_deploy = not (
                self.is_controlled_loss_phase(state, elixir) and state.round_num == 1
            )
            board_actions = self.board_manager.optimize(
                screen, state, allow_deploy=allow_deploy, budget=5.5
            )
            moved = sum(board_actions.values())
            if moved > 0:
                state.total_board_moves += moved
                screen = self.adb.screenshot()
                # If a star swap or value swap pushed a cycle/weak 1* (e.g.
                # auto-deployed Bomber 1*) onto the bench, cash it out right away!
                if (
                    (board_actions.get("value_swaps", 0) > 0 or board_actions.get("star_swaps", 0) > 0)
                    and (state.pending_sell or state.excess_sell_bench)
                    and self.ruler.enable_active_selling
                    and self.reader.phase(screen) == "deploy"
                ):
                    sold_name = self._sell_bench_unit(
                        screen,
                        state,
                        protected_slots=protected_bench_slots,
                        empty_slots=set(),
                        prefer_names=set(state.pending_sell) | set(state.excess_sell_bench),
                        only_preferred=True,
                    )
                    if sold_name:
                        sold.append(sold_name)
                        screen = self.adb.screenshot()
                        e_after = self._read_elixir(screen)
                        elixir = (
                            e_after
                            if e_after is not None
                            else (elixir + sell_value(sold_name))
                        )
                        state.last_round_end_elixir = elixir

            # Equip any claimed quest Equipment (T1/T3) or Trait Emblems (T2)
            # from the floating item tray onto the optimal troop on the board!
            if (
                state.pending_items
                and screen is not None
                and self.reader.phase(screen) == "deploy"
            ):
                eq_count = self.board_manager.equip_pending_items(screen, state)
                if eq_count > 0:
                    board_actions["items_equipped"] = eq_count
                    screen = self.adb.screenshot()
                if orb_collector is not None and screen is not None:
                    orb_collector(screen)

        units_after = self.reader.own_units(screen) if screen is not None else 0
        state.round_buys_list.extend(bought)
        state.round_sells_list.extend(sold)
        summary = {
            "round": state.round_num,
            "elixir": elixir,
            "bought": bought,
            "sold": sold,
            "board_actions": board_actions,
            "units": units_after,
            "units_before": units_before,
            "roster": state.report(),
            "reason": reason,
        }
        logger.info(
            f"[DEPLOY] R{state.round_num} bought {bought or 'nothing'} | "
            f"sold {sold or 'nothing'} | elixir left {elixir} ({reason}) | "
            f"units {units_before}->{units_after} | roster: {state.report()}"
        )
        return summary

    @staticmethod
    def _shop_strip_mad(img_a, img_b):
        """Mean absolute pixel difference across the 3 shop tiles (or None for mocks)."""
        if not isinstance(img_a, np.ndarray) or not isinstance(img_b, np.ndarray):
            return None
        if img_a.shape != img_b.shape:
            return None
        h, w = img_a.shape[:2]
        diffs = []
        for y0, y1, x0, x1 in SHOP_TILES:
            if y1 > h or x1 > w:
                continue
            a = img_a[y0:y1, x0:x1]
            b = img_b[y0:y1, x0:x1]
            if a.size > 0:
                diffs.append(float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()))
        if not diffs:
            return None
        return sum(diffs) / len(diffs)

    @staticmethod
    def _shop_refreshed(before_screen, after_screen, slot_idx=None):
        """True if shop tiles visually refreshed after a buy, False if still stale, None for mocks."""
        if not isinstance(before_screen, np.ndarray) or not isinstance(after_screen, np.ndarray):
            return None
        if before_screen.shape != after_screen.shape:
            return None
        h, w = before_screen.shape[:2]
        tile_mads = []
        for y0, y1, x0, x1 in SHOP_TILES:
            if y1 > h or x1 > w:
                tile_mads.append(0.0)
                continue
            a = before_screen[y0:y1, x0:x1]
            b = after_screen[y0:y1, x0:x1]
            tile_mads.append(
                float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) if a.size > 0 else 0.0
            )
        if slot_idx is not None and 0 <= slot_idx < len(tile_mads) and tile_mads[slot_idx] >= 15.0:
            return True
        return sum(1 for m in tile_mads if m >= 12.0) >= 2

    def _sell_board_pending(self, screen, state, prefer_names):
        """Sell an explicit `prefer_names` (spear_merge/merge_sell) unit stuck on the board.

        Strictly verifies `identify_unit(shot) == target_name` before selling and
        requires >= 2 friendly board units so the arena is never emptied.
        """
        if screen is None or not prefer_names or self.reader.phase(screen) != "deploy":
            return None
        if not hasattr(self.reader, "board_units"):
            return None
        board_units = self.reader.board_units(screen)
        if len(board_units) < 2:
            return None
        elixir_before = (
            self._read_elixir(screen) if is_fast_transport(self.adb) else None
        )
        candidates = []
        seen_hexes = set()
        hex_stars = {(u.row, u.col): u.star for u in board_units if u.row is not None}
        for (r, c), known_name in list(state.board_map.items()):
            if known_name in prefer_names and 0 <= r < len(PLAYER_HEX_ROWS) and 0 <= c < len(PLAYER_HEX_ROWS[r]):
                st_board = max(hex_stars.get((r, c), 1), state.star(known_name))
                if st_board >= 3:
                    continue
                candidates.append((r, c, known_name, st_board))
                seen_hexes.add((r, c))
        # Also probe up to 2 unmapped 1*/2* board hexes in case a freshly bought
        # cycle/merge_sell/spear troop auto-deployed onto an open arena hex!
        unmapped_added = 0
        for bu in board_units:
            if unmapped_added >= 2:
                break
            if bu.row is None or bu.col is None or bu.star > 2:
                continue
            pos = (bu.row, bu.col)
            if pos in seen_hexes or pos in state.board_map:
                continue
            if 0 <= bu.row < len(PLAYER_HEX_ROWS) and 0 <= bu.col < len(PLAYER_HEX_ROWS[bu.row]):
                candidates.append((bu.row, bu.col, None, bu.star))
                seen_hexes.add(pos)
                unmapped_added += 1

        for r, c, known_name, vis_star in candidates:
            hx, hy = PLAYER_HEX_ROWS[r][c]
            t_tap = time.monotonic()
            self.adb.tap(hx, hy)
            if is_fast_transport(self.adb):
                shot, nm = wait_for_frame(
                    self.adb,
                    lambda f: self.reader.identify_unit(f)
                    if (f is not None and self.reader.phase(f) == "deploy")
                    else None,
                    timeout_s=0.62,
                    poll_s=0.06,
                    min_wait_s=0.10,
                    after_ts=t_tap,
                )
            else:
                time.sleep(0.22)
                shot = self.adb.screenshot()
                nm = self.reader.identify_unit(shot)
            if shot is not None and self.reader.phase(shot) != "deploy":
                return None
            if nm in prefer_names and (known_name is None or nm == known_name):
                if state.star(nm) >= 3 and state.copies.get(nm, 0) == 4:
                    self.adb.tap(*PANEL_CLOSE_TAP)
                    time.sleep(0.10)
                    continue
                method = self._execute_sell(hx, hy, shot, elixir_before=elixir_before)
                logger.info(f"[SELL] sold board-deployed {nm} at hex({r},{c}) via {method}")
                state.board_map.pop((r, c), None)
                eff_star = 2 if (vis_star == 1 and state.copies.get(nm, 0) == 2) else vis_star
                state.sold(nm, sold_star=eff_star)
                return nm
            if nm is not None:
                state.board_map[(r, c)] = nm
                self.adb.tap(*PANEL_CLOSE_TAP)
                time.sleep(0.10)
        return None

    def _execute_sell(self, cx, cy, shot, elixir_before=None):
        """Sell the currently selected unit via 'Vender' button, or drag-down fallback."""
        ip = self.reader.image_processor
        pos = ip.find_template(shot, SELL_BUTTON, SELL_THRESHOLD)
        if pos:
            t_tap = time.monotonic()
            self.adb.tap(*pos)
            if is_fast_transport(self.adb):
                def _sell_confirmed(f):
                    if f is None:
                        return False
                    if self.reader.phase(f) != "deploy":
                        return True
                    if elixir_before is not None:
                        e = self._read_elixir(f)
                        if e is not None and e > elixir_before:
                            return True
                    return self.reader.identify_unit(f) is None

                wait_for_frame(
                    self.adb,
                    _sell_confirmed,
                    timeout_s=0.65,
                    poll_s=0.05,
                    min_wait_s=0.08,
                    after_ts=t_tap,
                )
            else:
                time.sleep(0.18)
            return "button"
        try:
            os.makedirs("debug_images", exist_ok=True)
            cv2.imwrite("debug_images/sell_panel.png", shot)
        except Exception:
            pass
        self.adb.tap(*PANEL_CLOSE_TAP)
        if is_fast_transport(self.adb):
            wait_for_frame(
                self.adb,
                lambda f: f is None or self.reader.identify_unit(f) is None,
                timeout_s=0.35,
                poll_s=0.05,
                min_wait_s=0.06,
            )
        else:
            time.sleep(0.10)
        t_sw = time.monotonic()
        self.adb.swipe(cx, cy, *SELL_DROP_POINT, duration_ms=280)
        if is_fast_transport(self.adb):
            wait_for_frame(
                self.adb,
                lambda f: f is not None
                and (
                    self.reader.phase(f) != "deploy"
                    or (
                        elixir_before is not None
                        and (self._read_elixir(f) or -1) > elixir_before
                    )
                ),
                timeout_s=0.65,
                poll_s=0.05,
                min_wait_s=0.10,
                after_ts=t_sw,
            )
        else:
            time.sleep(0.20)
        return "drag"

    @staticmethod
    def _can_sell_as_1star(name, vis_star, state, allow_3rd_copy=True, board_names=None):
        """True iff a visually 1* bench slot can legitimately be a 1* troop (never an occluded 2*/3*!).

        Merge Tactics copy invariant:
        - `copies <= 1`: untracked/1* -> safe to sell.
        - `copies == 2`: merged into ONE 2* (0 x 1* exist) -> NEVER sell (protects occluded 2*!).
        - `copies == 3`: ONE 2* + ONE 1* -> 1 copy from 3*! Sellable ONLY when
          `allow_3rd_copy=True` (bench full / instant 3* funding) AND `name` is already on board.
        - `copies == 4`: ONE 3* -> sellable ONLY if `name` is already on board (bench copy is excess!).
        - `copies >= 5`: already 3* + extra copy -> any 1* copy on bench is strictly an excess duplicate!
        """
        if vis_star != 1:
            return False
        cnt = state.copies.get(name, 0)
        if cnt <= 1 or cnt >= 5:
            return True
        b_names = board_names if board_names is not None else set(state.board_map.values())
        if cnt == 4 and name in b_names:
            return True
        if cnt == 3 and name in b_names and (allow_3rd_copy or unit_costs.get(name, 2) >= 5):
            return True
        return False

    def _sell_bench_unit(
        self,
        screen,
        state,
        protected_slots=None,
        empty_slots=None,
        prefer_names=None,
        avoid_names=None,
        exclude_names=None,
        only_preferred=False,
        allow_isolated_plan=False,
        allow_any_1star=False,
        allow_3rd_copy=True,
        allow_2star_overflow=False,
        allow_any_bench=False,
    ):
        """Inspect occupied bench slots and sell one safe unit.

        Protection rules:
        - `exclude_names`: hard NEVER-SELL list (e.g. the card we are funding or buying).
        - `vis_star >= 3`: NEVER sold (3* carries are strictly sacred).
        - `pending_sell` / `prefer_names`: always highest sell priority.
        - Isolated 1* off-plan units (0 active synergies): sellable.
        - Isolated 1* initial-plan units (0 active synergies): sellable ONLY
          when `allow_isolated_plan=True` (funding a merge or synergy swap!).
        - 2*+ carries and active synergy anchors (`state.is_protected(name)`):
          NEVER sold unless `allow_2star_overflow` (off-board 2* with copies<=2) or `allow_any_bench=True`.
        """
        protected_slots = protected_slots if protected_slots is not None else set()
        empty_slots = empty_slots if empty_slots is not None else set()
        prefer_names = prefer_names or set()
        avoid_names = avoid_names or set()
        exclude_names = exclude_names or set()
        plan_set = state.effective_plan()

        if screen is not None and self.reader.phase(screen) != "deploy":
            return None

        bench_stars = {}
        if screen is not None:
            candidate_indices = self.reader.occupied_bench_slots(screen)
            for bu in self.reader.bench_units_detected(screen):
                if bu.slot_idx is not None:
                    bench_stars[bu.slot_idx] = bu.star
            if not candidate_indices and allow_any_bench:
                candidate_indices = list(range(len(BENCH_CELLS)))
        else:
            candidate_indices = list(range(len(BENCH_CELLS)))

        if not candidate_indices:
            return None

        # Newly bought cycle / spear units land in the rightmost open bench slot,
        # so scanning right-to-left when targeting `prefer_names` cuts lookup taps 2-3x!
        if prefer_names:
            candidate_indices = list(reversed(candidate_indices))

        fallback_candidate = None  # (priority, idx, cx, cy, name)
        t_sell_start = time.monotonic()
        z_fallback_reason = "no_perception"
        rec_sell = getattr(self, "flight_recorder", None)

        def _record_sell_telemetry(sold_unit, method_lbl, slot_i, snap_frame=None):
            if rec_sell is None:
                return
            dur_ms = round((time.monotonic() - t_sell_start) * 1000.0, 1)
            anom_path = None
            if dur_ms >= 2000.0:
                anom_path = rec_sell.record_anomaly_frame(
                    snap_frame if snap_frame is not None else screen,
                    state,
                    "slow_sell",
                    f"{sold_unit} bench[{slot_i}] via {method_lbl} ({dur_ms/1000.0:.2f}s, fb={z_fallback_reason})",
                    reader=self.reader,
                )
            rec_sell.record_event(
                state.match_id,
                state.round_num,
                "sell_timing",
                {
                    "unit": sold_unit,
                    "slot_idx": slot_i,
                    "method": method_lbl,
                    "duration_ms": dur_ms,
                    "fallback_reason": "" if method_lbl == "0-tap" else z_fallback_reason,
                    "path": anom_path,
                },
            )

        elixir_before = (
            self._read_elixir(screen)
            if (screen is not None and is_fast_transport(self.adb))
            else None
        )

        # ZERO-TAP TURBO SELL (~0.35s vs ~4.5s SIFT tapping!):
        # When `UnitCropClassifier` is active on a live frame, rank all confidently
        # identified bench slots (conf >= 0.85, bar-anchored crop only) in <1ms and
        # fast-swipe the #1 safe victim straight to SELL_DROP_POINT without tapping!
        perception = getattr(self.reader, "perception", None)
        if (
            screen is not None
            and elixir_before is not None
            and perception is not None
            and getattr(perception, "enabled", False)
            and is_fast_transport(self.adb)
            and hasattr(self.adb, "swipe")
        ):
            try:
                perc = perception.perceive_own(screen, self.reader) or {}
                perc_bench = perc.get("bench", ())
                perc_board_names = {
                    pu.name for pu in perc.get("board", ())
                    if pu.name and pu.confidence >= 0.70
                }
            except Exception:
                perc_bench = ()
                perc_board_names = set()
            board_names_z = set(state.board_map.values()) | perc_board_names
            cand_set_z = set(candidate_indices)
            best_z = None  # (rank, idx, name, sell_star, is_excess_dup)
            for pu in perc_bench:
                if (
                    getattr(pu, "source", "crop") == "yolo"
                    or pu.confidence < 0.72
                    or pu.slot_idx is None
                    or pu.slot_idx not in cand_set_z
                    or pu.slot_idx in empty_slots
                ):
                    continue
                idx = pu.slot_idx
                if (
                    idx in protected_slots
                    and not allow_any_bench
                    and not allow_any_1star
                    and not allow_2star_overflow
                    and not prefer_names
                ):
                    continue
                name = pu.name
                vis_star = max(pu.star, bench_stars.get(idx, 1))
                if vis_star >= 3:
                    protected_slots.add(idx)
                    continue
                if name in exclude_names:
                    continue
                cur_cnt = state.copies.get(name, 0)
                is_excess_dup = (
                    (name in state.excess_sell_bench and (cur_cnt >= 5 or name in board_names_z))
                    or (
                        cur_cnt >= 5
                        and vis_star <= 2
                    )
                    or (
                        cur_cnt == 4
                        and name in board_names_z
                        and vis_star <= 2
                    )
                )
                can_2s_ovf = (
                    allow_2star_overflow
                    and vis_star <= 2
                    and cur_cnt <= 2
                    and state.star(name) <= 2
                    and (
                        is_free_cycle_troop(name)
                        or (bool(board_names_z) and name not in board_names_z)
                    )
                )
                if only_preferred and prefer_names:
                    is_pref = name in prefer_names
                else:
                    advisory_ok = name in prefer_names and (
                        self._can_sell_as_1star(
                            name, vis_star, state, allow_3rd_copy=allow_3rd_copy, board_names=board_names_z
                        )
                        or can_2s_ovf
                    )
                    is_pref = advisory_ok or name in state.pending_sell or is_excess_dup
                is_prot = state.is_protected(name) or (vis_star >= 2 and not is_pref)
                is_plan_u = name in plan_set
                is_avoid_u = name in avoid_names and not is_pref
                is_pandora_u = (
                    self._modifier(state).pandora_rightmost_bench
                    and idx == max(candidate_indices)
                    and unit_costs.get(name, 2) >= 4
                    and not is_pref
                )
                is_synergy_carry_1s = (
                    vis_star == 1
                    and unit_costs.get(name, 2) >= 4
                    and (shared_traits_with(board_names_z, name) > 0 or name in plan_set)
                )
                eff_sell_star = 2 if (vis_star == 1 and cur_cnt == 2) else vis_star
                z_cand = None
                if is_pref:
                    z_cand = (0.0, idx, name, eff_sell_star, is_excess_dup)
                elif not only_preferred:
                    if not is_prot and not is_plan_u and not is_avoid_u and not is_pandora_u and not is_synergy_carry_1s:
                        z_cand = (0.5, idx, name, eff_sell_star, False)
                    elif not is_prot and not is_plan_u and not is_synergy_carry_1s:
                        z_cand = (1.0, idx, name, eff_sell_star, False)
                    elif not is_prot and allow_isolated_plan and not is_synergy_carry_1s:
                        z_cand = (2.0, idx, name, eff_sell_star, False)
                    elif not is_prot and is_synergy_carry_1s and allow_isolated_plan:
                        # Keep synergistic 4/5-cost 1* (e.g. Mega Knight waiting for 2*)
                        # behind all low-cost bench clutter!
                        z_cand = (2.6, idx, name, eff_sell_star, False)
                    elif (
                        allow_any_1star
                        and self._can_sell_as_1star(
                            name, vis_star, state, allow_3rd_copy=allow_3rd_copy, board_names=board_names_z
                        )
                        and not is_avoid_u
                    ):
                        z_cand = (3.15 if is_synergy_carry_1s else 3.0, idx, name, vis_star, is_excess_dup)
                    elif (
                        allow_any_1star
                        and self._can_sell_as_1star(
                            name, vis_star, state, allow_3rd_copy=allow_3rd_copy, board_names=board_names_z
                        )
                    ):
                        # Last-resort 1* even if shop shows a copy (prevents R6 5/5 bench freeze!)
                        z_cand = (3.35 if is_synergy_carry_1s else 3.25, idx, name, vis_star, is_excess_dup)
                    elif can_2s_ovf and not is_avoid_u:
                        z_cand = (3.5, idx, name, max(vis_star, state.star(name)), False)
                    elif can_2s_ovf:
                        z_cand = (3.8, idx, name, max(vis_star, state.star(name)), False)
                if z_cand is not None and (best_z is None or z_cand[0] < best_z[0]):
                    best_z = z_cand

            if best_z is not None:
                _, z_idx, z_name, z_star, z_excess = best_z
                sx, sy = BENCH_CELLS[z_idx]
                t_sw = time.monotonic()
                if hasattr(self.adb, "_ctrl_swipe"):
                    self.adb.swipe(sx, sy - 20, *SELL_DROP_POINT, duration_ms=210, profile="fast_sell")
                else:
                    self.adb.swipe(sx, sy - 20, *SELL_DROP_POINT, duration_ms=300)
                t_after_sw = time.monotonic()

                def _z_sold(f):
                    if f is None:
                        return False
                    if self.reader.phase(f) != "deploy":
                        return ("phase", None)
                    e = self._read_elixir(f)
                    if e is not None and e > elixir_before:
                        return ("sold", e)
                    if (
                        hasattr(self.reader, "occupied_bench_slots")
                        and (time.monotonic() - t_after_sw) >= 0.32
                        and z_idx not in self.reader.occupied_bench_slots(f)
                    ):
                        return ("sold_slot", e)
                    return False

                _, z_ev = wait_for_frame(
                    self.adb,
                    _z_sold,
                    timeout_s=0.85,
                    poll_s=0.04,
                    min_wait_s=0.10,
                    after_ts=t_sw,
                )
                if not z_ev and hasattr(self.adb, "screenshot"):
                    # Re-check on a fresh frame before entering SIFT / returning None
                    # so a slightly delayed sell confirmation never deadlocks the shop!
                    fresh_z = self.adb.screenshot()
                    if fresh_z is not None:
                        if self.reader.phase(fresh_z) != "deploy":
                            return None
                        e_fresh = self._read_elixir(fresh_z)
                        if e_fresh is not None and e_fresh > elixir_before:
                            z_ev = ("sold", e_fresh)
                        elif (
                            hasattr(self.reader, "occupied_bench_slots")
                            and z_idx not in self.reader.occupied_bench_slots(fresh_z)
                        ):
                            z_ev = ("sold_slot", e_fresh)
                if z_ev and z_ev[0] == "phase":
                    return None
                if z_ev and z_ev[0] in ("sold", "sold_slot"):
                    tag_lbl = "excess 3* duplicate " if z_excess else ""
                    via_lbl = (
                        f"{elixir_before}->{z_ev[1]} elixir"
                        if z_ev[0] == "sold"
                        else f"bench[{z_idx}] vacated, elx={z_ev[1]}"
                    )
                    logger.info(
                        f"[SELL] 0-tap fast-swipe sold {tag_lbl}{z_name} from bench[{z_idx}] "
                        f"({via_lbl})"
                    )
                    state.sold(z_name, keep_3star=z_excess, sold_star=z_star)
                    empty_slots.add(z_idx)
                    protected_slots.discard(z_idx)
                    _record_sell_telemetry(z_name, "0-tap", z_idx)
                    return z_name
                z_fallback_reason = f"swipe_unconfirmed:{z_name}"
                logger.info(
                    f"[SELL] 0-tap fast-swipe unconfirmed on {z_name} bench[{z_idx}] "
                    f"(elx={elixir_before}); falling back to button"
                )
            else:
                z_seen = [
                    f"b[{p.slot_idx}]:{p.name}({p.confidence:.2f})"
                    for p in perc_bench
                    if getattr(p, "source", "crop") != "yolo"
                ]
                z_fallback_reason = f"no_eligible_crop:{','.join(z_seen[:5])}"
                logger.debug(
                    f"[SELL] 0-tap skipped (no eligible victim among {z_seen}); using SIFT"
                )

        def _inspect_slot(tx, ty):
            t_tap = time.monotonic()
            self.adb.tap(tx, ty)
            if is_fast_transport(self.adb):
                def _panel_ready(f):
                    if f is None:
                        return False
                    if self.reader.phase(f) != "deploy":
                        return ("battle", None)
                    nm = self.reader.identify_unit(f)
                    if nm is not None:
                        return ("unit", nm)
                    if allow_any_bench and self.reader.image_processor.find_template(
                        f, SELL_BUTTON, SELL_THRESHOLD
                    ):
                        return ("sell_btn", None)
                    return False

                s_frame, ev = wait_for_frame(
                    self.adb,
                    _panel_ready,
                    timeout_s=0.45,
                    poll_s=0.05,
                    min_wait_s=0.08,
                    after_ts=t_tap,
                )
                if ev and ev[0] == "battle":
                    return s_frame, "__battle__"
                if ev and ev[0] == "unit":
                    return s_frame, ev[1]
                return s_frame, self.reader.identify_unit(s_frame)
            time.sleep(0.20)
            s_frame = self.adb.screenshot()
            if self.reader.phase(s_frame) != "deploy":
                return s_frame, "__battle__"
            return s_frame, self.reader.identify_unit(s_frame)

        for idx in candidate_indices:
            cx, cy = BENCH_CELLS[idx]
            if idx in empty_slots:
                continue
            if idx in protected_slots and not allow_any_bench and not allow_any_1star and not allow_2star_overflow and not prefer_names:
                continue

            pre_tap_screen = (
                self.adb.screenshot()
                if (self.dataset_collector is not None and is_fast_transport(self.adb))
                else screen
            )
            shot, name = _inspect_slot(cx, cy)
            if name == "__battle__":
                return None

            if name is None:
                if allow_any_bench and bench_stars.get(idx, 1) < 3 and self.reader.image_processor.find_template(
                    shot, SELL_BUTTON, SELL_THRESHOLD
                ):
                    method = self._execute_sell(cx, cy, shot, elixir_before=elixir_before)
                    logger.info(f"[SELL] emergency bench[{idx}] unknown unit via {method}")
                    empty_slots.add(idx)
                    protected_slots.discard(idx)
                    return "unknown"
                empty_slots.add(idx)
                continue

            if (
                self.dataset_collector is not None
                and pre_tap_screen is not None
                and self.reader.identify_unit(pre_tap_screen) is None
            ):
                self.dataset_collector.record_unit(
                    pre_tap_screen,
                    name,
                    cx,
                    cy,
                    zone="bench",
                    match_id=state.match_id,
                    round_num=state.round_num,
                    pos_key=("bench", idx),
                    frame_key=f"{state.match_id}_R{state.round_num}_bench",
                )

            vis_star = bench_stars.get(idx, 1)
            # NEVER sell a 3* bench unit or a hard-excluded target (e.g. funding/buy target)!
            if vis_star >= 3 or name in exclude_names:
                if vis_star >= 3:
                    protected_slots.add(idx)
                self.adb.tap(*PANEL_CLOSE_TAP)
                if is_fast_transport(self.adb):
                    wait_for_frame(
                        self.adb,
                        lambda f: f is None or self.reader.identify_unit(f) is None,
                        timeout_s=0.35,
                        poll_s=0.05,
                        min_wait_s=0.06,
                    )
                else:
                    time.sleep(0.12)
                continue

            board_names_cur = set(state.board_map.values())
            cur_cnt = state.copies.get(name, 0)
            is_excess_dup = (
                (name in state.excess_sell_bench and (cur_cnt >= 5 or name in board_names_cur))
                or (
                    cur_cnt >= 5
                    and vis_star <= 2
                )
                or (
                    cur_cnt == 4
                    and name in board_names_cur
                    and vis_star <= 2
                )
            )
            can_2s_ovf = (
                allow_2star_overflow
                and bool(board_names_cur)
                and vis_star <= 2
                and cur_cnt <= 2
                and state.star(name) <= 2
                and name not in board_names_cur
            )
            # When the caller asks strictly for explicit `prefer_names` (e.g. cashing out
            # a freshly bought 5-cost cycle unit), NEVER let an unrelated excess duplicate
            # hijack the sell and leave the 5-cost rotting on the bench!
            # When `only_preferred=False` (advisory P4 surrogate / victim preference),
            # NEVER let an advisory preference bypass 2*+ / 3rd-copy protection!
            if only_preferred and prefer_names:
                is_preferred = name in prefer_names
            else:
                advisory_ok = (
                    name in prefer_names
                    and (
                        self._can_sell_as_1star(
                            name, vis_star, state, allow_3rd_copy=allow_3rd_copy, board_names=board_names_cur
                        )
                        or can_2s_ovf
                    )
                )
                is_preferred = advisory_ok or name in state.pending_sell or is_excess_dup
            # Visually protect any untracked 2*/3* bench unit from accidental
            # off-synergy selling (e.g. a quest/starter 2* Dart Goblin headed to 3*!),
            # UNLESS it is an explicit excess duplicate of an already-3* unit or merge_sell.
            is_protected = state.is_protected(name) or (vis_star >= 2 and not is_preferred)
            is_plan = name in plan_set
            is_avoided = name in avoid_names and not is_preferred
            eff_sell_star = 2 if (vis_star == 1 and cur_cnt == 2) else vis_star

            # Immediate sell: explicitly marked pending_sell / excess 3* duplicate / preferred
            if is_preferred:
                method = self._execute_sell(cx, cy, shot, elixir_before=elixir_before)
                tag_lbl = "excess 3* duplicate " if is_excess_dup else ""
                logger.info(f"[SELL] sold {tag_lbl}{name} from bench[{idx}] via {method}")
                state.sold(name, keep_3star=is_excess_dup, sold_star=eff_sell_star)
                empty_slots.add(idx)
                protected_slots.discard(idx)
                _record_sell_telemetry(name, method, idx, snap_frame=shot)
                return name

            if not only_preferred:
                # Under `el_banco_de_pandora`, let an isolated 4/5-cost sitting on the
                # rightmost occupied bench slot transform into a free high-cost reroll
                # next round instead of selling it eagerly!
                is_pandora_reroll = (
                    self._modifier(state).pandora_rightmost_bench
                    and idx == max(candidate_indices)
                    and unit_costs.get(name, 2) >= 4
                    and not is_preferred
                )
                is_synergy_carry_1s = (
                    vis_star == 1
                    and unit_costs.get(name, 2) >= 4
                    and (shared_traits_with(board_names_cur, name) > 0 or name in plan_set)
                )
                # Off-plan isolated 1* not currently offered as a duplicate in shop
                if not is_protected and not is_plan and not is_avoided and not is_pandora_reroll and not is_synergy_carry_1s:
                    method = self._execute_sell(cx, cy, shot, elixir_before=elixir_before)
                    logger.info(f"[SELL] sold off-synergy {name} from bench[{idx}] via {method}")
                    state.sold(name, sold_star=eff_sell_star)
                    empty_slots.add(idx)
                    protected_slots.discard(idx)
                    _record_sell_telemetry(name, method, idx, snap_frame=shot)
                    return name

                # Candidate fallbacks (ranked: off-plan avoided -> isolated plan 1*
                # -> synergistic 4/5-cost 1* -> safe 1* / excess duplicate -> late-game off-board 2* overflow -> any bench)
                if not is_protected and not is_plan and not is_synergy_carry_1s:
                    cand = (1, idx, cx, cy, name, eff_sell_star)
                elif not is_protected and allow_isolated_plan and not is_synergy_carry_1s:
                    cand = (2, idx, cx, cy, name, eff_sell_star)
                elif not is_protected and is_synergy_carry_1s and allow_isolated_plan:
                    cand = (2.6, idx, cx, cy, name, eff_sell_star)
                elif (
                    allow_any_1star
                    and self._can_sell_as_1star(
                        name, vis_star, state, allow_3rd_copy=allow_3rd_copy, board_names=board_names_cur
                    )
                    and not is_avoided
                ):
                    cand = (3.15 if is_synergy_carry_1s else 3.0, idx, cx, cy, name, vis_star)
                elif (
                    allow_any_1star
                    and self._can_sell_as_1star(
                        name, vis_star, state, allow_3rd_copy=allow_3rd_copy, board_names=board_names_cur
                    )
                ):
                    cand = (3.35 if is_synergy_carry_1s else 3.25, idx, cx, cy, name, vis_star)
                elif can_2s_ovf and not is_avoided:
                    # Late-game 5/5 full bench with >=10 elixir: sell weakest off-board 2*
                    # (including occluded-badge 2* where vis_star==1!) so we NEVER freeze
                    # in R5-R9 finals with 10-41 unspent elixir!
                    cand = (3.5, idx, cx, cy, name, max(vis_star, state.star(name)))
                elif can_2s_ovf:
                    cand = (3.8, idx, cx, cy, name, max(vis_star, state.star(name)))
                elif allow_any_bench:
                    cand = (4, idx, cx, cy, name, eff_sell_star)
                else:
                    cand = None

                if cand is not None and (
                    fallback_candidate is None or cand[0] < fallback_candidate[0]
                ):
                    fallback_candidate = cand

            if is_protected:
                protected_slots.add(idx)

            self.adb.tap(*PANEL_CLOSE_TAP)
            if is_fast_transport(self.adb):
                wait_for_frame(
                    self.adb,
                    lambda f: f is None or self.reader.identify_unit(f) is None,
                    timeout_s=0.35,
                    poll_s=0.05,
                    min_wait_s=0.06,
                )
            else:
                time.sleep(0.12)

        if fallback_candidate is not None:
            _, idx, cx, cy, name, fb_star = fallback_candidate
            shot, fb_name = _inspect_slot(cx, cy)
            if fb_name == "__battle__":
                return None
            method = self._execute_sell(cx, cy, shot, elixir_before=elixir_before)
            keep_3s = state.copies.get(name, 0) >= 4
            logger.info(f"[SELL] sold {name} from bench[{idx}] via {method}")
            state.sold(name, keep_3star=keep_3s, sold_star=fb_star)
            empty_slots.add(idx)
            protected_slots.discard(idx)
            _record_sell_telemetry(name, method, idx, snap_frame=shot)
            return name

        return None

    def _sell_one(self, screen):
        """Backward-compatible helper that sells one bench unit on full bench."""
        return self._sell_bench_unit(screen, RunState(), allow_any_bench=True) is not None

    def _save_reason(self, cards, elixir, state):
        """Human-readable reason the planner chose to save elixir."""
        affordable = [card for card in cards if card.cost <= elixir]
        if not affordable:
            return "nothing affordable"
        if len(state.active_troops()) >= MAX_DISTINCT_TROOPS:
            return f"roster full ({MAX_DISTINCT_TROOPS} kinds), waiting for merges/synergies"
        return "saving elixir"

    def _read_elixir(self, screen):
        if screen is None:
            return None
        return self.reader.image_processor.read_elixir(screen, list(ELIXIR_RECT), force=True)
