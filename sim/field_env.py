"""
Field Lobby Environment (`FieldLobbyEnv`) — 1 Policy Seat vs 3 Real Human Boards.

Addresses the pure self-play bias where 4 copies of our own bot produce weaker or
stylistically narrow late-game boards compared to live human lobbies. Uses the
recorded Season 12 human board bank (`data/reference/field_s12.json`, adapted from
arapchonok/CR-Merge-Tactics-AI-Bot MIT + enrichable via `utils/extract_field_boards.py`):

- Each of the 3 rival seats draws real recorded boards matching the current round
  (`min(8, round_num)`) guided by a persistent per-match hidden skill (`PERSISTENCE=0.5`,
  `RIVAL_SHIFT=0.4`) so strong rivals stay strong across rounds.
- Strictly decoupled RNG streams: rival board draws, pairings, and card levels
  depend ONLY on `(seed, seat, round)`, never on hero purchases — enabling low-variance
  Common Random Numbers (CRN) A/B evaluations.
- Multi-ruler support across all 5 supported rulers (`royale_king`, `barbarian_king`,
  `empress`, `elixir_loong`, `goblin_queen`).
- Models realistic deploy-phase action time limits, tap failure noise, shared-pool
  copy reservation/release on rival elimination, and optional noisy scouting.
"""

from __future__ import annotations

import bisect
from functools import lru_cache
import json
import math
from pathlib import Path
import random
from statistics import NormalDist

from config.modifiers import get_modifier, normalize_modifier_id
from config.strategy_weights import CHAMPION_WEIGHTS
from config.target_comp import _TIER_OF
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from core.board_state import ShopCard
from core.expectimax_planner import ExpectimaxPlanner
from core.placement_solver import solve_placement
from sim.combat_2d import BUILDING_IDS, default_layout_for_team
from sim.fastfight_bridge import get_default_engine
from sim.tournament_lab import (
    ROUND_ELIXIR_INCOME,
    STARTING_TROOPS,
    SharedPool,
    SimPlayer,
    TROPHY_BY_PLACE,
    _grant_round_income,
    _seed_for,
)

DEFAULT_FIELD_PATH = Path(__file__).resolve().parent.parent / "data" / "reference" / "field_s12.json"
LAST_FIELD_ROUND = 8
PERSISTENCE = 0.50
RIVAL_SHIFT = 0.40
DEFAULT_HERO_CARD_LEVEL = 16

# Empirical deploy budgets & action timings (seconds)
DEPLOY_SECONDS = {1: 13.0, 2: 20.0, 3: 25.0, 4: 30.0, 5: 35.0, 6: 40.0}
BUY_SECONDS = 0.67
SELL_SECONDS = 0.82
ACTION_FAIL_BUY = 0.02
ACTION_FAIL_SELL = 0.005

SUPPORTED_RULERS = ("royale_king", "barbarian_king", "empress", "elixir_loong", "goblin_queen")
_NORM = NormalDist()


@lru_cache(maxsize=4)
def load_field_bank(path: str = str(DEFAULT_FIELD_PATH)) -> dict:
    """Load and validate the canonical Field board bank JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError(f"Invalid field bank format: {path}")
    return data


def field_sessions(path: str = str(DEFAULT_FIELD_PATH)) -> tuple[str, ...]:
    """Return sorted unique session identifiers in the Field bank."""
    return tuple(sorted({str(r["session"]) for r in load_field_bank(path)["rows"]}))


def split_field_sessions(path: str = str(DEFAULT_FIELD_PATH)) -> tuple[frozenset[str], frozenset[str]]:
    """Deterministic 2/3 dev vs 1/3 holdout (`check`) split with zero session overlap."""
    names = field_sessions(path)
    check = frozenset(names[2::3])
    return frozenset(names) - check, check


@lru_cache(maxsize=16)
def _grouped_by_round(path: str, sessions: frozenset[str] | None):
    rounds: dict[int, list] = {r: [] for r in range(1, LAST_FIELD_ROUND + 1)}
    for row in load_field_bank(path)["rows"]:
        if sessions is None or row["session"] in sessions:
            rounds[min(LAST_FIELD_ROUND, max(1, int(row["round"])))].append(row)
    for r, rows in rounds.items():
        rows.sort(key=lambda x: (float(x["power"]), str(x["session"]), int(x.get("match", 0))))
        if len(rows) < 5:
            raise ValueError(f"Only {len(rows)} recorded boards for round {r} in {path}")
    return {r: (tuple(float(x["power"]) for x in rows), tuple(rows)) for r, rows in rounds.items()}


def _copies_for_star(star: int) -> int:
    return 1 << (max(1, min(4, int(star))) - 1)


def _board_to_copies(board_rows) -> dict[str, int]:
    copies: dict[str, int] = {}
    for entry in board_rows:
        tid = entry[2]
        star = int(entry[3] or 1)
        if tid in unit_costs:
            copies[tid] = copies.get(tid, 0) + _copies_for_star(star)
    return copies


def _board_to_team_spec(board_rows, ruler="royale_king", rounds_lost=0, card_level=16):
    units = []
    items = []
    extra_traits = {}
    num_dummies = 0
    for entry in board_rows:
        r, c, tid, star, item = entry
        if tid == "trait_dummy":
            num_dummies += 1
        u_idx = len(units)
        units.append({
            "name": tid,
            "star": max(1, min(4, int(star or 1))),
            "row": int(r),
            "col": int(c),
        })
        if item:
            if str(item).endswith("_emblem"):
                tr = str(item)[:-7]
                extra_traits[tr] = extra_traits.get(tr, 0) + 1
            else:
                items.append([str(item), u_idx])
    return {
        "units": units,
        "items": items,
        "extra_traits": extra_traits,
        "ruler": ruler,
        "rounds_lost": int(rounds_lost),
        "undead_kos": 0,
        "num_dummies": num_dummies,
        "card_level": card_level,
    }


def _scout_intel_from_board(board_rows, scout_rows=None, scout_noise=False, rng=None):
    """Build `state.scout_intel` dict from a rival's recorded scout or final board."""
    source = scout_rows if (scout_noise and scout_rows) else board_rows
    enemy_units = []
    left_p = right_p = 0
    for entry in source:
        r, c, tid, star = int(entry[0]), int(entry[1]), entry[2], int(entry[3] or 1)
        if not tid or tid not in unit_costs:
            continue
        if scout_noise and rng is not None and rng.random() < 0.08:
            continue  # simulate occasional occluded/missed rival unit
        enemy_units.append({"name": tid, "row": r, "col": c, "star": star})
        pwr = star
        if c <= 1:
            left_p += pwr
        elif c >= 3:
            right_p += pwr
    heavy = "left" if left_p > right_p else ("right" if right_p > left_p else "center")
    return {
        "enemy_units": enemy_units,
        "enemy_count": len(enemy_units),
        "left_power": left_p,
        "right_power": right_p,
        "heavy_side": heavy,
        "backline_side": heavy,
    }


class _FieldRival:
    __slots__ = (
        "seat",
        "ruler_type",
        "hp",
        "alive",
        "skill",
        "card_level",
        "rounds_lost",
        "eliminated_round",
        "eliminated_hp_overflow",
        "board",
        "scout",
        "held_copies",
    )

    def __init__(self, seat: int, ruler_type: str, skill: float, card_level: int):
        self.seat = seat
        self.ruler_type = ruler_type
        self.hp = 12 if ruler_type == "goblin_queen" else 10
        self.alive = True
        self.skill = skill
        self.card_level = card_level
        self.rounds_lost = 0
        self.eliminated_round = 99
        self.eliminated_hp_overflow = 0
        self.board = []
        self.scout = []
        self.held_copies: dict[str, int] = {}


class FieldLobbyEnv:
    """1 hero policy seat vs 3 human-field rivals drawn from `field_s12.json`."""

    def __init__(
        self,
        *,
        seed: int = 42,
        hero_ruler: str = "royale_king",
        planner_factory=None,
        weights=CHAMPION_WEIGHTS,
        match_modifier: str = "none",
        split: str = "all",
        path: str = str(DEFAULT_FIELD_PATH),
        execution_noise: bool = True,
        scout_noise: bool = True,
        hero_card_level: int = DEFAULT_HERO_CARD_LEVEL,
        rival_shift: float = RIVAL_SHIFT,
        use_placement_solver: bool = True,
        use_last_look: bool = False,
        last_look_fn=None,
        max_rounds: int = 12,
        pre_deploy_callback=None,
        round_callback=None,
        action_callback=None,
    ):
        self.seed = int(seed)
        self.hero_ruler = str(hero_ruler)
        self.planner_factory = planner_factory
        self.weights = weights
        self.match_modifier = normalize_modifier_id(match_modifier)
        self.path = str(path)
        self.execution_noise = bool(execution_noise)
        self.scout_noise = bool(scout_noise)
        self.hero_card_level = int(hero_card_level)
        self.rival_shift = float(rival_shift)
        self.use_placement_solver = bool(use_placement_solver)
        self.use_last_look = bool(use_last_look)
        self.last_look_fn = last_look_fn
        self.max_rounds = int(max_rounds)
        self.pre_deploy_callback = pre_deploy_callback
        self.round_callback = round_callback
        self.action_callback = action_callback

        if split == "dev":
            sessions, _ = split_field_sessions(self.path)
        elif split == "check":
            _, sessions = split_field_sessions(self.path)
        else:
            sessions = None
        self.groups = _grouped_by_round(self.path, sessions)
        self.card_levels = load_field_bank(self.path).get("card_levels") or [16]

    def _make_hero_planner(self):
        if self.planner_factory is not None:
            return self.planner_factory(self.hero_ruler)
        return ExpectimaxPlanner(None, None, ruler_id=self.hero_ruler, weights=self.weights)

    def _draw_rival_row(self, rival: _FieldRival, round_num: int):
        rng = random.Random(_seed_for(self.seed, 0xF1E1D, rival.seat, round_num))
        powers, rows = self.groups[min(LAST_FIELD_ROUND, max(1, round_num))]
        z = (
            self.rival_shift
            + math.sqrt(PERSISTENCE) * rival.skill
            + math.sqrt(1.0 - PERSISTENCE) * rng.gauss(0.0, 1.0)
        )
        idx = bisect.bisect_left(powers, _NORM.cdf(z)) + rng.randint(-2, 2)
        idx = max(0, min(len(rows) - 1, idx))
        return rows[idx]

    def _sync_rival_pool(self, pool: SharedPool, rival: _FieldRival, new_copies: dict[str, int]):
        for tid, cnt in rival.held_copies.items():
            if cnt > 0:
                pool.release(tid, cnt)
        taken: dict[str, int] = {}
        for tid, cnt in new_copies.items():
            avail = pool.counts.get(tid, 0)
            take_n = min(int(cnt), avail)
            if take_n > 0:
                for _ in range(take_n):
                    pool.take(tid)
                taken[tid] = take_n
        rival.held_copies = taken

    def _run_hero_deploy(self, hero: SimPlayer, pool: SharedPool, q_rng: random.Random, exec_rng: random.Random, round_num: int):
        """Run hero deploy turn with optional realistic action clock & tap failures."""
        mod_rules = get_modifier(self.match_modifier)
        mod_known = get_modifier(hero.state.modifier)
        clock = float(DEPLOY_SECONDS.get(round_num, 45.0)) if self.execution_noise else 999.0

        def _spend_time(base_s: float, fail_p: float) -> bool:
            nonlocal clock
            if not self.execution_noise:
                return True
            clock -= base_s * exec_rng.uniform(0.75, 1.30)
            if clock <= 0.0:
                return False
            return exec_rng.random() >= fail_p

        def _record_sell_bonus():
            if mod_rules.sell_next_round_elixir > 0:
                hero.next_round_sell_orbs += mod_rules.sell_next_round_elixir

        def _check_quests():
            if hero.ruler_type in ("royale_king", "barbarian_king"):
                hp_lost = 10 - hero.state.current_hp
                for tier, thr in ((1, 3), (2, 6), (3, 9)):
                    if hp_lost >= thr and hero.quests_claimed < tier:
                        hero.claim_ruler_quest(tier, pool, q_rng)
            elif hero.ruler_type == "elixir_loong":
                for tier, req in ((1, 2), (2, 3), (3, 5)):
                    if hero.rounds_won >= req and hero.quests_claimed < tier:
                        hero.claim_ruler_quest(tier, pool, q_rng)
            elif hero.ruler_type == "goblin_queen":
                for tier, mreq, rfb in ((1, 3, 3), (2, 10, 5), (3, 20, 7)):
                    if (hero.merges_done >= mreq or round_num >= rfb) and hero.quests_claimed < tier:
                        hero.claim_ruler_quest(tier, pool, q_rng)
            else:
                for tier, mreq, rfb in ((1, 3, 3), (2, 20, 6), (3, 45, 9)):
                    if (hero.merges_done >= mreq or round_num >= rfb) and hero.quests_claimed < tier:
                        hero.claim_ruler_quest(tier, pool, q_rng)

        _check_quests()
        hero.empress_bonus_this_round = 0
        hero.state.observe_elixir(hero.elixir, hero.planner.ruler.loss_bonus_delta_min)

        for _ in range(18):
            if clock <= 0.5:
                break
            if not hero.shop:
                hero.shop = pool.draw_shop(hero.unlocked_personal)
            cards = [
                ShopCard(
                    name=n,
                    cost=unit_costs[n],
                    center=(255 + i * 150, 1460),
                    is_merge=(hero.units.get(n, 0) > 0 and (hero.units[n] % 2 == 1)),
                )
                for i, n in enumerate(hero.shop)
            ]
            choice, tag = hero.planner.choose_action(cards, hero.elixir, hero.state)
            if self.action_callback is not None:
                self.action_callback(hero, cards, choice, tag, self.match_modifier)

            if choice is None and hero.planner.ruler.enable_active_selling:
                wanted = hero.planner._wanted_unaffordable_card(cards, hero.elixir, hero.state)
                if wanted is not None:
                    shop_names = {c.name for c in cards}
                    sellable = [
                        n for n, cnt in list(hero.units.items())
                        if n not in shop_names and not hero.state.is_protected(n) and cnt == 1
                    ]
                    if sellable:
                        if not _spend_time(SELL_SECONDS, ACTION_FAIL_SELL):
                            continue
                        victim = sellable[0]
                        ecfg_s = getattr(hero.planner, "expectimax_config", None)
                        if (
                            ecfg_s is not None
                            and ecfg_s.enable_surrogate_sell_victim
                            and len(sellable) > 1
                            and hasattr(hero.planner, "choose_sell_victim")
                        ):
                            victim = hero.planner.choose_sell_victim(
                                sellable, hero.units, hero.state,
                                team_cap=hero.team_cap(), mods=hero.mods,
                                ruler_type=hero.ruler_type, rounds_lost=hero.rounds_lost,
                            )
                        hero.elixir += sell_value(victim, star=1)
                        pool.release(victim, 1)
                        del hero.units[victim]
                        hero.state.sold(victim)
                        _record_sell_bonus()
                        continue

            if choice is None:
                affordable_shop = {c.name for c in cards if c.cost <= hero.elixir}
                cashout = [
                    n for n in list(hero.units)
                    if (n in hero.state.pending_sell or _TIER_OF.get(n) == "D")
                    and n not in affordable_shop
                ]
                if cashout:
                    if not _spend_time(SELL_SECONDS, ACTION_FAIL_SELL):
                        continue
                    victim = cashout[0]
                    copies = hero.units[victim]
                    hero.elixir += sell_value(victim, star=hero.state.star(victim))
                    pool.release(victim, copies)
                    del hero.units[victim]
                    hero.state.sold(victim)
                    _record_sell_bonus()
                    continue
                ecfg_l = getattr(hero.planner, "expectimax_config", None)
                if (
                    ecfg_l is not None
                    and ecfg_l.enable_bench_liquidation
                    and hero.planner.ruler.enable_active_selling
                    and hasattr(hero.planner, "choose_bench_liquidation")
                ):
                    liq = hero.planner.choose_bench_liquidation(
                        hero.units, hero.state, cards, hero.elixir, hero.team_cap(),
                        mods=hero.mods, ruler_type=hero.ruler_type, rounds_lost=hero.rounds_lost,
                    )
                    if liq is not None and liq in hero.units:
                        if not _spend_time(SELL_SECONDS, ACTION_FAIL_SELL):
                            continue
                        copies = hero.units[liq]
                        hero.elixir += sell_value(liq, star=hero.state.star(liq))
                        pool.release(liq, copies)
                        del hero.units[liq]
                        hero.state.sold(liq)
                        _record_sell_bonus()
                        continue
                break

            prev_copies = hero.units.get(choice.name, 0)
            needs_slot = (prev_copies % 2 == 0)
            if needs_slot and hero.total_slots_used() >= hero.max_total_slots():
                is_junk = tag in ("cycle", "spear_cycle")
                victims = [
                    n for n in list(hero.units)
                    if n in hero.state.pending_sell
                    or (not hero.state.is_protected(n) and (not is_junk or n not in hero.state.plan))
                ]
                if not victims:
                    break
                if not _spend_time(SELL_SECONDS, ACTION_FAIL_SELL):
                    continue
                victim = victims[0]
                ecfg_v = getattr(hero.planner, "expectimax_config", None)
                if (
                    ecfg_v is not None
                    and ecfg_v.enable_surrogate_sell_victim
                    and len(victims) > 1
                    and hasattr(hero.planner, "choose_sell_victim")
                ):
                    victim = hero.planner.choose_sell_victim(
                        victims, hero.units, hero.state,
                        team_cap=hero.team_cap(), mods=hero.mods,
                        ruler_type=hero.ruler_type, rounds_lost=hero.rounds_lost,
                    )
                v_copies = hero.units[victim]
                hero.elixir += sell_value(victim, star=hero.state.star(victim))
                pool.release(victim, v_copies)
                del hero.units[victim]
                hero.state.sold(victim)
                _record_sell_bonus()
                continue

            if not _spend_time(BUY_SECONDS, ACTION_FAIL_BUY):
                continue

            actual_cost = 0 if (mod_rules.first_buy_free_per_round and hero.state.round_buys == 0) else choice.cost
            hero.elixir -= actual_cost
            pool.take(choice.name)
            hero.units[choice.name] = prev_copies + 1

            if prev_copies in (1, 3, 7):
                hero.merges_done += 1
                hero.elixir += 1
                if hero.ruler_type == "empress" and hero.empress_bonus_this_round < 5:
                    hero.elixir += 1
                    hero.empress_bonus_this_round += 1
                if hero.merge_elixir_left > 0:
                    hero.elixir += 1
                    hero.merge_elixir_left -= 1
                if hero.ruler_type == "empress":
                    _check_quests()

            is_cyc = tag in ("cycle", "spear_cycle", "merge_sell", "spear_merge")
            hero.state.buy(choice.name, cost=actual_cost, is_cycle=is_cyc, from_merge_arrow=choice.is_merge)
            hero.shop = pool.draw_shop(hero.unlocked_personal)
            hero.state.observe_elixir(hero.elixir, hero.planner.ruler.loss_bonus_delta_min)

            should_sell = (
                tag in ("spear_merge", "merge_sell")
                or (tag == "cycle" and (choice.cost >= 4 or actual_cost == 0 or mod_known.immediate_sell_all_cycles))
            )
            if tag == "spear_cycle":
                should_sell = not any(is_free_cycle_troop(n) for n in hero.shop)
            if should_sell and choice.name in hero.units:
                if _spend_time(SELL_SECONDS, ACTION_FAIL_SELL):
                    v_copies = hero.units[choice.name]
                    hero.elixir += sell_value(choice.name, star=hero.state.star(choice.name))
                    pool.release(choice.name, v_copies)
                    del hero.units[choice.name]
                    hero.state.sold(choice.name)
                    _record_sell_bonus()

        hero.state.last_round_end_elixir = hero.elixir

    def run_match(self) -> dict:
        """Run one full 4-player match (seat 0 = hero, seats 1..3 = real Field rivals)."""
        pool = SharedPool(random.Random(_seed_for(self.seed, 0x9001)))
        starter_rng = random.Random(_seed_for(self.seed, 0x57A7))
        q_rng = random.Random(_seed_for(self.seed, 0x4E57))
        exec_rng = random.Random(_seed_for(self.seed, 0xE7EC))
        pairing_rng = random.Random(_seed_for(self.seed, 0x9A17))
        init_rng = random.Random(_seed_for(self.seed, 0xF100))

        hero = SimPlayer(
            seat=0,
            name="hero",
            ruler_type=self.hero_ruler,
            planner=self._make_hero_planner(),
            elixir=5,
        )
        if self.match_modifier != "none":
            hero.state.modifier = self.match_modifier
            mod_prof = get_modifier(self.match_modifier)
            if mod_prof.start_with_dummy:
                hero.mods["num_dummies"] += 1
                hero.state.num_dummies += 1
            if mod_prof.grants_starting_equipment:
                hero.mods["equipments"].append("maidens_shield")
                hero.state.equipped_items.append(("maidens_shield", None))

        st = starter_rng.choice(STARTING_TROOPS)
        pool.take(st)
        hero.units[st] = 1
        hero.state.copies[st] = 1
        hero.shop = pool.draw_shop(hero.unlocked_personal)

        rivals = []
        for s in (1, 2, 3):
            r_ruler = init_rng.choice(SUPPORTED_RULERS)
            r_skill = init_rng.gauss(0.0, 1.0)
            base_lvl = init_rng.choice(self.card_levels)
            r_lvl = max(1, min(16, int(round(base_lvl))))
            rivals.append(_FieldRival(seat=s, ruler_type=r_ruler, skill=r_skill, card_level=r_lvl))

        eng = get_default_engine()
        round_num = 1
        hero_wins = 0

        while round_num <= self.max_rounds:
            alive_entities = ([hero] if hero.alive else []) + [r for r in rivals if r.alive]
            if len(alive_entities) <= 1 or not hero.alive:
                break

            # Prepare rival boards from Field bank (decoupled from hero RNG!)
            for rv in rivals:
                if not rv.alive:
                    continue
                row_data = self._draw_rival_row(rv, round_num)
                rv.board = row_data["board"]
                rv.scout = row_data.get("scout") or []
                self._sync_rival_pool(pool, rv, _board_to_copies(rv.board))

            # Pairings
            order = list(alive_entities)
            pairing_rng.shuffle(order)
            pairings = []
            for i in range(0, len(order) - 1, 2):
                pairings.append((order[i], order[i + 1], False))
            ghost_seats = set()
            if len(order) % 2 == 1:
                ghost = pairing_rng.choice(order[:-1])
                pairings.append((order[-1], ghost, True))
                ghost_seats.add(order[-1].seat)

            paired_opp = {}
            for pa, pb, is_gh in pairings:
                paired_opp[pa.seat] = pb
                if not is_gh:
                    paired_opp[pb.seat] = pa

            if round_num > 1:
                hero.state.next_round()
                _grant_round_income(hero)
            hero.state._alive_count = len(alive_entities)
            hero.state._all_hps = [hero.state.current_hp if hero.alive else 0] + [
                rv.hp if rv.alive else 0 for rv in rivals
            ]
            hero.state._self_slot = 0
            hero.state.next_opp_is_ghost = (0 in ghost_seats)
            hero.state.alive_opp_rulers = tuple(rv.ruler_type for rv in rivals if rv.alive)

            # Sync hero pool tracker & scout intel for next rival
            pt = getattr(hero.planner, "pool_tracker", None)
            if pt is not None:
                pt.update_own(hero.units)
                for rv in rivals:
                    if not rv.alive:
                        pt.eliminate_opponent(f"seat_{rv.seat}")
                nxt = paired_opp.get(0)
                if isinstance(nxt, _FieldRival):
                    sc_rng = random.Random(_seed_for(self.seed, 0x5C07, round_num))
                    intel = _scout_intel_from_board(
                        nxt.board, nxt.scout, scout_noise=self.scout_noise, rng=sc_rng
                    )
                    hero.state.scout_intel = intel
                    opp_c = {}
                    for u in intel["enemy_units"]:
                        opp_c[u["name"]] = opp_c.get(u["name"], 0) + _copies_for_star(u["star"])
                    pt.update_opponent(f"seat_{nxt.seat}", opp_c, round_num=round_num)

            if self.pre_deploy_callback is not None:
                self.pre_deploy_callback(round_num, hero, rivals, self.match_modifier)

            self._run_hero_deploy(hero, pool, q_rng, exec_rng, round_num)

            if self.round_callback is not None:
                self.round_callback(round_num, hero, rivals, self.match_modifier)

            # Resolve pairings via 2D Hex FastFight
            for p_idx, (pa, pb, pb_is_ghost) in enumerate(pairings):
                b_seed = _seed_for(self.seed, 0xBA771E, round_num, p_idx)

                def _spec_for(ent, opp_ent):
                    if ent.seat == 0:
                        fa = ent.select_field()
                        units_raw = [{"name": nm, "star": st} for nm, st in fa]
                        if self.use_placement_solver and units_raw:
                            placed_init = default_layout_for_team(units_raw)
                            init_map = {pos: units_raw[idx]["name"] for idx, pos in placed_init}
                            star_map = {u["name"]: u["star"] for u in units_raw}
                            solved_res = solve_placement(
                                init_map, stars=star_map, scout_intel=getattr(ent.state, "scout_intel", None)
                            )
                            solved_map = solved_res["layout"] if isinstance(solved_res, dict) else init_map
                            pos_by_name = {}
                            for pos, nm in solved_map.items():
                                pos_by_name.setdefault(nm, []).append(pos)
                            for u in units_raw:
                                lst = pos_by_name.get(u["name"])
                                if lst:
                                    r, c = lst.pop(0)
                                    u["row"], u["col"] = r, c
                        spec = {
                            "units": units_raw,
                            "items": list(ent.mods["equipments"]),
                            "extra_traits": dict(ent.mods["extra_traits"]),
                            "ruler": ent.ruler_type,
                            "rounds_lost": ent.rounds_lost,
                            "undead_kos": ent.mods["undead_kos"],
                            "num_dummies": ent.mods["num_dummies"],
                            "card_level": self.hero_card_level,
                        }
                        if self.use_last_look and self.last_look_fn is not None and isinstance(opp_ent, _FieldRival):
                            opp_spec_preview = _board_to_team_spec(
                                opp_ent.scout if (self.scout_noise and opp_ent.scout) else opp_ent.board,
                                ruler=opp_ent.ruler_type,
                                rounds_lost=opp_ent.rounds_lost,
                                card_level=opp_ent.card_level,
                            )
                            # Strictly independent planning seed (never pass combat seed `b_seed`!)
                            ll_seed = _seed_for(self.seed, 0x1A57100, round_num, p_idx)
                            spec = self.last_look_fn(spec, opp_spec_preview, self.match_modifier, ll_seed)
                        return spec
                    return _board_to_team_spec(
                        ent.board,
                        ruler=ent.ruler_type,
                        rounds_lost=ent.rounds_lost,
                        card_level=ent.card_level,
                    )

                spec_a = _spec_for(pa, pb)
                spec_b = _spec_for(pb, pa)
                out = eng.simulate_one(spec_a, spec_b, match_modifier=self.match_modifier, seed=b_seed)
                winner = out["winner"]

                if pa.seat == 0:
                    pa.elixir += out["goblin_elixir_a"]
                    pa.mods["undead_kos"] += out["kos_a"]
                    if winner == "A":
                        hero_wins += 1
                if pb.seat == 0 and not pb_is_ghost:
                    pb.elixir += out["goblin_elixir_b"]
                    pb.mods["undead_kos"] += out["kos_b"]
                    if winner == "B":
                        hero_wins += 1

                def _damage_loser(loser, dmg_amt):
                    if loser.seat == 0:
                        loser.rounds_lost += 1
                        new_hp = loser.state.current_hp - dmg_amt
                        if new_hp <= 0:
                            loser.alive = False
                            loser.eliminated_round = round_num
                            loser.eliminated_hp_overflow = new_hp
                            loser.state.current_hp = 0
                        else:
                            loser.state.current_hp = new_hp
                            if loser.ruler_type == "royale_king":
                                rk_rng = random.Random(_seed_for(self.seed, 0x207A, round_num))
                                bonus = rk_rng.randint(4, 8)
                                loser.elixir += bonus
                                loser.state.loss_bonuses += 1
                    else:
                        loser.rounds_lost += 1
                        new_hp = loser.hp - dmg_amt
                        if new_hp <= 0:
                            loser.alive = False
                            loser.eliminated_round = round_num
                            loser.eliminated_hp_overflow = new_hp
                            loser.hp = 0
                            self._sync_rival_pool(pool, loser, {})
                        else:
                            loser.hp = new_hp

                if winner == "A":
                    if pa.seat == 0:
                        pa.rounds_won += 1
                    if not pb_is_ghost:
                        _damage_loser(pb, max(1, int(out["damage_to_b"])))
                elif winner == "B":
                    if pb.seat == 0 and not pb_is_ghost:
                        pb.rounds_won += 1
                    _damage_loser(pa, max(1, int(out["damage_to_a"])))

            round_num += 1

        # Compute final placement (1..4) with exact alive / elim_round / HP tie-breaks
        def _rank_key(ent):
            if ent.seat == 0:
                return (1 if ent.alive else 0, ent.eliminated_round, ent.state.current_hp if ent.alive else ent.eliminated_hp_overflow)
            return (1 if ent.alive else 0, ent.eliminated_round, ent.hp if ent.alive else ent.eliminated_hp_overflow)

        all_ents = [hero] + rivals
        ranked = sorted(all_ents, key=_rank_key, reverse=True)
        place = next(i + 1 for i, e in enumerate(ranked) if e.seat == 0)
        return {
            "seed": self.seed,
            "ruler": self.hero_ruler,
            "modifier": self.match_modifier,
            "place": place,
            "trophies": TROPHY_BY_PLACE[place],
            "final_round": round_num - 1,
            "hero_wins": hero_wins,
            "hp_end": hero.state.current_hp,
        }


def evaluate_field_policy(
    seeds,
    *,
    rulers=SUPPORTED_RULERS,
    planner_factory=None,
    weights=CHAMPION_WEIGHTS,
    split="all",
    execution_noise=True,
    scout_noise=True,
    use_placement_solver=True,
    use_last_look=False,
    last_look_fn=None,
    match_modifier="none",
) -> dict:
    """Evaluate a policy over `seeds` rotating across `rulers` in `FieldLobbyEnv`."""
    results = []
    ruler_list = tuple(rulers)
    for idx, s in enumerate(seeds):
        r = ruler_list[idx % len(ruler_list)]
        env = FieldLobbyEnv(
            seed=int(s),
            hero_ruler=r,
            planner_factory=planner_factory,
            weights=weights,
            match_modifier=match_modifier,
            split=split,
            execution_noise=execution_noise,
            scout_noise=scout_noise,
            use_placement_solver=use_placement_solver,
            use_last_look=use_last_look,
            last_look_fn=last_look_fn,
        )
        results.append(env.run_match())

    n = max(1, len(results))
    return {
        "n": len(results),
        "avg_place": sum(x["place"] for x in results) / n,
        "avg_trophies": sum(x["trophies"] for x in results) / n,
        "top1_rate": sum(1 for x in results if x["place"] == 1) / n,
        "top2_rate": sum(1 for x in results if x["place"] <= 2) / n,
        "avg_round": sum(x["final_round"] for x in results) / n,
        "rows": results,
    }
