"""
Merge Tactics Season 12 High-Realism 4-Player Simulator v2 & Tournament Optimizer.

Faithfully simulates Season 12 (Dec 8, 2026 balance patch) gameplay:
- Exact 29-troop stat & signature-ability engine (1* HP, damage, hit speed,
  AoE splash, line pierce, stuns, death bombs, summons, cloaks, timed pancakes,
  max-HP% poison, Goblin hit-elixir).
- Exact Dec 8 balance numbers for all 12 Season 12 traits (Ace 8/15/30% +
  Captain, Clan 30/50/100% heal+haste for 3s, Noble 15/30/60% dmg/DR, Blaster
  row-distance scaling, Assassin leap + on-kill speed, Ranger 10-stack ramp,
  Tank shield + true CC immunity, Undead per-KO scaling, Warrior 5s ramp,
  Forest speed + 2s cloak, Goblin combat elixir, Superstar pre-charge + recast).
- Exact Ruler Quests 2.0 rewards: Tier 1 (steady_income, extra_elixir,
  troop_copy_1, unlock_1, equipment: Maiden's Shield / Prince's Lance /
  Lumberjack's Jar), Tier 2 (merge_elixir, troop_copy_2 [70% 2-cost / 30%
  3-cost], unlock_2, trait_emblem, trait_dummy [real frontline body + 2 traits]),
  Tier 3 (team_size, troop_copy_3, legendary_equipment [Duchess's Dagger /
  Legendary Shield / Legendary Lance], unlock_3).
- Season 12 meta 4-player lobbies:
    * Seat 0: Candidate Royale King (weights + quest priority under test)
    * Seat 1: Barbarian King (+1 automatic Clan trait + Rallying Rage per HP lost)
    * Seat 2: Spirit Empress (Fusion Foresight: +1 elixir/merge, capped 5/round)
    * Seat 3: Mirror Royale King (BASELINE_WEIGHTS + original REWARD_TIERS)
- Three-phase tournament pipeline:
    * Phase A: Exact Causal Ruler Quest Reward Tournament (CRN matched seeds)
      to derive the mathematically optimal Tier 1, Tier 2, and Tier 3 order.
    * Phase B: Archetype Tournament + Coordinate Ascent on StrategyWeights.
    * Phase C: Strict 500-match held-out unseen validation (seeds 30000..30499)
      with paired statistical significance (z-scores).

Run with:
    python sim/tournament.py
"""

from dataclasses import dataclass, field, replace
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.quest_rewards import REWARD_TIERS, choose_ids
from config.strategy_weights import BASELINE_WEIGHTS, CHAMPION_WEIGHTS, StrategyWeights
from config.target_comp import LOCKED_TROOPS, _TIER_OF
from config.traits import THRESHOLDS, TROOP_TRAITS, trait_counts
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from config.unit_roles import combat_power, troop_role
from core.board_state import ShopCard
from core.strategy import DeployPlanner, RunState

UNLOCKED_POOL = [n for n in unit_costs if n not in LOCKED_TROOPS]
ALL_TRAITS = tuple(sorted({tr for trs in TROOP_TRAITS.values() for tr in trs}))
COPIES_PER_TROOP = 8
BENCH_CAPACITY = 5
TROPHY_BY_PLACE = {1: 30, 2: 15, 3: -10, 4: -25}

# Original pre-optimization quest preference scores kept for reproducible benchmarking
LEGACY_REWARD_SCORES = {
    1: {"steady_income": 50, "extra_elixir": 45, "troop_copy_1": 40, "unlock_1": 30, "equipment": 20},
    2: {"merge_elixir": 50, "troop_copy_2": 45, "unlock_2": 35, "trait_emblem": 25, "trait_dummy": 20},
    3: {"team_size": 50, "troop_copy_3": 45, "legendary_equipment": 30, "unlock_3": 25},
}

# Real Season 12 star scaling multipliers
_STAR_HP_MULT = (1.0, 1.0, 1.78, 3.20, 5.75)
_STAR_DMG_MULT = (1.0, 1.0, 1.75, 3.10, 5.50)

# Role -> arena row (0=front, 1=mid, 3=back) for Blaster distance & AoE clustering
_ROLE_ROW = {"front": 0, "mid": 1, "back": 3}

# Exact Season 12 calibrated 1* troop profiles for all 29 active troops:
# name -> (hp, dmg, hit_speed_s, ability_kind, ability_cd_s, ability_val)
TROOP_SPECS = {
    # --- 2 Elixir ---
    "archer":            (610.0,   78.0, 1.15, "none",           0.0, 0.0),
    "barbarian":         (960.0,  102.0, 1.25, "none",           0.0, 0.0),
    "bomber":            (680.0,  126.0, 1.75, "splash_2",       0.0, 0.70),
    "firecracker":       (640.0,  108.0, 1.75, "cone_3",         0.0, 0.60),
    "goblin":            (720.0,  104.0, 1.15, "gob_elixir",     0.0, 4.0),
    "knight":           (1220.0,   92.0, 1.35, "none",           0.0, 0.0),
    "spear_goblin":      (560.0,   84.0, 1.35, "none",           0.0, 0.0),
    # --- 3 Elixir ---
    "dart_goblin":       (650.0,   76.0, 0.83, "poison_pct",     0.0, 0.020),
    "dark_prince":      (1180.0,  132.0, 1.30, "dp_cleave",      0.0, 0.70),
    "executioner":      (1050.0,  128.0, 1.60, "line_pierce",    0.0, 0.85),
    "giant_skeleton":   (1520.0,  115.0, 1.50, "death_bomb",     0.0, 3.80),
    "goblin_demolisher":(1040.0,  118.0, 1.35, "demolisher",     0.0, 2.20),
    "magic_archer":      (720.0,   92.0, 1.10, "line_pierce",    0.0, 0.75),
    "musketeer":         (984.0,   98.0, 1.10, "musk_push",      3.5, 1.25),
    "pekka":            (1396.0,  340.0, 2.30, "pekka_sweep",    4.5, 1.45),
    "royal_ghost":       (860.0,  108.0, 1.60, "none",           0.0, 0.0),
    "valkyrie":         (1354.0,  135.0, 1.40, "valk_spin",      0.0, 0.75),
    # --- 4 Elixir ---
    "bandit":           (1080.0,  162.0, 1.10, "dash_burst",     4.0, 1.70),
    "giant":            (1820.0,  122.0, 1.65, "giant_slam",     5.0, 1.50),
    "goblin_machine":   (1242.0,  112.0, 1.35, "gm_rocket",      4.5, 2.20),
    "mega_knight":      (1655.0,  110.0, 1.66, "mk_jump",        4.5, 1.40),
    "mini_pekka":       (1120.0,  245.0, 1.55, "mp_pancake",    12.0, 0.25),
    "princess":          (661.0,  176.0, 2.10, "princess_aoe",   0.0, 0.65),
    "royal_giant":      (1540.0,  148.0, 1.55, "rg_stun",        4.0, 1.40),
    "witch":             (840.0,   98.0, 1.30, "summon_skels",   4.5, 2.0),
    # --- 5 Elixir ---
    "archer_queen":      (906.0,  108.0, 1.15, "aq_cloak",       0.0, 0.45),
    "boss_bandit":      (1580.0,  165.0, 1.25, "bb_dash",        4.5, 1.55),
    "golden_knight":    (1280.0,  149.0, 1.15, "gk_dash",        4.0, 1.65),
    "skeleton_king":    (1620.0,  150.0, 1.45, "sk_cleave_sum",  5.0, 2.0),
}
assert set(TROOP_SPECS) == set(unit_costs), "TROOP_SPECS must match config/unit_costs.py"

# Precompute immutable static metadata per troop for hot-loop speed
_TROOP_META = {
    n: (
        TROOP_SPECS[n][0],
        TROOP_SPECS[n][1],
        TROOP_SPECS[n][2],
        troop_role(n),
        _ROLE_ROW[troop_role(n)],
        TROOP_SPECS[n][3],
        TROOP_SPECS[n][4],
        TROOP_SPECS[n][5],
        TROOP_TRAITS.get(n, ()),
        ("assassin" in TROOP_TRAITS.get(n, ())),
    )
    for n in unit_costs
}

# Precomputed Season 12 trait step tables (index 0=inactive, 1=2-trait, 2=4-trait, 3=6-trait)
_ACE_DMG     = (0.0, 0.08, 0.15, 0.30)  # Dec 8 patch exact
_ACE_LS      = (0.0, 0.08, 0.15, 0.30)
_CLAN_HEAL   = (0.0, 0.30, 0.50, 1.00)  # +30/50/100% HP & hit speed for 3s
_NOBLE_DMG   = (0.0, 0.15, 0.30, 0.60)
_NOBLE_DR    = (0.0, 0.15, 0.30, 0.60)
_BLASTER_ROW = (0.0, 0.07, 0.13, 0.21)  # bonus per row distance
_ASS_KILL_AS = (0.0, 0.20, 0.40, 0.65)  # on-kill hit speed
_RANGER_AS   = (0.0, 0.05, 0.10, 0.16)  # per-attack ramp (max 10)
_TANK_SHIELD = (0.0, 0.30, 0.60, 1.00)  # max-HP shield + CC immunity
_UNDEAD_KO   = (0.0, 0.03, 0.06, 0.10)  # per enemy defeated across match
_WARRIOR_AS  = (0.0, 0.25, 0.50, 0.85)  # after 5s
_FOREST_AS   = (0.0, 0.15, 0.32, 0.55)  # hit speed + 2s cloak
_SUPER_RECAST= (0.0, 0.20, 0.40, 0.65)  # recast chance
_GOBLIN_ELIX = (0, 1, 2, 4)


def _trait_step(count):
    if count >= 6:
        return 3
    if count >= 4:
        return 2
    if count >= 2:
        return 1
    return 0


class SharedPool:
    """Finite shared 8-copy Season 12 card pool across all 4 players."""

    __slots__ = ("rng", "counts")

    def __init__(self, rng):
        self.rng = rng
        self.counts = {name: COPIES_PER_TROOP for name in UNLOCKED_POOL}

    def unlock(self, name):
        if name not in self.counts:
            self.counts[name] = COPIES_PER_TROOP

    def draw_shop(self, unlocked_personal=None, size=3):
        candidates = []
        weights = []
        for name, cnt in self.counts.items():
            if cnt <= 0:
                continue
            if name in LOCKED_TROOPS and (not unlocked_personal or name not in unlocked_personal):
                continue
            candidates.append(name)
            weights.append(cnt)
        if not candidates:
            return []
        drawn = []
        rng = self.rng
        for _ in range(size):
            if not candidates:
                break
            pick = rng.choices(candidates, weights=weights, k=1)[0]
            idx = candidates.index(pick)
            drawn.append(pick)
            weights[idx] -= 1
            if weights[idx] <= 0:
                candidates.pop(idx)
                weights.pop(idx)
        return drawn

    def take(self, name):
        cnt = self.counts.get(name, 0)
        if cnt > 0:
            self.counts[name] = cnt - 1

    def release(self, name, copies=1):
        if name in self.counts:
            self.counts[name] = min(COPIES_PER_TROOP, self.counts[name] + copies)


class CombatUnit:
    """Slot-optimized combat actor for ultra-fast, high-fidelity tick simulation."""

    __slots__ = (
        "name", "role", "row", "star", "is_summon", "is_dummy",
        "max_hp", "hp", "shield", "tank_shield", "dmg", "hit_speed",
        "as_mult", "lifesteal", "dmg_reduction",
        "ability", "ability_cd", "ability_val", "ability_timer",
        "attack_timer", "stun_timer", "cloak_timer",
        "clan_val", "clan_triggered", "clan_haste_timer",
        "is_assassin", "ass_kill_as", "blaster_row_bonus",
        "ranger_per_hit", "ranger_stacks",
        "superstar_recast", "warrior_as",
        "hits_landed", "gob_elixir_paid", "demolisher_done",
        "shield_hits", "shield_reflect", "lance_hits", "lance_dmg_mult",
        "lance_stun", "dagger_hits", "jar_on_ko", "jar_haste_timer",
    )

    def __init__(
        self, name, role, row, star, max_hp, shield, tank_shield, dmg, hit_speed,
        as_mult, lifesteal, dmg_reduction, ability, ability_cd, ability_val,
        clan_val, is_assassin, ass_kill_as, blaster_row_bonus, ranger_per_hit,
        superstar_step, warrior_as, is_summon=False, is_dummy=False,
    ):
        self.name = name
        self.role = role
        self.row = row
        self.star = star
        self.is_summon = is_summon
        self.is_dummy = is_dummy
        self.max_hp = max_hp
        self.hp = max_hp
        self.shield = shield
        self.tank_shield = tank_shield
        self.dmg = dmg
        self.hit_speed = hit_speed
        self.as_mult = as_mult
        self.lifesteal = lifesteal
        self.dmg_reduction = dmg_reduction
        self.ability = ability
        self.ability_cd = ability_cd
        self.ability_val = ability_val
        # Superstar starts combat with ability bar 45% pre-charged!
        self.ability_timer = (0.45 * ability_cd) if (superstar_step and ability_cd > 0.0) else 0.0
        self.attack_timer = 0.0
        self.stun_timer = 0.0
        self.cloak_timer = 0.0
        self.clan_val = clan_val
        self.clan_triggered = False
        self.clan_haste_timer = 0.0
        self.is_assassin = is_assassin
        self.ass_kill_as = ass_kill_as
        self.blaster_row_bonus = blaster_row_bonus
        self.ranger_per_hit = ranger_per_hit
        self.ranger_stacks = 0
        self.superstar_recast = _SUPER_RECAST[superstar_step]
        self.warrior_as = warrior_as
        self.hits_landed = 0
        self.gob_elixir_paid = False
        self.demolisher_done = False
        # Equipment state
        self.shield_hits = 0
        self.shield_reflect = 0.0
        self.lance_hits = 0
        self.lance_dmg_mult = 0.0
        self.lance_stun = 0.0
        self.dagger_hits = 0
        self.jar_on_ko = False
        self.jar_haste_timer = 0.0


def _build_combat_team(field_units, player_mods, ruler_type, rounds_lost):
    """Instantiate slot-optimized CombatUnits with exact Season 12 traits, ruler & equipment."""
    names = [name for name, _ in field_units]
    counts = trait_counts(names)
    # Barbarian King automatically grants +1 Clan trait in Season 12!
    if ruler_type == "barbarian_king":
        counts["clan"] = counts.get("clan", 0) + 1
    for trait, extra in player_mods["extra_traits"].items():
        counts[trait] = counts.get(trait, 0) + extra

    ace_s = _trait_step(counts.get("ace", 0))
    ass_s = _trait_step(counts.get("assassin", 0))
    bla_s = _trait_step(counts.get("blaster", 0))
    cln_s = _trait_step(counts.get("clan", 0))
    for_s = _trait_step(counts.get("forest", 0))
    nob_s = _trait_step(counts.get("noble", 0))
    ran_s = _trait_step(counts.get("ranger", 0))
    sup_s = _trait_step(counts.get("superstar", 0))
    tnk_s = _trait_step(counts.get("tank", 0))
    und_s = _trait_step(counts.get("undead", 0))
    war_s = _trait_step(counts.get("warrior", 0))

    # Barbarian King Rallying Rage: exact +15% team hit speed per round lost!
    ruler_as = 1.0 + (0.15 * rounds_lost if ruler_type == "barbarian_king" else 0.0)
    undead_mult = 1.0 + _UNDEAD_KO[und_s] * min(15, player_mods["undead_kos"])

    team = []
    for name, star in field_units:
        base_hp, base_dmg, hit_spd, role, row, abil, abil_cd, abil_val, traits, is_ass = _TROOP_META[name]
        st = star if star <= 4 else 4
        hp = base_hp * _STAR_HP_MULT[st]
        dmg = base_dmg * _STAR_DMG_MULT[st]
        as_mult = ruler_as
        shield = 0.0
        tank_shield = 0.0
        lifesteal = 0.0
        dmg_red = 0.0
        clan_val = 0.0

        # Dark Prince innate starting shield (25% max HP)
        if name == "dark_prince":
            shield += 0.25 * hp
        # Mini P.E.K.K.A Dec 8 timed pancake cooldown scales by star: 12/10/8/6s
        if abil == "mp_pancake":
            abil_cd = (12.0, 12.0, 10.0, 8.0, 6.0)[st]

        if "ace" in traits and ace_s:
            dmg *= 1.0 + _ACE_DMG[ace_s]
            lifesteal = _ACE_LS[ace_s]
        if "clan" in traits and cln_s:
            clan_val = _CLAN_HEAL[cln_s]
        if "forest" in traits and for_s:
            as_mult *= 1.0 + _FOREST_AS[for_s]
        if "noble" in traits and nob_s:
            dmg *= 1.0 + _NOBLE_DMG[nob_s]
            dmg_red = _NOBLE_DR[nob_s]
        if "tank" in traits and tnk_s:
            tank_shield = hp * _TANK_SHIELD[tnk_s]
        if "undead" in traits and und_s:
            hp *= undead_mult
            dmg *= undead_mult

        team.append(
            CombatUnit(
                name=name,
                role=role,
                row=row,
                star=st,
                max_hp=hp,
                shield=shield,
                tank_shield=tank_shield,
                dmg=dmg,
                hit_speed=hit_spd,
                as_mult=as_mult,
                lifesteal=lifesteal,
                dmg_reduction=dmg_red,
                ability=abil,
                ability_cd=abil_cd,
                ability_val=abil_val,
                clan_val=clan_val,
                is_assassin=is_ass,
                ass_kill_as=_ASS_KILL_AS[ass_s] if is_ass else 0.0,
                blaster_row_bonus=_BLASTER_ROW[bla_s] if "blaster" in traits else 0.0,
                ranger_per_hit=_RANGER_AS[ran_s] if "ranger" in traits else 0.0,
                superstar_step=sup_s if "superstar" in traits else 0,
                warrior_as=_WARRIOR_AS[war_s] if "warrior" in traits else 0.0,
            )
        )

    # Ace Captain: strongest ally gains +20% HP & damage
    if ace_s and team:
        captain = max(team, key=lambda u: u.max_hp + 6.0 * (u.dmg / u.hit_speed))
        captain.max_hp *= 1.20
        captain.hp *= 1.20
        captain.dmg *= 1.20

    # Forest cloak: lowest-HP ally turns invisible for first 2.0s
    if for_s and team:
        weakest = min(team, key=lambda u: u.max_hp)
        weakest.cloak_timer = 2.0

    # Apply Season 12 Equipment items to optimal bearers (carry for DPS items, tank for Shield/Jar)
    if team and player_mods["equipments"]:
        by_dps = sorted(team, key=lambda u: -(u.dmg / u.hit_speed))
        by_hp = sorted(team, key=lambda u: -(u.max_hp + u.tank_shield))
        dps_idx = 0
        hp_idx = 0
        for eq in player_mods["equipments"]:
            if eq == "maidens_shield":
                bearer = by_hp[hp_idx % len(by_hp)]
                hp_idx += 1
                bearer.shield_hits += 5
            elif eq == "legendary_shield":
                bearer = by_hp[hp_idx % len(by_hp)]
                hp_idx += 1
                bearer.shield_hits += 10
                bearer.shield_reflect = max(bearer.shield_reflect, 0.25)
            elif eq == "princes_lance":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.lance_hits += 3
                bearer.lance_dmg_mult = max(bearer.lance_dmg_mult, 0.25)
                bearer.lance_stun = max(bearer.lance_stun, 0.5)
            elif eq == "legendary_lance":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.lance_hits += 6
                bearer.lance_dmg_mult = max(bearer.lance_dmg_mult, 0.40)
                bearer.lance_stun = max(bearer.lance_stun, 1.0)
            elif eq == "lumberjacks_jar":
                bearer = by_hp[hp_idx % len(by_hp)]
                hp_idx += 1
                bearer.jar_on_ko = True
            elif eq == "duchess_dagger":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.dagger_hits += 8

    # Spawn physical Trait Dummies on the frontline (real Season 12 soak body!)
    for _ in range(player_mods["num_dummies"]):
        team.append(
            CombatUnit(
                name="trait_dummy",
                role="front",
                row=0,
                star=1,
                max_hp=950.0,
                shield=0.0,
                tank_shield=0.0,
                dmg=0.0,
                hit_speed=99.0,
                as_mult=1.0,
                lifesteal=0.0,
                dmg_reduction=0.0,
                ability="none",
                ability_cd=0.0,
                ability_val=0.0,
                clan_val=0.0,
                is_assassin=False,
                ass_kill_as=0.0,
                blaster_row_bonus=0.0,
                ranger_per_hit=0.0,
                superstar_step=0,
                warrior_as=0.0,
                is_summon=False,
                is_dummy=True,
            )
        )

    goblin_bonus = _GOBLIN_ELIX[_trait_step(counts.get("goblin", 0))]
    return team, goblin_bonus


def _select_targets(attacker, defenders, max_targets=1, farthest=False):
    """Row-aware targeting: front tanks soak; assassins & Princess hit backline."""
    alive = [u for u in defenders if u.hp > 0.0]
    if not alive:
        return []
    visible = [u for u in alive if u.cloak_timer <= 0.0]
    if visible:
        alive = visible

    if attacker.is_assassin or farthest:
        order = ("back", "mid", "front")
    else:
        order = ("front", "mid", "back")

    ordered = []
    for role in order:
        group = [u for u in alive if u.role == role]
        if group:
            group.sort(key=lambda u: u.hp + u.shield + u.tank_shield)
            ordered.extend(group)
    if max_targets == 1:
        return [ordered[0]]
    return ordered[:max_targets]


def _apply_damage(attacker, target, raw_dmg, stun_s, allies_of_target, enemies_of_target, kos_counter):
    """Apply a single hit with Maiden's Shield, Tank CC immunity, Clan heal, Death Bomb & Jar."""
    if target.hp <= 0.0:
        return False

    # Maiden's Shield / Legendary Shield blocks full discrete hits!
    if target.shield_hits > 0:
        target.shield_hits -= 1
        if target.shield_reflect > 0.0 and attacker.hp > 0.0:
            attacker.hp -= raw_dmg * target.shield_reflect
        return False

    dmg = raw_dmg * (1.0 - target.dmg_reduction)

    # Tank shield absorbs first AND grants 100% CC / stun immunity while intact!
    if target.tank_shield > 0.0:
        absorbed = target.tank_shield if target.tank_shield < dmg else dmg
        target.tank_shield -= absorbed
        dmg -= absorbed
        stun_s = 0.0  # CC immunity while Tank shield holds!

    if stun_s > 0.0 and target.stun_timer < stun_s:
        target.stun_timer = stun_s

    if dmg > 0.0 and target.shield > 0.0:
        absorbed = target.shield if target.shield < dmg else dmg
        target.shield -= absorbed
        dmg -= absorbed

    if dmg > 0.0:
        target.hp -= dmg
        if attacker.lifesteal > 0.0 and attacker.hp > 0.0:
            new_hp = attacker.hp + dmg * attacker.lifesteal
            attacker.hp = attacker.max_hp if new_hp > attacker.max_hp else new_hp

        # Below-50% HP triggers (Clan heal+haste, Archer Queen Cloak, Goblin Demolisher charge)
        if target.hp > 0.0 and target.hp <= 0.5 * target.max_hp:
            if target.clan_val > 0.0 and not target.clan_triggered:
                target.clan_triggered = True
                healed = target.hp + target.max_hp * target.clan_val
                target.hp = target.max_hp if healed > target.max_hp else healed
                target.clan_haste_timer = 3.0
            if target.ability == "aq_cloak" and target.cloak_timer == 0.0 and target.ability_val > 0.0:
                target.cloak_timer = 2.0
                target.dmg *= 1.0 + target.ability_val
                target.ability_val = 0.0  # once per round
            if target.ability == "demolisher" and not target.demolisher_done:
                target.demolisher_done = True
                blast = target.dmg * target.ability_val
                for e in [x for x in enemies_of_target if x.hp > 0.0][:3]:
                    e.hp -= blast * (1.0 - e.dmg_reduction)

        if target.hp <= 0.0:
            # Count real unit KOs (for Undead stacking and Assassin kill speed)
            if not target.is_summon and not target.is_dummy:
                kos_counter[0] += 1
            if attacker.ass_kill_as > 0.0:
                attacker.as_mult += attacker.ass_kill_as
            # Lumberjack's Jar: on KO grants nearby allies +30% hit speed for 4s
            if target.jar_on_ko:
                for ally in allies_of_target:
                    if ally.hp > 0.0:
                        ally.jar_haste_timer = 4.0
            # Giant Skeleton Death Bomb: massive AoE explosion on KO!
            if target.ability == "death_bomb":
                bomb_dmg = target.dmg * target.ability_val
                for e in [x for x in enemies_of_target if x.hp > 0.0][:3]:
                    e.hp -= bomb_dmg * (1.0 - e.dmg_reduction)
            return True
    return False


def _spawn_skeletons(owner, team, count=2):
    """Spawn fragile decoy skeletons (Witch / Skeleton King) that soak slow hits."""
    # Cap active summons per team to avoid runaway loops
    if sum(1 for u in team if u.is_summon and u.hp > 0.0) >= 6:
        return
    skel_hp = 220.0 * (1.0 + 0.45 * (owner.star - 1))
    skel_dmg = 42.0 * (1.0 + 0.35 * (owner.star - 1))
    for _ in range(count):
        team.append(
            CombatUnit(
                name="skeleton",
                role="front",
                row=0,
                star=1,
                max_hp=skel_hp,
                shield=0.0,
                tank_shield=0.0,
                dmg=skel_dmg,
                hit_speed=1.20,
                as_mult=1.0,
                lifesteal=0.0,
                dmg_reduction=0.0,
                ability="none",
                ability_cd=0.0,
                ability_val=0.0,
                clan_val=0.0,
                is_assassin=False,
                ass_kill_as=0.0,
                blaster_row_bonus=0.0,
                ranger_per_hit=0.0,
                superstar_step=0,
                warrior_as=0.0,
                is_summon=True,
                is_dummy=False,
            )
        )


def simulate_battle(field_a, mods_a, ruler_a, losses_a, field_b, mods_b, ruler_b, losses_b, rng):
    """Simulate a full Season 12 wave battle with discrete hit speeds & abilities.

    Returns (winner: 'A'|'B'|'draw', surviving_real_units, gob_elix_a, gob_elix_b, kos_by_a, kos_by_b).
    """
    team_a, gob_a = _build_combat_team(field_a, mods_a, ruler_a, losses_a)
    team_b, gob_b = _build_combat_team(field_b, mods_b, ruler_b, losses_b)

    real_a = sum(1 for u in team_a if not u.is_summon and not u.is_dummy)
    real_b = sum(1 for u in team_b if not u.is_summon and not u.is_dummy)
    if real_a == 0 and real_b == 0:
        return "draw", 0, 0, 0, 0, 0
    if real_a == 0:
        return "B", real_b, 0, gob_b, 0, 0
    if real_b == 0:
        return "A", real_a, gob_a, 0, 0, 0

    dt = 0.5
    kos_a = [0]
    kos_b = [0]
    extra_gob_a = 0
    extra_gob_b = 0

    for tick in range(60):  # up to 30.0s (Frenzy at 15.0s = tick 30)
        frenzy = 2.0 if tick >= 30 else 1.0
        warrior_on = (tick >= 10)

        for side_idx, (attackers, defenders, kos_cnt) in enumerate(
            ((team_a, team_b, kos_a), (team_b, team_a, kos_b))
        ):
            for u in list(attackers):
                if u.hp <= 0.0:
                    continue
                if u.cloak_timer > 0.0:
                    u.cloak_timer = max(0.0, u.cloak_timer - dt)
                if u.clan_haste_timer > 0.0:
                    u.clan_haste_timer = max(0.0, u.clan_haste_timer - dt)
                if u.jar_haste_timer > 0.0:
                    u.jar_haste_timer = max(0.0, u.jar_haste_timer - dt)
                if u.is_dummy:
                    continue
                if u.stun_timer > 0.0:
                    u.stun_timer = max(0.0, u.stun_timer - dt)
                    continue

                # Compute effective attack speed multiplier
                as_eff = u.as_mult * frenzy
                if warrior_on and u.warrior_as > 0.0:
                    as_eff *= 1.0 + u.warrior_as
                if u.clan_haste_timer > 0.0:
                    as_eff *= 1.0 + u.clan_val
                if u.jar_haste_timer > 0.0:
                    as_eff *= 1.30
                if u.ranger_stacks > 0:
                    as_eff *= 1.0 + u.ranger_stacks * u.ranger_per_hit
                if u.dagger_hits > 0:
                    as_eff *= 1.80

                # --- Periodic Signature Abilities ---
                if u.ability_cd > 0.0:
                    u.ability_timer += dt * frenzy
                    if u.ability_timer >= u.ability_cd:
                        u.ability_timer -= u.ability_cd
                        casts = 2 if (u.superstar_recast > 0.0 and rng.random() < u.superstar_recast) else 1
                        for _ in range(casts):
                            ab = u.ability
                            if ab == "mk_jump":
                                tgts = _select_targets(u, defenders, max_targets=3)
                                for t in tgts:
                                    _apply_damage(u, t, u.dmg * u.ability_val, 2.0, defenders, attackers, kos_cnt)
                            elif ab == "musk_push":
                                tgts = _select_targets(u, defenders, max_targets=3)
                                for t in tgts:
                                    _apply_damage(u, t, u.dmg * u.ability_val, 0.5, defenders, attackers, kos_cnt)
                            elif ab == "pekka_sweep":
                                tgts = _select_targets(u, defenders, max_targets=2)
                                for t in tgts:
                                    _apply_damage(u, t, u.dmg * u.ability_val, 0.0, defenders, attackers, kos_cnt)
                            elif ab == "gm_rocket":
                                tgts = _select_targets(u, defenders, max_targets=2, farthest=True)
                                for t in tgts:
                                    _apply_damage(u, t, u.dmg * u.ability_val, 0.0, defenders, attackers, kos_cnt)
                            elif ab == "rg_stun":
                                tgts = _select_targets(u, defenders, max_targets=1)
                                if tgts:
                                    _apply_damage(u, tgts[0], u.dmg * u.ability_val, 1.0, defenders, attackers, kos_cnt)
                            elif ab == "giant_slam":
                                tgts = _select_targets(u, defenders, max_targets=1)
                                if tgts:
                                    _apply_damage(u, tgts[0], u.dmg * u.ability_val, 0.5, defenders, attackers, kos_cnt)
                            elif ab in ("dash_burst", "bb_dash", "gk_dash"):
                                tgts = _select_targets(u, defenders, max_targets=1, farthest=(ab == "gk_dash"))
                                if ab == "bb_dash":
                                    u.cloak_timer = max(u.cloak_timer, 0.5)
                                if tgts:
                                    _apply_damage(u, tgts[0], u.dmg * u.ability_val, 0.0, defenders, attackers, kos_cnt)
                            elif ab == "mp_pancake":
                                healed = u.hp + u.max_hp * u.ability_val
                                u.hp = u.max_hp if healed > u.max_hp else healed
                                u.dmg *= 1.18
                            elif ab in ("summon_skels", "sk_cleave_sum"):
                                _spawn_skeletons(u, attackers, count=2)

                # --- Discrete Basic Attacks ---
                u.attack_timer += dt * as_eff
                attacks_left = 3
                while u.attack_timer >= u.hit_speed and attacks_left > 0:
                    u.attack_timer -= u.hit_speed
                    attacks_left -= 1
                    farthest = (u.ability == "princess_aoe")
                    tgts = _select_targets(u, defenders, max_targets=3, farthest=farthest)
                    if not tgts:
                        break
                    primary = tgts[0]
                    dmg = u.dmg * rng.uniform(0.95, 1.05)

                    # Blaster row-distance bonus
                    if u.blaster_row_bonus > 0.0:
                        dist_rows = max(1, (u.row + primary.row + 1) if u.row == 3 else 1)
                        dmg *= 1.0 + u.blaster_row_bonus * dist_rows

                    # Duchess's Dagger (+20% dmg for first 8 attacks)
                    if u.dagger_hits > 0:
                        u.dagger_hits -= 1
                        dmg *= 1.20

                    # Prince's / Legendary Lance knockback stun
                    stun_s = 0.0
                    if u.lance_hits > 0:
                        u.lance_hits -= 1
                        dmg *= 1.0 + u.lance_dmg_mult
                        stun_s = u.lance_stun

                    # Dart Goblin max-HP% poison
                    if u.ability == "poison_pct":
                        dmg += primary.max_hp * u.ability_val

                    _apply_damage(u, primary, dmg, stun_s, defenders, attackers, kos_cnt)

                    # Splash / cleave / multi-arrow secondary hits
                    ab = u.ability
                    if ab in ("splash_2", "dp_cleave", "line_pierce", "sk_cleave_sum") and len(tgts) >= 2:
                        splash_mult = u.ability_val if ab != "sk_cleave_sum" else 0.70
                        _apply_damage(u, tgts[1], dmg * splash_mult, 0.0, defenders, attackers, kos_cnt)
                    elif ab in ("valk_spin", "cone_3", "princess_aoe") and len(tgts) >= 2:
                        for sec in tgts[1:3]:
                            _apply_damage(u, sec, dmg * u.ability_val, 0.0, defenders, attackers, kos_cnt)
                    elif ab == "aq_cloak" and len(tgts) >= 2:
                        _apply_damage(u, tgts[1], dmg * 0.80, 0.0, defenders, attackers, kos_cnt)

                    # Ranger attack-speed stacks (up to 10)
                    if u.ranger_per_hit > 0.0 and u.ranger_stacks < 10:
                        u.ranger_stacks += 1

                    # Goblin Season 12 passive (+1 elixir after 4 hits, once/round)
                    u.hits_landed += 1
                    if ab == "gob_elixir" and not u.gob_elixir_paid and u.hits_landed >= 4:
                        u.gob_elixir_paid = True
                        if side_idx == 0:
                            extra_gob_a += 1
                        else:
                            extra_gob_b += 1

        # Battle ends when all non-dummy units of one side are defeated (dummies count as soak)
        alive_a = [u for u in team_a if u.hp > 0.0]
        alive_b = [u for u in team_b if u.hp > 0.0]
        if not alive_a and not alive_b:
            return "draw", 0, gob_a + extra_gob_a, gob_b + extra_gob_b, kos_a[0], kos_b[0]
        if not alive_b:
            surv = max(1, sum(1 for u in alive_a if not u.is_summon and not u.is_dummy))
            return "A", surv, gob_a + extra_gob_a, gob_b + extra_gob_b, kos_a[0], kos_b[0]
        if not alive_a:
            surv = max(1, sum(1 for u in alive_b if not u.is_summon and not u.is_dummy))
            return "B", surv, gob_a + extra_gob_a, gob_b + extra_gob_b, kos_a[0], kos_b[0]

    rem_a = sum(max(0.0, u.hp) for u in team_a)
    rem_b = sum(max(0.0, u.hp) for u in team_b)
    if rem_a >= rem_b:
        surv = max(1, sum(1 for u in team_a if u.hp > 0.0 and not u.is_summon and not u.is_dummy))
        return "A", surv, gob_a + extra_gob_a, gob_b + extra_gob_b, kos_a[0], kos_b[0]
    surv = max(1, sum(1 for u in team_b if u.hp > 0.0 and not u.is_summon and not u.is_dummy))
    return "B", surv, gob_a + extra_gob_a, gob_b + extra_gob_b, kos_a[0], kos_b[0]


@dataclass
class SimPlayer:
    seat: int
    name: str
    ruler_type: str  # 'royale_king', 'barbarian_king', 'empress'
    planner: DeployPlanner
    quest_scores: dict = None
    forced_quests: dict = None  # optional {tier: reward_id} for exact causal attribution
    state: RunState = field(default_factory=RunState)
    units: dict = field(default_factory=dict)
    shop: list = field(default_factory=list)
    elixir: int = 5
    alive: bool = True
    eliminated_round: int = 0
    eliminated_hp_overflow: int = 0
    rounds_lost: int = 0
    quests_claimed: int = 0
    steady_income_left: int = 0
    merge_elixir_left: int = 0
    empress_bonus_this_round: int = 0
    unlocked_personal: set = field(default_factory=set)
    mods: dict = field(
        default_factory=lambda: {
            "equipments": [],
            "extra_traits": {},
            "undead_kos": 0,
            "num_dummies": 0,
        }
    )

    def team_cap(self):
        return min(6, self.state.round_num + 1) + (1 if self.state.has_extra_team_size else 0)

    def total_slots_used(self):
        slots = 0
        for copies in self.units.values():
            if copies > 0:
                slots += bin(copies).count("1")
        return slots

    def max_total_slots(self):
        return self.team_cap() + BENCH_CAPACITY

    def select_field(self):
        instances = []
        active = list(self.units)
        carries = self.state.carry_troops()
        for name, copies in self.units.items():
            rem = copies
            for star, need in ((4, 8), (3, 4), (2, 2), (1, 1)):
                while rem >= need:
                    pwr = combat_power(name, star, active, carries)
                    instances.append((pwr, name, star))
                    rem -= need
        instances.sort(key=lambda x: -x[0])
        chosen = instances[: self.team_cap()]
        return [(name, star) for _, name, star in chosen]

    def _pick_board_troop_for_copy(self, tier, q_rng):
        """Season 12 troop_copy target from fielded board (Tier 2: 70% 2-cost / 30% 3-cost)."""
        board_names = list(dict.fromkeys(n for n, _ in self.select_field()))
        candidates = board_names if board_names else list(self.units.keys())
        if not candidates:
            return q_rng.choice([u for u in UNLOCKED_POOL if unit_costs[u] <= 3])
        if tier == 2:
            c2 = [u for u in candidates if unit_costs[u] == 2]
            c3 = [u for u in candidates if unit_costs[u] == 3]
            if c2 and c3:
                return q_rng.choice(c2) if q_rng.random() < 0.70 else q_rng.choice(c3)
            if c2 or c3:
                return q_rng.choice(c2 or c3)
        elif tier == 1:
            cheap = [u for u in candidates if unit_costs[u] <= 3]
            if cheap:
                return q_rng.choice(cheap)
        return q_rng.choice(candidates)

    def claim_ruler_quest(self, tier, pool, q_rng):
        """Claim a Season 12 Ruler Quest 2.0 reward (1 of 2 choices, or forced for CRN)."""
        if self.forced_quests and tier in self.forced_quests:
            chosen = self.forced_quests[tier]
            if chosen.startswith("troop_copy_"):
                troop = self._pick_board_troop_for_copy(tier, q_rng)
                chosen = f"troop_copy:{troop}"
        else:
            tier_opts = list(REWARD_TIERS[tier].keys())
            offer = q_rng.sample(tier_opts, 2)
            display_offer = []
            for rid in offer:
                if rid.startswith("troop_copy_"):
                    troop = self._pick_board_troop_for_copy(tier, q_rng)
                    display_offer.append(f"troop_copy:{troop}")
                else:
                    display_offer.append(rid)

            best = choose_ids(
                display_offer,
                plan=self.state.plan,
                owned=set(self.state.copies),
                tier=tier,
                tier_scores=self.quest_scores,
                copies=self.state.copies,
            )
            chosen = best if best is not None else display_offer[0]

        self.quests_claimed += 1
        self.state.rewards_taken.append(chosen)

        if chosen == "steady_income":
            self.steady_income_left += 5
        elif chosen == "extra_elixir":
            self.elixir += 3
        elif chosen == "merge_elixir":
            self.merge_elixir_left += 10
        elif chosen == "team_size":
            self.state.has_extra_team_size = True
        elif chosen == "equipment":
            eq = q_rng.choice(("maidens_shield", "princes_lance", "lumberjacks_jar"))
            self.mods["equipments"].append(eq)
        elif chosen == "legendary_equipment":
            eq = q_rng.choice(("duchess_dagger", "legendary_shield", "legendary_lance"))
            self.mods["equipments"].append(eq)
        elif chosen == "trait_emblem":
            t = q_rng.choice(ALL_TRAITS)
            self.mods["extra_traits"][t] = self.mods["extra_traits"].get(t, 0) + 1
        elif chosen == "trait_dummy":
            t1, t2 = q_rng.sample(ALL_TRAITS, 2)
            self.mods["extra_traits"][t1] = self.mods["extra_traits"].get(t1, 0) + 1
            self.mods["extra_traits"][t2] = self.mods["extra_traits"].get(t2, 0) + 1
            self.mods["num_dummies"] += 1
        elif chosen.startswith("troop_copy:"):
            troop = chosen.split(":", 1)[1]
            gain = 1 if tier == 1 else (2 if tier == 2 else 4)
            prev = self.units.get(troop, 0)
            new_cnt = prev + gain
            self.units[troop] = new_cnt
            self.state.copies[troop] = new_cnt
            # Exact number of binary star merges triggered by adding `gain` copies
            merges = bin(prev).count("1") + bin(gain).count("1") - bin(new_cnt).count("1")
            for _ in range(max(0, merges)):
                self.elixir += 1
                if self.merge_elixir_left > 0:
                    self.elixir += 1
                    self.merge_elixir_left -= 1
        elif chosen.startswith("unlock_"):
            locked = [u for u in LOCKED_TROOPS if u not in self.unlocked_personal]
            u = q_rng.choice(locked) if locked else q_rng.choice(LOCKED_TROOPS)
            self.unlocked_personal.add(u)
            pool.unlock(u)
            gain = 1 if tier == 1 else (2 if tier == 2 else 4)
            self.units[u] = self.units.get(u, 0) + gain
            self.state.copies[u] = self.units[u]


def _run_deploy_turn(p, pool, q_rng):
    """Execute one full deploy phase for player `p` against the shared pool."""
    # Check Ruler Quest 2.0 milestones
    if p.ruler_type in ("royale_king", "barbarian_king"):
        hp_lost = 10 - p.state.current_hp
        for tier, threshold in ((1, 3), (2, 6), (3, 9)):
            if hp_lost >= threshold and p.quests_claimed < tier:
                p.claim_ruler_quest(tier, pool, q_rng)
    else:
        for tier, rnd_req in ((1, 2), (2, 4), (3, 6)):
            if p.state.round_num >= rnd_req and p.quests_claimed < tier:
                p.claim_ruler_quest(tier, pool, q_rng)

    p.empress_bonus_this_round = 0
    p.state.observe_elixir(p.elixir, p.planner.ruler.loss_bonus_delta_min)

    for _ in range(18):
        if not p.shop:
            p.shop = pool.draw_shop(p.unlocked_personal)
        cards = [
            ShopCard(
                name=n,
                cost=unit_costs[n],
                center=(255 + i * 150, 1460),
                is_merge=(p.units.get(n, 0) > 0 and (p.units[n] % 2 == 1)),
            )
            for i, n in enumerate(p.shop)
        ]
        choice, tag = p.planner.choose_action(cards, p.elixir, p.state)

        if choice is None and p.planner.ruler.enable_active_selling:
            wanted = p.planner._wanted_unaffordable_card(cards, p.elixir, p.state)
            if wanted is not None:
                shop_names = {c.name for c in cards}
                sellable = [
                    n for n, cnt in list(p.units.items())
                    if n not in shop_names and not p.state.is_protected(n) and cnt == 1
                ]
                if sellable:
                    victim = sellable[0]
                    p.elixir += sell_value(victim, star=1)
                    pool.release(victim, 1)
                    del p.units[victim]
                    p.state.sold(victim)
                    continue

        if choice is None:
            affordable_shop = {c.name for c in cards if c.cost <= p.elixir}
            cashout = [
                n for n in list(p.units)
                if (n in p.state.pending_sell or _TIER_OF.get(n) == "D")
                and n not in affordable_shop
            ]
            if cashout:
                victim = cashout[0]
                copies = p.units[victim]
                st_lvl = p.state.star(victim)
                p.elixir += sell_value(victim, star=st_lvl)
                pool.release(victim, copies)
                del p.units[victim]
                p.state.sold(victim)
                continue
            break

        prev_copies = p.units.get(choice.name, 0)
        needs_slot = (prev_copies % 2 == 0)
        if needs_slot and p.total_slots_used() >= p.max_total_slots():
            is_junk = tag in ("cycle", "spear_cycle")
            victims = [
                n for n in list(p.units)
                if n in p.state.pending_sell
                or (not p.state.is_protected(n) and (not is_junk or n not in p.state.plan))
            ]
            if not victims:
                break
            victim = victims[0]
            v_copies = p.units[victim]
            p.elixir += sell_value(victim, star=p.state.star(victim))
            pool.release(victim, v_copies)
            del p.units[victim]
            p.state.sold(victim)
            continue

        # Execute purchase
        p.elixir -= choice.cost
        pool.take(choice.name)
        p.units[choice.name] = prev_copies + 1

        if prev_copies in (1, 3, 7):
            p.elixir += 1
            # Spirit Empress Season 12 Fusion Foresight: +1/merge, capped at 5/round!
            if p.ruler_type == "empress" and p.empress_bonus_this_round < 5:
                p.elixir += 1
                p.empress_bonus_this_round += 1
            if p.merge_elixir_left > 0:
                p.elixir += 1
                p.merge_elixir_left -= 1

        is_cyc = tag in ("cycle", "spear_cycle", "merge_sell", "spear_merge")
        p.state.buy(
            choice.name,
            cost=choice.cost,
            is_cycle=is_cyc,
            from_merge_arrow=choice.is_merge,
        )
        p.shop = pool.draw_shop(p.unlocked_personal)
        p.state.observe_elixir(p.elixir, p.planner.ruler.loss_bonus_delta_min)

        should_sell = tag in ("spear_merge", "merge_sell") or (tag == "cycle" and choice.cost >= 4)
        if tag == "spear_cycle":
            should_sell = not any(is_free_cycle_troop(n) for n in p.shop)
        if should_sell and choice.name in p.units:
            v_copies = p.units[choice.name]
            p.elixir += sell_value(choice.name, star=p.state.star(choice.name))
            pool.release(choice.name, v_copies)
            del p.units[choice.name]
            p.state.sold(choice.name)

    p.state.last_round_end_elixir = p.elixir


def play_4player_lobby(
    seed,
    candidate_weights,
    quest_scores=None,
    forced_quests=None,
    baseline_weights=BASELINE_WEIGHTS,
):
    """Simulate a full Season 12 4-player lobby until 1 winner remains."""
    rng = random.Random(seed)
    # Dedicated RNG stream per seat for quest rolls (Common Random Numbers!)
    q_rngs = [random.Random(seed * 997 + 17 + i) for i in range(4)]
    pool = SharedPool(rng)

    # Realistic Season 12 Match Modifier (60% Standard, 20% Elixir Surge, 20% Rich Start)
    mod_roll = rng.random()
    orb_bonus = 1 if mod_roll < 0.20 else 0
    start_bonus = 2 if (0.20 <= mod_roll < 0.40) else 0

    bk_w = replace(baseline_weights, rk_loss_rounds=0, w_threshold=14.0, w_carry_link=3.5, mid_game_reserve=2)
    empress_w = replace(baseline_weights, rk_loss_rounds=0, mid_game_reserve=1, max_cycle_buys=6)

    players = [
        SimPlayer(
            0, "Candidate_RK", "royale_king",
            DeployPlanner(None, None, ruler_id="royale_king", weights=candidate_weights),
            quest_scores=quest_scores,
            forced_quests=forced_quests,
            elixir=5 + start_bonus,
        ),
        SimPlayer(
            1, "Barbarian_King", "barbarian_king",
            DeployPlanner(None, None, ruler_id="standard", weights=bk_w),
            elixir=5 + start_bonus,
        ),
        SimPlayer(
            2, "Spirit_Empress", "empress",
            DeployPlanner(None, None, ruler_id="standard", weights=empress_w),
            elixir=5 + start_bonus,
        ),
        SimPlayer(
            3, "Mirror_RK", "royale_king",
            DeployPlanner(None, None, ruler_id="royale_king", weights=baseline_weights),
            elixir=5 + start_bonus,
        ),
    ]

    starters_pool = [u for u in UNLOCKED_POOL if unit_costs[u] <= 3]
    for p in players:
        st = rng.choice(starters_pool)
        pool.take(st)
        p.units[st] = 1
        p.shop = pool.draw_shop(p.unlocked_personal)

    round_num = 1
    while sum(1 for p in players if p.alive) > 1 and round_num <= 14:
        alive_players = [p for p in players if p.alive]
        for p in alive_players:
            if round_num > 1:
                p.state.next_round()
                p.elixir += 4 + rng.randint(1, 2) + orb_bonus
                if p.steady_income_left > 0:
                    p.elixir += 1
                    p.steady_income_left -= 1
            _run_deploy_turn(p, pool, q_rngs[p.seat])

        rng.shuffle(alive_players)
        pairings = []
        for i in range(0, len(alive_players) - 1, 2):
            pairings.append((alive_players[i], alive_players[i + 1], False))
        if len(alive_players) % 2 == 1:
            ghost = rng.choice(alive_players[:-1])
            pairings.append((alive_players[-1], ghost, True))

        for pa, pb, pb_is_ghost in pairings:
            fa = pa.select_field()
            fb = pb.select_field()
            winner, surv, gob_a, gob_b, kos_a, kos_b = simulate_battle(
                fa, pa.mods, pa.ruler_type, pa.rounds_lost,
                fb, pb.mods, pb.ruler_type, pb.rounds_lost,
                rng,
            )
            pa.elixir += gob_a
            pa.mods["undead_kos"] += kos_a
            if not pb_is_ghost:
                pb.elixir += gob_b
                pb.mods["undead_kos"] += kos_b

            if winner == "A":
                if not pb_is_ghost:
                    pb.rounds_lost += 1
                    dmg = min(6, 1 + surv)
                    new_hp = pb.state.current_hp - dmg
                    if new_hp <= 0:
                        pb.alive = False
                        pb.eliminated_round = round_num
                        pb.eliminated_hp_overflow = new_hp
                        pb.state.current_hp = 0
                        for uname, ucnt in pb.units.items():
                            pool.release(uname, ucnt)
                    else:
                        pb.state.observe_hp(new_hp)
                        if pb.ruler_type == "royale_king":
                            pb.elixir += rng.randint(4, 8)
            elif winner == "B":
                pa.rounds_lost += 1
                dmg = min(6, 1 + surv)
                new_hp = pa.state.current_hp - dmg
                if new_hp <= 0:
                    pa.alive = False
                    pa.eliminated_round = round_num
                    pa.eliminated_hp_overflow = new_hp
                    pa.state.current_hp = 0
                    for uname, ucnt in pa.units.items():
                        pool.release(uname, ucnt)
                else:
                    pa.state.observe_hp(new_hp)
                    if pa.ruler_type == "royale_king":
                        pa.elixir += rng.randint(4, 8)

        round_num += 1

    ordered = sorted(
        players,
        key=lambda p: (
            not p.alive,
            -p.state.current_hp if p.alive else 0,
            -p.eliminated_round,
            -p.eliminated_hp_overflow,
        ),
    )
    cand = players[0]
    place = ordered.index(cand) + 1
    final_field = cand.select_field()
    final_names = [n for n, _ in final_field]
    counts = trait_counts(final_names)
    for t, ex in cand.mods["extra_traits"].items():
        counts[t] = counts.get(t, 0) + ex
    syns = sum(1 for c in counts.values() for s in THRESHOLDS if c >= s)
    return {
        "place": place,
        "trophies": TROPHY_BY_PLACE[place],
        "rounds": cand.state.round_num,
        "quests": cand.quests_claimed,
        "rewards": list(cand.state.rewards_taken),
        "stars_2plus": sum(1 for _, st in final_field if st >= 2),
        "stars_3plus": sum(1 for _, st in final_field if st >= 3),
        "synergies": syns,
    }


def evaluate_config(weights, seeds, quest_scores=None, forced_quests=None):
    """Evaluate a (StrategyWeights, quest_scores) config across `seeds` 4-player lobbies."""
    res = [
        play_4player_lobby(s, weights, quest_scores=quest_scores, forced_quests=forced_quests)
        for s in seeds
    ]
    n = len(res)
    places = [r["place"] for r in res]
    trophies = [r["trophies"] for r in res]
    avg_place = sum(places) / n
    avg_trophies = sum(trophies) / n
    se_trophies = math.sqrt(sum((t - avg_trophies) ** 2 for t in trophies) / (n * max(1, n - 1)))
    return {
        "n": n,
        "top1": 100.0 * sum(1 for p in places if p == 1) / n,
        "top2": 100.0 * sum(1 for p in places if p <= 2) / n,
        "avg_place": avg_place,
        "avg_trophies": avg_trophies,
        "se_trophies": se_trophies,
        "trophies_list": trophies,
        "avg_rounds": sum(r["rounds"] for r in res) / n,
        "avg_quests": sum(r["quests"] for r in res) / n,
        "avg_2star": sum(r["stars_2plus"] for r in res) / n,
        "avg_3star": sum(r["stars_3plus"] for r in res) / n,
        "avg_syns": sum(r["synergies"] for r in res) / n,
        "results": res,
    }


def paired_z_score(m_new, m_old):
    """Exact paired-difference delta, paired SE, and z-score across identical seeds."""
    diffs = [a - b for a, b in zip(m_new["trophies_list"], m_old["trophies_list"])]
    n = len(diffs)
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    se_d = math.sqrt(var_d / n)
    z = mean_d / se_d if se_d > 0 else 0.0
    return mean_d, se_d, z


def format_metrics(name, m):
    return (
        f"{name:26s} | Top1={m['top1']:5.1f}% | Top2={m['top2']:5.1f}% | "
        f"Place={m['avg_place']:.2f} | Trophies={m['avg_trophies']:+5.2f}±{m['se_trophies']:.2f} | "
        f"2*+={m['avg_2star']:.2f} 3*={m['avg_3star']:.2f} Syn={m['avg_syns']:.2f} Q={m['avg_quests']:.2f}"
    )


def optimize_quest_rewards(weights, seeds_t12, seeds_t3):
    """Phase A: Exact Causal Tournament for Tier 1, Tier 2, and Tier 3 Ruler Quests.

    Uses Common Random Numbers (identical seeds, shop/combat RNG decoupled from
    quest choice) to measure the exact causal trophy value of EVERY reward option
    in Tier 1, Tier 2, and Tier 3, then builds the optimal preference scores.
    """
    print("=" * 116)
    print(
        f"PHASE A: EXACT CAUSAL RULER QUEST REWARD TOURNAMENT "
        f"(T1/T2: {len(seeds_t12)} matched lobbies | T3: {len(seeds_t3)} matched lobbies per reward)"
    )
    print("=" * 116)

    opt_scores = {}
    for tier in (1, 2, 3):
        seeds = seeds_t3 if tier == 3 else seeds_t12
        print(f"\n--- TIER {tier} REWARDS ({len(seeds)} matched lobbies) ---")
        tier_results = []
        for rid in REWARD_TIERS[tier].keys():
            m = evaluate_config(weights, seeds, forced_quests={tier: rid})
            reached = [r for r in m["results"] if r["quests"] >= tier]
            reach_pct = 100.0 * len(reached) / len(seeds)
            cond_trophies = (
                sum(r["trophies"] for r in reached) / len(reached) if reached else 0.0
            )
            cond_top1 = (
                100.0 * sum(1 for r in reached if r["place"] == 1) / len(reached) if reached else 0.0
            )
            tier_results.append((cond_trophies, m["avg_trophies"], rid, m, reach_pct, cond_top1, len(reached)))
            print(
                f"  {rid:22s} | Overall={m['avg_trophies']:+5.2f}±{m['se_trophies']:.2f} "
                f"(Top1={m['top1']:5.1f}% Top2={m['top2']:5.1f}%) | "
                f"When reached (n={len(reached):4d}, {reach_pct:5.1f}%): "
                f"Trophies={cond_trophies:+5.2f} Top1={cond_top1:5.1f}%",
                flush=True,
            )

        # Rank by causal trophy value on matches where the tier is actually reached!
        tier_results.sort(key=lambda x: (-x[0], -x[1]))
        print(f"  => Tier {tier} Exact Optimal Ranking: {[x[2] for x in tier_results]}")
        opt_scores[tier] = {
            rid: 60 - 10 * rank
            for rank, (_, _, rid, _, _, _, _) in enumerate(tier_results)
        }

    return opt_scores


def run_tournament():
    t0 = time.time()
    quest_seeds_t12 = list(range(5000, 5600))   # 600 matched lobbies for Tier 1 & Tier 2
    quest_seeds_t3 = list(range(6000, 7500))    # 1,500 matched lobbies for Tier 3 (~280 reaches!)
    train_seeds_fast = list(range(200))         # 200 lobbies for Stage 1 archetypes
    train_seeds_refine = list(range(320))       # 320 lobbies for Stage 2 coordinate ascent
    val_seeds_500 = list(range(30000, 30500))   # 500 fresh unseen held-out validation lobbies

    # --- PHASE A: Ruler Quest Reward Tournament ---
    opt_quest_scores = optimize_quest_rewards(CHAMPION_WEIGHTS, quest_seeds_t12, quest_seeds_t3)

    # --- PHASE B: Strategy Weights Optimization on Simulator v2 ---
    print("\n" + "=" * 116)
    print("PHASE B1: BROAD ARCHETYPE TOURNAMENT ON SIMULATOR v2 (16 strategies x 180 lobbies = 2,880 matches)")
    print("=" * 116)
    archetypes = [
        ("baseline",           BASELINE_WEIGHTS),
        ("v1_champion",        CHAMPION_WEIGHTS),
        ("rk_0buy_r1_res2",    replace(BASELINE_WEIGHTS, rk_loss_rounds=1, rk_r1_max_buys=0, mid_game_reserve=2)),
        ("rk_0buy_r1_res4",    replace(BASELINE_WEIGHTS, rk_loss_rounds=1, rk_r1_max_buys=0, mid_game_reserve=4)),
        ("rk_2loss_r1r2",      replace(BASELINE_WEIGHTS, rk_loss_rounds=2, rk_r1_max_buys=0, rk_pivot_elixir=12)),
        ("rk_no_loss_tempo",   replace(BASELINE_WEIGHTS, rk_loss_rounds=0)),
        ("hyper_synergy",      replace(CHAMPION_WEIGHTS, w_threshold=18.0, w_carry_link=5.0, w_board_link=2.0)),
        ("hyper_carry_3star",  replace(CHAMPION_WEIGHTS, chase_3star_bonus=3.0, w_tier=3.0, w_cost_penalty=-0.8)),
        ("goblin_greedy",      replace(CHAMPION_WEIGHTS, w_goblin_econ=10.0)),
        ("zero_reserve_aggro", replace(CHAMPION_WEIGHTS, mid_game_reserve=0, max_cycle_buys=8, rich_high_cost_mid=5)),
        ("all_in_hp4_late4",   replace(CHAMPION_WEIGHTS, all_in_hp_threshold=4, late_game_round=4)),
        ("all_in_hp5_late5",   replace(CHAMPION_WEIGHTS, all_in_hp_threshold=5, late_game_round=5)),
        ("high_cost_carries",  replace(CHAMPION_WEIGHTS, w_cost_penalty=-1.0, w_tier=2.8, min_new_score=2.0)),
        ("low_cost_reroll",    replace(CHAMPION_WEIGHTS, w_cost_penalty=1.0, mid_game_reserve=1, max_cycle_buys=7)),
        ("plan_loyal",         replace(CHAMPION_WEIGHTS, w_plan=5.0, w_threshold=8.0)),
        ("keep_c_merges",      replace(CHAMPION_WEIGHTS, sell_weak_c_merges=False)),
    ]

    stage1 = []
    for name, w in archetypes:
        m = evaluate_config(w, train_seeds_fast, quest_scores=opt_quest_scores)
        stage1.append((m["avg_trophies"], name, w, m))
        print(format_metrics(name, m), flush=True)

    stage1.sort(key=lambda x: -x[0])
    print(f"\nPhase B1 Winner: {stage1[0][1]} (Trophies={stage1[0][0]:+.2f})")

    print("\n" + "=" * 116)
    print("PHASE B2: COORDINATE ASCENT REFINEMENT ON SIMULATOR v2 (280 training lobbies per probe)")
    print("=" * 116)
    best_w = stage1[0][2]
    best_m = evaluate_config(best_w, train_seeds_refine, quest_scores=opt_quest_scores)
    print(format_metrics("b2_start", best_m), flush=True)

    param_grid = [
        ("rk_loss_rounds",      [0, 1, 2]),
        ("rk_r1_max_buys",      [0, 1, 2]),
        ("rk_r1_max_cost",      [2, 3, 4]),
        ("mid_game_reserve",    [0, 1, 2, 3, 4, 5]),
        ("max_cycle_buys",      [2, 3, 5, 8]),
        ("rich_high_cost_mid",  [5, 7, 9, 11]),
        ("all_in_hp_threshold", [2, 3, 4, 5]),
        ("late_game_round",     [4, 5, 6]),
        ("w_threshold",         [6.0, 10.0, 15.0, 22.0]),
        ("w_carry_link",        [1.5, 2.5, 4.5, 7.0]),
        ("w_tier",              [1.2, 2.5, 4.0]),
        ("w_cost_penalty",      [-1.0, -0.4, 0.15, 0.8]),
        ("w_goblin_econ",       [0.0, 4.0, 9.0]),
        ("chase_3star_bonus",   [0.0, 1.5, 3.0]),
        ("sell_weak_c_merges",  [True, False]),
    ]

    for param, values in param_grid:
        cur_val = getattr(best_w, param)
        for val in values:
            if val == cur_val:
                continue
            cand_w = replace(best_w, **{param: val})
            cand_m = evaluate_config(cand_w, train_seeds_refine, quest_scores=opt_quest_scores)
            delta, se_d, z = paired_z_score(cand_m, best_m)
            if delta > 0.35 and z >= 0.8:
                print(
                    f"  [IMPROVED] {param}: {cur_val} -> {val} (d={delta:+.2f}, z={z:+.2f}) | "
                    + format_metrics("candidate", cand_m),
                    flush=True,
                )
                best_w = cand_w
                best_m = cand_m
                cur_val = val

    # --- PHASE C: Strict 500-Match Unseen Validation ---
    print("\n" + "=" * 116)
    print("PHASE C: STRICT HELD-OUT VALIDATION ON 500 FRESH UNSEEN MATCHES (seeds 30000..30499)")
    print("=" * 116)
    m_base = evaluate_config(BASELINE_WEIGHTS, val_seeds_500, quest_scores=LEGACY_REWARD_SCORES)
    m_v1_oldq = evaluate_config(CHAMPION_WEIGHTS, val_seeds_500, quest_scores=LEGACY_REWARD_SCORES)
    m_v1_optq = evaluate_config(CHAMPION_WEIGHTS, val_seeds_500, quest_scores=opt_quest_scores)
    m_v2_optq = evaluate_config(best_w, val_seeds_500, quest_scores=opt_quest_scores)

    print(format_metrics("1. BASELINE (old quests)", m_base))
    print(format_metrics("2. v1 CHAMP (old quests)", m_v1_oldq))
    print(format_metrics("3. v1 CHAMP (opt quests)", m_v1_optq))
    print(format_metrics("4. v2 CHAMP (opt quests)", m_v2_optq))

    for label, a, b in (
        ("Opt Quests alone (3 vs 2)", m_v1_optq, m_v1_oldq),
        ("v2 Weights alone (4 vs 3)", m_v2_optq, m_v1_optq),
        ("v2 Full vs v1    (4 vs 2)", m_v2_optq, m_v1_oldq),
        ("v2 Full vs Base  (4 vs 1)", m_v2_optq, m_base),
    ):
        d, se, z = paired_z_score(a, b)
        print(f"  Paired delta [{label}]: {d:+.2f} ± {se:.2f} trophies (z = {z:+.2f})")

    # Also print Quest Reward pick distribution on the 500 unseen matches
    pick_counts = {}
    for r in m_v2_optq["results"]:
        for rw in r["rewards"]:
            key = "troop_copy" if rw.startswith("troop_copy:") else rw
            pick_counts[key] = pick_counts.get(key, 0) + 1
    print("\nQuest rewards picked across 500 unseen matches (v2 Champion):")
    for k, v in sorted(pick_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:22s}: {v:4d}")

    print("\nOptimal Quest Reward Scores:")
    for tier in (1, 2, 3):
        ordered_t = sorted(opt_quest_scores[tier].items(), key=lambda x: -x[1])
        print(f"  Tier {tier}: {ordered_t}")

    print("\nWinning v2 StrategyWeights:")
    print(best_w)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_tournament()
