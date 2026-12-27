"""
Experimental fork of the local Merge Tactics tournament simulator.

The simulator mixes source-checked rules with provisional combat data. This
fork improves experiment quality; it does not make undocumented values exact.

Season 12 model:
- Provisional, manually encoded 29-troop base stats, star scaling, abilities and equipment.
- Source-checked Season 12 trait values, quest reward categories and Dec 8 balance changes.
- Cost-tiered shared-pool counts and 2-Elixir starting troops from a community guide.
- No random match modifier: modifier effects depend on league and are not implemented.
- Modeled Ruler Quests 2.0 rewards: Tier 1 (steady_income, extra_elixir,
  troop_copy_1, unlock_1, equipment: Maiden's Shield / Prince's Lance /
  Lumberjack's Jar), Tier 2 (merge_elixir, troop_copy_2 [70% 2-cost / 30%
  3-cost], unlock_2, trait_emblem, trait_dummy [real frontline body + 2 traits]),
  Tier 3 (team_size, troop_copy_3, legendary_equipment [Duchess's Dagger /
  Legendary Shield / Legendary Lance], unlock_3).
- Season 12 meta 4-player lobbies:
    * Seat 0: Candidate Royale King (weights + quest priority under test)
    * Seats 1-3: three opponents sampled from a configurable, mixed archetype pool
      (or the original fixed lineup with `opponent_mode="legacy"`)
- Three-phase tournament pipeline:
    * Phase A: Matched-seed comparison of Ruler Quest rewards within this model.
    * Phase B: Archetype Tournament + Coordinate Ascent on StrategyWeights.
    * Phase C: 500 held-out simulator lobbies (seeds 30000..30499), not
      validation against real game outcomes.

Run the experimental tournament with:
    python sim/tournament_lab.py
"""

from dataclasses import dataclass, field, replace
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.modifiers import get_modifier, normalize_modifier_id
from config.quest_rewards import REWARD_TIERS, choose_ids
from config.strategy_weights import BASELINE_WEIGHTS, CHAMPION_WEIGHTS, StrategyWeights
from config.target_comp import LOCKED_TROOPS, _TIER_OF
from config.traits import THRESHOLDS, TROOP_TRAITS, trait_counts
from config.unit_costs import is_free_cycle_troop, sell_value, unit_costs
from config.unit_roles import combat_power, troop_role
from core.board_state import ShopCard
from core.strategy import DeployPlanner, RunState

UNLOCKED_POOL = [n for n in unit_costs if n not in LOCKED_TROOPS]
STARTING_TROOPS = tuple(n for n in UNLOCKED_POOL if unit_costs[n] == 2)
ALL_TRAITS = tuple(sorted({tr for trs in TROOP_TRAITS.values() for tr in trs}))
POOL_COPIES_BY_COST = {2: 8, 3: 6, 4: 4, 5: 4}
ROUND_ELIXIR_INCOME = 4
BENCH_CAPACITY = 5
TROPHY_BY_PLACE = {1: 30, 2: 15, 3: -10, 4: -25}


def _seed_for(seed, *parts):
    """Derive a stable independent RNG seed for a subsystem or match event."""
    value = seed & ((1 << 64) - 1)
    for part in parts:
        value = (value * 6364136223846793005 + int(part) + 1442695040888963407) & (
            (1 << 64) - 1
        )
    return value


@dataclass(frozen=True)
class OpponentArchetype:
    name: str
    ruler_type: str
    weights: StrategyWeights
    search_config: object = None
    power_weights: object = None
    planner_factory: object = None


def opponent_archetypes(baseline_weights=BASELINE_WEIGHTS, include_loong=False, include_goblin_queen=False):
    """Return policy variants for synthetic opponents; none are real-player data."""
    base = (
        OpponentArchetype("mirror_royale_king", "royale_king", baseline_weights),
        OpponentArchetype(
            "tempo_royale_king",
            "royale_king",
            replace(
                baseline_weights,
                rk_loss_rounds=0,
                rk_r1_max_buys=2,
                mid_game_reserve=0,
                max_cycle_buys=7,
            ),
        ),
        OpponentArchetype(
            "barbarian_king_synergy",
            "barbarian_king",
            replace(
                baseline_weights,
                rk_loss_rounds=0,
                w_threshold=14.0,
                w_carry_link=3.5,
                mid_game_reserve=2,
            ),
        ),
        OpponentArchetype(
            "spirit_empress_economy",
            "empress",
            replace(
                baseline_weights,
                rk_loss_rounds=0,
                mid_game_reserve=1,
                max_cycle_buys=6,
            ),
        ),
        OpponentArchetype(
            "synergy_builder",
            "royale_king",
            replace(
                baseline_weights,
                rk_loss_rounds=0,
                w_threshold=18.0,
                w_carry_link=5.0,
                w_board_link=2.0,
            ),
        ),
        OpponentArchetype(
            "carry_builder",
            "royale_king",
            replace(
                baseline_weights,
                rk_loss_rounds=0,
                chase_3star_bonus=2.0,
                w_tier=3.0,
                mid_game_reserve=1,
            ),
        ),
    )
    out = base
    if include_loong:
        out = out + (
            OpponentArchetype(
                "elixir_loong_tempo",
                "elixir_loong",
                replace(
                    baseline_weights,
                    rk_loss_rounds=0,
                    mid_game_reserve=1,
                    max_cycle_buys=6,
                ),
            ),
        )
    if include_goblin_queen:
        out = out + (
            OpponentArchetype(
                "goblin_queen_swarm",
                "goblin_queen",
                replace(
                    baseline_weights,
                    rk_loss_rounds=0,
                    w_goblin_econ=6.0,
                    mid_game_reserve=1,
                    max_cycle_buys=6,
                ),
            ),
        )
    return out


def _select_opponents(seed, baseline_weights=BASELINE_WEIGHTS, pool=None):
    """Choose a reproducible diverse subset without coupling to gameplay RNG."""
    profiles = tuple(pool) if pool is not None else opponent_archetypes(baseline_weights)
    if len(profiles) < 3:
        raise ValueError("the mixed opponent pool must contain at least three archetypes")
    if len({profile.name for profile in profiles}) != len(profiles):
        raise ValueError("opponent archetype names must be unique")
    return random.Random(_seed_for(seed, 0x0F0E)).sample(
        profiles, 3
    )


# Original pre-optimization quest preference scores kept for reproducible benchmarking
LEGACY_REWARD_SCORES = {
    1: {"steady_income": 50, "extra_elixir": 45, "troop_copy_1": 40, "unlock_1": 30, "equipment": 20},
    2: {"merge_elixir": 50, "troop_copy_2": 45, "unlock_2": 35, "trait_emblem": 25, "trait_dummy": 20},
    3: {"team_size": 50, "troop_copy_3": 45, "legendary_equipment": 30, "unlock_3": 25},
}

# Provisional star scaling multipliers; exact per-troop values are not verified.
_STAR_HP_MULT = (1.0, 1.0, 1.78, 3.20, 5.75)
_STAR_DMG_MULT = (1.0, 1.0, 1.75, 3.10, 5.50)

# Role -> arena row (0=front, 1=mid, 3=back) for Blaster distance & AoE clustering
_ROLE_ROW = {"front": 0, "mid": 1, "back": 3}

# Manually encoded Season 12 1* troop profiles; values require game-data validation:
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

# Official Season 12 trait step tables (index 0=inactive, 1=2-trait, 2=4-trait, 3=6-trait)
_ACE_DMG     = (0.0, 0.08, 0.15, 0.30)  # modeled Dec 8 patch values
_ACE_LS      = (0.0, 0.08, 0.15, 0.30)
_CLAN_HEAL   = (0.0, 0.30, 0.50, 1.00)
_CLAN_HASTE  = (0.0, 0.15, 0.30, 0.60)
_NOBLE_DMG   = (0.0, 0.15, 0.30, 0.60)
_NOBLE_DR    = (0.0, 0.15, 0.30, 0.60)
_BLASTER_ROW = (0.0, 0.10, 0.15, 0.30)  # bonus per modeled hex distance
_ASS_KILL_AS = (0.0, 0.50, 1.00, 2.00)  # temporary hit speed for 3s
_RANGER_AS   = (0.0, 0.05, 0.08, 0.12)  # per-attack ramp (max 10)
_TANK_SHIELD = (0.0, 0.50, 1.00, 2.00)  # max-HP shield + control immunity
_UNDEAD_KO   = (0.0, 0.01, 0.02, 0.04)  # per enemy defeated across match
_WARRIOR_AS  = (0.0, 0.30, 0.60, 1.20)  # after 5s
_FOREST_AS   = (0.0, 0.15, 0.30, 0.60)
_FOREST_CLOAK_CD = (0.0, 4.5, 3.5, 2.5)
_SUPER_PRECHARGE = (0.0, 1 / 3, 2 / 3, 1.0)
_SUPER_RECAST = (0.0, 0.50, 0.50, 0.50)


def pool_size_for_troop(name):
    """Return the researched base shared-pool count for a troop's Elixir cost."""
    return POOL_COPIES_BY_COST[unit_costs[name]]


def _trait_step(count):
    if count >= 6:
        return 3
    if count >= 4:
        return 2
    if count >= 2:
        return 1
    return 0


class SharedPool:
    """Finite shared Season 12 card pool, sized by troop Elixir cost."""

    __slots__ = ("rng", "counts")

    def __init__(self, rng):
        self.rng = rng
        self.counts = {name: pool_size_for_troop(name) for name in UNLOCKED_POOL}

    def unlock(self, name):
        if name not in self.counts:
            self.counts[name] = pool_size_for_troop(name)

    def draw_shop(self, unlocked_personal=None, size=3):
        counts = self.counts
        if unlocked_personal:
            candidates = []
            weights = []
            for name, cnt in counts.items():
                if cnt > 0 and (name not in LOCKED_TROOPS or name in unlocked_personal):
                    candidates.append(name)
                    weights.append(cnt)
        else:
            candidates = []
            weights = []
            for name, cnt in counts.items():
                if cnt > 0 and name not in LOCKED_TROOPS:
                    candidates.append(name)
                    weights.append(cnt)
        if not candidates:
            return []
        drawn = []
        choices = self.rng.choices
        for _ in range(size):
            if not candidates:
                break
            pick = choices(candidates, weights=weights, k=1)[0]
            idx = candidates.index(pick)
            drawn.append(pick)
            w_new = weights[idx] - 1
            if w_new <= 0:
                candidates.pop(idx)
                weights.pop(idx)
            else:
                weights[idx] = w_new
        return drawn

    def take(self, name):
        cnt = self.counts.get(name, 0)
        if cnt > 0:
            self.counts[name] = cnt - 1

    def release(self, name, copies=1):
        if name in self.counts:
            self.counts[name] = min(pool_size_for_troop(name), self.counts[name] + copies)


class CombatUnit:
    """Slot-optimized combat actor for ultra-fast, high-fidelity tick simulation."""

    __slots__ = (
        "name", "role", "row", "star", "is_summon", "is_dummy",
        "max_hp", "hp", "shield", "tank_shield", "dmg", "hit_speed",
        "as_mult", "lifesteal", "dmg_reduction",
        "ability", "ability_cd", "ability_val", "ability_timer",
        "attack_timer", "stun_timer", "cloak_timer",
        "clan_heal", "clan_haste", "clan_triggered", "clan_haste_timer",
        "is_assassin", "ass_kill_as", "ass_kill_haste_timer",
        "is_forest", "forest_cloak_cd", "blaster_row_bonus",
        "ranger_per_hit", "ranger_stacks",
        "superstar_recast", "warrior_as",
        "hits_landed", "gob_elixir_paid", "demolisher_done", "mp_pancake_done",
        "shield_hits", "shield_reflect", "shield_knockback_stun",
        "lance_hits", "lance_dmg_mult", "lance_stun", "leg_lance_ko",
        "axe_hits", "leg_axe_hits", "harpoon_ready", "slow_timer",
        "dagger_hits", "jar_on_ko", "jar_haste_timer",
        "wings_on_ko", "cloak_cape_ready", "cape_haste_timer",
    )

    def __init__(
        self, name, role, row, star, max_hp, shield, tank_shield, dmg, hit_speed,
        as_mult, lifesteal, dmg_reduction, ability, ability_cd, ability_val,
        clan_heal, clan_haste, is_assassin, ass_kill_as, is_forest,
        forest_cloak_cd, blaster_row_bonus, ranger_per_hit, superstar_step,
        warrior_as, is_summon=False, is_dummy=False,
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
        self.ability_timer = (
            _SUPER_PRECHARGE[superstar_step] * ability_cd
            if superstar_step and ability_cd > 0.0
            else 0.0
        )
        self.attack_timer = 0.0
        self.stun_timer = 0.0
        self.cloak_timer = 0.0
        self.clan_heal = clan_heal
        self.clan_haste = clan_haste
        self.clan_triggered = False
        self.clan_haste_timer = 0.0
        self.is_assassin = is_assassin
        self.ass_kill_as = ass_kill_as
        self.ass_kill_haste_timer = 0.0
        self.is_forest = is_forest
        self.forest_cloak_cd = forest_cloak_cd
        self.blaster_row_bonus = blaster_row_bonus
        self.ranger_per_hit = ranger_per_hit
        self.ranger_stacks = 0
        self.superstar_recast = _SUPER_RECAST[superstar_step]
        self.warrior_as = warrior_as
        self.hits_landed = 0
        self.gob_elixir_paid = False
        self.demolisher_done = False
        self.mp_pancake_done = False
        # Equipment state (official Season 12: 8 T1 + 4 T3 Legendary)
        self.shield_hits = 0
        self.shield_reflect = 0.0
        self.shield_knockback_stun = 0.0
        self.lance_hits = 0
        self.lance_dmg_mult = 0.0
        self.lance_stun = 0.0
        self.leg_lance_ko = False
        self.axe_hits = 0
        self.leg_axe_hits = 0
        self.harpoon_ready = False
        self.slow_timer = 0.0
        self.dagger_hits = 0
        self.jar_on_ko = False
        self.jar_haste_timer = 0.0
        self.wings_on_ko = False
        self.cloak_cape_ready = False
        self.cape_haste_timer = 0.0


def _build_combat_team(field_units, player_mods, ruler_type, rounds_lost, match_modifier="none"):
    """Instantiate combat units from the modeled traits, ruler, and equipment."""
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
    gob_s = _trait_step(counts.get("goblin", 0))
    nob_s = _trait_step(counts.get("noble", 0))
    ran_s = _trait_step(counts.get("ranger", 0))
    sup_s = _trait_step(counts.get("superstar", 0))
    tnk_s = _trait_step(counts.get("tank", 0))
    und_s = _trait_step(counts.get("undead", 0))
    war_s = _trait_step(counts.get("warrior", 0))

    # Modeled Barbarian King Rallying Rage: +15% team hit speed per round lost.
    ruler_as = 1.0 + (0.15 * rounds_lost if ruler_type == "barbarian_king" else 0.0)
    undead_mult = 1.0 + _UNDEAD_KO[und_s] * player_mods["undead_kos"]
    clan_heal = _CLAN_HEAL[cln_s]
    clan_haste = _CLAN_HASTE[cln_s]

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

        # Dark Prince innate starting shield (25% max HP)
        if name == "dark_prince":
            shield += 0.25 * hp
        # Mini P.E.K.K.A Dec 8 timed pancake cooldown scales by star: 12/10/8/6s (1x/round)
        if abil == "mp_pancake":
            abil_cd = (12.0, 12.0, 10.0, 8.0, 6.0)[st]

        if "ace" in traits and ace_s:
            dmg *= 1.0 + _ACE_DMG[ace_s]
            lifesteal = _ACE_LS[ace_s]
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
                clan_heal=clan_heal,
                clan_haste=clan_haste,
                is_assassin=is_ass,
                ass_kill_as=_ASS_KILL_AS[ass_s] if is_ass else 0.0,
                is_forest="forest" in traits,
                forest_cloak_cd=_FOREST_CLOAK_CD[for_s] if "forest" in traits else 0.0,
                blaster_row_bonus=_BLASTER_ROW[bla_s] if "blaster" in traits else 0.0,
                ranger_per_hit=_RANGER_AS[ran_s] if "ranger" in traits else 0.0,
                superstar_step=sup_s if "superstar" in traits else 0,
                warrior_as=_WARRIOR_AS[war_s] if "warrior" in traits else 0.0,
            )
        )

    # The Captain receives three times the current Ace damage and lifesteal bonus.
    if ace_s and team:
        captain = max(team, key=lambda u: u.max_hp + 6.0 * (u.dmg / u.hit_speed))
        if "ace" in TROOP_TRAITS.get(captain.name, ()):
            captain.dmg /= 1.0 + _ACE_DMG[ace_s]
        captain.dmg *= 1.0 + 3.0 * _ACE_DMG[ace_s]
        captain.lifesteal = 3.0 * _ACE_LS[ace_s]

    # Apply official Season 12 Equipment items (8 T1 + 4 T3 Legendary) to optimal bearers
    if team and player_mods["equipments"]:
        by_dps = sorted(team, key=lambda u: -(u.dmg / u.hit_speed))
        by_hp = sorted(team, key=lambda u: -(u.max_hp + u.tank_shield))
        dps_idx = 0
        hp_idx = 0
        for eq in player_mods["equipments"]:
            if eq == "pekka_sword":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.dmg *= 1.50
                bearer.lifesteal = max(bearer.lifesteal, 0.30)
            elif eq == "maidens_shield":
                bearer = by_hp[hp_idx % len(by_hp)]
                hp_idx += 1
                bearer.shield += 0.10 * bearer.max_hp
                bearer.shield_hits += 5
            elif eq == "legendary_shield":
                bearer = by_hp[hp_idx % len(by_hp)]
                hp_idx += 1
                bearer.shield_hits += 5
                bearer.shield_knockback_stun = max(bearer.shield_knockback_stun, 0.8)
            elif eq == "princes_lance":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.lance_hits += 3
                bearer.lance_dmg_mult = max(bearer.lance_dmg_mult, 0.10)
                bearer.lance_stun = max(bearer.lance_stun, 0.5)
            elif eq == "legendary_lance":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.leg_lance_ko = True
            elif eq == "valkyries_axe":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.axe_hits += 3
            elif eq == "legendary_axe":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.leg_axe_hits += 5
            elif eq == "fishermans_hook":
                bearer = by_hp[hp_idx % len(by_hp)]
                hp_idx += 1
                bearer.harpoon_ready = True
            elif eq == "lumberjacks_jar":
                bearer = by_hp[hp_idx % len(by_hp)]
                hp_idx += 1
                bearer.as_mult *= 1.10
                bearer.jar_on_ko = True
            elif eq == "battle_healers_blessing":
                bearer = by_hp[hp_idx % len(by_hp)]
                hp_idx += 1
                bearer.shield += 0.10 * bearer.max_hp
                bearer.wings_on_ko = True
            elif eq == "archer_queens_cape":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.cloak_cape_ready = True
            elif eq == "duchess_dagger":
                bearer = by_dps[dps_idx % len(by_dps)]
                dps_idx += 1
                bearer.dagger_hits += 8

    # Match modifier `bebida_monstruosa`: lowest-HP real troop gains +100% HP and +50% DMG!
    if normalize_modifier_id(match_modifier) == "bebida_monstruosa" and team:
        real_units = [u for u in team if not u.is_summon and not u.is_dummy]
        if real_units:
            monster = min(real_units, key=lambda u: (u.max_hp, u.name))
            monster.max_hp *= 2.0
            monster.hp *= 2.0
            monster.dmg *= 1.50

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
                clan_heal=clan_heal,
                clan_haste=clan_haste,
                is_assassin=False,
                ass_kill_as=0.0,
                is_forest=False,
                forest_cloak_cd=0.0,
                blaster_row_bonus=0.0,
                ranger_per_hit=0.0,
                superstar_step=0,
                warrior_as=0.0,
                is_summon=False,
                is_dummy=True,
            )
        )

    # Goblin trait grants Goblin units/orbs, not Golden Elixir; its summon model
    # is intentionally omitted until its generation rules are verified.
    return team, 0


_ROLE_RANK_FRONT = {"front": 0, "mid": 1, "back": 2}
_ROLE_RANK_BACK = {"back": 0, "mid": 1, "front": 2}


def _select_targets(attacker, defenders, max_targets=1, farthest=False):
    """Row-aware targeting: front tanks soak; assassins & Princess hit backline."""
    role_ranks = _ROLE_RANK_BACK if (attacker.is_assassin or farthest) else _ROLE_RANK_FRONT
    if max_targets == 1:
        # Fast zero-allocation single-pass selection (identical order & tie-break)
        best_vis = None
        best_vis_key = None
        best_clk = None
        best_clk_key = None
        for u in defenders:
            hp = u.hp
            if hp <= 0.0:
                continue
            key = (role_ranks.get(u.role, 3), hp + u.shield + u.tank_shield)
            if u.cloak_timer <= 0.0:
                if best_vis_key is None or key < best_vis_key:
                    best_vis_key = key
                    best_vis = u
            elif best_vis is None and (best_clk_key is None or key < best_clk_key):
                best_clk_key = key
                best_clk = u
        picked = best_vis if best_vis is not None else best_clk
        return [picked] if picked is not None else []

    alive = []
    visible = []
    for u in defenders:
        if u.hp > 0.0:
            alive.append(u)
            if u.cloak_timer <= 0.0:
                visible.append(u)
    if not alive:
        return []
    pool = visible if visible else alive
    pool.sort(key=lambda u: (role_ranks.get(u.role, 3), u.hp + u.shield + u.tank_shield))
    return pool[:max_targets]


def _advance_forest_cloak(team, timer, dt):
    """Advance the Forest trait cadence and cloak its lowest-HP living troop."""
    cooldown = next((u.forest_cloak_cd for u in team if u.forest_cloak_cd > 0.0), 0.0)
    if cooldown <= 0.0:
        return 0.0
    timer += dt
    while timer >= cooldown:
        forest_units = [u for u in team if u.is_forest and u.hp > 0.0]
        if forest_units:
            weakest = min(forest_units, key=lambda u: u.hp)
            weakest.cloak_timer = max(weakest.cloak_timer, 2.0)
        timer -= cooldown
    return timer


def _apply_damage(attacker, target, raw_dmg, stun_s, allies_of_target, enemies_of_target, kos_counter):
    """Apply a single hit with Maiden's Shield, Tank CC immunity, Clan heal, Death Bomb & Jar."""
    if target.hp <= 0.0:
        return False

    # Maiden's Shield / Legendary Shield blocks full discrete hits (+ knockback stun on Legendary)!
    if target.shield_hits > 0:
        target.shield_hits -= 1
        if target.shield_reflect > 0.0 and attacker.hp > 0.0:
            attacker.hp -= raw_dmg * target.shield_reflect
        if (
            target.shield_knockback_stun > 0.0
            and attacker.hp > 0.0
            and attacker.tank_shield <= 0.0
            and attacker.shield_hits <= 0
        ):
            attacker.stun_timer = max(attacker.stun_timer, target.shield_knockback_stun)
        return False

    dmg = raw_dmg * (1.0 - target.dmg_reduction)

    # Tank shield absorbs first; control immunity ends as soon as it breaks.
    if target.tank_shield > 0.0:
        absorbed = target.tank_shield if target.tank_shield < dmg else dmg
        target.tank_shield -= absorbed
        dmg -= absorbed
        if target.tank_shield > 0.0:
            stun_s = 0.0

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
            if target.clan_heal > 0.0 and not any(
                ally.clan_triggered for ally in allies_of_target
            ):
                for ally in allies_of_target:
                    ally.clan_triggered = True
                    if ally.hp > 0.0:
                        healed = ally.hp + ally.max_hp * target.clan_heal
                        ally.hp = ally.max_hp if healed > ally.max_hp else healed
                        ally.clan_haste_timer = 3.0
            if target.ability == "aq_cloak" and target.cloak_timer == 0.0 and target.ability_val > 0.0:
                target.cloak_timer = 2.0
                target.dmg *= 1.0 + target.ability_val
                target.ability_val = 0.0  # once per round
            if target.cloak_cape_ready:
                target.cloak_cape_ready = False
                target.cloak_timer = max(target.cloak_timer, 5.0)
                target.cape_haste_timer = 5.0
            if target.ability == "demolisher" and not target.demolisher_done:
                target.demolisher_done = True
                blast = target.dmg * target.ability_val
                for e in [x for x in enemies_of_target if x.hp > 0.0][:3]:
                    e.hp -= blast * (1.0 - e.dmg_reduction)

        if target.hp <= 0.0:
            kos_counter[0] += 1
            if attacker.ass_kill_as > 0.0:
                attacker.ass_kill_haste_timer = 3.0
            # Lumberjack's Jar: on KO grants nearby allies +30% hit speed for 5s
            if target.jar_on_ko:
                for ally in allies_of_target:
                    if ally.hp > 0.0:
                        ally.jar_haste_timer = 5.0
            # Battle Healer's Blessing (Wings): on KO heals nearby allies +500 HP
            if target.wings_on_ko:
                for ally in allies_of_target:
                    if ally.hp > 0.0:
                        ally.hp = min(ally.max_hp, ally.hp + 500.0)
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
                clan_heal=owner.clan_heal,
                clan_haste=owner.clan_haste,
                is_assassin=False,
                ass_kill_as=0.0,
                is_forest=False,
                forest_cloak_cd=0.0,
                blaster_row_bonus=0.0,
                ranger_per_hit=0.0,
                superstar_step=0,
                warrior_as=0.0,
                is_summon=True,
                is_dummy=False,
            )
        )


def simulate_battle(
    field_a,
    mods_a,
    ruler_a,
    losses_a,
    field_b,
    mods_b,
    ruler_b,
    losses_b,
    rng,
    match_modifier="none",
):
    """Simulate a full Season 12 wave battle with discrete hit speeds & abilities.

    Returns (winner: 'A'|'B'|'draw', surviving_real_units, gob_elix_a, gob_elix_b, kos_by_a, kos_by_b).
    """
    team_a, gob_a = _build_combat_team(field_a, mods_a, ruler_a, losses_a, match_modifier=match_modifier)
    team_b, gob_b = _build_combat_team(field_b, mods_b, ruler_b, losses_b, match_modifier=match_modifier)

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
    forest_timers = [0.0, 0.0]
    forest_cd_a = next((u.forest_cloak_cd for u in team_a if u.forest_cloak_cd > 0.0), 0.0)
    forest_cd_b = next((u.forest_cloak_cd for u in team_b if u.forest_cloak_cd > 0.0), 0.0)

    initiative = rng.randrange(2)
    for tick in range(60):  # up to 30.0s (Frenzy at 15.0s = tick 30)
        frenzy = 2.0 if tick >= 30 else 1.0
        warrior_on = (tick >= 10)

        sides = ((team_a, team_b, kos_a), (team_b, team_a, kos_b))
        for action_order in range(2):
            side_idx = (initiative + tick + action_order) % 2
            attackers, defenders, kos_cnt = sides[side_idx]
            last_stand_active = (
                normalize_modifier_id(match_modifier) == "ultimo_esfuerzo"
                and sum(
                    1 for x in attackers if x.hp > 0.0 and not x.is_summon and not x.is_dummy
                ) == 1
            )
            for u in list(attackers):
                if u.hp <= 0.0:
                    continue
                last_stand_mult = (
                    2.0 if (last_stand_active and not u.is_summon and not u.is_dummy) else 1.0
                )
                if u.cloak_timer > 0.0:
                    u.cloak_timer = max(0.0, u.cloak_timer - dt)
                if u.clan_haste_timer > 0.0:
                    u.clan_haste_timer = max(0.0, u.clan_haste_timer - dt)
                if u.ass_kill_haste_timer > 0.0:
                    u.ass_kill_haste_timer = max(0.0, u.ass_kill_haste_timer - dt)
                if u.jar_haste_timer > 0.0:
                    u.jar_haste_timer = max(0.0, u.jar_haste_timer - dt)
                if u.cape_haste_timer > 0.0:
                    u.cape_haste_timer = max(0.0, u.cape_haste_timer - dt)
                if u.slow_timer > 0.0:
                    u.slow_timer = max(0.0, u.slow_timer - dt)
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
                    as_eff *= 1.0 + u.clan_haste
                if u.ass_kill_haste_timer > 0.0:
                    as_eff *= 1.0 + u.ass_kill_as
                if u.jar_haste_timer > 0.0:
                    as_eff *= 1.30
                if u.cape_haste_timer > 0.0:
                    as_eff *= 1.50
                if u.slow_timer > 0.0:
                    as_eff *= 0.50
                if u.ranger_stacks > 0:
                    as_eff *= 1.0 + u.ranger_stacks * u.ranger_per_hit
                if u.dagger_hits > 0:
                    as_eff *= 2.80  # Duchess' Dagger: +180% Hit Speed for first 8 attacks!

                # --- Periodic Signature Abilities ---
                if u.ability_cd > 0.0:
                    u.ability_timer += dt * frenzy
                    if u.ability_timer >= u.ability_cd:
                        u.ability_timer -= u.ability_cd
                        casts = 2 if (u.superstar_recast > 0.0 and rng.random() < u.superstar_recast) else 1
                        for _ in range(casts):
                            ab = u.ability
                            ab_dmg = u.dmg * u.ability_val * last_stand_mult
                            if ab == "mk_jump":
                                tgts = _select_targets(u, defenders, max_targets=3)
                                for t in tgts:
                                    _apply_damage(u, t, ab_dmg, 2.0, defenders, attackers, kos_cnt)
                            elif ab == "musk_push":
                                tgts = _select_targets(u, defenders, max_targets=3)
                                for t in tgts:
                                    _apply_damage(u, t, ab_dmg, 0.5, defenders, attackers, kos_cnt)
                            elif ab == "pekka_sweep":
                                tgts = _select_targets(u, defenders, max_targets=2)
                                for t in tgts:
                                    _apply_damage(u, t, ab_dmg, 0.0, defenders, attackers, kos_cnt)
                            elif ab == "gm_rocket":
                                tgts = _select_targets(u, defenders, max_targets=2, farthest=True)
                                for t in tgts:
                                    _apply_damage(u, t, ab_dmg, 0.0, defenders, attackers, kos_cnt)
                            elif ab == "rg_stun":
                                tgts = _select_targets(u, defenders, max_targets=1)
                                if tgts:
                                    _apply_damage(u, tgts[0], ab_dmg, 1.0, defenders, attackers, kos_cnt)
                            elif ab == "giant_slam":
                                tgts = _select_targets(u, defenders, max_targets=1)
                                if tgts:
                                    _apply_damage(u, tgts[0], ab_dmg, 0.5, defenders, attackers, kos_cnt)
                            elif ab in ("dash_burst", "bb_dash", "gk_dash"):
                                tgts = _select_targets(u, defenders, max_targets=1, farthest=(ab == "gk_dash"))
                                if ab == "bb_dash":
                                    u.cloak_timer = max(u.cloak_timer, 0.5)
                                if tgts:
                                    _apply_damage(u, tgts[0], ab_dmg, 0.0, defenders, attackers, kos_cnt)
                            elif ab == "mp_pancake" and not u.mp_pancake_done:
                                # Official Season 12 Pancake: 1x per round after 12/10/8/6s,
                                # levels up a random living ally +1* (up to 4*).
                                u.mp_pancake_done = True
                                cands = [
                                    a for a in attackers
                                    if a.hp > 0.0 and not a.is_summon and not a.is_dummy and a.star < 4
                                ]
                                other_cands = [a for a in cands if a is not u]
                                pool_cands = other_cands if other_cands else cands
                                if pool_cands:
                                    ally = rng.choice(pool_cands)
                                    old_st = ally.star
                                    new_st = min(4, old_st + 1)
                                    hp_ratio = _STAR_HP_MULT[new_st] / _STAR_HP_MULT[old_st]
                                    dmg_ratio = _STAR_DMG_MULT[new_st] / _STAR_DMG_MULT[old_st]
                                    old_max = ally.max_hp
                                    ally.star = new_st
                                    ally.max_hp *= hp_ratio
                                    ally.hp = min(ally.max_hp, ally.hp + (ally.max_hp - old_max))
                                    ally.dmg *= dmg_ratio
                                    if ally.tank_shield > 0.0:
                                        ally.tank_shield *= hp_ratio
                            elif ab in ("summon_skels", "sk_cleave_sum"):
                                _spawn_skeletons(u, attackers, count=2)

                # --- Discrete Basic Attacks ---
                u.attack_timer += dt * as_eff
                attacks_left = 3
                while u.attack_timer >= u.hit_speed and attacks_left > 0:
                    u.attack_timer -= u.hit_speed
                    attacks_left -= 1
                    farthest = (u.ability == "princess_aoe") or u.harpoon_ready
                    tgts = _select_targets(u, defenders, max_targets=3, farthest=farthest)
                    if not tgts:
                        break
                    primary = tgts[0]
                    dmg = u.dmg * last_stand_mult * rng.uniform(0.95, 1.05)

                    # Blaster row-distance bonus
                    if u.blaster_row_bonus > 0.0:
                        dist_rows = max(1, (u.row + primary.row + 1) if u.row == 3 else 1)
                        dmg *= 1.0 + u.blaster_row_bonus * dist_rows

                    # Fisherman's Hook (Harpoon): replaces 1st attack -> pulls farthest & slows -50% AS for 3s
                    # Maiden's Shield / Legendary Shield grants CC immunity for 5 hits (consumes 1 hit).
                    if u.harpoon_ready:
                        u.harpoon_ready = False
                        if primary.shield_hits > 0:
                            primary.shield_hits -= 1
                            continue
                        if primary.tank_shield <= 0.0:
                            primary.slow_timer = max(primary.slow_timer, 3.0)
                        primary.row = 0  # pulled into frontline!
                        continue

                    # Legendary Lance: 1st hit knocks single target OUT OF THE ARENA (1x/round!)
                    if u.leg_lance_ko:
                        u.leg_lance_ko = False
                        if primary.shield_hits > 0:
                            primary.shield_hits -= 1
                        elif primary.tank_shield <= 0.0:
                            primary.hp = 0.0
                            kos_cnt[0] += 1
                            if u.ass_kill_as > 0.0:
                                u.ass_kill_haste_timer = 3.0
                        else:
                            _apply_damage(u, primary, dmg * 2.0, 0.0, defenders, attackers, kos_cnt)
                        continue

                    # Duchess's Dagger (+20% dmg & +180% AS for first 8 attacks)
                    if u.dagger_hits > 0:
                        u.dagger_hits -= 1
                        dmg *= 1.20

                    # Valkyrie's Axe (+10% dmg & 100% AoE for 3 hits) / Legendary Axe (100% AoE 5 hits)
                    axe_aoe = False
                    if u.leg_axe_hits > 0:
                        u.leg_axe_hits -= 1
                        axe_aoe = True
                    elif u.axe_hits > 0:
                        u.axe_hits -= 1
                        dmg *= 1.10
                        axe_aoe = True

                    # Prince's Lance (+10% dmg + knockback stun for 3 hits)
                    stun_s = 0.0
                    if u.lance_hits > 0:
                        u.lance_hits -= 1
                        dmg *= 1.0 + u.lance_dmg_mult
                        stun_s = u.lance_stun

                    # Dart Goblin max-HP% poison
                    if u.ability == "poison_pct":
                        dmg += primary.max_hp * u.ability_val

                    _apply_damage(u, primary, dmg, stun_s, defenders, attackers, kos_cnt)

                    if axe_aoe and len(tgts) >= 2:
                        for sec in tgts[1:3]:
                            _apply_damage(u, sec, dmg, 0.0, defenders, attackers, kos_cnt)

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

                    # Official Goblin unit passive (1x/round): 6/5/4/3 hits -> 1/2/4/8 elixir!
                    u.hits_landed += 1
                    if ab == "gob_elixir" and not u.gob_elixir_paid:
                        hit_req = (6, 6, 5, 4, 3)[u.star]
                        if u.hits_landed >= hit_req:
                            u.gob_elixir_paid = True
                            gain_elix = (1, 1, 2, 4, 8)[u.star]
                            if side_idx == 0:
                                extra_gob_a += gain_elix
                            else:
                                extra_gob_b += gain_elix

        if forest_cd_a > 0.0:
            forest_timers[0] = _advance_forest_cloak(team_a, forest_timers[0], dt)
        if forest_cd_b > 0.0:
            forest_timers[1] = _advance_forest_cloak(team_b, forest_timers[1], dt)

        # Battle ends when all units of one side are defeated.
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
    if rem_a == rem_b:
        winner = "A" if rng.randrange(2) == 0 else "B"
    else:
        winner = "A" if rem_a > rem_b else "B"
    if winner == "A":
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
    forced_quests: dict = None  # optional {tier: reward_id} for matched model comparisons
    granular_quests: object = None  # optional bool override for exp_03 causal A/B
    power_weights: object = None
    state: RunState = field(default_factory=RunState)
    units: dict = field(default_factory=dict)
    shop: list = field(default_factory=list)
    elixir: int = 5
    alive: bool = True
    eliminated_round: int = 0
    eliminated_hp_overflow: int = 0
    rounds_lost: int = 0
    rounds_won: int = 0
    quests_claimed: int = 0
    merges_done: int = 0
    steady_income_left: int = 0
    merge_elixir_left: int = 0
    empress_bonus_this_round: int = 0
    next_round_sell_orbs: int = 0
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
        return (
            min(6, self.state.round_num + 1)
            + (1 if self.state.has_extra_team_size else 0)
            + (1 if self.ruler_type == "elixir_loong" else 0)
        )

    def total_slots_used(self):
        slots = 0
        for copies in self.units.values():
            if copies > 0:
                slots += bin(copies).count("1")
        return slots

    def max_total_slots(self):
        return self.team_cap() + BENCH_CAPACITY

    def select_field(self, enemy_board_size=None, enforce_bench_cap=True):
        if (
            hasattr(self.planner, "should_deliberate_bench_r4")
            and self.planner.should_deliberate_bench_r4(
                self.state, enemy_board_size, quests_claimed=self.quests_claimed
            )
            and self.units
            and (not enforce_bench_cap or self.total_slots_used() <= 1 + BENCH_CAPACITY)
        ):
            # Deliberate R4 bench: field only the single weakest unit so we lose -6 HP -> 1 HP
            # (only physically legal when remaining units fit inside BENCH_CAPACITY = 5 slots!)
            weakest = min(
                self.units.items(),
                key=lambda kv: (self.state.star(kv[0]), unit_costs.get(kv[0], 2), kv[0]),
            )
            return [(weakest[0], 1)]
        ecfg = getattr(self.planner, "expectimax_config", None)
        surr = getattr(self.planner, "surrogate", None)
        if ecfg is not None and ecfg.enable_surrogate_lineup and surr is not None and surr.ready:
            from core.expectimax_planner import select_optimal_field

            opp_emb = (
                self.planner._scouted_opp_emb(self.state)
                if hasattr(self.planner, "_scouted_opp_emb")
                else None
            )
            return select_optimal_field(
                self.units,
                self.state,
                self.team_cap(),
                surr,
                round_num=self.state.round_num,
                ruler_type=self.ruler_type,
                rounds_lost=self.rounds_lost,
                extra_traits=self.mods["extra_traits"],
                num_equipments=len(self.mods["equipments"]),
                num_dummies=self.mods["num_dummies"],
                undead_kos=self.mods["undead_kos"],
                opp_emb=opp_emb,
                power_weights=self.power_weights,
                two_pass=ecfg.lineup_two_pass,
                exact_subset_limit=ecfg.exact_subset_limit,
                margin_weight=ecfg.lineup_margin_w,
            )
        instances = []
        active = list(self.units)
        carries = self.state.carry_troops()
        for name, copies in self.units.items():
            rem = copies
            for star, need in ((4, 8), (3, 4), (2, 2), (1, 1)):
                while rem >= need:
                    pwr = combat_power(name, star, active, carries, power_weights=self.power_weights)
                    instances.append((pwr, name, star))
                    rem -= need
        instances.sort(key=lambda x: -x[0])
        chosen = instances[: self.team_cap()]
        return [(name, star) for _, name, star in chosen]

    def _pick_quest_reward_troop(self, tier, q_rng):
        """Pick the troop required by a Season 12 random or lineup-copy reward."""
        if tier == 1:
            candidates = [n for n in UNLOCKED_POOL if unit_costs[n] == 2]
            return q_rng.choice(candidates)
        if tier == 3:
            cost = q_rng.choices((2, 3, 4, 5), weights=(45, 35, 15, 5), k=1)[0]
            candidates = [n for n in UNLOCKED_POOL if unit_costs[n] == cost]
            if not candidates:
                raise RuntimeError(f"No unlocked {cost}-Elixir troop for Tier 3 reward")
            return q_rng.choice(candidates)
        if tier != 2:
            raise ValueError(f"Unsupported troop-reward tier: {tier}")

        # Tier 2 is a 2-Star copy from the player's lineup, not a random troop.
        board_names = list(dict.fromkeys(n for n, _ in self.select_field()))
        candidates = board_names if board_names else list(self.units.keys())
        c2 = [u for u in candidates if unit_costs[u] == 2]
        c3 = [u for u in candidates if unit_costs[u] == 3]
        if c2 and c3:
            return q_rng.choice(c2) if q_rng.random() < 0.70 else q_rng.choice(c3)
        if c2 or c3:
            return q_rng.choice(c2 or c3)
        if candidates:
            return q_rng.choice(candidates)
        # Empty-board safeguard (rare R2/R3 sell-down before claiming Tier 2):
        # fall back to a random unlocked 2- or 3-cost troop so simulations do not crash.
        fallback = [u for u in UNLOCKED_POOL if unit_costs[u] <= 3]
        return q_rng.choice(fallback)

    def claim_ruler_quest(self, tier, pool, q_rng):
        """Claim a Season 12 Ruler Quest 2.0 reward (1 of 2 choices, or forced for CRN)."""
        if self.forced_quests and tier in self.forced_quests:
            chosen = self.forced_quests[tier]
            if chosen.startswith("troop_copy_"):
                troop = self._pick_quest_reward_troop(tier, q_rng)
                chosen = f"troop_copy:{troop}"
        else:
            tier_opts = list(REWARD_TIERS[tier].keys())
            offer = q_rng.sample(tier_opts, 2)
            _T1_OFFER_POOL = (
                "equipment_sword",
                "equipment_shield",
                "equipment_lance",
                "equipment_harpoon",
                "equipment_axe",
                "equipment_potion",
                "equipment_wings",
                "equipment_cloak",
            )
            _T3_OFFER_POOL = (
                "legendary_equipment_dagger",
                "legendary_equipment_shield",
                "legendary_equipment_lance",
                "legendary_equipment_axe",
            )
            display_offer = []
            for rid in offer:
                if rid.startswith("troop_copy_"):
                    troop = self._pick_quest_reward_troop(tier, q_rng)
                    display_offer.append(f"troop_copy:{troop}")
                elif rid == "equipment":
                    display_offer.append(q_rng.choice(_T1_OFFER_POOL))
                elif rid == "legendary_equipment":
                    display_offer.append(q_rng.choice(_T3_OFFER_POOL))
                elif rid == "trait_emblem":
                    # Official Season 12 Trusty Trait: offers the emblem for your MOST COMMON
                    # board trait (ruler bonus & existing emblems included; ties broken randomly).
                    board_names = list(dict.fromkeys(n for n, _ in self.select_field()))
                    b_counts = trait_counts(board_names)
                    if self.ruler_type == "barbarian_king":
                        b_counts["clan"] = b_counts.get("clan", 0) + 1
                    for tr_k, tr_v in self.mods["extra_traits"].items():
                        b_counts[tr_k] = b_counts.get(tr_k, 0) + tr_v
                    if b_counts:
                        max_c = max(b_counts.values())
                        top_traits = [t for t, c in b_counts.items() if c == max_c and t in ALL_TRAITS]
                        tr_pick = q_rng.choice(top_traits) if top_traits else q_rng.choice(ALL_TRAITS)
                    else:
                        tr_pick = q_rng.choice(ALL_TRAITS)
                    display_offer.append(f"trait_emblem_{tr_pick}")
                else:
                    display_offer.append(rid)

            ecfg_q = getattr(self.planner, "expectimax_config", None)
            use_planner_quest = (
                ecfg_q is not None
                and hasattr(self.planner, "choose_quest_reward")
                and (
                    ecfg_q.enable_surrogate_quests
                    or (ecfg_q.enable_turn_tree_solver and self.ruler_type == "royale_king")
                )
            )
            if use_planner_quest:
                best = self.planner.choose_quest_reward(
                    display_offer,
                    self.state,
                    tier=tier,
                    tier_scores=self.quest_scores,
                    mods=self.mods,
                    ruler_type=self.ruler_type,
                    rounds_lost=self.rounds_lost,
                )
            else:
                best = choose_ids(
                    display_offer,
                    plan=self.state.plan,
                    owned=set(self.state.copies),
                    tier=tier,
                    tier_scores=self.quest_scores,
                    copies=self.state.copies,
                    round_num=self.state.round_num,
                    hp=self.state.current_hp,
                    granular=self.granular_quests,
                )
            chosen = best if best is not None else display_offer[0]

        self.quests_claimed += 1
        self.state.rewards_taken.append(chosen)

        _T1_EQ_MAP = {
            "equipment_sword": "pekka_sword",
            "equipment_shield": "maidens_shield",
            "equipment_lance": "princes_lance",
            "equipment_harpoon": "fishermans_hook",
            "equipment_axe": "valkyries_axe",
            "equipment_potion": "lumberjacks_jar",
            "equipment_wings": "battle_healers_blessing",
            "equipment_cloak": "archer_queens_cape",
        }
        _T3_EQ_MAP = {
            "legendary_equipment_dagger": "duchess_dagger",
            "legendary_equipment_shield": "legendary_shield",
            "legendary_equipment_lance": "legendary_lance",
            "legendary_equipment_axe": "legendary_axe",
        }
        if chosen == "steady_income":
            self.steady_income_left += 5
        elif chosen == "extra_elixir":
            self.elixir += 3
        elif chosen == "merge_elixir":
            self.merge_elixir_left += 10
        elif chosen == "team_size":
            self.state.has_extra_team_size = True
        elif chosen == "equipment":
            eq = q_rng.choice(tuple(_T1_EQ_MAP.values()))
            self.mods["equipments"].append(eq)
        elif chosen in _T1_EQ_MAP:
            self.mods["equipments"].append(_T1_EQ_MAP[chosen])
        elif chosen == "legendary_equipment":
            eq = q_rng.choice(tuple(_T3_EQ_MAP.values()))
            self.mods["equipments"].append(eq)
        elif chosen in _T3_EQ_MAP:
            self.mods["equipments"].append(_T3_EQ_MAP[chosen])
        elif chosen == "trait_emblem":
            t = q_rng.choice(ALL_TRAITS)
            self.mods["extra_traits"][t] = self.mods["extra_traits"].get(t, 0) + 1
        elif chosen.startswith("trait_emblem_"):
            t = chosen.split("trait_emblem_", 1)[1]
            if t not in ALL_TRAITS:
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
            # Number of binary star merges implied by the modeled copy thresholds
            merges = bin(prev).count("1") + bin(gain).count("1") - bin(new_cnt).count("1")
            for _ in range(max(0, merges)):
                self.merges_done += 1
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


def _run_deploy_turn(p, pool, q_rng, match_modifier="none", action_callback=None):
    """Execute one full deploy phase for player `p` against the shared pool."""
    mod_rules = get_modifier(match_modifier)
    mod_known = get_modifier(p.state.modifier)

    def _record_sell_bonus():
        if mod_rules.sell_next_round_elixir > 0:
            p.next_round_sell_orbs += mod_rules.sell_next_round_elixir

    # Check Ruler Quest 2.0 milestones
    def _check_ruler_quests():
        if p.ruler_type in ("royale_king", "barbarian_king"):
            hp_lost = 10 - p.state.current_hp
            for tier, threshold in ((1, 3), (2, 6), (3, 9)):
                if hp_lost >= threshold and p.quests_claimed < tier:
                    p.claim_ruler_quest(tier, pool, q_rng)
        elif p.ruler_type == "elixir_loong":
            # Official Elixir Loong quests: Win 2 / 3 / 5 rounds
            for tier, win_req in ((1, 2), (2, 3), (3, 5)):
                if p.rounds_won >= win_req and p.quests_claimed < tier:
                    p.claim_ruler_quest(tier, pool, q_rng)
        elif p.ruler_type == "goblin_queen":
            # Season 12 Goblin Queen quests: merges / KOs with round fallback
            for tier, merge_req, rnd_fallback in ((1, 3, 3), (2, 10, 5), (3, 20, 7)):
                if (p.merges_done >= merge_req or p.state.round_num >= rnd_fallback) and p.quests_claimed < tier:
                    p.claim_ruler_quest(tier, pool, q_rng)
        else:
            # Official Spirit Empress quests: 3 / 20 / 45 merges (with round safety fallback)
            for tier, merge_req, rnd_fallback in ((1, 3, 3), (2, 20, 6), (3, 45, 9)):
                if (p.merges_done >= merge_req or p.state.round_num >= rnd_fallback) and p.quests_claimed < tier:
                    p.claim_ruler_quest(tier, pool, q_rng)

    _check_ruler_quests()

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
        if action_callback is not None:
            action_callback(p, cards, choice, tag, match_modifier)

        if choice is None and p.planner.ruler.enable_active_selling:
            wanted = p.planner._wanted_unaffordable_card(cards, p.elixir, p.state)
            if wanted is not None:
                shop_names = {c.name for c in cards}
                sellable = [
                    n for n, cnt in list(p.units.items())
                    if n not in shop_names and not p.state.is_protected(n) and cnt == 1
                ]
                if sellable:
                    ecfg_s = getattr(p.planner, "expectimax_config", None)
                    if (
                        ecfg_s is not None
                        and ecfg_s.enable_surrogate_sell_victim
                        and len(sellable) > 1
                        and hasattr(p.planner, "choose_sell_victim")
                    ):
                        victim = p.planner.choose_sell_victim(
                            sellable,
                            p.units,
                            p.state,
                            team_cap=p.team_cap(),
                            mods=p.mods,
                            ruler_type=p.ruler_type,
                            rounds_lost=p.rounds_lost,
                            power_weights=p.power_weights,
                        )
                    else:
                        victim = sellable[0]
                    p.elixir += sell_value(victim, star=1)
                    pool.release(victim, 1)
                    del p.units[victim]
                    p.state.sold(victim)
                    _record_sell_bonus()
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
                _record_sell_bonus()
                continue
            ecfg_l = getattr(p.planner, "expectimax_config", None)
            if (
                ecfg_l is not None
                and ecfg_l.enable_bench_liquidation
                and p.planner.ruler.enable_active_selling
                and hasattr(p.planner, "choose_bench_liquidation")
            ):
                liq = p.planner.choose_bench_liquidation(
                    p.units,
                    p.state,
                    cards,
                    p.elixir,
                    p.team_cap(),
                    mods=p.mods,
                    ruler_type=p.ruler_type,
                    rounds_lost=p.rounds_lost,
                    power_weights=p.power_weights,
                )
                if liq is not None and liq in p.units:
                    copies = p.units[liq]
                    st_lvl = p.state.star(liq)
                    p.elixir += sell_value(liq, star=st_lvl)
                    pool.release(liq, copies)
                    del p.units[liq]
                    p.state.sold(liq)
                    _record_sell_bonus()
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
            ecfg_v = getattr(p.planner, "expectimax_config", None)
            if (
                ecfg_v is not None
                and ecfg_v.enable_surrogate_sell_victim
                and len(victims) > 1
                and hasattr(p.planner, "choose_sell_victim")
            ):
                victim = p.planner.choose_sell_victim(
                    victims,
                    p.units,
                    p.state,
                    team_cap=p.team_cap(),
                    mods=p.mods,
                    ruler_type=p.ruler_type,
                    rounds_lost=p.rounds_lost,
                    power_weights=p.power_weights,
                )
            else:
                victim = victims[0]
            v_copies = p.units[victim]
            p.elixir += sell_value(victim, star=p.state.star(victim))
            pool.release(victim, v_copies)
            del p.units[victim]
            p.state.sold(victim)
            _record_sell_bonus()
            continue

        # Execute purchase (`invita_la_casa`: first buy each round costs 0!)
        actual_cost = 0 if (mod_rules.first_buy_free_per_round and p.state.round_buys == 0) else choice.cost
        p.elixir -= actual_cost
        pool.take(choice.name)
        p.units[choice.name] = prev_copies + 1

        if prev_copies in (1, 3, 7):
            p.merges_done += 1
            p.elixir += 1
            # Spirit Empress Season 12 Fusion Foresight: +1/merge, capped at 5/round!
            if p.ruler_type == "empress" and p.empress_bonus_this_round < 5:
                p.elixir += 1
                p.empress_bonus_this_round += 1
            if p.merge_elixir_left > 0:
                p.elixir += 1
                p.merge_elixir_left -= 1
            if p.ruler_type == "empress":
                _check_ruler_quests()

        is_cyc = tag in ("cycle", "spear_cycle", "merge_sell", "spear_merge")
        p.state.buy(
            choice.name,
            cost=actual_cost,
            is_cycle=is_cyc,
            from_merge_arrow=choice.is_merge,
        )
        p.shop = pool.draw_shop(p.unlocked_personal)
        p.state.observe_elixir(p.elixir, p.planner.ruler.loss_bonus_delta_min)

        should_sell = (
            tag in ("spear_merge", "merge_sell")
            or (
                tag == "cycle"
                and (choice.cost >= 4 or actual_cost == 0 or mod_known.immediate_sell_all_cycles)
            )
        )
        if tag == "spear_cycle":
            should_sell = not any(is_free_cycle_troop(n) for n in p.shop)
        if should_sell and choice.name in p.units:
            v_copies = p.units[choice.name]
            p.elixir += sell_value(choice.name, star=p.state.star(choice.name))
            pool.release(choice.name, v_copies)
            del p.units[choice.name]
            p.state.sold(choice.name)
            _record_sell_bonus()

    p.state.last_round_end_elixir = p.elixir


def _grant_round_income(player):
    player.elixir += ROUND_ELIXIR_INCOME
    if player.ruler_type == "elixir_loong":
        player.elixir += 1
    if player.steady_income_left > 0:
        player.elixir += 1
        player.steady_income_left -= 1
    if player.next_round_sell_orbs > 0:
        player.elixir += player.next_round_sell_orbs
        player.next_round_sell_orbs = 0


def play_4player_lobby(
    seed,
    candidate_weights,
    quest_scores=None,
    forced_quests=None,
    baseline_weights=BASELINE_WEIGHTS,
    opponent_mode="mixed",
    opponent_pool=None,
    candidate_planner_factory=None,
    scout_pool_from_round=None,
    candidate_power_weights=None,
    match_modifier="none",
    candidate_knows_modifier=True,
    candidate_granular_quests=None,
    r4_scout_miscount_prob=0.0,
    round_callback=None,
    pre_deploy_callback=None,
    candidate_ruler="royale_king",
    scouting_mode="legacy",
    use_fastfight=False,
    action_callback=None,
):
    """Simulate a full Season 12 4-player lobby until 1 winner remains."""
    if opponent_mode not in ("mixed", "legacy"):
        raise ValueError("opponent_mode must be 'mixed' or 'legacy'")
    if scouting_mode not in ("legacy", "fair_symmetric"):
        raise ValueError("scouting_mode must be 'legacy' or 'fair_symmetric'")

    shop_rng = random.Random(_seed_for(seed, 0x510F))
    pairing_rng = random.Random(_seed_for(seed, 0xA1A1))
    starter_rng = random.Random(_seed_for(seed, 0x57A7))
    opponents = _select_opponents(seed, baseline_weights, opponent_pool)
    # Independent quest streams prevent offer draws consuming other random streams.
    q_rngs = [random.Random(_seed_for(seed, 0x0E57, i)) for i in range(4)]
    pool = SharedPool(shop_rng)

    cand_rid = (
        "spirit_empress"
        if candidate_ruler == "empress"
        else str(candidate_ruler or "royale_king")
    )
    cand_sim_ruler = "empress" if cand_rid == "spirit_empress" else cand_rid
    cand_planner = (
        candidate_planner_factory(candidate_weights)
        if candidate_planner_factory is not None
        else DeployPlanner(None, None, ruler_id=cand_rid, weights=candidate_weights)
    )
    candidate = SimPlayer(
        0, f"Candidate_{cand_sim_ruler}", cand_sim_ruler,
        cand_planner,
        quest_scores=quest_scores,
        forced_quests=forced_quests,
        granular_quests=candidate_granular_quests,
        power_weights=candidate_power_weights,
        elixir=5,
    )
    if opponent_mode == "legacy":
        legacy_opponents = (
            OpponentArchetype(
                "Barbarian_King",
                "barbarian_king",
                replace(
                    baseline_weights,
                    rk_loss_rounds=0,
                    w_threshold=14.0,
                    w_carry_link=3.5,
                    mid_game_reserve=2,
                ),
            ),
            OpponentArchetype(
                "Spirit_Empress",
                "empress",
                replace(
                    baseline_weights,
                    rk_loss_rounds=0,
                    mid_game_reserve=1,
                    max_cycle_buys=6,
                ),
            ),
            OpponentArchetype("Mirror_RK", "royale_king", baseline_weights),
        )
    else:
        legacy_opponents = opponents

    def _make_opp_planner(profile):
        if getattr(profile, "planner_factory", None) is not None:
            return profile.planner_factory(profile.weights)
        rid = (
            profile.ruler_type
            if profile.ruler_type in ("royale_king", "barbarian_king", "elixir_loong", "goblin_queen")
            else ("spirit_empress" if profile.ruler_type == "empress" else "standard")
        )
        if profile.search_config is not None:
            from core.turn_search import TurnSearchPlanner
            return TurnSearchPlanner(
                None,
                None,
                ruler_id=rid,
                weights=profile.weights,
                search_config=profile.search_config,
            )
        return DeployPlanner(None, None, ruler_id=rid, weights=profile.weights)

    players = [candidate] + [
        SimPlayer(
            seat,
            profile.name,
            profile.ruler_type,
            _make_opp_planner(profile),
            elixir=5,
            power_weights=profile.power_weights,
        )
        for seat, profile in enumerate(legacy_opponents, start=1)
    ]

    match_modifier = normalize_modifier_id(match_modifier)
    if match_modifier and match_modifier != "none":
        if scouting_mode == "fair_symmetric":
            for p in players:
                p.state.modifier = match_modifier
        else:
            candidate.state.modifier = match_modifier if candidate_knows_modifier else None
        mod_prof = get_modifier(match_modifier)
        if mod_prof.start_with_dummy:
            for p in players:
                p.mods["num_dummies"] += 1
                p.state.num_dummies += 1
        if mod_prof.grants_starting_equipment:
            for p in players:
                p.mods["equipments"].append("maidens_shield")
                p.state.equipped_items.append(("maidens_shield", None))

    for p in players:
        st = starter_rng.choice(STARTING_TROOPS)
        pool.take(st)
        p.units[st] = 1
        p.shop = pool.draw_shop(p.unlocked_personal)

    fastfight_eng = None
    if use_fastfight:
        from sim.fastfight_bridge import get_default_engine
        fastfight_eng = get_default_engine()

    round_num = 1
    while sum(1 for p in players if p.alive) > 1 and round_num <= 14:
        alive_players = [p for p in players if p.alive]
        # Pre-compute this round's pairings (identical RNG draws to post-deploy) so
        # players know whether they face a ghost round during deploy, just like live UI!
        paired_order = list(alive_players)
        pairing_rng.shuffle(paired_order)
        pairings = []
        for i in range(0, len(paired_order) - 1, 2):
            pairings.append((paired_order[i], paired_order[i + 1], False))
        ghost_seats = set()
        if len(paired_order) % 2 == 1:
            ghost = pairing_rng.choice(paired_order[:-1])
            pairings.append((paired_order[-1], ghost, True))
            ghost_seats.add(paired_order[-1].seat)

        # Map each alive seat -> its exact next paired opponent (for fair symmetric scouting)
        paired_opp = {}
        for pa, pb, is_gh in pairings:
            paired_opp[pa.seat] = pb
            if not is_gh:
                paired_opp[pb.seat] = pa

        for p in alive_players:
            if round_num > 1:
                p.state.next_round()
                _grant_round_income(p)
            p.state._alive_count = len(alive_players)
            p.state._all_hps = [pl.state.current_hp if pl.alive else 0 for pl in players]
            p.state._self_slot = p.seat
            p.state.next_opp_is_ghost = p.seat in ghost_seats
            p.state.alive_opp_rulers = tuple(
                pl.ruler_type for pl in alive_players if pl.seat != p.seat
            )

        if pre_deploy_callback is not None:
            pre_deploy_callback(round_num, players, match_modifier)

        for p in alive_players:
            if (
                scouting_mode == "fair_symmetric"
                and hasattr(p.planner, "pool_tracker")
            ):
                # Fair P5 symmetric scouting: EVERY seat sees ONLY its next opponent's
                # deployed field (no hidden bench, no unscouted opponents) + decays stale info!
                pt = p.planner.pool_tracker
                pt.update_own(p.state.copies)
                pt.unlocked_personal = set(p.unlocked_personal)
                pt.prune_stale_opponents(round_num, max_age=2)
                for dead_p in players:
                    if not dead_p.alive and dead_p.seat != p.seat:
                        pt.eliminate_opponent(dead_p.seat)
                if scout_pool_from_round is None or round_num >= scout_pool_from_round:
                    opp_p = paired_opp.get(p.seat)
                    if opp_p is not None and opp_p.seat != p.seat:
                        # Convert deployed field units (not bench!) into visible copy counts
                        vis_copies = {}
                        for nm, st in opp_p.select_field():
                            vis_copies[nm] = vis_copies.get(nm, 0) + (1 if st == 1 else (2 if st == 2 else (4 if st == 3 else 8)))
                        pt.update_opponent(opp_p.seat, vis_copies, round_num=round_num)
            elif (
                scouting_mode == "legacy"
                and p.seat == 0
                and scout_pool_from_round is not None
                and round_num >= scout_pool_from_round
                and hasattr(p.planner, "pool_tracker")
            ):
                pt = p.planner.pool_tracker
                pt.update_own(p.state.copies)
                pt.unlocked_personal = set(p.unlocked_personal)
                for opp in alive_players:
                    if opp.seat != 0:
                        pt.update_opponent(opp.seat, opp.units, round_num=round_num)
                for dead_p in players:
                    if not dead_p.alive and dead_p.seat != 0:
                        pt.eliminate_opponent(dead_p.seat)
            _run_deploy_turn(
                p, pool, q_rngs[p.seat], match_modifier=match_modifier, action_callback=action_callback
            )

        if round_callback is not None:
            round_callback(round_num, players, match_modifier)

        for pairing_index, (pa, pb, pb_is_ghost) in enumerate(pairings):
            eff_pb_size = pb.team_cap()
            eff_pa_size = pa.team_cap()
            if r4_scout_miscount_prob > 0.0 and round_num == 4:
                mc_rng = random.Random(_seed_for(seed, 0x5C07, round_num, pairing_index))
                if pa.seat == 0 and eff_pb_size >= 6 and mc_rng.random() < r4_scout_miscount_prob:
                    eff_pb_size = 5
                elif pb.seat == 0 and eff_pa_size >= 6 and mc_rng.random() < r4_scout_miscount_prob:
                    eff_pa_size = 5
            fa = pa.select_field(enemy_board_size=eff_pb_size)
            fb = pb.select_field(enemy_board_size=eff_pa_size)
            b_seed = _seed_for(seed, 0xBA771E, round_num, pairing_index)
            if fastfight_eng is not None:
                out2d = fastfight_eng.simulate_one(
                    {
                        "units": [{"name": nm, "star": st} for nm, st in fa],
                        "items": list(pa.mods["equipments"]),
                        "extra_traits": dict(pa.mods["extra_traits"]),
                        "ruler": pa.ruler_type,
                        "rounds_lost": pa.rounds_lost,
                        "undead_kos": pa.mods["undead_kos"],
                        "num_dummies": pa.mods["num_dummies"],
                    },
                    {
                        "units": [{"name": nm, "star": st} for nm, st in fb],
                        "items": list(pb.mods["equipments"]),
                        "extra_traits": dict(pb.mods["extra_traits"]),
                        "ruler": pb.ruler_type,
                        "rounds_lost": pb.rounds_lost,
                        "undead_kos": pb.mods["undead_kos"],
                        "num_dummies": pb.mods["num_dummies"],
                    },
                    match_modifier=match_modifier,
                    seed=b_seed,
                )
                winner = out2d["winner"]
                surv = out2d["survivors_a"] if winner == "A" else (out2d["survivors_b"] if winner == "B" else 0)
                gob_a, gob_b = out2d["goblin_elixir_a"], out2d["goblin_elixir_b"]
                kos_a, kos_b = out2d["kos_a"], out2d["kos_b"]
            else:
                winner, surv, gob_a, gob_b, kos_a, kos_b = simulate_battle(
                    fa, pa.mods, pa.ruler_type, pa.rounds_lost,
                    fb, pb.mods, pb.ruler_type, pb.rounds_lost,
                    random.Random(b_seed),
                    match_modifier=match_modifier,
                )
            pa.elixir += gob_a
            pa.mods["undead_kos"] += kos_a
            if not pb_is_ghost:
                pb.elixir += gob_b
                pb.mods["undead_kos"] += kos_b

            # Season 12 Goblin Queen passive: ~33% chance per KO to spawn a bonus 2-elixir Goblin copy
            for pl_g, kos_g, active_g in ((pa, kos_a, True), (pb, kos_b, not pb_is_ghost)):
                if active_g and pl_g.ruler_type == "goblin_queen" and kos_g > 0:
                    gq_rng = random.Random(_seed_for(seed, 0x60B1, round_num, pl_g.seat))
                    g_cands = [u for u in ("goblin", "spear_goblin", "dart_goblin") if pool.counts.get(u, 0) > 0]
                    if g_cands and gq_rng.random() < min(0.75, 0.30 * kos_g):
                        g_u = gq_rng.choice(g_cands)
                        if pl_g.total_slots_used() < pl_g.max_total_slots() or (pl_g.units.get(g_u, 0) % 2 == 1):
                            pool.take(g_u)
                            prev_g = pl_g.units.get(g_u, 0)
                            pl_g.units[g_u] = prev_g + 1
                            pl_g.state.copies[g_u] = prev_g + 1
                            if prev_g in (1, 3, 7):
                                pl_g.merges_done += 1
                                pl_g.elixir += 1

            if winner == "A":
                pa.rounds_won += 1
                if not pb_is_ghost:
                    pb.rounds_lost += 1
                    dmg = 1 + surv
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
                            loss_rng = random.Random(_seed_for(seed, 0x1055, round_num, pb.seat))
                            pb.elixir += loss_rng.randint(4, 8)
            elif winner == "B":
                if not pb_is_ghost:
                    pb.rounds_won += 1
                pa.rounds_lost += 1
                dmg = 1 + surv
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
                        loss_rng = random.Random(_seed_for(seed, 0x1055, round_num, pa.seat))
                        pa.elixir += loss_rng.randint(4, 8)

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
        "seat_places": {p.seat: ordered.index(p) + 1 for p in players},
        "seat_trophies": {p.seat: TROPHY_BY_PLACE[ordered.index(p) + 1] for p in players},
        "seat_names": {p.seat: p.name for p in players},
        "seat_rulers": {p.seat: p.ruler_type for p in players},
        "rounds": cand.state.round_num,
        "quests": cand.quests_claimed,
        "rewards": list(cand.state.rewards_taken),
        "stars_2plus": sum(1 for _, st in final_field if st >= 2),
        "stars_3plus": sum(1 for _, st in final_field if st >= 3),
        "synergies": syns,
    }


def play_symmetric_4player_lobby(
    seed,
    seat_specs,
    match_modifier="none",
    use_fastfight=False,
    scout_pool_from_round=2,
    pre_deploy_callback=None,
    round_callback=None,
    action_callback=None,
):
    """Strictly symmetric 4-seat lobby (`scouting_mode='fair_symmetric'`, zero Seat-0 privilege).

    `seat_specs` must be a sequence of 4 `OpponentArchetype` instances (one per seat).
    Every seat shares identical scouting rules (only next paired opponent's deployed field),
    shared modifier visibility, and can run any planner (`ExpectimaxPlanner`, `PolicyNet`, etc.).
    """
    if len(seat_specs) != 4:
        raise ValueError("play_symmetric_4player_lobby requires exactly 4 seat specs")
    s0 = seat_specs[0]
    # Ensure opponent archetype names are unique for `_select_opponents`
    opps = tuple(
        replace(sp, name=f"seat{idx}_{sp.name}")
        for idx, sp in enumerate(seat_specs[1:], start=1)
    )
    return play_4player_lobby(
        seed,
        s0.weights,
        opponent_mode="mixed",
        opponent_pool=opps,
        candidate_planner_factory=s0.planner_factory,
        scout_pool_from_round=scout_pool_from_round,
        candidate_power_weights=s0.power_weights,
        match_modifier=match_modifier,
        candidate_knows_modifier=True,
        pre_deploy_callback=pre_deploy_callback,
        round_callback=round_callback,
        candidate_ruler=s0.ruler_type,
        scouting_mode="fair_symmetric",
        use_fastfight=use_fastfight,
        action_callback=action_callback,
    )


def evaluate_config(
    weights,
    seeds,
    quest_scores=None,
    forced_quests=None,
    opponent_mode="mixed",
    opponent_pool=None,
    candidate_planner_factory=None,
    scout_pool_from_round=None,
    candidate_power_weights=None,
):
    """Evaluate a (StrategyWeights, quest_scores) config across `seeds` 4-player lobbies."""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("at least one seed is required")
    res = [
        play_4player_lobby(
            s,
            weights,
            quest_scores=quest_scores,
            forced_quests=forced_quests,
            opponent_mode=opponent_mode,
            opponent_pool=opponent_pool,
            candidate_planner_factory=candidate_planner_factory,
            scout_pool_from_round=scout_pool_from_round,
            candidate_power_weights=candidate_power_weights,
        )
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
        "seeds": seeds,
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
    new_scores = m_new["trophies_list"]
    old_scores = m_old["trophies_list"]
    if len(new_scores) != len(old_scores) or not new_scores:
        raise ValueError("paired evaluations must have the same non-zero number of matches")
    if "seeds" in m_new or "seeds" in m_old:
        if m_new.get("seeds") != m_old.get("seeds"):
            raise ValueError("paired evaluations must use identical seeds in identical order")
    diffs = [a - b for a, b in zip(new_scores, old_scores)]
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
    """Compare modeled Tier 1, 2, and 3 rewards on matched simulator seeds.

    Separate random streams reduce confounding between runs. Results are
    simulator-relative and do not establish objectively optimal rewards.
    """
    print("=" * 116)
    print(
        f"PHASE A: MATCHED-SEED RULER QUEST MODEL COMPARISON "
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

        # Rank by modeled trophy value on matches where the tier is reached.
        tier_results.sort(key=lambda x: (-x[0], -x[1]))
        print(f"  => Tier {tier} Best modeled ranking: {[x[2] for x in tier_results]}")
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
    val_seeds_500 = list(range(30000, 30500))   # held out from tuning; same simulator model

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

    # --- PHASE C: Held-out simulator-seed comparison ---
    print("\n" + "=" * 116)
    print("PHASE C: HELD-OUT SIMULATOR-SEED COMPARISON (500 modeled lobbies; not real-match validation)")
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

    # Also print Quest Reward pick distribution on the held-out simulator lobbies
    pick_counts = {}
    for r in m_v2_optq["results"]:
        for rw in r["rewards"]:
            key = "troop_copy" if rw.startswith("troop_copy:") else rw
            pick_counts[key] = pick_counts.get(key, 0) + 1
    print("\nQuest rewards picked across 500 held-out simulator lobbies (v2 Champion):")
    for k, v in sorted(pick_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:22s}: {v:4d}")

    print("\nBest modeled Quest Reward Scores:")
    for tier in (1, 2, 3):
        ordered_t = sorted(opt_quest_scores[tier].items(), key=lambda x: -x[1])
        print(f"  Tier {tier}: {ordered_t}")

    print("\nWinning v2 StrategyWeights:")
    print(best_w)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_tournament()
