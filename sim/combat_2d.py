"""
Unified 2D Hex Combat Engine for Merge Tactics (Stockfish P2 — Reference Implementation).

Merges the full Season 12 tactical mechanics of `sim/tournament_lab.py` with the
real 2D 8x5 hex geometry of `core/placement_solver.py` into ONE canonical engine
matching `sim_fastfight/` (Rust) specification-for-specification:
  - 8x5 staggered hex arena (`our row 0..3` -> global `y=3..0`, `enemy row 0..3` -> `y=4..7`)
  - High-resolution tick `dt = 0.1s` (max `30.0s`, Frenzy `+65%` AS after `15.0s`)
  - Alternating tick initiative (`tick % 2 == 0` Team A first, else Team B first)
  - All 29 Season 12 troops + `trait_dummy` + `skeleton`, full 2D abilities
  - All 12 Season 12 traits (2/4/6 steps), including real Goblin 2/4/6 combat trigger
  - All 12 Season 12 equipment items bound to SPECIFIC bearer indices `(item_id, unit_idx)`
  - Combat-active modifiers (`bebida_monstruosa`, `ultimo_esfuerzo`) & all 5 rulers
  - Deterministic SplitMix64 PRNG so Python and Rust produce matched outcomes.
"""

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path

from config.modifiers import normalize_modifier_id
from config.traits import TROOP_TRAITS, trait_counts
from config.unit_roles import troop_role

ENGINE_VERSION = 2

# Arena geometry constants
ROWS_PER_SIDE = 4
COLS = 5
TOTAL_ROWS = 8
HEX_ROW_STEP = 0.8660254037844386  # sqrt(3) / 2
DT = 0.1
MAX_TICKS = 300  # 30.0s
FRENZY_START_TICK = 150  # 15.0s -> +65% attack speed
FRENZY_MULT = 1.65

STAR_HP_MULT = (1.0, 1.0, 1.78, 3.20, 5.75)
STAR_DMG_MULT = (1.0, 1.0, 1.75, 3.10, 5.50)

# Official Season 12 trait step tables (index 0=inactive, 1=2-trait, 2=4-trait, 3=6-trait)
ACE_DMG = (0.0, 0.08, 0.15, 0.30)
ACE_LS = (0.0, 0.08, 0.15, 0.30)
CLAN_HEAL = (0.0, 0.30, 0.50, 1.00)
CLAN_HASTE = (0.0, 0.15, 0.30, 0.60)
NOBLE_DMG = (0.0, 0.15, 0.30, 0.60)
NOBLE_DR = (0.0, 0.15, 0.30, 0.60)
BLASTER_HEX = (0.0, 0.10, 0.15, 0.30)
ASS_KILL_AS = (0.0, 0.50, 1.00, 2.00)
RANGER_AS = (0.0, 0.05, 0.08, 0.12)
TANK_SHIELD = (0.0, 0.50, 1.00, 2.00)
UNDEAD_KO = (0.0, 0.01, 0.02, 0.04)
WARRIOR_AS = (0.0, 0.30, 0.60, 1.20)
WARRIOR_MS = (0.0, 0.25, 0.45, 0.70)
FOREST_AS = (0.0, 0.15, 0.30, 0.60)
FOREST_CLOAK_CD = (0.0, 4.5, 3.5, 2.5)
SUPER_PRECHARGE = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
SUPER_RECAST = (0.0, 0.50, 0.50, 0.50)
# Goblin 2/4/6 real Season 12 trait: team Goblin attack speed boost + extra goblin orb/elixir procs
GOBLIN_AS = (0.0, 0.10, 0.22, 0.40)
GOBLIN_HIT_REDUCTION = (0, 1, 2, 3)

# Canonical Season 12 troop 2D combat specs:
# name -> (hp, dmg, hit_speed_s, range_hex, move_speed, ability_kind, ability_cd, ability_val)
TROOP_2D_SPECS = {
    # 2 Elixir
    "archer":            (610.0,   78.0, 1.15, 4.5, 1.40, "none",          0.0, 0.0),
    "barbarian":         (960.0,  102.0, 1.25, 1.4, 1.55, "none",          0.0, 0.0),
    "bomber":            (680.0,  126.0, 1.75, 3.6, 1.35, "splash_2",      0.0, 0.70),
    "firecracker":       (640.0,  108.0, 1.75, 4.2, 1.40, "cone_3",        0.0, 0.60),
    "goblin":            (720.0,  104.0, 1.15, 1.4, 1.75, "gob_elixir",    0.0, 6.0),
    "knight":           (1220.0,   92.0, 1.35, 1.4, 1.45, "knight_taunt",  4.0, 0.20),
    "spear_goblin":      (560.0,   84.0, 1.35, 3.5, 1.50, "none",          0.0, 0.0),
    # 3 Elixir
    "dart_goblin":       (650.0,   76.0, 0.83, 4.4, 1.55, "poison_pct",    0.0, 0.020),
    "dark_prince":      (1180.0,  132.0, 1.30, 1.5, 1.65, "dp_cleave",     0.0, 0.70),
    "executioner":      (1050.0,  128.0, 1.60, 4.0, 1.35, "line_pierce",   0.0, 0.85),
    "giant_skeleton":   (1520.0,  115.0, 1.50, 1.4, 1.30, "death_bomb",    0.0, 3.80),
    "goblin_demolisher":(1040.0,  118.0, 1.35, 3.2, 1.45, "demolisher",    0.0, 2.20),
    "magic_archer":      (720.0,   92.0, 1.10, 4.8, 1.40, "line_pierce",   0.0, 0.75),
    "musketeer":         (984.0,   98.0, 1.10, 4.4, 1.40, "musk_push",     3.5, 1.25),
    "pekka":            (1396.0,  340.0, 2.30, 1.5, 1.25, "pekka_sweep",   4.5, 1.45),
    "royal_ghost":       (860.0,  108.0, 1.60, 1.4, 1.60, "rg_cloak",      5.0, 3.00),
    "valkyrie":         (1354.0,  135.0, 1.40, 1.5, 1.45, "valk_spin",     0.0, 0.75),
    # 4 Elixir
    "bandit":           (1080.0,  162.0, 1.10, 1.4, 1.75, "dash_burst",    4.0, 1.70),
    "giant":            (1820.0,  122.0, 1.65, 1.4, 1.25, "giant_slam",    5.0, 1.50),
    "goblin_machine":   (1242.0,  112.0, 1.35, 1.5, 1.40, "gm_rocket",     4.5, 2.20),
    "mega_knight":      (1655.0,  110.0, 1.66, 1.6, 1.40, "mk_jump",       4.5, 1.40),
    "mini_pekka":       (1120.0,  245.0, 1.55, 1.4, 1.55, "mp_pancake",   12.0, 0.25),
    "princess":          (661.0,  176.0, 2.10, 5.6, 1.35, "princess_aoe",  0.0, 0.65),
    "royal_giant":      (1540.0,  148.0, 1.55, 3.6, 1.30, "rg_stun",       4.0, 1.40),
    "witch":             (840.0,   98.0, 1.30, 4.2, 1.35, "summon_skels",  4.5, 2.0),
    # 5 Elixir
    "archer_queen":      (906.0,  108.0, 1.15, 4.8, 1.45, "aq_cloak",      0.0, 0.45),
    "boss_bandit":      (1580.0,  165.0, 1.25, 1.5, 1.70, "bb_dash",       4.5, 1.55),
    "golden_knight":    (1280.0,  149.0, 1.15, 1.4, 1.70, "gk_dash",       4.0, 1.65),
    "skeleton_king":    (1620.0,  150.0, 1.45, 1.5, 1.40, "sk_cleave_sum", 5.0, 2.0),
    # Special arena objects & Season 12 defensive buildings
    "trait_dummy":       (950.0,    0.0, 99.0, 1.0, 0.00, "none",          0.0, 0.0),
    "skeleton":          (240.0,   52.0, 1.25, 1.3, 1.55, "none",          0.0, 0.0),
    "elixir_collector":  (800.0,    0.0, 99.0, 1.0, 0.00, "collector",    10.0, 1.0),
    "tesla":             (600.0,   60.0, 0.71, 2.0, 0.00, "none",          0.0, 0.0),
    "x_bow":             (600.0,  200.0, 0.50, 8.0, 0.00, "none",          0.0, 0.0),
    "mortar":            (600.0,  240.0, 2.50, 6.0, 0.00, "princess_aoe",  0.0, 0.50),
    "inferno_tower":     (800.0,   20.0, 0.50, 3.0, 0.00, "inferno_ramp",  0.0, 8.0),
    "tombstone":         (200.0,    0.0, 99.0, 1.0, 0.00, "summon_skels",  3.0, 1.0),
    "the_echo":          (600.0,    0.0, 99.0, 1.0, 0.00, "none",          0.0, 0.0),
    "cannon":            (600.0,  120.0, 0.90, 3.5, 0.00, "none",          0.0, 0.0),
}

# Season 12 exact building star tables (HP[1..4], DMG[1..4], hit_speed[1..4])
# Adapted from arapchonok/CR-Merge-Tactics-AI-Bot (MIT License) / mergetactics.gg S12.
BUILDING_IDS = frozenset({
    "elixir_collector",
    "tesla",
    "x_bow",
    "mortar",
    "inferno_tower",
    "tombstone",
    "the_echo",
    "cannon",
})

BUILDING_STAR_TABLES = {
    "elixir_collector": ((800.0, 1200.0, 1800.0, 2700.0), (0.0, 0.0, 0.0, 0.0), (99.0, 99.0, 99.0, 99.0)),
    "tesla":            ((600.0,  900.0, 1350.0, 2025.0), (60.0, 96.0, 153.0, 244.0), (0.71, 0.60, 0.50, 0.41)),
    "x_bow":            ((600.0,  900.0, 1350.0, 2025.0), (200.0, 320.0, 512.0, 819.0), (0.50, 0.42, 0.35, 0.29)),
    "mortar":           ((600.0,  900.0, 1350.0, 2025.0), (240.0, 384.0, 614.0, 982.0), (2.50, 2.08, 1.75, 1.47)),
    "inferno_tower":    ((800.0, 1200.0, 1800.0, 2700.0), (20.0, 32.0, 51.0, 81.0), (0.50, 0.42, 0.35, 0.29)),
    "tombstone":        ((200.0,  800.0, 2000.0, 4000.0), (0.0, 0.0, 0.0, 0.0), (99.0, 99.0, 99.0, 99.0)),
    "the_echo":         ((600.0,  900.0, 1350.0, 2025.0), (0.0, 0.0, 0.0, 0.0), (99.0, 99.0, 99.0, 99.0)),
    "cannon":           ((600.0,  900.0, 1350.0, 2025.0), (120.0, 192.0, 307.0, 491.0), (0.90, 0.80, 0.70, 0.60)),
}

# Measured Season 12 ability cast/windup durations in seconds (from 817 recorded fights,
# arapchonok/CR-Merge-Tactics-AI-Bot MIT). Prevents unrealistically fast fights and
# overrating expensive cast-heavy units in late rounds. Set MT_FIGHT_TEMPO=0 to disable.
ABILITY_CAST_TIME = {
    "magic_archer": 1.2,
    "knight": 1.4,
    "goblin_machine": 1.5,
    "musketeer": 1.8,
    "pekka": 2.0,
    "royal_giant": 2.0,
    "boss_bandit": 2.1,
    "witch": 2.1,
    "bandit": 2.1,
    "golden_knight": 2.1,
    "skeleton_king": 2.1,
    "giant": 2.2,
    "mega_knight": 2.4,
    "bomber": 2.7,
    "princess": 2.7,
    "archer_queen": 3.0,
    "royal_ghost": 0.0,  # stays active while invisible
}
DEFAULT_ABILITY_CAST_TIME = 2.1

# Special tile aliases
TILE_ALIASES = {
    "jump": "jump",
    "jump_tile": "jump",
    "tile_training": "jump",
    "invisibility": "invisibility",
    "invisibility_tile": "invisibility",
    "invis": "invisibility",
    "invis_tile": "invisibility",
    "cursed": "cursed",
    "cursed_tile": "cursed",
    "damage_tile": "cursed",
    "wormhole": "wormhole",
    "wormhole_tile": "wormhole",
}


def normalize_tile_id(tile_id):
    if not tile_id:
        return None
    return TILE_ALIASES.get(str(tile_id).strip().lower())


def card_level_scale(level) -> float:
    """Supercell card-level scaling relative to Level 16 reference (`1.02**(level - 16)`)."""
    if level is None or isinstance(level, bool):
        return 1.0
    try:
        lvl = int(level)
    except (TypeError, ValueError):
        return 1.0
    if 1 <= lvl < 16:
        return 1.02 ** (lvl - 16)
    return 1.0


_S12_REF_CACHE = None


def load_s12_troop_reference():
    """Load mergetactics.gg S12 Dec 8 lvl-16 troop reference table (cached)."""
    global _S12_REF_CACHE
    if _S12_REF_CACHE is None:
        ref_path = Path(__file__).resolve().parent.parent / "data" / "reference" / "troop_stats_reference.json"
        if ref_path.is_file():
            raw = json.loads(ref_path.read_text(encoding="utf-8"))
            _S12_REF_CACHE = raw.get("troops", raw) if isinstance(raw, dict) else {}
        else:
            _S12_REF_CACHE = {}
    return _S12_REF_CACHE

# Equipment ID alias normalization (live template names <-> canonical simulator IDs)
EQUIPMENT_ALIASES = {
    "equipment_sword": "pekka_sword",
    "equipment_shield": "maidens_shield",
    "equipment_lance": "princes_lance",
    "equipment_harpoon": "fishermans_hook",
    "equipment_axe": "valkyries_axe",
    "equipment_potion": "lumberjacks_jar",
    "equipment_wings": "battle_healers_blessing",
    "equipment_cloak": "archer_queens_cape",
    "legendary_equipment_shield": "legendary_shield",
    "legendary_equipment_lance": "legendary_lance",
    "legendary_equipment_axe": "legendary_axe",
    "legendary_equipment_dagger": "duchess_dagger",
    "pekkas_sword": "pekka_sword",
    "dagger": "duchess_dagger",
}

_TANK_ITEMS = frozenset({
    "maidens_shield",
    "legendary_shield",
    "fishermans_hook",
    "lumberjacks_jar",
    "battle_healers_blessing",
})


class SplitMix64:
    """Exact 64-bit SplitMix64 PRNG shared identically between Python and Rust."""

    __slots__ = ("state",)

    def __init__(self, seed=1):
        self.state = int(seed) & 0xFFFFFFFFFFFFFFFF

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_f64(self):
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))


def hex_to_world(row_global, col):
    """Convert `(row_global in 0..7, col in 0..4)` to continuous 2D hex coordinates."""
    return (float(col) + (0.5 if (int(row_global) & 1) else 0.0), float(row_global) * HEX_ROW_STEP)


def side_row_to_global(row, is_team_a):
    """Map local row (`0=frontline .. 3=backline`) into global `0..7` (`A: 3..0, B: 4..7`)."""
    r = max(0, min(ROWS_PER_SIDE - 1, int(row)))
    return (3 - r) if is_team_a else (4 + r)


def _dist2d(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def _point_to_segment_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    c1 = vx * wx + vy * wy
    if c1 <= 0.0:
        return math.hypot(px - ax, py - ay)
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        return math.hypot(px - bx, py - by)
    t = c1 / c2
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _trait_step(count):
    if count >= 6:
        return 3
    if count >= 4:
        return 2
    if count >= 2:
        return 1
    return 0


def default_layout_for_team(units):
    """Assign sensible tactical `(row, col)` coordinates when a caller passes flat `(name, star)` units."""
    used = set()
    placed = []
    f_cols = (2, 1, 3, 0, 4)
    b_cols = (0, 4, 2, 1, 3)

    def _pick(order):
        for pos in order:
            if pos not in used:
                used.add(pos)
                return pos
        for r in range(ROWS_PER_SIDE):
            for c in range(COLS):
                if (r, c) not in used:
                    used.add((r, c))
                    return (r, c)
        return (0, 2)

    for idx, u in enumerate(units):
        name = u["name"]
        role = troop_role(name)
        if u.get("row") is not None and u.get("col") is not None:
            pos = (max(0, min(3, int(u["row"]))), max(0, min(4, int(u["col"]))))
            used.add(pos)
        elif role == "front":
            pos = _pick([(0, c) for c in f_cols] + [(1, c) for c in f_cols])
        elif role == "mid":
            pos = _pick([(1, c) for c in f_cols] + [(0, c) for c in f_cols] + [(2, c) for c in f_cols])
        else:
            pos = _pick([(3, c) for c in b_cols] + [(2, c) for c in b_cols])
        placed.append((idx, pos))
    return placed


@dataclass
class Unit2D:
    name: str
    side: int  # 0 = Team A, 1 = Team B
    star: int
    x: float
    y: float
    max_hp: float
    hp: float
    shield: float
    tank_shield: float
    dmg: float
    hit_speed: float
    as_mult: float
    range_hex: float
    move_speed: float
    ability: str
    ability_cd: float
    ability_val: float
    lifesteal: float = 0.0
    dmg_reduction: float = 0.0
    clan_heal: float = 0.0
    clan_haste: float = 0.0
    is_assassin: bool = False
    ass_kill_as: float = 0.0
    is_forest: bool = False
    forest_cloak_cd: float = 0.0
    blaster_hex_bonus: float = 0.0
    ranger_per_hit: float = 0.0
    superstar_step: int = 0
    warrior_as: float = 0.0
    warrior_ms: float = 0.0
    goblin_step: int = 0
    is_summon: bool = False
    is_dummy: bool = False
    is_building: bool = False
    cursed_tile: bool = False
    # Runtime combat state
    atk_cd: float = 0.0
    abil_timer: float = 0.0
    cast_lock_timer: float = 0.0
    stun_timer: float = 0.0
    slow_timer: float = 0.0
    cloak_timer: float = 0.0
    clan_haste_timer: float = 0.0
    ass_haste_timer: float = 0.0
    jar_haste_timer: float = 0.0
    cape_haste_timer: float = 0.0
    ranger_stacks: int = 0
    goblin_hits: int = 0
    inferno_target_idx: int = -1
    inferno_hits: int = 0
    clan_triggered: bool = False
    demolisher_done: bool = False
    mp_pancake_done: bool = False
    aq_cloak_done: bool = False
    last_stand_applied: bool = False
    # Bound equipment state
    shield_hits: int = 0
    shield_knockback_stun: float = 0.0
    lance_hits: int = 0
    lance_dmg_mult: float = 0.0
    lance_stun: float = 0.0
    leg_lance_ko: bool = False
    axe_hits: int = 0
    leg_axe_hits: int = 0
    harpoon_ready: bool = False
    jar_on_ko: bool = False
    wings_on_ko: bool = False
    cloak_cape_ready: bool = False
    dagger_hits: int = 0


def _normalize_team_spec(team_spec):
    """Accept flexible team dicts (`units`, `items`, `extra_traits`, `ruler`, `rounds_lost`, `undead_kos`, `num_dummies`, `card_level`, `special_tiles`)."""
    raw_units = []
    default_lvl = team_spec.get("card_level")
    for item in team_spec.get("units") or ():
        if isinstance(item, dict):
            nm = str(item["name"])
            if nm == "stab_goblin":
                nm = "goblin"
            raw_units.append(
                {
                    "name": nm,
                    "star": max(1, min(4, int(item.get("star", 1)))),
                    "row": item.get("row"),
                    "col": item.get("col"),
                    "tile": normalize_tile_id(item.get("tile")),
                    "card_level": item.get("card_level", default_lvl),
                }
            )
        else:
            nm, st = str(item[0]), int(item[1])
            if nm == "stab_goblin":
                nm = "goblin"
            row = item[2] if len(item) >= 4 else None
            col = item[3] if len(item) >= 4 else None
            raw_units.append(
                {
                    "name": nm,
                    "star": max(1, min(4, st)),
                    "row": row,
                    "col": col,
                    "tile": None,
                    "card_level": default_lvl,
                }
            )
    raw_tiles = {}
    for k, v in (team_spec.get("special_tiles") or {}).items():
        norm_t = normalize_tile_id(v)
        if not norm_t:
            continue
        if isinstance(k, (tuple, list)) and len(k) == 2:
            raw_tiles[(int(k[0]), int(k[1]))] = norm_t
        elif isinstance(k, str) and "," in k:
            parts = k.split(",", 1)
            raw_tiles[(int(parts[0].strip()), int(parts[1].strip()))] = norm_t
    return {
        "units": raw_units,
        "items": list(team_spec.get("items") or ()),
        "extra_traits": dict(team_spec.get("extra_traits") or {}),
        "ruler": str(team_spec.get("ruler") or "royale_king"),
        "rounds_lost": int(team_spec.get("rounds_lost") or 0),
        "undead_kos": int(team_spec.get("undead_kos") or 0),
        "num_dummies": int(team_spec.get("num_dummies") or 0),
        "special_tiles": raw_tiles,
    }


def _apply_equipment(unit, eq_id):
    eq = EQUIPMENT_ALIASES.get(eq_id, eq_id)
    if eq == "pekka_sword":
        unit.dmg *= 1.50
        unit.lifesteal = max(unit.lifesteal, 0.30)
    elif eq == "maidens_shield":
        unit.shield += 0.10 * unit.max_hp
        unit.shield_hits += 5
    elif eq == "legendary_shield":
        unit.shield_hits += 5
        unit.shield_knockback_stun = max(unit.shield_knockback_stun, 0.8)
    elif eq == "princes_lance":
        unit.lance_hits += 3
        unit.lance_dmg_mult = max(unit.lance_dmg_mult, 0.10)
        unit.lance_stun = max(unit.lance_stun, 0.5)
    elif eq == "legendary_lance":
        unit.leg_lance_ko = True
    elif eq == "valkyries_axe":
        unit.axe_hits += 3
    elif eq == "legendary_axe":
        unit.leg_axe_hits += 5
    elif eq == "fishermans_hook":
        unit.harpoon_ready = True
    elif eq == "lumberjacks_jar":
        unit.as_mult *= 1.10
        unit.jar_on_ko = True
    elif eq == "battle_healers_blessing":
        unit.shield += 0.10 * unit.max_hp
        unit.wings_on_ko = True
    elif eq == "archer_queens_cape":
        unit.cloak_cape_ready = True
    elif eq == "duchess_dagger":
        unit.dagger_hits += 8


def _build_team_2d(team_spec, side, match_modifier="none", use_s12_ref_stats=False):
    spec = _normalize_team_spec(team_spec)
    mod_id = normalize_modifier_id(match_modifier)
    is_a = (side == 0)
    raw_units = spec["units"]
    placements = default_layout_for_team(raw_units)
    pos_by_idx = {idx: pos for idx, pos in placements}
    special_tiles = spec["special_tiles"]
    s12_ref = load_s12_troop_reference() if use_s12_ref_stats else {}

    names = [u["name"] for u in raw_units if u["name"] != "trait_dummy" and u["name"] not in BUILDING_IDS]
    counts = trait_counts(names)
    if spec["ruler"] == "barbarian_king":
        counts["clan"] = counts.get("clan", 0) + 1
    for tr, ex in spec["extra_traits"].items():
        counts[tr] = counts.get(tr, 0) + int(ex)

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

    ruler_as = 1.0 + (0.15 * spec["rounds_lost"] if spec["ruler"] == "barbarian_king" else 0.0)
    undead_mult = 1.0 + UNDEAD_KO[und_s] * spec["undead_kos"]

    has_explicit_tile = any(u.get("tile") for u in raw_units) or bool(special_tiles)
    mod_default_tile = {
        "tile_training": ("jump", (0, 2)),
        "cursed_tile": ("cursed", (0, 2)),
        "invisibility_tile": ("invisibility", (3, 2)),
    }.get(mod_id)
    mod_tile_idx = None
    if mod_default_tile is not None and not has_explicit_tile and raw_units:
        target_rc = mod_default_tile[1]
        cands = [
            i for i, u in enumerate(raw_units)
            if u["name"] != "trait_dummy" and u["name"] not in BUILDING_IDS
        ]
        if cands:
            mod_tile_idx = min(
                cands,
                key=lambda i: (
                    abs(pos_by_idx[i][0] - target_rc[0]) + abs(pos_by_idx[i][1] - target_rc[1]),
                    i,
                ),
            )

    units = []
    for idx, u_in in enumerate(raw_units):
        name = u_in["name"]
        st = u_in["star"]
        base_hp, base_dmg, hit_spd, rng_hex, mv_spd, abil, abil_cd, abil_val = TROOP_2D_SPECS.get(
            name, (900.0, 100.0, 1.35, 1.5, 1.45, "none", 0.0, 0.0)
        )
        is_dummy = (name in ("trait_dummy", "the_echo"))
        is_building = (name in BUILDING_IDS)
        if is_building and name in BUILDING_STAR_TABLES:
            hp_tbl, dmg_tbl, hs_tbl = BUILDING_STAR_TABLES[name]
            hp = hp_tbl[st - 1]
            dmg = dmg_tbl[st - 1]
            hit_spd = hs_tbl[st - 1]
            if name == "elixir_collector":
                abil_cd = (10.0, 8.0, 5.0, 3.0)[st - 1]
        elif use_s12_ref_stats and name in s12_ref and not is_dummy:
            ref_row = s12_ref[name]
            hp = float(ref_row["hp"][st - 1])
            dmg = float(ref_row["damage"][st - 1])
            hit_spd = float(ref_row["hit_speed"])
            rng_hex = max(1.4, float(ref_row["range"]) + 0.4)
        else:
            hp = base_hp if is_dummy else base_hp * STAR_HP_MULT[st]
            dmg = 0.0 if is_dummy else base_dmg * STAR_DMG_MULT[st]

        if not is_dummy and not is_building:
            lvl_scale = card_level_scale(u_in.get("card_level"))
            if lvl_scale != 1.0:
                hp *= lvl_scale
                dmg *= lvl_scale

        as_mult = ruler_as if not is_building else 1.0
        shield = 0.0
        tank_shield = 0.0
        lifesteal = 0.0
        dmg_red = 0.0
        traits = TROOP_TRAITS.get(name, ())
        is_ass = "assassin" in traits

        if name == "dark_prince":
            shield += 0.25 * hp
        if abil == "mp_pancake":
            abil_cd = (12.0, 12.0, 10.0, 8.0, 6.0)[st]
        elif abil == "rg_cloak":
            abil_cd = (5.0, 5.0, 4.0, 3.0, 1.0)[st]
        elif abil == "gob_elixir":
            base_hits = (6, 6, 5, 4, 3)[st]
            abil_val = float(max(2, base_hits - GOBLIN_HIT_REDUCTION[gob_s]))

        if "ace" in traits and ace_s:
            dmg *= 1.0 + ACE_DMG[ace_s]
            lifesteal = ACE_LS[ace_s]
        if "blaster" in traits and bla_s:
            rng_hex += 1.0
        if "forest" in traits and for_s:
            as_mult *= 1.0 + FOREST_AS[for_s]
        if "goblin" in traits and gob_s:
            as_mult *= 1.0 + GOBLIN_AS[gob_s]
        if "noble" in traits and nob_s:
            dmg *= 1.0 + NOBLE_DMG[nob_s]
            dmg_red = NOBLE_DR[nob_s]
        if "tank" in traits and tnk_s:
            tank_shield = hp * TANK_SHIELD[tnk_s]
        if "undead" in traits and und_s:
            hp *= undead_mult
            dmg *= undead_mult

        row_loc, col_loc = pos_by_idx[idx]
        unit_tile = u_in.get("tile") or special_tiles.get((row_loc, col_loc))
        if unit_tile is None and mod_tile_idx == idx and mod_default_tile is not None:
            unit_tile = mod_default_tile[0]

        # Mirror enemy column so symmetric layouts align properly across the center line
        col_g = col_loc if is_a else (COLS - 1 - col_loc)
        row_g = side_row_to_global(row_loc, is_a)
        if unit_tile == "wormhole" and not is_dummy and not is_building:
            row_g = (TOTAL_ROWS - 1) - row_g
        wx, wy = hex_to_world(row_g, col_g)

        start_cloak = 5.0 if (unit_tile == "invisibility" and not is_dummy) else 0.0
        is_cursed = (unit_tile == "cursed" and not is_dummy and not is_building)
        if is_cursed:
            dmg *= 1.50

        u2d = Unit2D(
            name=name,
            side=side,
            star=st,
            x=wx,
            y=wy,
            max_hp=hp,
            hp=hp,
            shield=shield,
            tank_shield=tank_shield,
            dmg=dmg,
            hit_speed=hit_spd,
            as_mult=as_mult,
            range_hex=rng_hex,
            move_speed=mv_spd,
            ability=abil,
            ability_cd=abil_cd,
            ability_val=abil_val,
            lifesteal=lifesteal,
            dmg_reduction=dmg_red,
            clan_heal=CLAN_HEAL[cln_s],
            clan_haste=CLAN_HASTE[cln_s],
            is_assassin=is_ass,
            ass_kill_as=ASS_KILL_AS[ass_s] if is_ass else 0.0,
            is_forest="forest" in traits,
            forest_cloak_cd=FOREST_CLOAK_CD[for_s] if "forest" in traits else 0.0,
            blaster_hex_bonus=BLASTER_HEX[bla_s] if "blaster" in traits else 0.0,
            ranger_per_hit=RANGER_AS[ran_s] if "ranger" in traits else 0.0,
            superstar_step=sup_s if "superstar" in traits else 0,
            warrior_as=WARRIOR_AS[war_s] if "warrior" in traits else 0.0,
            warrior_ms=WARRIOR_MS[war_s] if "warrior" in traits else 0.0,
            goblin_step=gob_s if "goblin" in traits else 0,
            is_dummy=is_dummy,
            is_building=is_building,
            cursed_tile=is_cursed,
            cloak_timer=start_cloak,
        )
        # Superstar precharge fills starting ability bar
        if u2d.superstar_step and u2d.ability_cd > 0.0:
            u2d.abil_timer = u2d.ability_cd * SUPER_PRECHARGE[u2d.superstar_step]
        # Assassin or Jump Tile opening leap onto enemy backline column!
        if (is_ass or unit_tile == "jump") and not is_dummy and not is_building:
            leap_row_g = (TOTAL_ROWS - 1) if is_a else 0
            u2d.x, u2d.y = hex_to_world(leap_row_g, col_g)
        units.append(u2d)

    # Ace Captain receives 3x Ace bonus
    real_non_dummy = [u for u in units if not u.is_dummy and not u.is_building]
    if ace_s and real_non_dummy:
        captain = max(real_non_dummy, key=lambda u: u.max_hp + 6.0 * (u.dmg / max(0.2, u.hit_speed)))
        if "ace" in TROOP_TRAITS.get(captain.name, ()):
            captain.dmg /= 1.0 + ACE_DMG[ace_s]
        captain.dmg *= 1.0 + 3.0 * ACE_DMG[ace_s]
        captain.lifesteal = 3.0 * ACE_LS[ace_s]

    # Bind equipment items to specific bearer indices (or smart fallback if index omitted)
    if real_non_dummy and spec["items"]:
        by_dps = sorted(real_non_dummy, key=lambda u: -(u.dmg / max(0.2, u.hit_speed)))
        by_hp = sorted(real_non_dummy, key=lambda u: -(u.max_hp + u.tank_shield))
        dps_i = hp_i = 0
        for item_entry in spec["items"]:
            if isinstance(item_entry, dict):
                eq_id = item_entry.get("item") or item_entry.get("id")
                b_idx = item_entry.get("unit_idx")
                b_name = item_entry.get("bearer")
            elif isinstance(item_entry, (list, tuple)) and len(item_entry) >= 2:
                eq_id, second = item_entry[0], item_entry[1]
                b_idx = second if isinstance(second, int) else None
                b_name = second if isinstance(second, str) else None
            else:
                eq_id, b_idx, b_name = str(item_entry), None, None

            eq_norm = EQUIPMENT_ALIASES.get(str(eq_id), str(eq_id))
            bearer = None
            if b_idx is not None and 0 <= b_idx < len(units) and not units[b_idx].is_dummy and not units[b_idx].is_building:
                bearer = units[b_idx]
            elif b_name:
                matches = [u for u in real_non_dummy if u.name == b_name]
                if matches:
                    bearer = max(matches, key=lambda u: u.star)
            if bearer is None:
                if eq_norm in _TANK_ITEMS:
                    bearer = by_hp[hp_i % len(by_hp)]
                    hp_i += 1
                else:
                    bearer = by_dps[dps_i % len(by_dps)]
                    dps_i += 1
            _apply_equipment(bearer, eq_norm)

    # Modifier `bebida_monstruosa` / `monster_drink`: lowest-HP real troop gains +100% HP and +50% DMG!
    if mod_id == "bebida_monstruosa" and real_non_dummy:
        monster = min(real_non_dummy, key=lambda u: (u.max_hp, u.name))
        monster.max_hp *= 2.0
        monster.hp *= 2.0
        monster.dmg *= 1.50

    # Spawn extra Trait Dummies (including `trait_dummy` modifier if none explicitly present)
    existing_dummies = sum(1 for u in units if u.is_dummy)
    target_dummies = spec["num_dummies"] + (1 if mod_id == "trait_dummy" and existing_dummies == 0 and spec["num_dummies"] == 0 else 0)
    extra_dummies = max(0, target_dummies - existing_dummies)
    for d_i in range(extra_dummies):
        d_col = (2, 1, 3, 0, 4)[d_i % 5]
        d_row_g = side_row_to_global(0, is_a)
        wx, wy = hex_to_world(d_row_g, d_col if is_a else (COLS - 1 - d_col))
        units.append(
            Unit2D(
                name="trait_dummy",
                side=side,
                star=1,
                x=wx,
                y=wy,
                max_hp=950.0,
                hp=950.0,
                shield=0.0,
                tank_shield=0.0,
                dmg=0.0,
                hit_speed=99.0,
                as_mult=1.0,
                range_hex=1.0,
                move_speed=0.0,
                ability="none",
                ability_cd=0.0,
                ability_val=0.0,
                clan_heal=CLAN_HEAL[cln_s],
                clan_haste=CLAN_HASTE[cln_s],
                is_dummy=True,
            )
        )

    return units


def _pick_target(attacker, defenders):
    """Spatial target selection: farthest for Princess, nearest visible otherwise."""
    visible = [d for d in defenders if d.hp > 0.0 and d.cloak_timer <= 0.0]
    pool = visible if visible else [d for d in defenders if d.hp > 0.0]
    if not pool:
        return None
    if attacker.ability == "princess_aoe":
        return max(pool, key=lambda d: (_dist2d(attacker.x, attacker.y, d.x, d.y), -d.hp))
    return min(pool, key=lambda d: (_dist2d(attacker.x, attacker.y, d.x, d.y), d.hp))


def _apply_hit_2d(attacker, target, raw_dmg, stun_s, allies_of_target, enemies_of_target, ko_box):
    if target.hp <= 0.0:
        return False

    if target.shield_hits > 0:
        target.shield_hits -= 1
        if (
            target.shield_knockback_stun > 0.0
            and attacker.hp > 0.0
            and attacker.tank_shield <= 0.0
            and attacker.shield_hits <= 0
        ):
            attacker.stun_timer = max(attacker.stun_timer, target.shield_knockback_stun)
        return False

    dmg = raw_dmg * (1.0 - target.dmg_reduction)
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
            attacker.hp = min(attacker.max_hp, attacker.hp + dmg * attacker.lifesteal)

        # Below-50% HP triggers
        if target.hp > 0.0 and target.hp <= 0.5 * target.max_hp:
            if target.clan_heal > 0.0 and not any(a.clan_triggered for a in allies_of_target):
                for a in allies_of_target:
                    a.clan_triggered = True
                    if a.hp > 0.0:
                        a.hp = min(a.max_hp, a.hp + a.max_hp * target.clan_heal)
                        a.clan_haste_timer = 3.0
            if target.ability == "aq_cloak" and not target.aq_cloak_done:
                target.aq_cloak_done = True
                target.cloak_timer = max(target.cloak_timer, 2.0)
                target.dmg *= 1.0 + target.ability_val
            if target.cloak_cape_ready:
                target.cloak_cape_ready = False
                target.cloak_timer = max(target.cloak_timer, 5.0)
                target.cape_haste_timer = 5.0
            if target.ability == "demolisher" and not target.demolisher_done:
                target.demolisher_done = True
                blast = target.dmg * target.ability_val
                for e in enemies_of_target:
                    if e.hp > 0.0 and _dist2d(target.x, target.y, e.x, e.y) <= 2.2:
                        e.hp -= blast * (1.0 - e.dmg_reduction)

        if target.hp <= 0.0:
            ko_box[0] += 1
            if attacker.ass_kill_as > 0.0:
                attacker.ass_haste_timer = 3.0
            if target.jar_on_ko:
                for a in allies_of_target:
                    if a.hp > 0.0 and _dist2d(target.x, target.y, a.x, a.y) <= 2.5:
                        a.jar_haste_timer = 5.0
            if target.wings_on_ko:
                for a in allies_of_target:
                    if a.hp > 0.0 and _dist2d(target.x, target.y, a.x, a.y) <= 2.5:
                        a.hp = min(a.max_hp, a.hp + 500.0)
            if target.ability == "death_bomb":
                bomb = target.dmg * target.ability_val
                for e in enemies_of_target:
                    if e.hp > 0.0 and _dist2d(target.x, target.y, e.x, e.y) <= 2.3:
                        e.hp -= bomb * (1.0 - e.dmg_reduction)
            if target.cursed_tile:
                cursed_blast = 0.25 * target.max_hp
                for e in enemies_of_target:
                    if e.hp > 0.0 and _dist2d(target.x, target.y, e.x, e.y) <= 2.0:
                        e.hp -= cursed_blast * (1.0 - e.dmg_reduction)
            return True
    return False


def _spawn_skeletons_2d(owner, team, count):
    base_hp = 240.0 * STAR_HP_MULT[owner.star]
    base_dmg = 52.0 * STAR_DMG_MULT[owner.star]
    offsets = ((-0.6, 0.3), (0.6, 0.3), (0.0, -0.5))
    for i in range(int(count)):
        ox, oy = offsets[i % len(offsets)]
        team.append(
            Unit2D(
                name="skeleton",
                side=owner.side,
                star=owner.star,
                x=max(0.0, min(4.5, owner.x + ox)),
                y=max(0.0, min(7.0 * HEX_ROW_STEP, owner.y + oy)),
                max_hp=base_hp,
                hp=base_hp,
                shield=0.0,
                tank_shield=0.0,
                dmg=base_dmg,
                hit_speed=1.25,
                as_mult=1.0,
                range_hex=1.3,
                move_speed=1.55,
                ability="none",
                ability_cd=0.0,
                ability_val=0.0,
                is_summon=True,
            )
        )


def simulate_combat_2d(
    team_a_spec,
    team_b_spec,
    match_modifier="none",
    seed=42,
    ability_time_scale=None,
    use_s12_ref_stats=None,
):
    """Run one complete deterministic 2D Hex battle at `dt = 0.1s`.

    Returns dict:
        - `winner`: `"A"`, `"B"`, or `"draw"`
        - `survivors_a`, `survivors_b`: surviving non-summon non-dummy non-building counts
        - `damage_to_a`, `damage_to_b`: exact HP damage (`1 + survivors` to loser)
        - `kos_a`, `kos_b`: total KOs scored by each side
        - `goblin_elixir_a`, `goblin_elixir_b`: combat elixir generated by Goblins / Collectors
        - `hp_frac_a`, `hp_frac_b`: remaining HP fractions
        - `duration_s`: combat duration in seconds
        - `score`: continuous evaluation score for placement optimization
    """
    if ability_time_scale is None:
        ability_time_scale = 0.0 if os.environ.get("MT_FIGHT_TEMPO", "1") == "0" else 1.0
    else:
        ability_time_scale = max(0.0, float(ability_time_scale))
    if use_s12_ref_stats is None:
        use_s12_ref_stats = os.environ.get("MT_S12_REF_STATS", "0") == "1"
    mod_id = normalize_modifier_id(match_modifier)

    rng = SplitMix64(seed)
    team_a = _build_team_2d(
        team_a_spec, side=0, match_modifier=mod_id, use_s12_ref_stats=bool(use_s12_ref_stats)
    )
    team_b = _build_team_2d(
        team_b_spec, side=1, match_modifier=mod_id, use_s12_ref_stats=bool(use_s12_ref_stats)
    )

    if not team_a and not team_b:
        return {
            "winner": "draw",
            "survivors_a": 0,
            "survivors_b": 0,
            "damage_to_a": 0,
            "damage_to_b": 0,
            "kos_a": 0,
            "kos_b": 0,
            "goblin_elixir_a": 0,
            "goblin_elixir_b": 0,
            "hp_frac_a": 0.0,
            "hp_frac_b": 0.0,
            "duration_s": 0.0,
            "score": 0.0,
        }

    # Fisherman's Hook opening pull (pulls farthest non-immune enemy adjacent + 2s slow)
    for allies, enemies in ((team_a, team_b), (team_b, team_a)):
        for u in allies:
            if u.harpoon_ready and u.hp > 0.0:
                u.harpoon_ready = False
                cands = [e for e in enemies if e.hp > 0.0 and not e.is_dummy]
                if cands:
                    victim = max(cands, key=lambda e: _dist2d(u.x, u.y, e.x, e.y))
                    if victim.tank_shield <= 0.0 and victim.shield_hits <= 0:
                        dx, dy = victim.x - u.x, victim.y - u.y
                        d = math.hypot(dx, dy)
                        if d > 1.2:
                            victim.x = u.x + (dx / d) * 1.1
                            victim.y = u.y + (dy / d) * 1.1
                        victim.slow_timer = max(victim.slow_timer, 2.0)

    init_hp_a = sum(u.max_hp for u in team_a if not u.is_dummy) or 1.0
    init_hp_b = sum(u.max_hp for u in team_b if not u.is_dummy) or 1.0

    kos_a = [0]
    kos_b = [0]
    gob_elx = [0, 0]
    forest_timer = [0.0, 0.0]
    forest_cd = [
        next((u.forest_cloak_cd for u in team_a if u.forest_cloak_cd > 0.0), 0.0),
        next((u.forest_cloak_cd for u in team_b if u.forest_cloak_cd > 0.0), 0.0),
    ]

    ticks_run = 0
    for tick in range(MAX_TICKS):
        alive_a = [u for u in team_a if u.hp > 0.0]
        alive_b = [u for u in team_b if u.hp > 0.0]
        if not alive_a or not alive_b:
            break
        ticks_run = tick + 1
        t_sec = tick * DT
        frenzy = FRENZY_MULT if tick >= FRENZY_START_TICK else 1.0

        # Modifier `ultimo_esfuerzo` / `last_stand`: last surviving non-dummy troop deals +100% DMG!
        if mod_id == "ultimo_esfuerzo":
            for alive_side in (alive_a, alive_b):
                real_alive = [
                    u for u in alive_side if not u.is_dummy and not u.is_summon and not u.is_building
                ]
                if len(real_alive) == 1 and not real_alive[0].last_stand_applied:
                    real_alive[0].last_stand_applied = True
                    real_alive[0].dmg *= 2.0

        # Forest periodic cloak cadence
        for s_idx, alive_side in ((0, alive_a), (1, alive_b)):
            if forest_cd[s_idx] > 0.0:
                forest_timer[s_idx] += DT
                if forest_timer[s_idx] >= forest_cd[s_idx]:
                    forest_timer[s_idx] -= forest_cd[s_idx]
                    f_units = [u for u in alive_side if u.is_forest]
                    if f_units:
                        weak = min(f_units, key=lambda u: u.hp)
                        weak.cloak_timer = max(weak.cloak_timer, 2.0)

        # Alternate initiative every tick (eliminates deterministic Team A bias!)
        sides_order = (
            ((0, alive_a, team_a, alive_b, team_b, kos_a), (1, alive_b, team_b, alive_a, team_a, kos_b))
            if (tick % 2 == 0)
            else ((1, alive_b, team_b, alive_a, team_a, kos_b), (0, alive_a, team_a, alive_b, team_b, kos_a))
        )

        for s_idx, attackers, allies_all, defenders, enemies_all, ko_box in sides_order:
            for u in attackers:
                if u.hp <= 0.0 or u.is_dummy:
                    continue
                if u.cloak_timer > 0.0:
                    u.cloak_timer = max(0.0, u.cloak_timer - DT)
                if u.clan_haste_timer > 0.0:
                    u.clan_haste_timer = max(0.0, u.clan_haste_timer - DT)
                if u.ass_haste_timer > 0.0:
                    u.ass_haste_timer = max(0.0, u.ass_haste_timer - DT)
                if u.jar_haste_timer > 0.0:
                    u.jar_haste_timer = max(0.0, u.jar_haste_timer - DT)
                if u.cape_haste_timer > 0.0:
                    u.cape_haste_timer = max(0.0, u.cape_haste_timer - DT)
                if u.slow_timer > 0.0:
                    u.slow_timer = max(0.0, u.slow_timer - DT)
                # Cursed Tile DoT burn (5% max HP/s) + explosion on self-burn KO
                if u.cursed_tile:
                    u.hp -= 0.05 * u.max_hp * DT
                    if u.hp <= 0.0:
                        cursed_blast = 0.25 * u.max_hp
                        for e in enemies_all:
                            if e.hp > 0.0 and _dist2d(u.x, u.y, e.x, e.y) <= 2.0:
                                e.hp -= cursed_blast * (1.0 - e.dmg_reduction)
                        continue
                if u.stun_timer > 0.0:
                    u.stun_timer = max(0.0, u.stun_timer - DT)
                    continue
                if u.cast_lock_timer > 0.0:
                    u.cast_lock_timer = max(0.0, u.cast_lock_timer - DT)
                    continue

                # Passive timed structures (Elixir Collector / Tombstone) act without needing target in range
                if u.ability == "collector" and u.ability_cd > 0.0:
                    u.abil_timer += DT
                    if u.abil_timer >= u.ability_cd:
                        u.abil_timer -= u.ability_cd
                        gob_elx[s_idx] += 1
                    continue
                if u.is_building and u.ability == "summon_skels" and u.ability_cd > 0.0:
                    u.abil_timer += DT
                    if u.abil_timer >= u.ability_cd:
                        u.abil_timer -= u.ability_cd
                        _spawn_skeletons_2d(u, allies_all, int(u.ability_val))
                    continue

                tgt = _pick_target(u, defenders)
                if tgt is None:
                    break

                dist = _dist2d(u.x, u.y, tgt.x, tgt.y)
                # Move closer if out of range (buildings are immobile)
                if dist > u.range_hex:
                    if u.is_building or u.move_speed <= 0.0:
                        continue
                    ms_mult = 1.0 + (u.warrior_ms if t_sec >= 5.0 else 0.0)
                    if u.slow_timer > 0.0:
                        ms_mult *= 0.65
                    step = min(dist - u.range_hex * 0.92, u.move_speed * ms_mult * DT)
                    if step > 0.0 and dist > 1e-6:
                        u.x += (tgt.x - u.x) / dist * step
                        u.y += (tgt.y - u.y) / dist * step
                    continue

                # Effective attack speed with all trait/item/frenzy multipliers
                eff_as = u.as_mult * frenzy
                if u.warrior_as > 0.0 and t_sec >= 5.0:
                    eff_as *= 1.0 + u.warrior_as
                if u.ranger_per_hit > 0.0 and u.ranger_stacks > 0:
                    eff_as *= 1.0 + u.ranger_per_hit * u.ranger_stacks
                if u.clan_haste_timer > 0.0:
                    eff_as *= 1.0 + u.clan_haste
                if u.ass_haste_timer > 0.0:
                    eff_as *= 1.0 + u.ass_kill_as
                if u.jar_haste_timer > 0.0:
                    eff_as *= 1.30
                if u.cape_haste_timer > 0.0:
                    eff_as *= 1.30
                if u.dagger_hits > 0:
                    eff_as *= 2.80
                if u.slow_timer > 0.0:
                    eff_as *= 0.70

                # Ability cooldown tick
                cast_now = False
                if u.ability_cd > 0.0:
                    u.abil_timer += DT
                    if u.abil_timer >= u.ability_cd:
                        if u.ability == "mp_pancake":
                            if not u.mp_pancake_done:
                                u.mp_pancake_done = True
                                u.hp = min(u.max_hp, u.hp + 0.30 * u.max_hp)
                                u.dmg *= 1.0 + u.ability_val
                        else:
                            cast_now = True
                            if u.superstar_step and rng.next_f64() < SUPER_RECAST[u.superstar_step]:
                                u.abil_timer = u.ability_cd * 0.50
                            else:
                                u.abil_timer = 0.0

                if cast_now:
                    if u.ability == "summon_skels":
                        _spawn_skeletons_2d(u, allies_all, int(u.ability_val))
                    elif u.ability == "sk_cleave_sum":
                        for e in defenders:
                            if e.hp > 0.0 and _dist2d(u.x, u.y, e.x, e.y) <= 1.9:
                                _apply_hit_2d(u, e, u.dmg * 1.15, 0.0, enemies_all, allies_all, ko_box)
                        _spawn_skeletons_2d(u, allies_all, int(u.ability_val))
                    elif u.ability == "mk_jump":
                        u.x, u.y = tgt.x, tgt.y
                        for e in defenders:
                            if e.hp > 0.0 and _dist2d(u.x, u.y, e.x, e.y) <= 2.0:
                                _apply_hit_2d(u, e, u.dmg * u.ability_val, 0.7, enemies_all, allies_all, ko_box)
                    elif u.ability == "gm_rocket":
                        far = max((e for e in defenders if e.hp > 0.0), key=lambda e: _dist2d(u.x, u.y, e.x, e.y), default=tgt)
                        for e in defenders:
                            if e.hp > 0.0 and _dist2d(far.x, far.y, e.x, e.y) <= 1.8:
                                _apply_hit_2d(u, e, u.dmg * u.ability_val, 0.5, enemies_all, allies_all, ko_box)
                    elif u.ability in ("dash_burst", "bb_dash", "gk_dash"):
                        u.x, u.y = tgt.x, tgt.y
                        _apply_hit_2d(u, tgt, u.dmg * u.ability_val, 0.4, enemies_all, allies_all, ko_box)
                    elif u.ability == "giant_slam":
                        _apply_hit_2d(u, tgt, u.dmg * u.ability_val, 0.6, enemies_all, allies_all, ko_box)
                        if tgt.hp > 0.0 and tgt.tank_shield <= 0.0 and tgt.shield_hits <= 0:
                            push_y = 1.0 if s_idx == 0 else -1.0
                            tgt.y = max(0.0, min(7.0 * HEX_ROW_STEP, tgt.y + push_y))
                    elif u.ability == "musk_push":
                        _apply_hit_2d(u, tgt, u.dmg * u.ability_val, 0.5, enemies_all, allies_all, ko_box)
                    elif u.ability == "pekka_sweep":
                        for e in defenders:
                            if e.hp > 0.0 and _dist2d(u.x, u.y, e.x, e.y) <= 1.8:
                                _apply_hit_2d(u, e, u.dmg * u.ability_val, 0.0, enemies_all, allies_all, ko_box)
                    elif u.ability == "rg_stun":
                        _apply_hit_2d(u, tgt, u.dmg * u.ability_val, 0.6, enemies_all, allies_all, ko_box)
                    elif u.ability == "knight_taunt":
                        u.shield += u.max_hp * u.ability_val
                    elif u.ability == "rg_cloak":
                        u.cloak_timer = max(u.cloak_timer, u.ability_val)

                    if ability_time_scale > 0.0:
                        cast_t = ABILITY_CAST_TIME.get(u.name, DEFAULT_ABILITY_CAST_TIME)
                        if cast_t > 0.0:
                            u.cast_lock_timer = max(u.cast_lock_timer, cast_t * ability_time_scale)
                            continue

                u.atk_cd -= DT * eff_as
                if u.atk_cd > 0.0:
                    continue
                u.atk_cd += u.hit_speed

                if u.dagger_hits > 0:
                    u.dagger_hits -= 1
                if u.ranger_per_hit > 0.0 and u.ranger_stacks < 10:
                    u.ranger_stacks += 1

                # Compute base hit damage with Blaster distance scaling & Lance/Axe modifiers
                hit_dmg = u.dmg
                if u.blaster_hex_bonus > 0.0:
                    hit_dmg *= 1.0 + u.blaster_hex_bonus * max(1.0, dist)

                stun_s = 0.0
                if u.leg_lance_ko:
                    u.leg_lance_ko = False
                    hit_dmg = max(hit_dmg, 999999.0)
                elif u.lance_hits > 0:
                    u.lance_hits -= 1
                    hit_dmg *= 1.0 + u.lance_dmg_mult
                    stun_s = max(stun_s, u.lance_stun)

                if u.ability == "poison_pct":
                    hit_dmg += tgt.max_hp * u.ability_val
                elif u.ability == "inferno_ramp":
                    tgt_id = id(tgt)
                    if u.inferno_target_idx == tgt_id:
                        u.inferno_hits += 1
                    else:
                        u.inferno_target_idx = tgt_id
                        u.inferno_hits = 1
                    ramp_mult = min(u.ability_val, float(1 << min(3, (u.inferno_hits - 1) // 2)))
                    hit_dmg *= ramp_mult

                # Goblin hit-counter -> combat elixir proc!
                if u.ability == "gob_elixir":
                    u.goblin_hits += 1
                    if u.goblin_hits >= int(u.ability_val):
                        u.goblin_hits = 0
                        gob_elx[s_idx] += (1, 1, 2, 4, 8)[u.star]

                # Resolve hit pattern (single / splash / cone / line pierce / multi-arrow / axe cleave)
                if u.leg_axe_hits > 0:
                    u.leg_axe_hits -= 1
                    for e in defenders:
                        if e.hp > 0.0 and _dist2d(u.x, u.y, e.x, e.y) <= 1.9:
                            _apply_hit_2d(u, e, hit_dmg * 1.30, stun_s, enemies_all, allies_all, ko_box)
                elif u.axe_hits > 0:
                    u.axe_hits -= 1
                    for e in defenders:
                        if e.hp > 0.0 and _dist2d(u.x, u.y, e.x, e.y) <= 1.9:
                            _apply_hit_2d(u, e, hit_dmg * 1.15, stun_s, enemies_all, allies_all, ko_box)
                elif u.ability == "aq_cloak":
                    # Archer Queen hits up to 3 nearest targets within range
                    in_rng = sorted(
                        (e for e in defenders if e.hp > 0.0 and _dist2d(u.x, u.y, e.x, e.y) <= u.range_hex + 0.5),
                        key=lambda e: _dist2d(u.x, u.y, e.x, e.y),
                    )[:3]
                    for e in (in_rng or [tgt]):
                        _apply_hit_2d(u, e, hit_dmg, stun_s, enemies_all, allies_all, ko_box)
                elif u.ability == "line_pierce":
                    # Extend ray 2.5 hexes past primary target
                    dx, dy = tgt.x - u.x, tgt.y - u.y
                    d = max(1e-6, math.hypot(dx, dy))
                    ex, ey = tgt.x + (dx / d) * 2.5, tgt.y + (dy / d) * 2.5
                    _apply_hit_2d(u, tgt, hit_dmg, stun_s, enemies_all, allies_all, ko_box)
                    for e in defenders:
                        if e is not tgt and e.hp > 0.0:
                            if _point_to_segment_dist(e.x, e.y, u.x, u.y, ex, ey) <= 0.72:
                                _apply_hit_2d(u, e, hit_dmg * u.ability_val, 0.0, enemies_all, allies_all, ko_box)
                elif u.ability in ("splash_2", "princess_aoe", "cone_3"):
                    rad = 1.65 if u.ability == "princess_aoe" else 1.45
                    _apply_hit_2d(u, tgt, hit_dmg, stun_s, enemies_all, allies_all, ko_box)
                    hits = 0
                    max_extra = 2 if u.ability == "cone_3" else (1 if u.ability == "splash_2" else 5)
                    for e in defenders:
                        if e is not tgt and e.hp > 0.0 and _dist2d(tgt.x, tgt.y, e.x, e.y) <= rad:
                            _apply_hit_2d(u, e, hit_dmg * u.ability_val, 0.0, enemies_all, allies_all, ko_box)
                            hits += 1
                            if hits >= max_extra:
                                break
                elif u.ability in ("dp_cleave", "valk_spin"):
                    rad = 1.85 if u.ability == "valk_spin" else 1.55
                    _apply_hit_2d(u, tgt, hit_dmg, stun_s, enemies_all, allies_all, ko_box)
                    for e in defenders:
                        if e is not tgt and e.hp > 0.0 and _dist2d(u.x, u.y, e.x, e.y) <= rad:
                            _apply_hit_2d(u, e, hit_dmg * u.ability_val, 0.0, enemies_all, allies_all, ko_box)
                else:
                    _apply_hit_2d(u, tgt, hit_dmg, stun_s, enemies_all, allies_all, ko_box)

    surv_a = sum(1 for u in team_a if u.hp > 0.0 and not u.is_summon and not u.is_dummy and not u.is_building)
    surv_b = sum(1 for u in team_b if u.hp > 0.0 and not u.is_summon and not u.is_dummy and not u.is_building)
    rem_hp_a = sum(max(0.0, u.hp) for u in team_a if not u.is_dummy and not u.is_summon)
    rem_hp_b = sum(max(0.0, u.hp) for u in team_b if not u.is_dummy and not u.is_summon)
    frac_a = rem_hp_a / init_hp_a
    frac_b = rem_hp_b / init_hp_b

    if surv_a > 0 and surv_b == 0:
        winner = "A"
        dmg_a, dmg_b = 0, 1 + surv_a
    elif surv_b > 0 and surv_a == 0:
        winner = "B"
        dmg_a, dmg_b = 1 + surv_b, 0
    elif frac_a > frac_b + 1e-6:
        winner = "A"
        dmg_a, dmg_b = 0, max(1, surv_a)
    elif frac_b > frac_a + 1e-6:
        winner = "B"
        dmg_a, dmg_b = max(1, surv_b), 0
    else:
        winner = "draw"
        dmg_a, dmg_b = 0, 0

    score = (
        (100.0 if winner == "A" else (-100.0 if winner == "B" else 0.0))
        + 18.0 * (surv_a - surv_b)
        + 35.0 * (frac_a - frac_b)
    )
    return {
        "winner": winner,
        "survivors_a": surv_a,
        "survivors_b": surv_b,
        "damage_to_a": dmg_a,
        "damage_to_b": dmg_b,
        "kos_a": kos_a[0],
        "kos_b": kos_b[0],
        "goblin_elixir_a": gob_elx[0],
        "goblin_elixir_b": gob_elx[1],
        "hp_frac_a": round(frac_a, 4),
        "hp_frac_b": round(frac_b, 4),
        "duration_s": round(ticks_run * DT, 2),
        "score": round(score, 3),
    }
