"""
Match Modifiers registry and tactical profiles for Merge Tactics (Season 12).

Detected automatically on Round 1 via the language-independent central hexagonal
emblem (`templates/modifiers/*.png`, template matching + SIFT fallback) and used
by `DeployPlanner` / `TurnSearchPlanner` / `sim/tournament_lab.py` to adapt
economy, rolling, and comp selection.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModifierProfile:
    id: str
    label: str
    description: str
    # Economy / shop cycling modifiers
    sell_next_round_elixir: int = 0
    first_buy_free_per_round: bool = False
    extra_cycle_buys: int = 0
    immediate_sell_all_cycles: bool = False
    prefer_high_cost_free_buy: bool = False
    # Combat / bench / tile / training modifiers
    boost_low_hp_carry: bool = False
    pandora_rightmost_bench: bool = False
    orb_troop_spawns: bool = False
    tile_type: str = ""
    start_with_dummy: bool = False
    spawns_building: bool = False
    grants_starting_equipment: bool = False


DEFAULT_MODIFIER = ModifierProfile(
    id="none",
    label="Standard",
    description="No active match modifier detected.",
)

MODIFIERS = {
    "none": DEFAULT_MODIFIER,
    "negocios_fructiferos": ModifierProfile(
        id="negocios_fructiferos",
        label="Negocios fructíferos",
        description="Every troop sold grants +1 elixir orb at the start of the next round.",
        sell_next_round_elixir=1,
        extra_cycle_buys=2,
        immediate_sell_all_cycles=True,
    ),
    "invita_la_casa": ModifierProfile(
        id="invita_la_casa",
        label="Invita la casa",
        description="The first troop bought each round is free (0 elixir).",
        first_buy_free_per_round=True,
        prefer_high_cost_free_buy=True,
    ),
    "bebida_monstruosa": ModifierProfile(
        id="bebida_monstruosa",
        label="Bebida monstruosa",
        description="At combat start, lowest-HP troop gains +100% HP and +50% damage.",
        boost_low_hp_carry=True,
    ),
    "orbes_por_doquier": ModifierProfile(
        id="orbes_por_doquier",
        label="Orbes por doquier",
        description="Spawns a 3-cost 1* troop orb at R1 and on every player elimination.",
        orb_troop_spawns=True,
    ),
    "el_banco_de_pandora": ModifierProfile(
        id="el_banco_de_pandora",
        label="El banco de Pandora",
        description="Each round, the rightmost bench troop transforms into a random troop of equal cost.",
        pandora_rightmost_bench=True,
    ),
    "ultimo_esfuerzo": ModifierProfile(
        id="ultimo_esfuerzo",
        label="Último esfuerzo",
        description="The last surviving troop on each side deals +100% damage.",
    ),
    # Season 12 modifiers (full 20-modifier coverage)
    "echo_bench": ModifierProfile(
        id="echo_bench",
        label="Echo Bench",
        description="Duplicates the bench troop in the Echo slot each round (favors Spear Goblin cycles).",
        extra_cycle_buys=1,
    ),
    "mystery_shop": ModifierProfile(
        id="mystery_shop",
        label="Mystery Shop",
        description="Shop offers surprise/discounted troop slots each round.",
    ),
    "trait_training": ModifierProfile(
        id="trait_training",
        label="Trait Training",
        description="Grants bonus elixir orbs when reaching trait milestones (2/3/4 active traits).",
    ),
    "youre_mine": ModifierProfile(
        id="youre_mine",
        label="You're Mine",
        description="Defeating an opposing troop grants a 1* copy of the first enemy KO.",
    ),
    "trait_gift": ModifierProfile(
        id="trait_gift",
        label="Trait Gift",
        description="Grants bonus elixir/progression per active trait during the match.",
    ),
    "merge_training": ModifierProfile(
        id="merge_training",
        label="Merge Training",
        description="Grants a 5-elixir orb at merge milestones (1/5/10 merges).",
        extra_cycle_buys=1,
    ),
    "trade_training": ModifierProfile(
        id="trade_training",
        label="Trade Training",
        description="Selling a 2* troop grants a 5-elixir orb (up to 3 times per match).",
        extra_cycle_buys=1,
    ),
    "equipment_training": ModifierProfile(
        id="equipment_training",
        label="Equipment Training",
        description="Start the match with a random equipment item.",
        grants_starting_equipment=True,
    ),
    "tile_training": ModifierProfile(
        id="tile_training",
        label="Tile Training",
        description="Jump Tile appears: the unit placed on it leaps to the enemy backline at combat start.",
        tile_type="jump",
    ),
    "building_training": ModifierProfile(
        id="building_training",
        label="Building Training",
        description="Combat start: gain an orb containing a random 2* defensive building.",
        spawns_building=True,
    ),
    "trait_dummy": ModifierProfile(
        id="trait_dummy",
        label="Trait Dummy",
        description="Start the match with a Trait Dummy carrying 2 random traits on the board.",
        start_with_dummy=True,
    ),
    "first_choice": ModifierProfile(
        id="first_choice",
        label="First Choice",
        description="Enhanced opening troop choice at Round 1.",
    ),
    "cursed_tile": ModifierProfile(
        id="cursed_tile",
        label="Cursed Tile",
        description="Cursed Tile: tiled troop loses HP over time, gains +50% damage, and explodes on KO.",
        tile_type="cursed",
    ),
    "invisibility_tile": ModifierProfile(
        id="invisibility_tile",
        label="Invisibility Tile",
        description="Invisibility Tile: tiled troop starts combat invisible for 5 seconds.",
        tile_type="invisibility",
    ),
}

# English/reference aliases -> canonical repository modifier IDs
MODIFIER_ALIASES = {
    "smart_trade": "negocios_fructiferos",
    "first_free": "invita_la_casa",
    "monster_drink": "bebida_monstruosa",
    "orb_galore": "orbes_por_doquier",
    "pandoras_bench": "el_banco_de_pandora",
    "pandora_s_bench": "el_banco_de_pandora",
    "last_stand": "ultimo_esfuerzo",
    "jump_tile": "tile_training",
    "jump": "tile_training",
    "damage_tile": "cursed_tile",
    "cursed": "cursed_tile",
    "invis_tile": "invisibility_tile",
    "invisibility": "invisibility_tile",
    "you_re_mine": "youre_mine",
}

SEASON_12_MODIFIERS = tuple(k for k in MODIFIERS if k != "none")


def normalize_modifier_id(modifier_id) -> str:
    """Normalize English/Spanish modifier aliases to canonical IDs (or 'none')."""
    if not modifier_id:
        return "none"
    key = str(modifier_id).strip().lower()
    if key in MODIFIERS:
        return key
    return MODIFIER_ALIASES.get(key, key)


def get_modifier(modifier_id) -> ModifierProfile:
    """Return the `ModifierProfile` for `modifier_id` (or `DEFAULT_MODIFIER` if unknown/None)."""
    if not modifier_id:
        return DEFAULT_MODIFIER
    norm = normalize_modifier_id(modifier_id)
    return MODIFIERS.get(norm, DEFAULT_MODIFIER)
