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
    # Combat / bench modifiers
    boost_low_hp_carry: bool = False
    pandora_rightmost_bench: bool = False
    orb_troop_spawns: bool = False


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
    # Season 12 modifiers observed in Lot 1 gameplay (Ricky, Neal, ReTaik)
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
        description="Grants bonus trait progression during the match.",
    ),
    "youre_mine": ModifierProfile(
        id="youre_mine",
        label="You're Mine",
        description="Winning a round grants a copy of an opposing troop.",
    ),
    "trait_gift": ModifierProfile(
        id="trait_gift",
        label="Trait Gift",
        description="Grants a bonus trait emblem or dummy during the match.",
    ),
}


def get_modifier(modifier_id) -> ModifierProfile:
    """Return the `ModifierProfile` for `modifier_id` (or `DEFAULT_MODIFIER` if unknown/None)."""
    if not modifier_id:
        return DEFAULT_MODIFIER
    return MODIFIERS.get(str(modifier_id), DEFAULT_MODIFIER)
