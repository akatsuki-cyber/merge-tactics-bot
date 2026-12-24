"""
Troop positioning roles and combat value scoring for Season 12 Merge Tactics.

Roles follow pro Season 12 positioning guides:
- `front`: high-HP tanks and bruisers placed across row 0 to absorb aggro,
  interrupt spinners/carries, and wall off the backline.
- `mid`: melee DPS and assassins placed on row 1 behind primary tanks so they
  do not eat opening burst damage.
- `back`: ranged carries and supports tucked into row 3 corners behind tanks
  (limits adjacent enemy melee attackers and improves survival vs Assassins).
"""

from dataclasses import dataclass

from config.target_comp import TIER_SCORE, _TIER_OF
from config.traits import shared_traits_with, synergies_broken_if_removed, thresholds_completed
from config.unit_costs import unit_costs


@dataclass(frozen=True)
class PowerWeights:
    """Tunable board-valuation weights for `combat_power()` (P3-exposable)."""

    star2_power: float = 80.0
    star3_power: float = 93.4362
    star4_power: float = 240.0
    synergy_weight: float = 13.0087
    cost_weight: float = 1.9026
    tier_weight: float = 1.6119
    carry_link_weight: float = 5.8887


DEFAULT_POWER_WEIGHTS = PowerWeights()

TROOP_ROLES = {
    # Frontline tanks & bruisers (Row 0)
    "mega_knight": "front",
    "giant": "front",
    "pekka": "front",
    "giant_skeleton": "front",
    "golden_knight": "front",
    "dark_prince": "front",
    "valkyrie": "front",
    "boss_bandit": "front",
    "skeleton_king": "front",
    "knight": "front",
    "goblin_machine": "front",
    "royal_giant": "front",
    "trait_dummy": "front",
    # Mid-row melee DPS & assassins (Row 1)
    "mini_pekka": "mid",
    "barbarian": "mid",
    "bandit": "mid",
    "goblin": "mid",
    "royal_ghost": "mid",
    "goblin_demolisher": "mid",
    # Backline ranged carries & supports (Row 3 corners)
    "archer_queen": "back",
    "musketeer": "back",
    "princess": "back",
    "magic_archer": "back",
    "dart_goblin": "back",
    "witch": "back",
    "electro_wizard": "back",
    "executioner": "back",
    "firecracker": "back",
    "bomber": "back",
    "archer": "back",
    "spear_goblin": "back",
}

# Preferred (row, col) ordering per role (row 0 = frontline, row 3 = backline)
PREFERRED_HEXES = {
    "front": [
        (0, 2), (0, 1), (0, 3), (0, 0), (0, 4),
        (1, 2), (1, 1), (1, 3), (1, 0), (1, 4),
        (2, 2), (2, 1), (2, 3),
    ],
    "mid": [
        (1, 2), (1, 1), (1, 3), (1, 0), (1, 4),
        (0, 1), (0, 3), (0, 2), (0, 0), (0, 4),
        (2, 2), (2, 1), (2, 3),
    ],
    "back": [
        (3, 0), (3, 4), (3, 1), (3, 3), (3, 2),
        (2, 0), (2, 4), (2, 1), (2, 3), (2, 2),
        (1, 0), (1, 4),
    ],
}

STAR_BASE_POWER = {1: 10.0, 2: 50.0, 3: 120.0, 4: 240.0}
TIER_COMBAT_BONUS = {"S": 16.0, "A": 12.0, "B": 7.0, "C": 0.0, "D": -15.0}


def troop_role(name):
    """Return 'front', 'mid', or 'back' for `name` (defaults to 'front')."""
    return TROOP_ROLES.get(name, "front")


def combat_power(name, star=1, active_troops=None, carry_troops=None, power_weights=None):
    """Estimate the on-board combat value of fielding `name` at `star` level.

    Used by BoardManager and `sim/tournament_lab.py` to decide when a bench
    troop should replace a weaker troop currently standing on the arena.
    """
    pw = power_weights if power_weights is not None else DEFAULT_POWER_WEIGHTS
    active = list(active_troops or ())
    carries = list(carry_troops or ())
    if star == 2:
        base = pw.star2_power
    elif star == 3:
        base = pw.star3_power
    elif star >= 4:
        base = pw.star4_power
    else:
        base = STAR_BASE_POWER.get(star, 10.0)
    tier = pw.tier_weight * TIER_COMBAT_BONUS.get(_TIER_OF.get(name, "C"), 0.0)
    cost = float(unit_costs.get(name, 2))

    # Synergy contribution: holding an active 2/4/6 trait (if already counted)
    # or completing a 2/4/6 trait (if swapped in from bench)
    if name in active:
        synergy_pts = pw.synergy_weight * synergies_broken_if_removed(active, name)
    else:
        synergy_pts = pw.synergy_weight * thresholds_completed(active, name)

    carry_links = pw.carry_link_weight * shared_traits_with(carries, name)
    return base + tier + pw.cost_weight * cost + synergy_pts + carry_links
