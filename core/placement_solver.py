"""
Tactical 4x5 hex placement solver (P2 — anti-AoE, corner-dodge, assassin-snipe).

Works directly from `state.board_map` and `state.scout_intel` (compatible with
today's `{heavy_side, backline_side, left_power, right_power}` scouting AND
future unit-level `{enemy_units: [{"name", "row", "col", "star"}]}` scouting):
- Frontline (`front`) mirrors the enemy's `heavy_side` on row 0 to absorb aggro.
- Ranged carries (`back`) dodge into the opposite row-3 corner (`corner-dodge`),
  maximizing Blaster distance scaling and survival.
- Assassins (`assassin` trait) align on the enemy's `backline_side` to delete
  opposing carries on opening leap.
- Anti-AoE / anti-line-pierce spacing penalizes clustered ranged carries and
  same-column tank-carry stacks when AoE threats (`bomber`, `firecracker`,
  `magic_archer`, `executioner`, `mega_knight`, `dark_prince`) are present or
  assumed late-game.
- Minimal-drag planning: computes exact 1-swap / 2-swap moves from the current
  board layout so live `BoardManager` stays strictly inside its time budget.

Pure Python, zero ADB/OpenCV dependency, ~0.2-1.0 ms per solve.
"""

from dataclasses import dataclass
import os

from config.traits import TROOP_TRAITS
from config.unit_roles import troop_role

ROWS = 4
COLS = 5

AOE_AND_PIERCE_THREATS = frozenset({
    "bomber",
    "firecracker",
    "magic_archer",
    "executioner",
    "mega_knight",
    "dark_prince",
    "princess",
    "witch",
    "valkyrie",
})

FRAGILE_SNIPE_TARGETS = frozenset({
    "magic_archer",
    "princess",
    "archer",
    "firecracker",
    "dart_goblin",
    "musketeer",
})

LINE_PIERCE_THREATS = frozenset({
    "magic_archer",
    "executioner",
})

# Lot 2 (ReTaik placement invariants):
# Pure meat-shields absorb opening aggro (especially against P.E.K.K.A / Mini P.E.K.K.A)
# while ability bruisers shelter in row 1 to maximize jumps / dashes / missiles.
MEAT_SHIELD_TANKS = frozenset({
    "knight",
    "giant",
    "barbarian",
    "valkyrie",
    "trait_dummy",
})

ABILITY_BRUISERS = frozenset({
    "mega_knight",
    "goblin_machine",
    "bandit",
    "boss_bandit",
    "golden_knight",
    "skeleton_king",
})

HIGH_BURST_MELEE = frozenset({
    "pekka",
    "mini_pekka",
})

SHORT_RANGE_SHOOTERS = frozenset({
    "spear_goblin",
    "bomber",
    "goblin_demolisher",
})

# Lot 3 (arapchonok empirical human-row invariant across 3,281 live units):
# 93% of ranged shooters stay in rows 2-3 and 92% of melee stay in rows 0-1,
# with roamers allowed on any row. Prevents simulator blind-spot exploits.
HUMAN_ROW_ROAMERS = frozenset({
    "mini_pekka",
    "boss_bandit",
    "goblin_demolisher",
})


def is_human_usual_row(name: str, row: int) -> bool:
    """Return True if `row` (0=front .. 3=back) respects empirical human row priors."""
    if not name or name in HUMAN_ROW_ROAMERS or name == "trait_dummy":
        return True
    role = _fast_role(name)
    if role == "back":
        return int(row) >= 2
    return int(row) <= 1


def _human_row_priors_enabled(override=None) -> bool:
    if override is not None:
        return bool(override)
    return os.environ.get("MT_HUMAN_ROW_PRIORS", "0") == "1"


@dataclass(frozen=True)
class PlacementWeights:
    """Geometric & tactical scoring weights (exposable to P3 CMA-ES)."""

    w_front_row: float = 10.0         # Row 0 bonus per frontline weight
    w_mid_row: float = 6.0            # Row 1 bonus per mid melee weight
    w_back_row: float = 10.0          # Row 3 bonus per ranged carry weight
    w_blaster_dist: float = 3.5       # Extra row-distance bonus for Blaster trait
    w_mirror_heavy: float = 5.5       # Frontline matching enemy heavy_side
    w_dodge_heavy: float = 7.0        # Backline carry dodging opposite heavy_side
    w_corner_pocket: float = 3.0      # Ranged carry tucked on col 0 or col 4
    w_assassin_align: float = 8.5     # Assassin matching enemy backline_side
    w_aoe_cluster_pen: float = 5.0    # Penalty per adjacent backline/frontline pair
    w_pierce_col_pen: float = 6.5     # Penalty per shared column between carry & tank
    w_carry_exposed_pen: float = 14.0 # Harsh penalty if carry stands on row 0/1
    w_tank_back_pen: float = 9.0      # Penalty if tank sits idle on row 2/3
    w_shield_front: float = 2.5       # Bonus when a tank covers the carry's flank


DEFAULT_PLACEMENT_WEIGHTS = PlacementWeights()


_SIDE_BY_COL = ("left", "left", "center", "right", "right")
_ASSASSIN_NAMES = frozenset(n for n, ts in TROOP_TRAITS.items() if "assassin" in ts)
_BLASTER_NAMES = frozenset(n for n, ts in TROOP_TRAITS.items() if "blaster" in ts)
_TANK_NAMES = frozenset(n for n, ts in TROOP_TRAITS.items() if "tank" in ts)
_ROLE_CACHE = {n: troop_role(n) for n in TROOP_TRAITS}
_ROLE_CACHE["trait_dummy"] = troop_role("trait_dummy")
_SPECIAL_MICRO_UNITS = (
    frozenset({"giant_skeleton", "giant", "boss_bandit", "musketeer", "archer_queen", "trait_dummy"})
    | SHORT_RANGE_SHOOTERS
    | ABILITY_BRUISERS
    | MEAT_SHIELD_TANKS
)


def _fast_role(name):
    r = _ROLE_CACHE.get(name)
    if r is None:
        r = troop_role(name)
        _ROLE_CACHE[name] = r
    return r


def _is_assassin(name):
    return name in _ASSASSIN_NAMES


def _is_blaster(name):
    return name in _BLASTER_NAMES


def _hex_dist(p1, p2):
    """Chebyshev-adjusted grid distance (1 for immediate neighbors on 4x5 board)."""
    dr = p1[0] - p2[0]
    if dr < 0:
        dr = -dr
    dc = p1[1] - p2[1]
    if dc < 0:
        dc = -dc
    return dr if dr >= dc else dc


def _side_of_col(col):
    if 0 <= col < COLS:
        return _SIDE_BY_COL[col]
    if col <= 1:
        return "left"
    if col >= 3:
        return "right"
    return "center"


def _compile_intel_ctx(scout_intel):
    """Pre-extract invariant scouting sets once per `solve_placement()` call."""
    intel = scout_intel or {}
    heavy = intel.get("heavy_side")
    back_side = intel.get("backline_side") or heavy
    enemy_units = intel.get("enemy_units") or ()
    has_aoe = False
    has_pierce = False
    has_assassin = False
    enemy_gs_cols = set()
    enemy_musk_cols = set()
    enemy_fragile_cols = set()
    enemy_burst_cols = set()
    enemy_princess_cols = []
    enemy_front_count = 0
    if enemy_units:
        for u in enemy_units:
            if not isinstance(u, dict):
                continue
            unm = u.get("name")
            if not unm:
                continue
            if unm in AOE_AND_PIERCE_THREATS:
                has_aoe = True
            if unm in LINE_PIERCE_THREATS:
                has_pierce = True
            if unm in _ASSASSIN_NAMES:
                has_assassin = True
            if _fast_role(unm) == "front":
                enemy_front_count += 1
            uc = u.get("col")
            if uc is None:
                continue
            if unm == "giant_skeleton":
                enemy_gs_cols.add(uc)
            elif unm == "musketeer":
                enemy_musk_cols.add(uc)
            elif unm == "princess":
                enemy_princess_cols.append(uc)
            if unm in FRAGILE_SNIPE_TARGETS:
                enemy_fragile_cols.add(uc)
            if unm in HIGH_BURST_MELEE:
                enemy_burst_cols.add(uc)
    else:
        has_aoe = intel.get("enemy_count", 0) >= 4
    princess_bait_col = None
    if enemy_princess_cols:
        avg_p_col = sum(enemy_princess_cols) / len(enemy_princess_cols)
        princess_bait_col = 0 if avg_p_col <= 2.0 else (COLS - 1)
    lance_col = intel.get("enemy_legendary_lance_col")
    return (
        heavy,
        back_side,
        has_aoe,
        has_pierce,
        has_assassin,
        bool(enemy_units),
        frozenset(enemy_gs_cols),
        frozenset(enemy_musk_cols),
        frozenset(enemy_fragile_cols),
        frozenset(enemy_burst_cols),
        enemy_front_count,
        princess_bait_col,
        lance_col,
    )


def _detect_enemy_threats(scout_intel):
    """Infer AoE, pierce, and assassin threat flags from `scout_intel`."""
    intel = scout_intel or {}
    enemy_units = intel.get("enemy_units") or ()
    has_aoe = False
    has_pierce = False
    has_assassin = False
    if enemy_units:
        for u in enemy_units:
            nm = u.get("name") if isinstance(u, dict) else None
            if not nm:
                continue
            if nm in AOE_AND_PIERCE_THREATS:
                has_aoe = True
            if nm in LINE_PIERCE_THREATS:
                has_pierce = True
            if _is_assassin(nm):
                has_assassin = True
    else:
        # Without unit-level names in R4+, apply moderate anti-AoE discipline
        # because Season 12 meta lobbies almost always field >= 1 splash/pierce unit.
        has_aoe = intel.get("enemy_count", 0) >= 4
        has_pierce = False
    return has_aoe, has_pierce, has_assassin


def score_layout(
    layout,
    stars=None,
    scout_intel=None,
    weights=DEFAULT_PLACEMENT_WEIGHTS,
    _ctx=None,
):
    """Score a `{(row, col): name}` board layout with tactical geometry & scouting."""
    if not layout:
        return 0.0
    star_map = stars or {}
    (
        heavy,
        back_side,
        has_aoe,
        has_pierce,
        has_assassin,
        has_enemy_units,
        enemy_gs_cols,
        enemy_musk_cols,
        enemy_fragile_cols,
        enemy_burst_cols,
        enemy_front_count,
        princess_bait_col,
        lance_col,
    ) = _ctx if _ctx is not None else _compile_intel_ctx(scout_intel)

    score = 0.0
    front_positions = []
    back_positions = []
    row0_meat_cols = []
    our_tank_count = 0
    has_any_dummy = False
    unit_items = []
    has_heavy_lr = heavy in ("left", "right")
    opp_heavy = "right" if heavy == "left" else "left"
    has_back_lr = back_side in ("left", "right")

    w_front_row = weights.w_front_row
    w_mid_row = weights.w_mid_row
    w_back_row = weights.w_back_row
    w_blaster_dist = weights.w_blaster_dist
    w_mirror_heavy = weights.w_mirror_heavy
    w_dodge_heavy = weights.w_dodge_heavy
    w_corner_pocket = weights.w_corner_pocket
    w_assassin_align = weights.w_assassin_align
    w_aoe_cluster_pen = weights.w_aoe_cluster_pen
    w_pierce_col_pen = weights.w_pierce_col_pen
    w_carry_exposed_pen = weights.w_carry_exposed_pen
    w_tank_back_pen = weights.w_tank_back_pen
    w_shield_front = weights.w_shield_front

    use_human_rows = _human_row_priors_enabled()
    for (r, c), name in layout.items():
        role = _fast_role(name)
        st = float(star_map.get(name, 1))
        # Star weight scales tactical importance (3* carry matters far more than 1* filler!)
        imp = 0.75 + 0.55 * st
        if use_human_rows and not is_human_usual_row(name, r):
            score -= 60.0 * imp
        side = _SIDE_BY_COL[c] if 0 <= c < COLS else _side_of_col(c)
        if name in _TANK_NAMES:
            our_tank_count += 1
        if r == 0 and name in MEAT_SHIELD_TANKS:
            row0_meat_cols.append(c)
        if name == "trait_dummy":
            has_any_dummy = True
        if (
            name in _SPECIAL_MICRO_UNITS
            or princess_bait_col is not None
            or lance_col is not None
        ):
            unit_items.append((r, c, name, role, st, imp))

        if role == "front":
            front_positions.append((r, c, name, imp))
            if r == 0:
                score += w_front_row * imp
            elif r == 1:
                score += w_front_row * 0.45 * imp
            else:
                score -= w_tank_back_pen * (r - 1) * imp

            if has_heavy_lr:
                if side == heavy:
                    score += w_mirror_heavy * imp
                elif side == "center":
                    score += w_mirror_heavy * 0.35 * imp

        elif role == "mid":
            if r == 1:
                score += w_mid_row * imp
            elif r == 0:
                score += w_mid_row * 0.65 * imp
            elif r == 2:
                score += w_mid_row * 0.25 * imp
            else:
                score -= w_mid_row * 0.6 * imp

        else:  # backline ranged carry / support
            back_positions.append((r, c, name, imp))
            if r == 3:
                score += w_back_row * imp
            elif r == 2:
                score += w_back_row * 0.35 * imp
            else:
                score -= w_carry_exposed_pen * (2 - r) * imp

            if name in _BLASTER_NAMES:
                score += w_blaster_dist * r * imp

            if c == 0 or c == COLS - 1:
                score += w_corner_pocket * imp
            elif has_assassin and r == 3 and (c == 1 or c == 3):
                # Slight safety if tucked behind frontline against assassins
                score += w_corner_pocket * 0.5 * imp

            if has_heavy_lr:
                if side == opp_heavy:
                    score += w_dodge_heavy * imp
                elif side == heavy:
                    score -= w_dodge_heavy * 0.45 * imp

        if name in _ASSASSIN_NAMES:
            if r <= 1:
                score += 2.5 * imp
            if has_back_lr and side == back_side:
                score += w_assassin_align * imp

    # Anti-AoE / anti-splash spacing between ranged carries and between tanks
    aoe_mult = 1.0 if has_aoe else 0.35
    aoe_pen = w_aoe_cluster_pen * aoe_mult
    n_back = len(back_positions)
    for i in range(n_back):
        r1, c1, _, imp1 = back_positions[i]
        for j in range(i + 1, n_back):
            r2, c2, _, imp2 = back_positions[j]
            if -1 <= (r1 - r2) <= 1 and -1 <= (c1 - c2) <= 1:
                score -= aoe_pen * (imp1 if imp1 < imp2 else imp2)

    front_aoe_pen = aoe_pen * 0.55
    n_front = len(front_positions)
    for i in range(n_front):
        r1, c1, _, imp1 = front_positions[i]
        for j in range(i + 1, n_front):
            r2, c2, _, imp2 = front_positions[j]
            if -1 <= (r1 - r2) <= 1 and -1 <= (c1 - c2) <= 1:
                score -= front_aoe_pen * (imp1 if imp1 < imp2 else imp2)

    # Anti-line-pierce: avoid aligning our ranged carry directly behind our tank
    pierce_pen = w_pierce_col_pen * (1.2 if has_pierce else (0.45 if has_aoe else 0.15))
    for fr, fc, _, _ in front_positions:
        for br, bc, _, bimp in back_positions:
            if fc == bc and br > fr:
                score -= pierce_pen * bimp
            elif fr == 0 and br >= 2 and (fc - bc == 1 or bc - fc == 1):
                # Diagonal cover protects carry without eating Magic Archer / Executioner pierce!
                score += w_shield_front * bimp

    # Season 12 unit-specific micro-placement (Lot 1 + Lot 2 evidence)
    has_meat_shield = bool(row0_meat_cols)
    has_dummy_at_bait = (
        princess_bait_col is not None
        and layout.get((3, princess_bait_col)) == "trait_dummy"
    )

    for r, c, name, role, st, imp in unit_items:
        if name == "giant_skeleton" and r == 0:
            # Exposed center point so death bomb detonates first into enemy frontline (Neal 13:32)
            score += (3.5 if 1 <= c <= 3 else 1.5) * imp
        elif name == "giant" and r == 0 and c in enemy_gs_cols:
            # Align Giant opposite enemy Giant Skeleton for knockback (Neal 20:37)
            score += 5.0 * imp
        elif name == "boss_bandit":
            if our_tank_count >= 4 and c in enemy_musk_cols and r == 0:
                # Under 4-Tank shield, soak Musketeer snipe lane at row 0 (Ricky 05:51)
                score += 6.0 * imp
            elif r == 1 or r == 2:
                # Offset ~2 tiles back to trigger insta-dash onto enemy backline (ReTaik 14:57)
                score += 4.5 * imp
        elif name == "musketeer" and r == 2 and c in enemy_fragile_cols:
            # Step forward to row 2 to snipe opposite fragile carry directly (ReTaik 13:05)
            score += 5.5 * imp
        elif name == "archer_queen" and front_positions and not has_assassin and has_enemy_units:
            # Archer Queen multi-arrow range optimization (ReTaik 03:44):
            # When scouting reveals enemy layout (especially <=1 frontline tank or backliners),
            # step forward to row 2 (sheltered behind tanks) so all arrows hit multiple foes!
            if r == 2:
                thin_front_bonus = 4.0 if enemy_front_count <= 1 else 1.0
                score += (w_back_row * 0.72 + thin_front_bonus) * imp
            elif r == 1 and enemy_front_count <= 1 and any(-1 <= (fc - c) <= 1 for _, fc, _, _ in front_positions):
                # Compensate exposed penalty when sheltered behind frontline against pure-ranged comp
                score += (w_carry_exposed_pen * 0.85 + 3.0) * imp
        elif name in SHORT_RANGE_SHOOTERS and r == 2 and front_positions and not has_assassin and not has_aoe:
            # Short/medium-range shooters avoid 1-2s walk-up DPS loss from row 3 (ReTaik 05:42)
            score += w_back_row * 0.55 * imp

        # Lot 2 — Protect Ability Bruisers behind pure meat-shields (ReTaik 00:07-03:42)
        if name in ABILITY_BRUISERS and has_meat_shield:
            if r == 1 and any(-1 <= (mc - c) <= 1 for mc in row0_meat_cols):
                # Outweighs row 0 front bonus so Mega Knight / Goblin Machine / Bandit shelter behind tank!
                score += 8.0 * imp
            elif r == 0 and c in enemy_burst_cols:
                # Never feed an ability bruiser head-first into enemy P.E.K.K.A / Mini P.E.K.K.A!
                score -= 7.5 * imp
        elif name in MEAT_SHIELD_TANKS and r == 0 and c in enemy_burst_cols:
            # Pure meat-shield tanks enemy P.E.K.K.A / Mini P.E.K.K.A favorably (ReTaik 06:30-08:25)
            score += 6.0 * imp

        # Lot 2 — Anti-Princess farthest-target corner bait (ReTaik 05:00-05:41)
        if princess_bait_col is not None:
            if name == "trait_dummy":
                if r == 3 and c == princess_bait_col:
                    isolated = all(
                        _hex_dist((r, c), (br, bc)) >= 2
                        for br, bc, bnm, _ in back_positions
                        if bnm != "trait_dummy"
                    )
                    score += (w_tank_back_pen * 2.4 + (11.0 if isolated else 3.0)) * imp
            elif st <= 1.0 and role == "front" and r == 3 and c == princess_bait_col and not has_any_dummy:
                isolated = all(
                    _hex_dist((r, c), (br, bc)) >= 2
                    for br, bc, _, _ in back_positions
                )
                if isolated:
                    score += (w_tank_back_pen * 2.1 + 6.0) * imp
            elif has_dummy_at_bait and role == "back" and _hex_dist((r, c), (3, princess_bait_col)) <= 1:
                score -= 6.0 * imp

        if lance_col is not None and c == lance_col:
            # Bait enemy Legendary Lance with a 1* sacrifice and move 3* carries away (ReTaik 04:33)
            if st <= 1.0:
                score += 5.0
            elif st >= 3.0:
                score -= 9.0 * imp

    # Lot 2 — Anti-Assassin backline protection (ReTaik 08:28-08:57):
    # Penalize isolated corner carries when enemy has assassins and reward AT MOST ONE
    # tank/mid protector on row 2-3, STRICTLY ONLY when >=1 front/mid unit remains on
    # row 0-1 (so we NEVER pull our sole frontline tank/bruiser like Mini P.E.K.K.A or
    # Valkyrie off row 0 and leave the frontline empty!).
    if has_assassin and back_positions:
        has_front_01 = False
        protectors = []
        for fr, fc, fnm, fimp in front_positions:
            if fr <= 1:
                has_front_01 = True
            else:
                protectors.append((fr, fc, fnm, fimp))
        for br, bc, _, bimp in back_positions:
            guarded = has_front_01 and any(_hex_dist((br, bc), (pr, pc)) <= 1 for pr, pc, _, _ in protectors)
            if guarded:
                score += 9.0 * bimp
            elif br == 3 and bc in (0, COLS - 1):
                # Isolated corner carry is free food for opening assassin leaps
                score -= 7.0 * bimp
        if has_front_01 and protectors:
            # Reward at most 1 active protector (preferring lowest-star off-tank so 3*
            # frontline carries stay on row 0/1).
            best_prot = None
            for pr, pc, pnm, pimp in protectors:
                if any(_hex_dist((pr, pc), (br, bc)) <= 1 for br, bc, _, _ in back_positions):
                    if best_prot is None or pimp < best_prot[3]:
                        best_prot = (pr, pc, pnm, pimp)
            if best_prot is not None:
                pr, _, _, pimp = best_prot
                score += (weights.w_tank_back_pen * max(1, pr - 1) + weights.w_front_row * 0.65) * pimp
        elif not has_front_01 and protectors:
            # Heavy penalty if anti-assassin pulled every single front/mid unit off row 0-1!
            score -= 22.0 * len(protectors)

    return score


def _assign_role_order(units, stars, scout_intel, strategy):
    """Build one complete tactical candidate layout for `strategy`."""
    intel = scout_intel or {}
    heavy = intel.get("heavy_side")
    back_side = intel.get("backline_side") or heavy
    used = set()
    layout = {}

    def _pick(order):
        for pos in order:
            if pos not in used:
                used.add(pos)
                return pos
        for r in range(ROWS):
            for c in range(COLS):
                if (r, c) not in used:
                    used.add((r, c))
                    return (r, c)
        return None

    # Sort highest-star units first so core carries get prime hexes!
    # In `ability_shelter`, place pure meat-shields first on row 0 so ability bruisers tuck into row 1.
    if strategy == "ability_shelter":
        ordered_units = sorted(
            units,
            key=lambda n: (0 if n in MEAT_SHIELD_TANKS else (1 if n in ABILITY_BRUISERS else 2), -stars.get(n, 1), n),
        )
    else:
        ordered_units = sorted(units, key=lambda n: (-stars.get(n, 1), n))

    # Front / Back / Mid column orders per strategy archetype
    if strategy == "mirror_dodge" and heavy in ("left", "right"):
        f_cols = (1, 0, 3, 4, 2) if heavy == "left" else (3, 4, 1, 0, 2)
        b_cols = (4, 0, 3, 1, 2) if heavy == "left" else (0, 4, 1, 3, 2)
    elif strategy == "anti_aoe_split":
        f_cols = (0, 4, 2, 1, 3)
        b_cols = (4, 0, 2, 3, 1)
    elif strategy == "wide_flank":
        f_cols = (1, 3, 0, 4, 2)
        b_cols = (0, 4, 2, 1, 3)
    elif strategy == "compact_right":
        f_cols = (3, 4, 2, 1, 0)
        b_cols = (4, 2, 0, 3, 1)
    elif strategy == "compact_left":
        f_cols = (1, 0, 2, 3, 4)
        b_cols = (0, 2, 4, 1, 3)
    elif strategy == "anti_assassin":
        f_cols = (2, 1, 3, 0, 4)
        b_cols = (2, 1, 3, 0, 4)
    else:  # standard / ability_shelter / princess_bait
        f_cols = (2, 0, 4, 1, 3)
        b_cols = (0, 4, 2, 1, 3)

    a_cols = (0, 1, 2, 3, 4) if back_side == "left" else (4, 3, 2, 1, 0)
    enemy_units = intel.get("enemy_units") or ()
    enemy_princess_cols = [
        u.get("col") for u in enemy_units
        if isinstance(u, dict) and u.get("name") == "princess" and u.get("col") is not None
    ]
    princess_bait_col = (
        (0 if (sum(enemy_princess_cols) / len(enemy_princess_cols)) <= 2.0 else (COLS - 1))
        if enemy_princess_cols
        else None
    )
    has_meat = any(n in MEAT_SHIELD_TANKS for n in ordered_units)
    front_mid_units = [n for n in ordered_units if troop_role(n) in ("front", "mid")]
    # Pick the lowest-star front/mid off-tank as back protector ONLY when >=2 front/mid exist
    # so row 0 always keeps our strongest tank/bruiser!
    back_protector_name = (
        min(front_mid_units, key=lambda n: (stars.get(n, 1), 0 if troop_role(n) == "mid" else 1))
        if (strategy == "anti_assassin" and len(front_mid_units) >= 2 and len(ordered_units) >= 3)
        else None
    )
    back_protector_assigned = False

    for name in ordered_units:
        role = troop_role(name)
        if strategy == "princess_bait" and princess_bait_col is not None and name == "trait_dummy":
            order = [(3, princess_bait_col), (3, COLS - 1 - princess_bait_col)] + [(0, c) for c in f_cols]
        elif (
            strategy == "anti_assassin"
            and back_protector_name is not None
            and name == back_protector_name
            and not back_protector_assigned
        ):
            # Tuck 1 lowest-star tank/bruiser in row 3/2 to intercept assassin leaps on our carries
            back_protector_assigned = True
            order = [(3, 1), (3, 3), (2, 2), (2, 1), (2, 3)] + [(0, c) for c in f_cols]
        elif strategy == "ability_shelter" and name in ABILITY_BRUISERS and has_meat:
            order = [(1, c) for c in f_cols] + [(0, c) for c in f_cols] + [(2, c) for c in f_cols]
        elif strategy == "ability_shelter" and name == "archer_queen":
            order = [(2, c) for c in b_cols] + [(3, c) for c in b_cols] + [(1, c) for c in b_cols]
        elif _is_assassin(name):
            order = [(1, c) for c in a_cols] + [(0, c) for c in a_cols] + [(2, c) for c in a_cols]
        elif role == "front":
            order = [(0, c) for c in f_cols] + [(1, c) for c in f_cols] + [(2, c) for c in f_cols]
        elif role == "mid":
            order = [(1, c) for c in f_cols] + [(0, c) for c in f_cols] + [(2, c) for c in f_cols]
        else:
            if strategy == "princess_bait" and princess_bait_col is not None:
                safe_b_cols = [c for c in b_cols if abs(c - princess_bait_col) >= 2] + [c for c in b_cols if abs(c - princess_bait_col) < 2]
                order = [(3, c) for c in safe_b_cols] + [(2, c) for c in safe_b_cols]
            else:
                order = [(3, c) for c in b_cols] + [(2, c) for c in b_cols] + [(1, c) for c in b_cols]
        pos = _pick(order)
        if pos is not None:
            layout[pos] = name
    return layout


def _extract_minimal_swaps(current_map, target_map, max_moves=2):
    """Return up to `max_moves` `(src_pos, dst_pos)` swaps moving `current_map` toward `target_map`.

    Evaluates single-unit improvements so partial execution (1-2 drags in a busy
    deploy timer!) always fixes the highest-impact misposition first.
    """
    if not current_map or max_moves <= 0:
        return []
    work = dict(current_map)
    swaps = []
    # Match target positions by troop name; prefer moving biggest role mismatches first
    for _ in range(max_moves):
        best_move = None
        for t_pos, t_name in target_map.items():
            if work.get(t_pos) == t_name:
                continue
            src = next((p for p, n in work.items() if n == t_name and target_map.get(p) != n), None)
            if src is None:
                continue
            # Prefer fixing row mismatches (carry on front / tank on back) first!
            row_gain = abs(src[0] - t_pos[0])
            prio = (row_gain, t_pos[0] == 3 or t_pos[0] == 0)
            if best_move is None or prio > best_move[0]:
                best_move = (prio, src, t_pos)
        if best_move is None:
            break
        _, src, dst = best_move
        swaps.append((src, dst))
        if dst in work:
            work[src], work[dst] = work[dst], work[src]
        else:
            work[dst] = work.pop(src)
    return swaps


def solve_placement(
    units,
    stars=None,
    scout_intel=None,
    current_map=None,
    max_moves=2,
    weights=DEFAULT_PLACEMENT_WEIGHTS,
):
    """Find the highest-scoring 4x5 layout and minimal swap plan from `current_map`.

    Returns a dict:
        - `layout`: best `{(row, col): name}` layout
        - `score`: tactical score of `layout`
        - `strategy`: winning archetype name
        - `current_score`: score of `current_map` (or `None`)
        - `swaps`: up to `max_moves` `(src_rc, dst_rc)` drags to apply now
        - `candidates`: ranked list of `(score, strategy, layout)`
    """
    unit_list = list(units or ())
    star_map = stars or {}
    if not unit_list and current_map:
        unit_list = list(current_map.values())

    intel_ctx = _compile_intel_ctx(scout_intel)
    has_ass = intel_ctx[4]
    has_en_princess = intel_ctx[11] is not None
    has_bruiser_and_meat = any(n in ABILITY_BRUISERS for n in unit_list) and any(
        n in MEAT_SHIELD_TANKS for n in unit_list
    )
    strategies = ["standard", "mirror_dodge", "anti_aoe_split", "wide_flank", "compact_left", "compact_right"]
    if has_bruiser_and_meat or "archer_queen" in unit_list:
        strategies.insert(1, "ability_shelter")
    if has_ass:
        strategies.insert(1, "anti_assassin")
    if has_en_princess:
        strategies.insert(1, "princess_bait")
    candidates = []
    seen = set()
    for strat in strategies:
        lay = _assign_role_order(unit_list, star_map, scout_intel, strat)
        key = tuple(sorted(lay.items()))
        if key in seen:
            continue
        seen.add(key)
        sc = score_layout(lay, stars=star_map, scout_intel=scout_intel, weights=weights, _ctx=intel_ctx)
        candidates.append((sc, strat, lay))

    if current_map:
        # Also include current layout so we never force a lateral downgrade
        cur_sc = score_layout(current_map, stars=star_map, scout_intel=scout_intel, weights=weights, _ctx=intel_ctx)
        cur_key = tuple(sorted(current_map.items()))
        if cur_key not in seen:
            candidates.append((cur_sc, "keep_current", dict(current_map)))
    else:
        cur_sc = None

    candidates.sort(key=lambda x: -x[0])
    best_sc, best_strat, best_lay = candidates[0] if candidates else (0.0, "empty", {})

    # 1-ply local hill-climb on top candidate for carry/tank corner refinements
    all_positions = tuple((r, c) for r in range(ROWS) for c in range(COLS))
    if best_lay and len(best_lay) >= 2:
        improved = True
        iters = 0
        work_hill = dict(best_lay)
        while improved and iters < 3:
            improved = False
            iters += 1
            best_move = None  # (score, src, dst)
            best_local_sc = best_sc
            occ_positions = list(work_hill.keys())
            for src in occ_positions:
                src_name = work_hill[src]
                for dst in all_positions:
                    if dst == src:
                        continue
                    dst_name = work_hill.get(dst)
                    # Avoid scoring identical occupied swap (src, dst) and (dst, src) twice
                    if dst_name is not None and dst < src:
                        continue
                    if dst_name is not None:
                        work_hill[src], work_hill[dst] = dst_name, src_name
                    else:
                        del work_hill[src]
                        work_hill[dst] = src_name
                    tsc = score_layout(work_hill, stars=star_map, scout_intel=scout_intel, weights=weights, _ctx=intel_ctx)
                    if dst_name is not None:
                        work_hill[src], work_hill[dst] = src_name, dst_name
                    else:
                        del work_hill[dst]
                        work_hill[src] = src_name
                    if tsc > best_local_sc + 1e-6:
                        best_local_sc = tsc
                        best_move = (src, dst)
            if best_move is not None:
                src, dst = best_move
                if dst in work_hill:
                    work_hill[src], work_hill[dst] = work_hill[dst], work_hill[src]
                else:
                    work_hill[dst] = work_hill.pop(src)
                best_sc = best_local_sc
                best_lay = dict(work_hill)
                best_strat = f"{best_strat}+refine"
                improved = True

    swaps = []
    if current_map and best_lay and cur_sc is not None and best_sc > cur_sc + 1.0:
        # Pick the greedy best sequence of <= max_moves swaps from current_map
        work = dict(current_map)
        best_sw_sc = cur_sc
        for _ in range(max_moves):
            best_step = None
            for src in list(work.keys()):
                src_name = work[src]
                for dst in all_positions:
                    if dst == src:
                        continue
                    dst_name = work.get(dst)
                    if dst_name is not None and dst < src:
                        continue
                    if dst_name is not None:
                        work[src], work[dst] = dst_name, src_name
                    else:
                        del work[src]
                        work[dst] = src_name
                    tsc = score_layout(work, stars=star_map, scout_intel=scout_intel, weights=weights, _ctx=intel_ctx)
                    if dst_name is not None:
                        work[src], work[dst] = src_name, dst_name
                    else:
                        del work[dst]
                        work[src] = src_name
                    if tsc > best_sw_sc + 1.0 and (best_step is None or tsc > best_step[0]):
                        best_step = (tsc, src, dst)
            if best_step is None:
                break
            best_sw_sc, src, dst = best_step
            if dst in work:
                work[src], work[dst] = work[dst], work[src]
            else:
                work[dst] = work.pop(src)
            swaps.append((src, dst))

    return {
        "layout": best_lay,
        "score": round(best_sc, 3),
        "strategy": best_strat,
        "current_score": round(cur_sc, 3) if cur_sc is not None else None,
        "swaps": swaps,
        "candidates": [(round(sc, 3), st, lay) for sc, st, lay in candidates[:5]],
    }


# ---------------------------------------------------------------------------
# P2 — Fast 2D hex micro-simulator for geometry-aware placement selection
# ---------------------------------------------------------------------------
# Lightweight provisional 1* profiles (hp, dmg, hit_speed_s, range_hex, attack_kind)
# aligned with `sim/tournament_lab.py` so zero circular import is required.
_STAR_HP = (1.0, 1.0, 1.78, 3.20, 5.75)
_STAR_DMG = (1.0, 1.0, 1.75, 3.10, 5.50)

# Synced with sim/tournament_lab.py TROOP_SPECS (29 Season 12 troops + trait_dummy)
_UNIT_2D_PROFILE = {
    # 2 Elixir
    "archer":            (610.0,  78.0, 1.15, 4.5, "single"),
    "barbarian":         (960.0, 102.0, 1.25, 1.4, "single"),
    "bomber":            (680.0, 126.0, 1.75, 3.6, "splash"),
    "firecracker":       (640.0, 108.0, 1.75, 4.2, "splash"),
    "goblin":            (720.0, 104.0, 1.15, 1.4, "single"),
    "knight":           (1220.0,  92.0, 1.35, 1.4, "single"),
    "spear_goblin":      (560.0,  84.0, 1.35, 3.8, "single"),
    # 3 Elixir
    "dart_goblin":       (650.0,  76.0, 0.83, 4.8, "single"),
    "dark_prince":      (1180.0, 132.0, 1.30, 1.6, "splash"),
    "executioner":      (1050.0, 128.0, 1.60, 4.0, "pierce"),
    "giant_skeleton":   (1520.0, 115.0, 1.50, 1.4, "single"),
    "goblin_demolisher":(1040.0, 118.0, 1.35, 3.2, "splash"),
    "magic_archer":      (720.0,  92.0, 1.10, 5.0, "pierce"),
    "musketeer":         (984.0,  98.0, 1.10, 4.6, "single"),
    "pekka":            (1396.0, 340.0, 2.30, 1.4, "single"),
    "royal_ghost":       (860.0, 108.0, 1.60, 1.4, "single"),
    "valkyrie":         (1354.0, 135.0, 1.40, 1.6, "splash"),
    # 4 Elixir
    "bandit":           (1080.0, 162.0, 1.10, 1.4, "single"),
    "giant":            (1820.0, 122.0, 1.65, 1.4, "single"),
    "goblin_machine":   (1242.0, 112.0, 1.35, 1.5, "splash"),
    "mega_knight":      (1655.0, 110.0, 1.66, 1.6, "splash"),
    "mini_pekka":       (1120.0, 245.0, 1.55, 1.4, "single"),
    "princess":          (661.0, 176.0, 2.10, 5.6, "splash"),
    "royal_giant":      (1540.0, 148.0, 1.55, 3.6, "single"),
    "witch":             (840.0,  98.0, 1.30, 4.2, "splash"),
    # 5 Elixir
    "archer_queen":      (906.0, 108.0, 1.15, 4.8, "multi_arrow"),
    "boss_bandit":      (1580.0, 165.0, 1.25, 1.5, "single"),
    "golden_knight":    (1280.0, 149.0, 1.15, 1.4, "single"),
    "skeleton_king":    (1620.0, 150.0, 1.45, 1.5, "splash"),
    # Special arena objects
    "trait_dummy":       (950.0,   0.0, 2.00, 1.0, "single"),
}


def _euclidean(p1, p2):
    dr = p1[0] - p2[0]
    dc = p1[1] - p2[1]
    return (dr * dr + dc * dc) ** 0.5


def _point_to_segment_dist(pt, a, b):
    """Perpendicular distance from `pt` to segment `a -> b` (for line-pierce)."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    wx, wy = pt[0] - a[0], pt[1] - a[1]
    vv = vx * vx + vy * vy
    if vv <= 1e-9:
        return _euclidean(pt, a)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / vv))
    proj = (a[0] + t * vx, a[1] + t * vy)
    return _euclidean(pt, proj)


def _spawn_2d_team(layout, stars, is_enemy):
    units = []
    star_map = stars or {}
    for (r, c), name in layout.items():
        prof = _UNIT_2D_PROFILE.get(name, (900.0, 100.0, 1.35, 1.5, "single"))
        hp, dmg, hs, rng_h, kind = prof
        raw_st = star_map.get((r, c), star_map.get(name, 1))
        st = min(4, max(1, int(raw_st)))
        # Full 8x5 arena: enemy occupies rows 0..3 (row 0 = farthest, row 3 = center),
        # our team occupies rows 4..7 (our row 0 -> 4 center, our row 3 -> 7 backline).
        ar = (3 - r) if is_enemy else (4 + r)
        units.append({
            "name": name,
            "r": float(ar),
            "c": float(c),
            "hp": hp * _STAR_HP[st],
            "max_hp": hp * _STAR_HP[st],
            "dmg": dmg * _STAR_DMG[st],
            "hs": hs,
            "range": rng_h,
            "kind": kind,
            "is_ass": _is_assassin(name),
            "is_blaster": _is_blaster(name),
            "cd": 0.0,
            "leaped": False,
            "dashed": False,
            "bomb_done": False,
            "kb_cd": 0.0,
            "ab_cd": 0.0,
            "is_enemy": is_enemy,
            "orig_row": r,
        })
    return units


def simulate_layout_2d(our_layout, our_stars, enemy_layout, enemy_stars, dt=0.4, max_ticks=65):
    """Fast deterministic 2D hex duel simulator (returns outcome dict in < 0.5 ms).

    Models real movement, aggro distance, Assassin opening backline leaps,
    Boss Bandit 2-tile back-offset dash, Giant Skeleton death bomb, Giant
    knockback, Firecracker self-knockback, Blaster distance, splash, and pierce.
    """
    ours = _spawn_2d_team(our_layout, our_stars, is_enemy=False)
    enemies = _spawn_2d_team(enemy_layout, enemy_stars, is_enemy=True)
    if not ours:
        return {"win": False, "alive_ours": 0, "alive_enemies": len(enemies), "hp_frac": 0.0, "score": -100.0}
    if not enemies:
        return {"win": True, "alive_ours": len(ours), "alive_enemies": 0, "hp_frac": 1.0, "score": 100.0}

    # Assassin opening leap + Boss Bandit back-offset (~2 tiles) dash onto opposite backline!
    for team, foes, leap_row in ((ours, enemies, 0.2), (enemies, ours, 6.8)):
        for u in team:
            if u["is_ass"] and not u["leaped"]:
                u["leaped"] = True
                u["r"] = leap_row
                # Snap slightly toward closest backline enemy column
                back_foes = [f for f in foes if f["hp"] > 0]
                if back_foes:
                    target = min(back_foes, key=lambda f: (abs(f["c"] - u["c"]), -f["r"] if team is enemies else f["r"]))
                    u["c"] = target["c"]
                    u["r"] = target["r"] + (0.45 if team is ours else -0.45)
            elif u["name"] == "boss_bandit" and not u["dashed"] and u["orig_row"] in (1, 2):
                u["dashed"] = True
                back_foes = [f for f in foes if f["hp"] > 0]
                if back_foes:
                    target = min(back_foes, key=lambda f: (abs(f["c"] - u["c"]), -f["r"] if team is enemies else f["r"]))
                    u["c"] = target["c"]
                    u["r"] = target["r"] + (0.65 if team is ours else -0.65)

    def _trigger_death_bombs(units_list, foes_list):
        for u in units_list:
            if u["hp"] <= 0.0 and u["name"] == "giant_skeleton" and not u["bomb_done"]:
                u["bomb_done"] = True
                bomb_dmg = u["dmg"] * 3.8
                for f in foes_list:
                    if f["hp"] > 0.0 and _euclidean((u["r"], u["c"]), (f["r"], f["c"])) <= 1.85:
                        f["hp"] -= bomb_dmg

    for tick in range(max_ticks):
        _trigger_death_bombs(ours, enemies)
        _trigger_death_bombs(enemies, ours)
        alive_o = [u for u in ours if u["hp"] > 0]
        alive_e = [u for u in enemies if u["hp"] > 0]
        if not alive_o or not alive_e:
            break
        frenzy = 1.65 if tick >= 35 else 1.0

        # Alternate tick initiative every tick to eliminate deterministic player-first bias
        sides = (
            ((alive_o, alive_e), (alive_e, alive_o))
            if (tick % 2 == 0)
            else ((alive_e, alive_o), (alive_o, alive_e))
        )
        for attackers, defenders in sides:
            for u in attackers:
                if u["hp"] <= 0:
                    continue
                foes = [f for f in defenders if f["hp"] > 0]
                if not foes:
                    break
                # Princess targets the FARTHEST enemy within her attack range (ReTaik 05:00)
                if u["name"] == "princess":
                    in_rng = [f for f in foes if _euclidean((u["r"], u["c"]), (f["r"], f["c"])) <= u["range"]]
                    if in_rng:
                        tgt = max(in_rng, key=lambda f: _euclidean((u["r"], u["c"]), (f["r"], f["c"])))
                    else:
                        tgt = min(foes, key=lambda f: _euclidean((u["r"], u["c"]), (f["r"], f["c"])))
                else:
                    tgt = min(foes, key=lambda f: _euclidean((u["r"], u["c"]), (f["r"], f["c"])))
                dist = _euclidean((u["r"], u["c"]), (tgt["r"], tgt["c"]))
                if dist > u["range"]:
                    # Move toward target (1.45 hex/s)
                    step = min(dist - u["range"] + 0.1, 1.45 * dt)
                    if dist > 1e-6:
                        u["r"] += ((tgt["r"] - u["r"]) / dist) * step
                        u["c"] += ((tgt["c"] - u["c"]) / dist) * step
                    continue

                u["cd"] += dt * frenzy
                u["kb_cd"] = max(0.0, u["kb_cd"] - dt)
                u["ab_cd"] = max(0.0, u["ab_cd"] - dt)
                if u["cd"] < u["hs"]:
                    continue
                u["cd"] -= u["hs"]
                dmg = u["dmg"]
                if u["is_blaster"]:
                    dmg *= 1.0 + 0.08 * min(6.0, dist)

                if u["kind"] == "splash":
                    for f in foes:
                        fd = _euclidean((tgt["r"], tgt["c"]), (f["r"], f["c"]))
                        if fd <= 1.45:
                            f["hp"] -= dmg * (1.0 if f is tgt else 0.65)
                elif u["kind"] == "multi_arrow":
                    # Archer Queen shoots up to 3 distinct enemies in range (ReTaik 03:44)
                    in_rng = sorted(
                        (f for f in foes if _euclidean((u["r"], u["c"]), (f["r"], f["c"])) <= u["range"]),
                        key=lambda f: _euclidean((u["r"], u["c"]), (f["r"], f["c"])),
                    )
                    targets = in_rng[:3] if in_rng else [tgt]
                    for idx_t, f in enumerate(targets):
                        f["hp"] -= dmg * (1.0 if idx_t == 0 else 0.75)
                elif u["kind"] == "pierce":
                    p0 = (u["r"], u["c"])
                    p1 = (tgt["r"], tgt["c"])
                    for f in foes:
                        if f is tgt:
                            f["hp"] -= dmg
                        elif _point_to_segment_dist((f["r"], f["c"]), p0, p1) <= 0.72:
                            f["hp"] -= dmg * 0.75
                else:
                    tgt["hp"] -= dmg

                # Ability bruiser bursts (ReTaik 00:07-03:42): staying alive behind a meat-shield pays off!
                if u["name"] == "goblin_machine" and u["ab_cd"] <= 0.0:
                    u["ab_cd"] = 3.2
                    far_tgt = max(foes, key=lambda f: _euclidean((u["r"], u["c"]), (f["r"], f["c"])))
                    for f in foes:
                        if _euclidean((far_tgt["r"], far_tgt["c"]), (f["r"], f["c"])) <= 1.35:
                            f["hp"] -= dmg * 1.35
                elif u["name"] == "mega_knight" and u["ab_cd"] <= 0.0:
                    u["ab_cd"] = 4.2
                    for f in foes:
                        if _euclidean((tgt["r"], tgt["c"]), (f["r"], f["c"])) <= 1.75:
                            f["hp"] -= dmg * 1.25

                # Giant knockback pushes frontline target away (counters Giant Skeleton bomb)
                if u["name"] == "giant" and u["kb_cd"] <= 0.0 and tgt["hp"] > 0.0:
                    u["kb_cd"] = 4.5
                    push_dir = -1.0 if not u["is_enemy"] else 1.0
                    tgt["r"] = max(0.0, min(7.0, tgt["r"] + push_dir))
                # Firecracker S12 self-knockback increases survival & Blaster distance
                elif u["name"] == "firecracker":
                    recoil = 0.35 if not u["is_enemy"] else -0.35
                    u["r"] = max(0.0, min(7.0, u["r"] + recoil))

    _trigger_death_bombs(ours, enemies)
    _trigger_death_bombs(enemies, ours)

    alive_o = [u for u in ours if u["hp"] > 0]
    alive_e = [u for u in enemies if u["hp"] > 0]
    hp_o = sum(max(0.0, u["hp"]) for u in ours) / max(1.0, sum(u["max_hp"] for u in ours))
    hp_e = sum(max(0.0, u["hp"]) for u in enemies) / max(1.0, sum(u["max_hp"] for u in enemies))
    win = len(alive_o) > len(alive_e) or (len(alive_o) == len(alive_e) and hp_o >= hp_e)
    score = (50.0 if win else 0.0) + 12.0 * (len(alive_o) - len(alive_e)) + 25.0 * (hp_o - hp_e)
    return {
        "win": win,
        "alive_ours": len(alive_o),
        "alive_enemies": len(alive_e),
        "hp_frac": round(hp_o, 4),
        "enemy_hp_frac": round(hp_e, 4),
        "score": round(score, 3),
    }


def solve_placement_sim(
    units,
    stars=None,
    scout_intel=None,
    current_map=None,
    max_moves=2,
    weights=DEFAULT_PLACEMENT_WEIGHTS,
):
    """Select the best layout by combining geometric candidates + 2D combat micro-sim.

    Falls back cleanly to geometric `solve_placement()` when unit-level enemy
    positions (`scout_intel["enemy_units"]`) are not available.
    """
    geo = solve_placement(
        units,
        stars=stars,
        scout_intel=scout_intel,
        current_map=current_map,
        max_moves=max_moves,
        weights=weights,
    )
    enemy_units = (scout_intel or {}).get("enemy_units") or ()
    if not enemy_units:
        geo["mode"] = "geometric"
        return geo

    enemy_layout = {}
    enemy_stars = {}
    for eu in enemy_units:
        if not isinstance(eu, dict) or not eu.get("name"):
            continue
        r = eu.get("row")
        c = eu.get("col")
        if r is None or c is None:
            continue
        pos = (max(0, min(ROWS - 1, int(r))), max(0, min(COLS - 1, int(c))))
        enemy_layout[pos] = eu["name"]
        enemy_stars[pos] = int(eu.get("star", 1))
    enemy_count = int((scout_intel or {}).get("enemy_count") or 0)
    if not enemy_layout or (enemy_count >= 4 and len(enemy_layout) < max(2, int(enemy_count * 0.6))):
        geo["mode"] = "geometric"
        return geo

    # Evaluate top geometric archetypes + current layout + 1-swap flips on carries
    pool = []
    seen = set()
    for _, strat, lay in geo["candidates"]:
        key = tuple(sorted(lay.items()))
        if key not in seen:
            seen.add(key)
            pool.append((strat, lay))
    if current_map:
        key = tuple(sorted(current_map.items()))
        if key not in seen:
            seen.add(key)
            pool.append(("keep_current", dict(current_map)))

    # Add horizontal-mirror & column-shift variants of the best geometric layout
    best_base = geo["layout"]
    if best_base:
        mirrored = {(r, COLS - 1 - c): n for (r, c), n in best_base.items()}
        mk = tuple(sorted(mirrored.items()))
        if mk not in seen:
            seen.add(mk)
            pool.append(("mirror_x", mirrored))

    sim_ranked = []
    for strat, lay in pool:
        out = simulate_layout_2d(lay, stars, enemy_layout, enemy_stars)
        geo_tie = 0.02 * score_layout(lay, stars=stars, scout_intel=scout_intel, weights=weights)
        sim_ranked.append((out["score"] + geo_tie, strat, lay, out))
    sim_ranked.sort(key=lambda x: -x[0])

    best_score, best_strat, best_lay, best_out = sim_ranked[0]
    cur_total_sc = None
    swaps = []
    if current_map:
        cur_out = simulate_layout_2d(current_map, stars, enemy_layout, enemy_stars)
        cur_sim_sc = cur_out["score"]
        cur_total_sc = cur_sim_sc + 0.02 * score_layout(
            current_map, stars=stars, scout_intel=scout_intel, weights=weights
        )
        # Verify the ACTUAL layout reached after applying <= max_moves swaps on the
        # exact same composite objective (2D sim + geometric tiebreak) so partial
        # execution never breaks Princess bait or tactical positioning for ~1% noise!
        best_exec = None  # (exec_total_sc, strat, exec_lay, exec_out, exec_swaps)
        for cand_sc, cand_strat, cand_lay, _ in sim_ranked:
            if cand_sc <= cur_total_sc + 0.5:
                continue
            cand_swaps = _extract_minimal_swaps(current_map, cand_lay, max_moves=max_moves)
            if not cand_swaps:
                continue
            exec_lay = dict(current_map)
            for s_pos, d_pos in cand_swaps:
                if s_pos not in exec_lay:
                    continue
                if d_pos in exec_lay:
                    exec_lay[s_pos], exec_lay[d_pos] = exec_lay[d_pos], exec_lay[s_pos]
                else:
                    exec_lay[d_pos] = exec_lay.pop(s_pos)
            exec_out = simulate_layout_2d(exec_lay, stars, enemy_layout, enemy_stars)
            exec_total_sc = exec_out["score"] + 0.02 * score_layout(
                exec_lay, stars=stars, scout_intel=scout_intel, weights=weights
            )
            if exec_total_sc > cur_total_sc + 0.5 and (
                best_exec is None or exec_total_sc > best_exec[0]
            ):
                best_exec = (exec_total_sc, cand_strat, exec_lay, exec_out, cand_swaps)
        if best_exec is not None:
            best_score, best_strat, best_lay, best_out, swaps = best_exec
        else:
            best_score, best_strat, best_lay, best_out, swaps = (
                cur_total_sc,
                "keep_current",
                dict(current_map),
                cur_out,
                [],
            )
    return {
        "mode": "micro_sim_2d",
        "layout": best_lay,
        "score": best_score,
        "strategy": f"sim2d:{best_strat}",
        "sim_outcome": best_out,
        "current_score": cur_total_sc,
        "swaps": swaps,
        "candidates": [(sc, st, lay) for sc, st, lay, _ in sim_ranked[:5]],
    }


def evaluate_layout_fastfight(
    our_layout,
    our_stars,
    enemy_layout,
    enemy_stars,
    our_items=(),
    our_extra_traits=None,
    our_ruler="royale_king",
    our_rounds_lost=0,
    match_modifier="none",
    seed=42,
):
    """Evaluate a 2D hex layout via the unified P2 `FastFightEngine` (Rust daemon / Python 2D)."""
    from sim.fastfight_bridge import get_default_engine

    team_a = {
        "units": [
            {"name": nm, "star": int((our_stars or {}).get(nm, 1)), "row": int(r), "col": int(c)}
            for (r, c), nm in (our_layout or {}).items()
        ],
        "items": list(our_items or ()),
        "extra_traits": dict(our_extra_traits or {}),
        "ruler": our_ruler,
        "rounds_lost": int(our_rounds_lost),
        "undead_kos": 0,
        "num_dummies": 0,
    }
    team_b = {
        "units": [
            {"name": nm, "star": int((enemy_stars or {}).get(nm, 1)), "row": int(r), "col": int(c)}
            for (r, c), nm in (enemy_layout or {}).items()
        ],
        "items": [],
        "extra_traits": {},
        "ruler": "royale_king",
        "rounds_lost": 0,
        "undead_kos": 0,
        "num_dummies": 0,
    }
    return get_default_engine().simulate_one(
        team_a, team_b, match_modifier=match_modifier, seed=seed
    )


# ---------------------------------------------------------------------------
# Stockfish P4 — Nash Equilibrium / Regret-Matching+ 1v1 Counter-Placement
# ---------------------------------------------------------------------------

_SHARED_SPATIAL_SURROGATE = None


def _get_shared_spatial_surrogate():
    global _SHARED_SPATIAL_SURROGATE
    if _SHARED_SPATIAL_SURROGATE is None:
        try:
            from core.spatial_surrogate import SpatialCombatSurrogate

            _SHARED_SPATIAL_SURROGATE = SpatialCombatSurrogate()
        except Exception:
            _SHARED_SPATIAL_SURROGATE = False
    return _SHARED_SPATIAL_SURROGATE if _SHARED_SPATIAL_SURROGATE else None


def solve_zero_sum_nash(payoff_matrix, iters=300):
    """Solve a finite 2-player zero-sum game `M` (m x n) via Regret-Matching+.

    Row player maximizes `p^T M q`, column player minimizes `p^T M q`.
    Returns `(p_row, q_col, game_value, duality_gap)` where:
        `duality_gap = max_i (M q)_i - min_j (p^T M)_j` (<= ~1e-3 in 300 iters).
    """
    import numpy as np

    M = np.asarray(payoff_matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        return np.array([1.0]), np.array([1.0]), 0.0, 0.0
    m, n = M.shape
    if m == 1 or n == 1:
        p = np.zeros(m, dtype=np.float64)
        q = np.zeros(n, dtype=np.float64)
        if m == 1 and n == 1:
            p[0] = 1.0
            q[0] = 1.0
            return p, q, float(M[0, 0]), 0.0
        if m == 1:
            p[0] = 1.0
            j_star = int(np.argmin(M[0]))
            q[j_star] = 1.0
            return p, q, float(M[0, j_star]), 0.0
        i_star = int(np.argmax(M[:, 0]))
        p[i_star] = 1.0
        q[0] = 1.0
        return p, q, float(M[i_star, 0]), 0.0

    # Shift to positive scale so regret steps are numerically uniform
    m_min = float(M.min())
    m_span = max(1e-6, float(M.max() - m_min))
    Ms = (M - m_min) / m_span

    reg_p = np.zeros(m, dtype=np.float64)
    reg_q = np.zeros(n, dtype=np.float64)
    sum_p = np.zeros(m, dtype=np.float64)
    sum_q = np.zeros(n, dtype=np.float64)
    p = np.full(m, 1.0 / m, dtype=np.float64)
    q = np.full(n, 1.0 / n, dtype=np.float64)

    for t in range(1, max(20, int(iters)) + 1):
        # Row player Regret-Matching+ update
        u_rows = Ms @ q
        ev_p = float(p @ u_rows)
        reg_p = np.maximum(0.0, reg_p + (u_rows - ev_p))
        sp = float(reg_p.sum())
        p = (reg_p / sp) if sp > 1e-12 else np.full(m, 1.0 / m)

        # Column player (minimizer) Regret-Matching+ update
        u_cols = p @ Ms
        ev_q = float(u_cols @ q)
        reg_q = np.maximum(0.0, reg_q + (ev_q - u_cols))
        sq = float(reg_q.sum())
        q = (reg_q / sq) if sq > 1e-12 else np.full(n, 1.0 / n)

        # Linear averaging (CFR+) accelerates convergence to O(1/T)
        w = float(t)
        sum_p += w * p
        sum_q += w * q

    p_avg = sum_p / max(1e-12, float(sum_p.sum()))
    q_avg = sum_q / max(1e-12, float(sum_q.sum()))
    row_br = float(np.max(M @ q_avg))
    col_br = float(np.min(p_avg @ M))
    val = float(p_avg @ M @ q_avg)
    gap = max(0.0, row_br - col_br)
    return p_avg, q_avg, val, gap


def _generate_enemy_1v1_counter_layouts(enemy_layout):
    """Synthesize up to 4 plausible 1v1 opponent counter-layouts from their scouted board."""
    out = []
    seen = set()

    def _add(tag, lay):
        if not lay:
            return
        k = tuple(sorted(lay.items()))
        if k not in seen:
            seen.add(k)
            out.append((tag, lay))

    # R0: Observed layout unchanged
    _add("opp_observed", dict(enemy_layout))
    # R1: Horizontal mirror (most frequent live 1v1 counter-placement!)
    _add("opp_mirror_x", {(r, COLS - 1 - c): nm for (r, c), nm in enemy_layout.items()})
    # R2: Flip only backline/assassins horizontally while anchoring frontline
    back_flip = {}
    used = set()
    for (r, c), nm in sorted(enemy_layout.items()):
        if r >= 2 or _is_assassin(nm):
            tgt = (r, COLS - 1 - c)
            if tgt not in used and tgt not in enemy_layout:
                back_flip[tgt] = nm
                used.add(tgt)
            elif tgt not in used and (r, COLS - 1 - c) in enemy_layout and (
                enemy_layout[(r, COLS - 1 - c)] and (r >= 2 or _is_assassin(enemy_layout[(r, COLS - 1 - c)]))
            ):
                back_flip[tgt] = nm
                used.add(tgt)
            else:
                back_flip[(r, c)] = nm
                used.add((r, c))
        else:
            back_flip[(r, c)] = nm
            used.add((r, c))
    _add("opp_flank_flip", back_flip)
    # R3: Column shift +1 mod 5 (dodges straight-line pierce / assassin column lock)
    _add("opp_col_shift", {(r, (c + 1) % COLS): nm for (r, c), nm in enemy_layout.items()})
    return out[:4]


def _layout_to_spatial_team(
    layout,
    stars=None,
    items=(),
    extra_traits=None,
    ruler="royale_king",
    rounds_lost=0,
):
    star_map = stars or {}
    units = []
    pos_to_idx = {}
    for idx, ((r, c), nm) in enumerate(sorted(layout.items())):
        st = int(star_map.get((r, c), star_map.get(nm, 1)))
        units.append({"name": nm, "star": max(1, min(4, st)), "row": int(r), "col": int(c)})
        pos_to_idx[(r, c)] = idx
    # Map items specified as `(item_id, unit_idx_or_pos_or_name)` cleanly to unit_idx
    bound_items = []
    for it in items or ():
        if isinstance(it, (tuple, list)) and len(it) >= 2:
            iid, target = it[0], it[1]
            if isinstance(target, int) and 0 <= target < len(units):
                bound_items.append((iid, target))
            elif isinstance(target, tuple) and target in pos_to_idx:
                bound_items.append((iid, pos_to_idx[target]))
            elif isinstance(target, str):
                u_i = next((i for i, u in enumerate(units) if u["name"] == target), 0)
                if units:
                    bound_items.append((iid, u_i))
    return {
        "units": units,
        "items": bound_items,
        "extra_traits": dict(extra_traits or {}),
        "ruler": ruler,
        "rounds_lost": int(rounds_lost),
    }


def solve_placement_nash_1v1(
    units,
    stars=None,
    scout_intel=None,
    current_map=None,
    max_moves=2,
    weights=DEFAULT_PLACEMENT_WEIGHTS,
    our_items=(),
    our_extra_traits=None,
    our_ruler="royale_king",
    our_rounds_lost=0,
    match_modifier="none",
    lobby_hps=None,
    self_idx=0,
    round_num=6,
    opp_static_weight=0.45,
    rng_seed=None,
    spatial_surrogate=None,
    evaluator="fastfight",
    fastfight_seeds=(17, 53),
):
    """Compute a mixed Nash / Bayes-Nash 1v1 counter-placement.

    Constructs an `m x n` payoff matrix (`m <= 6` our layouts vs `n <= 4` opponent
    counter-layouts) and solves the exact zero-sum Nash equilibrium via
    Regret-Matching+ (`~0.3 ms`, duality gap `< 1e-3`).

    Evaluators:
    - `"fastfight"` (default): exact P2 unified 2D Hex engine (`FastFightEngine`:
      Rust daemon `~1 ms` or Python `sim/combat_2d.py` `~120 ms`), capturing exact
      line-pierce, Princess splash, Assassin leaps, all 12 traits & 12 bound items!
    - `"spatial"`: P3 `SpatialCombatSurrogate` ONNX (`~20 ms`, 15-bin damage PMF).
    - `"sim2d"`: lightweight 2D micro-simulator (`simulate_layout_2d`).
    """
    import random
    import numpy as np
    from core.icm import markov_icm_ev_from_dmg_dist

    geo = solve_placement(
        units,
        stars=stars,
        scout_intel=scout_intel,
        current_map=current_map,
        max_moves=max_moves,
        weights=weights,
    )
    enemy_units = (scout_intel or {}).get("enemy_units") or ()
    if not enemy_units:
        geo["mode"] = "geometric"
        return geo

    enemy_layout = {}
    enemy_stars = {}
    for eu in enemy_units:
        if not isinstance(eu, dict) or not eu.get("name"):
            continue
        r = eu.get("row")
        c = eu.get("col")
        if r is None or c is None:
            continue
        pos = (max(0, min(ROWS - 1, int(r))), max(0, min(COLS - 1, int(c))))
        enemy_layout[pos] = eu["name"]
        enemy_stars[pos] = int(eu.get("star", 1))
    if not enemy_layout:
        geo["mode"] = "geometric"
        return geo

    # Build our candidate pool (up to 6 distinct layouts including current & mirror_x)
    our_pool = []
    seen = set()

    def _add_our(tag, lay):
        if not lay:
            return
        k = tuple(sorted(lay.items()))
        if k not in seen:
            seen.add(k)
            our_pool.append((tag, lay))

    for _, strat, lay in geo["candidates"][:4]:
        _add_our(strat, lay)
    if geo["layout"]:
        _add_our("mirror_x", {(r, COLS - 1 - c): nm for (r, c), nm in geo["layout"].items()})
    if current_map:
        _add_our("keep_current", dict(current_map))
    our_pool = our_pool[:6]

    opp_pool = _generate_enemy_1v1_counter_layouts(enemy_layout)
    m, n = len(our_pool), len(opp_pool)
    if m == 0 or n == 0:
        geo["mode"] = "geometric"
        return geo

    ev_mode = str(evaluator or "fastfight").lower()
    surr = spatial_surrogate if spatial_surrogate is not None else (
        _get_shared_spatial_surrogate() if ev_mode == "spatial" else None
    )
    use_spatial = (ev_mode == "spatial") and (surr is not None and getattr(surr, "ready", False))
    use_fastfight = ev_mode == "fastfight"
    payoff = np.zeros((m, n), dtype=np.float64)
    actual_mode = "nash_1v1_sim2d"

    if use_fastfight:
        from sim.fastfight_bridge import get_default_engine

        eng = get_default_engine()
        our_teams = [
            _layout_to_spatial_team(
                lay,
                stars=stars,
                items=our_items,
                extra_traits=our_extra_traits,
                ruler=our_ruler,
                rounds_lost=our_rounds_lost,
            )
            for _, lay in our_pool
        ]
        opp_teams = [
            _layout_to_spatial_team(olay, stars=enemy_stars)
            for _, olay in opp_pool
        ]
        seeds_use = tuple(fastfight_seeds) if fastfight_seeds else (17,)
        reqs = []
        for i in range(m):
            for j in range(n):
                for sd in seeds_use:
                    reqs.append({
                        "team_a": our_teams[i],
                        "team_b": opp_teams[j],
                        "modifier": match_modifier,
                        "seed": int(sd),
                    })
        outs = eng.simulate_batch(reqs)
        k_idx = 0
        for i in range(m):
            for j in range(n):
                if lobby_hps is not None:
                    # Empirical 15-bin damage PMF from exact 2D Hex rollouts -> Markovian ICM!
                    pmf = [0.0] * 15
                    inv_s = 1.0 / len(seeds_use)
                    for _ in seeds_use:
                        o = outs[k_idx]
                        k_idx += 1
                        sdmg = int(o.get("dmg_to_b", 0)) - int(o.get("dmg_to_a", 0))
                        pmf[max(0, min(14, sdmg + 7))] += inv_s
                    payoff[i, j] = markov_icm_ev_from_dmg_dist(
                        lobby_hps,
                        self_idx=self_idx,
                        dmg_probs_15=pmf,
                        round_num=round_num,
                    )
                else:
                    sc_sum = 0.0
                    for _ in seeds_use:
                        o = outs[k_idx]
                        k_idx += 1
                        w = 100.0 if o.get("winner") == "A" else (50.0 if o.get("winner") == "DRAW" else 0.0)
                        sc_sum += w + 4.0 * (int(o.get("dmg_to_b", 0)) - int(o.get("dmg_to_a", 0)))
                    payoff[i, j] = sc_sum / len(seeds_use)
        actual_mode = "nash_1v1_fastfight"
    elif use_spatial:
        our_teams = [
            _layout_to_spatial_team(
                lay,
                stars=stars,
                items=our_items,
                extra_traits=our_extra_traits,
                ruler=our_ruler,
                rounds_lost=our_rounds_lost,
            )
            for _, lay in our_pool
        ]
        opp_teams = [
            _layout_to_spatial_team(olay, stars=enemy_stars)
            for _, olay in opp_pool
        ]
        pair_list = []
        for i in range(m):
            for j in range(n):
                pair_list.append({
                    "team_a": our_teams[i],
                    "team_b": opp_teams[j],
                    "modifier": match_modifier,
                })
        preds = surr.predict_batch(pair_list)
        idx_k = 0
        for i in range(m):
            for j in range(n):
                pr = preds[idx_k]
                idx_k += 1
                if lobby_hps is not None:
                    # Exact Markovian ICM trophy payoff using the 15-bin damage PMF!
                    payoff[i, j] = markov_icm_ev_from_dmg_dist(
                        lobby_hps,
                        self_idx=self_idx,
                        dmg_probs_15=pr["dmg_probs"],
                        round_num=round_num,
                    )
                else:
                    payoff[i, j] = 100.0 * pr["win_prob"] + 4.0 * (
                        pr["expected_dmg_to_b"] - pr["expected_dmg_to_a"]
                    )
        actual_mode = "nash_1v1_spatial"
    else:
        for i, (_, lay) in enumerate(our_pool):
            for j, (_, olay) in enumerate(opp_pool):
                out = simulate_layout_2d(lay, stars, olay, enemy_stars)
                payoff[i, j] = float(out["score"])
        actual_mode = "nash_1v1_sim2d"

    p_nash, q_nash, nash_val, duality_gap = solve_zero_sum_nash(payoff, iters=300)

    # Optional Bayes-Nash blend with opponent's observed layout `R0` (`opp_static_weight = 0.0` -> pure Nash)
    alpha = max(0.0, min(1.0, float(opp_static_weight)))
    q_blend = (1.0 - alpha) * q_nash
    q_blend[0] += alpha
    expected_vs_blend = payoff @ q_blend

    # Build final mixed sampling distribution:
    # - When `alpha == 0.0`: sample purely from `p_nash` (zero exploitability!)
    # - When `alpha > 0.0`: blend `p_nash` with softmax over `expected_vs_blend`
    if alpha <= 1e-6:
        p_choice = p_nash.copy()
    else:
        # Concentrate smoothly on layouts within the top band of `expected_vs_blend`
        shifted = expected_vs_blend - float(expected_vs_blend.max())
        temp = max(0.5, 0.15 * float(np.ptp(payoff) + 1e-6))
        br_soft = np.exp(shifted / temp)
        br_soft /= float(br_soft.sum())
        p_choice = (1.0 - alpha) * p_nash + alpha * br_soft
        p_choice /= float(p_choice.sum())

    # Deterministic/seeded sample from `p_choice`
    if rng_seed is not None:
        r_u = random.Random(int(rng_seed)).random()
        cum = 0.0
        chosen_idx = m - 1
        for i, pi in enumerate(p_choice):
            cum += float(pi)
            if r_u <= cum:
                chosen_idx = i
                break
    else:
        chosen_idx = int(np.argmax(p_choice))

    chosen_strat, chosen_lay = our_pool[chosen_idx]
    chosen_score = float(expected_vs_blend[chosen_idx])

    cur_idx = next((i for i, (st, _) in enumerate(our_pool) if st == "keep_current"), None)
    cur_score = float(expected_vs_blend[cur_idx]) if cur_idx is not None else None

    swaps = []
    if current_map:
        min_delta = 0.75 if lobby_hps is not None else 1.5
        if cur_score is None or chosen_score > cur_score + min_delta:
            swaps = _extract_minimal_swaps(current_map, chosen_lay, max_moves=max_moves)
        else:
            chosen_strat = "keep_current"
            chosen_lay = dict(current_map)
            chosen_score = cur_score if cur_score is not None else chosen_score

    return {
        "mode": actual_mode,
        "layout": chosen_lay,
        "score": round(chosen_score, 3),
        "current_score": round(cur_score, 3) if cur_score is not None else None,
        "strategy": f"nash1v1:{chosen_strat}",
        "swaps": swaps,
        "nash_value": round(float(nash_val), 3),
        "duality_gap": round(float(duality_gap), 5),
        "nash_probs": {our_pool[i][0]: round(float(p_nash[i]), 4) for i in range(m)},
        "opp_nash_probs": {opp_pool[j][0]: round(float(q_nash[j]), 4) for j in range(n)},
        "payoff_matrix": payoff.tolist(),
        "candidates": [
            (round(float(expected_vs_blend[i]), 3), our_pool[i][0], our_pool[i][1])
            for i in np.argsort(-expected_vs_blend)
        ],
    }


# ---------------------------------------------------------------------------
# Lot 3 — Pre-Combat `Last Look` (Multi-Ruler Item Carrier + Formation Search)
# ---------------------------------------------------------------------------

def last_look_enabled(override=None) -> bool:
    """Enabled by default after passing strict OOS CRN Gatekeeper (+3.05 troph, p=0.0124)."""
    if override is not None:
        return bool(override)
    return os.environ.get("MT_LAST_LOOK", "1") != "0"


def last_look_optimize(
    team_spec: dict,
    opp_spec: dict,
    match_modifier: str = "none",
    seed: int = 7717,
    *,
    locked_hexes=None,
    enforce_human_rows: bool = True,
    max_moves: int = 1,
    min_gain: float = 0.04,
    quick_seeds: int = 3,
    verify_seeds: int = 6,
) -> dict:
    """Pre-combat Last Look pass: optimize item carriers & 1-2 formation swaps via FastFight.

    - Multi-ruler: optimizes ANY equipped S12 item (sword, dagger, shield, lance, axe, etc.),
      not Dagger Duchess only.
    - Respects `is_human_usual_row` (when `enforce_human_rows=True`) so fragile carries are
      never sent to row 0 to exploit simulator blind spots.
    - Respects `locked_hexes`: if the player manually moved a unit this round, skips formation
      drags touching locked hexes (or all drags if `locked_hexes == "all"`).
    - Uses out-of-sample verification seeds (`seed + 10_000`) so candidates must beat the
      current board by `min_gain` on unseen seeds before any move is accepted.
    """
    from sim.combat_2d import BUILDING_IDS, default_layout_for_team
    from sim.fastfight_bridge import get_default_engine

    units_in = [dict(u) for u in (team_spec.get("units") or ())]
    if not units_in or not (opp_spec.get("units") or ()):
        return dict(team_spec)

    # Ensure every unit has concrete (row, col)
    placements = default_layout_for_team(units_in)
    for idx, (r, c) in placements:
        if units_in[idx].get("row") is None or units_in[idx].get("col") is None:
            units_in[idx]["row"], units_in[idx]["col"] = r, c

    cur_spec = dict(team_spec, units=units_in, items=list(team_spec.get("items") or ()))
    eng = get_default_engine()

    def _eval_win_score(specs, seed_base, n_seeds):
        battles = []
        for sp in specs:
            for k in range(n_seeds):
                battles.append({
                    "team_a": sp,
                    "team_b": opp_spec,
                    "modifier": match_modifier,
                    "seed": int(seed_base) + k,
                })
        outs = eng.simulate_batch(battles)
        res = []
        pos = 0
        for _ in specs:
            w_sum = 0.0
            sc_sum = 0.0
            for _ in range(n_seeds):
                o = outs[pos]
                pos += 1
                w = 1.0 if o["winner"] == "A" else (0.5 if o["winner"] == "draw" else 0.0)
                w_sum += w
                sc_sum += float(o.get("score", 0.0))
            res.append((w_sum / n_seeds, sc_sum / n_seeds))
        return res

    # 1. Item carrier optimization (multi-ruler, all 12 S12 equipment items)
    eligible_bearers = [
        i for i, u in enumerate(cur_spec["units"])
        if u["name"] != "trait_dummy" and u["name"] not in BUILDING_IDS
    ]
    if cur_spec["items"] and len(eligible_bearers) >= 2:
        items_now = list(cur_spec["items"])
        for it_idx, entry in enumerate(items_now):
            eq_id = entry[0] if isinstance(entry, (list, tuple)) else (
                entry.get("item") if isinstance(entry, dict) else str(entry)
            )
            cands = [cur_spec]
            for b_i in eligible_bearers:
                new_items = list(items_now)
                new_items[it_idx] = [eq_id, b_i]
                cands.append(dict(cur_spec, items=new_items))
            q_scores = _eval_win_score(cands, seed, quick_seeds)
            best_c = max(range(1, len(cands)), key=lambda i: (q_scores[i][0], q_scores[i][1]))
            if q_scores[best_c][0] > q_scores[0][0] + 1e-6 or q_scores[best_c][1] > q_scores[0][1] + 5.0:
                v_scores = _eval_win_score([cur_spec, cands[best_c]], seed + 10_000, verify_seeds)
                if (v_scores[1][0] - v_scores[0][0]) >= min_gain or (
                    v_scores[1][0] >= v_scores[0][0] and (v_scores[1][1] - v_scores[0][1]) >= 12.0
                ):
                    cur_spec = cands[best_c]
                    items_now = list(cur_spec["items"])

    # 2. Focused formation search (1-2 drags, respecting human rows & locked_hexes)
    if locked_hexes == "all" or max_moves <= 0:
        return cur_spec
    locked_set = set(locked_hexes or ())
    movable = [
        i for i, u in enumerate(cur_spec["units"])
        if u["name"] != "trait_dummy"
        and u["name"] not in BUILDING_IDS
        and (u["row"], u["col"]) not in locked_set
    ]
    if not movable:
        return cur_spec

    for _step in range(max_moves):
        units = cur_spec["units"]
        occ = {(u["row"], u["col"]): idx for idx, u in enumerate(units)}
        cand_specs = [cur_spec]
        seen_keys = {tuple((u["row"], u["col"]) for u in units)}

        # Generate high-leverage legal moves: mirror flips & key lane shifts
        for i in movable:
            r0, c0 = units[i]["row"], units[i]["col"]
            nm_i = units[i]["name"]
            target_cells = [(r0, COLS - 1 - c0), (r0, 0), (r0, 2), (r0, 4)]
            # Also try adjacent row inside legal human band
            alt_r = (1 if r0 == 0 else 0) if r0 <= 1 else (2 if r0 == 3 else 3)
            target_cells.append((alt_r, c0))
            for tr, tc in target_cells:
                if (tr, tc) == (r0, c0) or (tr, tc) in locked_set:
                    continue
                if enforce_human_rows and not is_human_usual_row(nm_i, tr):
                    continue
                j = occ.get((tr, tc))
                if j is not None:
                    if j not in movable:
                        continue
                    if enforce_human_rows and not is_human_usual_row(units[j]["name"], r0):
                        continue
                new_units = [dict(u) for u in units]
                new_units[i]["row"], new_units[i]["col"] = tr, tc
                if j is not None:
                    new_units[j]["row"], new_units[j]["col"] = r0, c0
                key = tuple((u["row"], u["col"]) for u in new_units)
                if key not in seen_keys:
                    seen_keys.add(key)
                    cand_specs.append(dict(cur_spec, units=new_units))
                if len(cand_specs) >= 12:
                    break
            if len(cand_specs) >= 12:
                break

        if len(cand_specs) <= 1:
            break

        q_scores = _eval_win_score(cand_specs, seed + 17 * _step, quick_seeds)
        # Keep top 2 finalists for OOS verification
        top_finalists = sorted(
            range(1, len(cand_specs)),
            key=lambda i: (q_scores[i][0], q_scores[i][1]),
            reverse=True,
        )[:2]
        v_list = [cur_spec] + [cand_specs[i] for i in top_finalists]
        v_scores = _eval_win_score(v_list, seed + 20_000 + 31 * _step, verify_seeds)
        best_f = max(range(1, len(v_list)), key=lambda i: (v_scores[i][0], v_scores[i][1]))
        gain_w = v_scores[best_f][0] - v_scores[0][0]
        gain_sc = v_scores[best_f][1] - v_scores[0][1]
        if gain_w >= min_gain or (gain_w >= 0.0 and gain_sc >= 12.0):
            cur_spec = v_list[best_f]
        else:
            break

    return cur_spec
