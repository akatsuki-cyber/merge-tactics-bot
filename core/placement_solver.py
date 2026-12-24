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
    "electro_wizard",
})

LINE_PIERCE_THREATS = frozenset({
    "magic_archer",
    "executioner",
})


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


def _is_assassin(name):
    return "assassin" in TROOP_TRAITS.get(name, ())


def _is_blaster(name):
    return "blaster" in TROOP_TRAITS.get(name, ())


def _hex_dist(p1, p2):
    """Chebyshev-adjusted grid distance (1 for immediate neighbors on 4x5 board)."""
    return max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))


def _side_of_col(col):
    if col <= 1:
        return "left"
    if col >= 3:
        return "right"
    return "center"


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
):
    """Score a `{(row, col): name}` board layout with tactical geometry & scouting."""
    if not layout:
        return 0.0
    intel = scout_intel or {}
    star_map = stars or {}
    heavy = intel.get("heavy_side")
    back_side = intel.get("backline_side") or heavy
    has_aoe, has_pierce, has_assassin = _detect_enemy_threats(intel)

    score = 0.0
    front_positions = []
    back_positions = []

    for (r, c), name in layout.items():
        role = troop_role(name)
        st = float(star_map.get(name, 1))
        # Star weight scales tactical importance (3* carry matters far more than 1* filler!)
        imp = 0.75 + 0.55 * st
        side = _side_of_col(c)

        if role == "front":
            front_positions.append((r, c, name, imp))
            if r == 0:
                score += weights.w_front_row * imp
            elif r == 1:
                score += weights.w_front_row * 0.45 * imp
            else:
                score -= weights.w_tank_back_pen * (r - 1) * imp

            if heavy in ("left", "right"):
                if side == heavy:
                    score += weights.w_mirror_heavy * imp
                elif side == "center":
                    score += weights.w_mirror_heavy * 0.35 * imp

        elif role == "mid":
            if r == 1:
                score += weights.w_mid_row * imp
            elif r == 0:
                score += weights.w_mid_row * 0.65 * imp
            elif r == 2:
                score += weights.w_mid_row * 0.25 * imp
            else:
                score -= weights.w_mid_row * 0.6 * imp

        else:  # backline ranged carry / support
            back_positions.append((r, c, name, imp))
            if r == 3:
                score += weights.w_back_row * imp
            elif r == 2:
                score += weights.w_back_row * 0.35 * imp
            else:
                score -= weights.w_carry_exposed_pen * (2 - r) * imp

            if _is_blaster(name):
                score += weights.w_blaster_dist * r * imp

            if c in (0, COLS - 1):
                score += weights.w_corner_pocket * imp
            elif has_assassin and r == 3 and c in (1, 3):
                # Slight safety if tucked behind frontline against assassins
                score += weights.w_corner_pocket * 0.5 * imp

            if heavy in ("left", "right"):
                opp_side = "right" if heavy == "left" else "left"
                if side == opp_side:
                    score += weights.w_dodge_heavy * imp
                elif side == heavy:
                    score -= weights.w_dodge_heavy * 0.45 * imp

        if _is_assassin(name):
            if r in (0, 1):
                score += 2.5 * imp
            if back_side in ("left", "right") and side == back_side:
                score += weights.w_assassin_align * imp

    # Anti-AoE / anti-splash spacing between ranged carries and between tanks
    aoe_mult = 1.0 if has_aoe else 0.35
    for i in range(len(back_positions)):
        r1, c1, _, imp1 = back_positions[i]
        for j in range(i + 1, len(back_positions)):
            r2, c2, _, imp2 = back_positions[j]
            if _hex_dist((r1, c1), (r2, c2)) <= 1:
                score -= weights.w_aoe_cluster_pen * aoe_mult * min(imp1, imp2)

    for i in range(len(front_positions)):
        r1, c1, _, imp1 = front_positions[i]
        for j in range(i + 1, len(front_positions)):
            r2, c2, _, imp2 = front_positions[j]
            if _hex_dist((r1, c1), (r2, c2)) <= 1:
                score -= weights.w_aoe_cluster_pen * 0.55 * aoe_mult * min(imp1, imp2)

    # Anti-line-pierce: avoid aligning our ranged carry directly behind our tank
    pierce_mult = 1.2 if has_pierce else (0.45 if has_aoe else 0.15)
    for fr, fc, _, _ in front_positions:
        for br, bc, _, bimp in back_positions:
            if fc == bc and br > fr:
                score -= weights.w_pierce_col_pen * pierce_mult * bimp
            elif abs(fc - bc) == 1 and fr == 0 and br >= 2:
                # Diagonal cover protects carry without eating Magic Archer / Executioner pierce!
                score += weights.w_shield_front * bimp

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
    else:  # standard
        f_cols = (2, 0, 4, 1, 3)
        b_cols = (0, 4, 2, 1, 3)

    a_cols = (0, 1, 2, 3, 4) if back_side == "left" else (4, 3, 2, 1, 0)

    for name in ordered_units:
        role = troop_role(name)
        if _is_assassin(name):
            order = [(1, c) for c in a_cols] + [(0, c) for c in a_cols] + [(2, c) for c in a_cols]
        elif role == "front":
            order = [(0, c) for c in f_cols] + [(1, c) for c in f_cols] + [(2, c) for c in f_cols]
        elif role == "mid":
            order = [(1, c) for c in f_cols] + [(0, c) for c in f_cols] + [(2, c) for c in f_cols]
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

    strategies = (
        "standard",
        "mirror_dodge",
        "anti_aoe_split",
        "wide_flank",
        "compact_left",
        "compact_right",
    )
    candidates = []
    seen = set()
    for strat in strategies:
        lay = _assign_role_order(unit_list, star_map, scout_intel, strat)
        key = tuple(sorted(lay.items()))
        if key in seen:
            continue
        seen.add(key)
        sc = score_layout(lay, stars=star_map, scout_intel=scout_intel, weights=weights)
        candidates.append((sc, strat, lay))

    if current_map:
        # Also include current layout so we never force a lateral downgrade
        cur_sc = score_layout(current_map, stars=star_map, scout_intel=scout_intel, weights=weights)
        cur_key = tuple(sorted(current_map.items()))
        if cur_key not in seen:
            candidates.append((cur_sc, "keep_current", dict(current_map)))
    else:
        cur_sc = None

    candidates.sort(key=lambda x: -x[0])
    best_sc, best_strat, best_lay = candidates[0] if candidates else (0.0, "empty", {})

    # 1-ply local hill-climb on top candidate for carry/tank corner refinements
    if best_lay and len(best_lay) >= 2:
        improved = True
        iters = 0
        while improved and iters < 3:
            improved = False
            iters += 1
            best_local = (best_sc, best_lay)
            occ_positions = list(best_lay.keys())
            all_positions = [(r, c) for r in range(ROWS) for c in range(COLS)]
            for src in occ_positions:
                for dst in all_positions:
                    if dst == src:
                        continue
                    trial = dict(best_lay)
                    if dst in trial:
                        trial[src], trial[dst] = trial[dst], trial[src]
                    else:
                        trial[dst] = trial.pop(src)
                    tsc = score_layout(trial, stars=star_map, scout_intel=scout_intel, weights=weights)
                    if tsc > best_local[0] + 1e-6:
                        best_local = (tsc, trial)
            if best_local[0] > best_sc + 1e-6:
                best_sc, best_lay = best_local
                best_strat = f"{best_strat}+refine"
                improved = True

    swaps = []
    if current_map and best_lay and cur_sc is not None and best_sc > cur_sc + 1.0:
        # Pick the greedy best sequence of <= max_moves swaps from current_map
        work = dict(current_map)
        best_sw_sc = cur_sc
        for _ in range(max_moves):
            best_step = None
            all_positions = [(r, c) for r in range(ROWS) for c in range(COLS)]
            for src in list(work.keys()):
                for dst in all_positions:
                    if dst == src:
                        continue
                    trial = dict(work)
                    if dst in trial:
                        trial[src], trial[dst] = trial[dst], trial[src]
                    else:
                        trial[dst] = trial.pop(src)
                    tsc = score_layout(trial, stars=star_map, scout_intel=scout_intel, weights=weights)
                    if tsc > best_sw_sc + 1.0 and (best_step is None or tsc > best_step[0]):
                        best_step = (tsc, src, dst, trial)
            if best_step is None:
                break
            best_sw_sc, src, dst, work = best_step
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
    "musketeer":         (740.0, 116.0, 1.15, 4.6, "single"),
    "pekka":            (1580.0, 210.0, 1.70, 1.4, "single"),
    "royal_ghost":       (920.0, 126.0, 1.30, 1.4, "single"),
    "valkyrie":         (1320.0, 114.0, 1.35, 1.6, "splash"),
    # 4 Elixir
    "bandit":            (980.0, 148.0, 1.10, 1.4, "single"),
    "giant":            (1820.0, 108.0, 1.55, 1.4, "single"),
    "goblin_machine":   (1460.0, 136.0, 1.35, 1.5, "splash"),
    "mega_knight":      (1880.0, 138.0, 1.55, 1.6, "splash"),
    "mini_pekka":       (1180.0, 225.0, 1.35, 1.4, "single"),
    "princess":          (680.0, 112.0, 1.95, 5.6, "splash"),
    "royal_giant":      (1520.0, 128.0, 1.55, 3.6, "single"),
    "witch":             (820.0,  98.0, 1.30, 4.2, "splash"),
    # 5 Elixir
    "archer_queen":      (940.0, 152.0, 0.95, 4.8, "single"),
    "boss_bandit":      (1380.0, 178.0, 1.10, 1.5, "single"),
    "golden_knight":    (1520.0, 156.0, 1.15, 1.4, "single"),
    "skeleton_king":    (1760.0, 152.0, 1.45, 1.5, "splash"),
    # Special arena objects
    "trait_dummy":      (1200.0,   0.0, 2.00, 1.0, "single"),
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
        })
    return units


def simulate_layout_2d(our_layout, our_stars, enemy_layout, enemy_stars, dt=0.4, max_ticks=65):
    """Fast deterministic 2D hex duel simulator (returns outcome dict in < 0.5 ms).

    Models real movement, aggro distance, Assassin opening backline leaps,
    Blaster row-distance bonus, splash radius (1.45 hex), and line-pierce rays.
    """
    ours = _spawn_2d_team(our_layout, our_stars, is_enemy=False)
    enemies = _spawn_2d_team(enemy_layout, enemy_stars, is_enemy=True)
    if not ours:
        return {"win": False, "alive_ours": 0, "alive_enemies": len(enemies), "hp_frac": 0.0, "score": -100.0}
    if not enemies:
        return {"win": True, "alive_ours": len(ours), "alive_enemies": 0, "hp_frac": 1.0, "score": 100.0}

    # Assassin opening leap onto opposite backline nearest to their column!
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

    for tick in range(max_ticks):
        alive_o = [u for u in ours if u["hp"] > 0]
        alive_e = [u for u in enemies if u["hp"] > 0]
        if not alive_o or not alive_e:
            break
        frenzy = 1.65 if tick >= 35 else 1.0

        for attackers, defenders in ((alive_o, alive_e), (alive_e, alive_o)):
            for u in attackers:
                if u["hp"] <= 0:
                    continue
                foes = [f for f in defenders if f["hp"] > 0]
                if not foes:
                    break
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
        sim_ranked.append((out["score"], strat, lay, out))
    sim_ranked.sort(key=lambda x: -x[0])

    best_score, best_strat, best_lay, best_out = sim_ranked[0]
    cur_sim_sc = None
    swaps = []
    if current_map:
        cur_sim_sc = simulate_layout_2d(current_map, stars, enemy_layout, enemy_stars)["score"]
        # Verify the ACTUAL layout reached after applying <= max_moves swaps so partial
        # execution of a multi-swap target never degrades the 2D combat score!
        best_exec = None  # (exec_score, strat, exec_lay, exec_out, exec_swaps)
        for cand_sc, cand_strat, cand_lay, _ in sim_ranked:
            if cand_sc <= cur_sim_sc + 0.5:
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
            exec_sc = exec_out["score"]
            if exec_sc > cur_sim_sc + 0.5 and (best_exec is None or exec_sc > best_exec[0]):
                best_exec = (exec_sc, cand_strat, exec_lay, exec_out, cand_swaps)
        if best_exec is not None:
            best_score, best_strat, best_lay, best_out, swaps = best_exec
    return {
        "mode": "micro_sim_2d",
        "layout": best_lay,
        "score": best_score,
        "strategy": f"sim2d:{best_strat}",
        "sim_outcome": best_out,
        "current_score": cur_sim_sc,
        "swaps": swaps,
        "candidates": [(sc, st, lay) for sc, st, lay, _ in sim_ranked[:5]],
    }
