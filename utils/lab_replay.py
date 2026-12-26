"""
Laboratory — Lost-Round Replay & Counter-Placement Optimizer (`utils/lab_replay.py`).

Reconstructs recent lost rounds from `logs/rounds.jsonl` + `logs/flight_recorder/*/events.jsonl`,
replays the exact 2D Hex battle via FastFight (`sim/bin/fastfight.exe` v2 or Python fallback),
and searches for a winning placement + item-carrier assignment showing *how we could have
positioned our cards to win instead of losing*.

CLI JSON endpoints (consumed by `dashboard-tauri` IPC):
    python utils/lab_replay.py --list-lost [--limit 15]
    python utils/lab_replay.py --analyze [--match-id ID --round R] [--seeds 100]
    python utils/lab_replay.py --simulate-custom '<json payload>'
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.modifiers import get_modifier, normalize_modifier_id
from config.unit_costs import unit_costs
from core.placement_solver import (
    _extract_minimal_swaps,
    is_human_usual_row,
    last_look_optimize,
    solve_placement,
    solve_placement_nash_1v1,
    solve_placement_sim,
)
from sim.combat_2d import BUILDING_IDS, default_layout_for_team
from sim.fastfight_bridge import get_default_engine

ROUNDS_LOG_PATH = ROOT_DIR / "logs" / "rounds.jsonl"
FLIGHT_DIR = ROOT_DIR / "logs" / "flight_recorder"

TROOP_LABELS_FR = {
    "archer": "Archère",
    "barbarian": "Barbare",
    "bomber": "Bombardier",
    "firecracker": "Artificière",
    "goblin": "Gobelin",
    "knight": "Chevalier",
    "spear_goblin": "Gobelin à lance",
    "dart_goblin": "Gobelin sarbacane",
    "dark_prince": "Prince ténébreux",
    "executioner": "Bourreau",
    "giant_skeleton": "Squelette géant",
    "goblin_demolisher": "Démolisseur gobelin",
    "magic_archer": "Archer magique",
    "musketeer": "Mousquetaire",
    "pekka": "P.E.K.K.A",
    "royal_ghost": "Fantôme royal",
    "valkyrie": "Valkyrie",
    "bandit": "Voleuse",
    "giant": "Géant",
    "goblin_machine": "Machine gobeline",
    "mega_knight": "Méga chevalier",
    "mini_pekka": "Mini P.E.K.K.A",
    "princess": "Princesse",
    "royal_giant": "Géant royal",
    "witch": "Sorcière",
    "archer_queen": "Reine des archères",
    "boss_bandit": "Boss voleuse",
    "golden_knight": "Chevalier d'or",
    "skeleton_king": "Roi squelette",
    "trait_dummy": "Mannequin",
}

ITEM_LABELS_FR = {
    "equipment_sword": "Épée de P.E.K.K.A",
    "pekka_sword": "Épée de P.E.K.K.A",
    "equipment_shield": "Bouclier de la Vierge",
    "maidens_shield": "Bouclier de la Vierge",
    "equipment_lance": "Lance du Prince",
    "princes_lance": "Lance du Prince",
    "equipment_axe": "Hache de Valkyrie",
    "valkyries_axe": "Hache de Valkyrie",
    "equipment_harpoon": "Harpon du Pêcheur",
    "fishermans_hook": "Harpon du Pêcheur",
    "equipment_potion": "Fiole du Bûcheron",
    "lumberjacks_jar": "Fiole du Bûcheron",
    "equipment_wings": "Bénédiction Guérisseuse",
    "battle_healers_blessing": "Bénédiction Guérisseuse",
    "equipment_cloak": "Cape de la Reine",
    "archer_queens_cape": "Cape de la Reine",
    "legendary_equipment_shield": "Bouclier Légendaire",
    "legendary_shield": "Bouclier Légendaire",
    "legendary_equipment_lance": "Lance Légendaire",
    "legendary_lance": "Lance Légendaire",
    "legendary_equipment_axe": "Hache Légendaire",
    "legendary_axe": "Hache Légendaire",
    "legendary_equipment_dagger": "Dague de Duchesse",
    "duchess_dagger": "Dague de Duchesse",
}

MODIFIER_LABELS_FR = {
    "none": "Aucun modificateur",
    "bebida_monstruosa": "Boisson Monstrueuse",
    "ultimo_esfuerzo": "Dernier Survivant",
    "invita_la_casa": "La Maison Régale",
    "negocios_fructiferos": "Affaires Fructueuses",
    "orbes_por_doquier": "Orbes Partout",
    "el_banco_de_pandora": "Banc de Pandore",
    "echo_bench": "Banc Écho",
    "mystery_shop": "Boutique Mystère",
    "trait_training": "Entraînement aux traits",
    "youre_mine": "Tu es à moi",
    "trait_gift": "Cadeau de trait",
    "merge_training": "Entraînement à la fusion",
    "trade_training": "Entraînement au commerce",
    "equipment_training": "Entraînement à l'équipement",
    "tile_training": "Entraînement aux cases",
    "building_training": "Entraînement aux bâtiments",
    "trait_dummy": "Mannequin spécial",
    "first_choice": "Premier choix",
    "cursed_tile": "Case Maudite",
    "invisibility_tile": "Case d'Invisibilité",
}


def _modifier_label_fr(modifier_id) -> str:
    norm = normalize_modifier_id(modifier_id or "none")
    return MODIFIER_LABELS_FR.get(norm, get_modifier(norm).label)


def _star_from_copies(copies: int) -> int:
    c = int(copies or 0)
    if c >= 8:
        return 4
    if c >= 4:
        return 3
    if c >= 2:
        return 2
    return 1


def _load_flight_events(match_id: str, flight_dir: Path = FLIGHT_DIR) -> list[dict]:
    ev_path = flight_dir / str(match_id) / "events.jsonl"
    if not ev_path.is_file():
        return []
    rows = []
    try:
        for line in ev_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    return rows


def _extract_items_from_record(rec: dict, events: list[dict], rnd: int) -> list:
    items = []
    # Check FlightRecorder item_equipped events up to round `rnd`
    equipped_by_item = {}
    for ev in events:
        if int(ev.get("round", 0)) > rnd:
            continue
        if ev.get("kind") == "anomaly":
            p = ev.get("payload") or {}
            if p.get("code") == "item_equipped" and p.get("item_id"):
                equipped_by_item[str(p["item_id"])] = str(p.get("bearer") or "")
    for rew in rec.get("rewards_taken") or ():
        r = str(rew)
        if r.startswith("equipment") or r.startswith("legendary_equipment"):
            bearer = equipped_by_item.get(r)
            if bearer:
                items.append([r, bearer])
            else:
                items.append(r)
    return items


def _reconstruct_our_units(rec: dict, events: list[dict], rnd: int) -> list[dict]:
    """Reconstruct our deployed board units `(name, star, row, col)` for round `rnd`."""
    copies = dict(rec.get("copies") or {})
    team_cap = min(6, int(rnd) + 1)
    if "team_size" in (rec.get("rewards_taken") or ()):
        team_cap += 1
    if str(rec.get("ruler") or "") == "elixir_loong":
        team_cap += 1

    # Start from board_map in rounds.jsonl
    placed: dict[tuple[int, int], tuple[str, int]] = {}
    for k, nm in (rec.get("board_map") or {}).items():
        if not nm or nm not in unit_costs and nm != "trait_dummy":
            continue
        parts = str(k).split(",")
        if len(parts) == 2:
            r, c = int(parts[0]), int(parts[1])
            if 0 <= r <= 3 and 0 <= c <= 4:
                placed[(r, c)] = (str(nm), _star_from_copies(copies.get(nm, 1)))

    # Enrich with latest FlightRecorder end-of-round ONNX board detections
    # Strictly reconcile against owned `copies` so an ONNX mislabel (e.g. firecracker 3*
    # read as executioner 3*) never hallucinates an unowned troop or duplicates an owned one.
    end_snaps = [
        ev for ev in events
        if ev.get("kind") == "snapshot"
        and int(ev.get("round", 0)) == rnd
        and (ev.get("payload") or {}).get("tag") == "end"
    ]
    if end_snaps:
        snap_p = end_snaps[-1].get("payload") or {}
        placed_names_now = {nm for nm, _ in placed.values()}
        for u in snap_p.get("onnx_board") or ():
            r, c = u.get("row"), u.get("col")
            nm = str(u.get("name") or "")
            u_star = max(1, min(4, int(u.get("star") or 1)))
            if r is None or c is None or not nm:
                continue
            pos = (int(r), int(c))
            if pos in placed or len(placed) >= team_cap:
                continue
            if nm in copies and copies[nm] > 0 and nm not in placed_names_now:
                st = _star_from_copies(copies[nm])
                placed[pos] = (nm, st)
                placed_names_now.add(nm)
            else:
                # Match by exact star level against remaining unplaced owned troops
                same_star = [
                    cand for cand, cnt in copies.items()
                    if cnt > 0 and cand in unit_costs and cand not in placed_names_now
                    and _star_from_copies(cnt) == u_star
                ]
                if len(same_star) == 1:
                    placed[pos] = (same_star[0], u_star)
                    placed_names_now.add(same_star[0])

    # Fill remaining board slots up to `team_cap` from highest-star owned copies not yet placed
    placed_names = {nm for nm, _ in placed.values()}
    remaining = [
        (nm, _star_from_copies(cnt), unit_costs.get(nm, 2))
        for nm, cnt in copies.items()
        if cnt > 0 and nm in unit_costs and nm not in placed_names
    ]
    remaining.sort(key=lambda x: (-x[1], -x[2], x[0]))

    raw_units = [
        {"name": nm, "star": st, "row": pos[0], "col": pos[1]}
        for pos, (nm, st) in sorted(placed.items())
    ]
    for nm, st, _ in remaining:
        if len(raw_units) >= team_cap:
            break
        raw_units.append({"name": nm, "star": st, "row": None, "col": None})

    # Assign concrete legal hexes to any unmapped unit via default_layout_for_team
    if raw_units:
        laid = default_layout_for_team(raw_units)
        for idx, (r, c) in laid:
            raw_units[idx]["row"] = int(r)
            raw_units[idx]["col"] = int(c)
    return raw_units


def _reconstruct_enemy_units(rec: dict, events: list[dict], rnd: int) -> tuple[list[dict], str]:
    """Reconstruct opponent board from `scout_intel` + `battle_start_enemy` events."""
    scout = rec.get("scout_intel") or {}
    enemy_units = []
    source = "none"

    if scout.get("enemy_units"):
        source = "scout_intel"
        for u in scout["enemy_units"]:
            if not isinstance(u, dict) or not u.get("name"):
                continue
            enemy_units.append({
                "name": str(u["name"]),
                "star": max(1, min(4, int(u.get("star") or 1))),
                "row": max(0, min(3, int(u.get("row", 0)))),
                "col": max(0, min(4, int(u.get("col", 2)))),
            })

    # Complement or fallback with FlightRecorder battle_start_enemy detections
    bs_evs = [
        ev for ev in events
        if ev.get("kind") == "battle_start_enemy" and int(ev.get("round", 0)) == rnd
    ]
    if bs_evs:
        bs_units = (bs_evs[-1].get("payload") or {}).get("enemy_units") or []
        named_bs = [
            {
                "name": str(u["name"]),
                "star": max(1, min(4, int(u.get("star") or 1))),
                "row": max(0, min(3, int(u.get("row", 0)))),
                "col": max(0, min(4, int(u.get("col", 2)))),
            }
            for u in bs_units
            if isinstance(u, dict) and u.get("name")
        ]
        if len(named_bs) > len(enemy_units):
            enemy_units = named_bs
            source = "battle_start_enemy"
        elif not enemy_units and bs_units:
            # Unnamed battle_start bars: approximate by star/row archetype so replay still runs
            source = "battle_start_inferred"
            for u in bs_units:
                r = max(0, min(3, int(u.get("row", 0))))
                c = max(0, min(4, int(u.get("col", 2))))
                st = max(1, min(4, int(u.get("star") or 1)))
                nm = "knight" if r <= 1 else "musketeer"
                enemy_units.append({"name": nm, "star": st, "row": r, "col": c})

    return enemy_units, source


def load_round_records(rounds_path: Path = ROUNDS_LOG_PATH) -> list[dict]:
    if not rounds_path.is_file():
        return []
    out = []
    for line in rounds_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def list_lost_rounds(
    limit: int = 15,
    rounds_path: Path = ROUNDS_LOG_PATH,
    flight_dir: Path = FLIGHT_DIR,
) -> list[dict]:
    """Return most recent lost rounds with reconstructed enemy availability."""
    records = load_round_records(rounds_path)
    lost = []
    for idx, rec in enumerate(records):
        res = rec.get("result")
        hp_delta = rec.get("hp_delta")
        is_loss = (res == "loss") or (isinstance(hp_delta, (int, float)) and hp_delta < 0)
        if not is_loss:
            continue
        mid = str(rec.get("match_id") or f"match_{idx}")
        rnd = int(rec.get("round") or 1)
        events = _load_flight_events(mid, flight_dir=flight_dir)
        our_units = _reconstruct_our_units(rec, events, rnd)
        enemy_units, enemy_src = _reconstruct_enemy_units(rec, events, rnd)
        if not our_units:
            continue
        lost.append({
            "id": f"{mid}:R{rnd}",
            "match_id": mid,
            "round": rnd,
            "ts": str(rec.get("ts") or ""),
            "ruler": str(rec.get("ruler") or "royale_king"),
            "modifier": normalize_modifier_id(rec.get("modifier") or "none"),
            "modifier_label": _modifier_label_fr(rec.get("modifier") or "none"),
            "hp_start": rec.get("hp_start"),
            "hp_end": rec.get("hp_end"),
            "hp_delta": hp_delta,
            "final_place": rec.get("final_place"),
            "our_count": len(our_units),
            "enemy_count": len(enemy_units),
            "enemy_source": enemy_src,
            "has_enemy_board": len(enemy_units) > 0,
            "our_units": our_units,
            "enemy_units": enemy_units,
        })
    lost.reverse()
    # Prefer rounds with enemy board data first while preserving recency tag
    return lost[: max(1, int(limit))]


def evaluate_matchup(
    team_a: dict,
    team_b: dict,
    match_modifier: str = "none",
    n_seeds: int = 80,
    seed_base: int = 202601,
) -> dict:
    """Evaluate `team_a` vs `team_b` across `n_seeds` via FastFight (Rust v2 or Python)."""
    eng = get_default_engine()
    mod = normalize_modifier_id(match_modifier or "none")
    battles = [
        {
            "team_a": team_a,
            "team_b": team_b,
            "modifier": mod,
            "seed": int(seed_base) + k,
        }
        for k in range(max(1, int(n_seeds)))
    ]
    outs = eng.simulate_batch(battles)
    n = max(1, len(outs))
    wins = sum(1 for o in outs if o["winner"] == "A")
    draws = sum(1 for o in outs if o["winner"] == "draw")
    avg_dmg_dealt = sum(float(o["damage_to_b"]) for o in outs) / n
    avg_dmg_taken = sum(float(o["damage_to_a"]) for o in outs) / n
    avg_dur = sum(float(o["duration_s"]) for o in outs) / n
    avg_score = sum(float(o["score"]) for o in outs) / n
    return {
        "backend": eng.backend,
        "seeds": n,
        "winrate": round((wins + 0.5 * draws) / n * 100.0, 1),
        "wins": wins,
        "draws": draws,
        "losses": n - wins - draws,
        "avg_dmg_dealt": round(avg_dmg_dealt, 2),
        "avg_dmg_taken": round(avg_dmg_taken, 2),
        "avg_duration_s": round(avg_dur, 1),
        "avg_score": round(avg_score, 2),
    }


def _resolve_item_indices(items: list, units: list[dict]) -> list:
    resolved = []
    for entry in items or ():
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            eq, bearer = str(entry[0]), entry[1]
            if isinstance(bearer, int) and 0 <= bearer < len(units):
                resolved.append([eq, bearer])
            else:
                idx = next((i for i, u in enumerate(units) if u["name"] == str(bearer)), 0)
                resolved.append([eq, idx])
        elif isinstance(entry, str):
            resolved.append([entry, 0])
    return resolved


def _describe_changes(base_spec: dict, opt_spec: dict) -> list[str]:
    """Produce concise French tactical recommendations between actual and optimal specs."""
    recs = []
    base_u = base_spec.get("units") or []
    opt_u = opt_spec.get("units") or []
    for bu, ou in zip(base_u, opt_u):
        if (bu["row"], bu["col"]) != (ou["row"], ou["col"]):
            lbl = TROOP_LABELS_FR.get(bu["name"], bu["name"])
            row_hint = (
                "ligne avant" if ou["row"] == 0
                else ("2e ligne" if ou["row"] == 1 else ("ligne arrière" if ou["row"] == 3 else "3e ligne"))
            )
            recs.append(
                f"Déplacer {lbl} {bu['star']}★ : ({bu['row']},{bu['col']}) → ({ou['row']},{ou['col']}) [{row_hint}]"
            )
    base_items = base_spec.get("items") or []
    opt_items = opt_spec.get("items") or []
    for bi, oi in zip(base_items, opt_items):
        if isinstance(bi, (list, tuple)) and isinstance(oi, (list, tuple)) and len(bi) >= 2 and len(oi) >= 2:
            if bi[1] != oi[1] and isinstance(oi[1], int) and 0 <= oi[1] < len(opt_u):
                it_lbl = ITEM_LABELS_FR.get(str(oi[0]), str(oi[0]))
                new_b = opt_u[oi[1]]
                b_lbl = TROOP_LABELS_FR.get(new_b["name"], new_b["name"])
                recs.append(f"Équiper {it_lbl} sur {b_lbl} {new_b['star']}★")
    if not recs:
        recs.append("Le placement actuel est déjà proche de l'optimum face à cette composition ennemie.")
    return recs


def optimize_counter_placement(
    our_spec: dict,
    opp_spec: dict,
    match_modifier: str = "none",
    n_eval_seeds: int = 80,
) -> dict:
    """Search across tactical archetypes, Nash 1v1, and multi-move Last Look for winning placement."""
    mod = normalize_modifier_id(match_modifier or "none")
    base_units = [dict(u) for u in (our_spec.get("units") or ())]
    base_items = _resolve_item_indices(our_spec.get("items") or [], base_units)
    base_spec = dict(our_spec, units=base_units, items=base_items)

    actual_eval = evaluate_matchup(base_spec, opp_spec, match_modifier=mod, n_seeds=n_eval_seeds, seed_base=300001)

    if not base_units or not (opp_spec.get("units") or ()):
        return {
            "actual": {"spec": base_spec, "metrics": actual_eval},
            "optimal": {"spec": base_spec, "metrics": actual_eval, "strategy": "actual"},
            "delta_winrate": 0.0,
            "recommendations": ["Adversaire non capturé sur cette manche — impossible d'optimiser le contre-placement."],
        }

    # Build candidate pool: actual + heuristic/sim archetypes + Nash 1v1 + horizontal mirror + Last Look polish
    candidates: list[tuple[str, dict]] = [("actual", base_spec)]
    cur_map = {(u["row"], u["col"]): u["name"] for u in base_units}
    stars = {u["name"]: u["star"] for u in base_units}
    scout_intel = {
        "enemy_units": list(opp_spec.get("units") or ()),
        "enemy_count": len(opp_spec.get("units") or ()),
        "heavy_side": "left"
        if sum(1 for u in opp_spec["units"] if u.get("col", 2) <= 1)
        > sum(1 for u in opp_spec["units"] if u.get("col", 2) >= 3)
        else "right",
    }

    def _spec_from_layout(layout_map: dict, tag: str):
        pos_by_name: dict[str, list[tuple[int, int]]] = {}
        for pos, nm in layout_map.items():
            pos_by_name.setdefault(nm, []).append(pos)
        new_u = []
        for u in base_units:
            lst = pos_by_name.get(u["name"])
            if lst:
                r, c = lst.pop(0)
                new_u.append(dict(u, row=int(r), col=int(c)))
            else:
                new_u.append(dict(u))
        candidates.append((tag, dict(base_spec, units=new_u)))

    # 1. Mirror flip (left <-> right)
    mirror_units = [dict(u, col=4 - int(u["col"])) for u in base_units]
    candidates.append(("mirror_flip", dict(base_spec, units=mirror_units)))

    # 2. Tactical solver & 2D micro-sim
    try:
        res_heur = solve_placement(list(cur_map.values()), stars=stars, scout_intel=scout_intel, current_map=cur_map)
        if res_heur.get("layout"):
            _spec_from_layout(res_heur["layout"], f"tactical:{res_heur.get('strategy', 'best')}")
    except Exception:
        pass
    try:
        res_sim = solve_placement_sim(
            list(cur_map.values()), stars=stars, scout_intel=scout_intel, current_map=cur_map, max_moves=6
        )
        if res_sim.get("layout"):
            _spec_from_layout(res_sim["layout"], f"sim2d:{res_sim.get('strategy', 'best')}")
    except Exception:
        pass
    try:
        res_nash = solve_placement_nash_1v1(
            list(cur_map.values()),
            stars=stars,
            scout_intel=scout_intel,
            current_map=cur_map,
            max_moves=6,
            our_ruler=str(base_spec.get("ruler") or "royale_king"),
            our_rounds_lost=int(base_spec.get("rounds_lost") or 0),
            match_modifier=mod,
        )
        if res_nash.get("layout"):
            _spec_from_layout(res_nash["layout"], str(res_nash.get("strategy") or "nash1v1"))
    except Exception:
        pass

    # 3. Last Look multi-move search (2 moves + item carrier optimization) from top seeds
    for tag, sp in list(candidates):
        try:
            polished = last_look_optimize(
                sp,
                opp_spec,
                match_modifier=mod,
                seed=7717,
                enforce_human_rows=True,
                max_moves=2,
                min_gain=0.01,
                quick_seeds=4,
                verify_seeds=8,
            )
            candidates.append((f"last_look({tag})", polished))
        except Exception:
            pass

    # Deduplicate by (positions, items)
    unique_cands: list[tuple[str, dict]] = []
    seen = set()
    for tag, sp in candidates:
        key = (
            tuple((u["name"], u["row"], u["col"]) for u in sp["units"]),
            tuple(tuple(it) if isinstance(it, (list, tuple)) else (str(it),) for it in sp.get("items") or ()),
        )
        if key not in seen:
            seen.add(key)
            unique_cands.append((tag, sp))

    # Screen all unique candidates on 24 fast seeds, then evaluate top 3 on full `n_eval_seeds` OOS!
    screened = []
    for tag, sp in unique_cands:
        ev = evaluate_matchup(sp, opp_spec, match_modifier=mod, n_seeds=24, seed_base=110001)
        screened.append((ev["winrate"], ev["avg_score"], tag, sp))
    screened.sort(key=lambda x: (-x[0], -x[1]))

    best_tag = "actual"
    best_spec = base_spec
    best_eval = actual_eval
    for _, _, tag, sp in screened[:3]:
        ev = evaluate_matchup(sp, opp_spec, match_modifier=mod, n_seeds=n_eval_seeds, seed_base=300001)
        if (ev["winrate"], ev["avg_score"]) > (best_eval["winrate"], best_eval["avg_score"]):
            best_tag = tag
            best_spec = sp
            best_eval = ev

    delta_wr = round(best_eval["winrate"] - actual_eval["winrate"], 1)
    return {
        "actual": {"spec": base_spec, "metrics": actual_eval},
        "optimal": {"spec": best_spec, "metrics": best_eval, "strategy": best_tag},
        "delta_winrate": delta_wr,
        "recommendations": _describe_changes(base_spec, best_spec),
    }


def analyze_lost_round(
    match_id: str | None = None,
    round_num: int | None = None,
    n_eval_seeds: int = 80,
    rounds_path: Path = ROUNDS_LOG_PATH,
    flight_dir: Path = FLIGHT_DIR,
) -> dict:
    """Load a specific lost round (default: most recent lost round with enemy board) and optimize it."""
    records = load_round_records(rounds_path)
    target_rec = None
    target_events = []

    if match_id and round_num is not None:
        for rec in reversed(records):
            if str(rec.get("match_id")) == str(match_id) and int(rec.get("round") or 0) == int(round_num):
                target_rec = rec
                target_events = _load_flight_events(str(match_id), flight_dir=flight_dir)
                break
    else:
        # Pick the most recent lost round that has enemy units captured
        fallback_rec = None
        fallback_events = []
        for rec in reversed(records):
            is_loss = (rec.get("result") == "loss") or (
                isinstance(rec.get("hp_delta"), (int, float)) and rec["hp_delta"] < 0
            )
            if not is_loss:
                continue
            mid = str(rec.get("match_id") or "")
            rnd = int(rec.get("round") or 1)
            evs = _load_flight_events(mid, flight_dir=flight_dir)
            en_u, _ = _reconstruct_enemy_units(rec, evs, rnd)
            if fallback_rec is None:
                fallback_rec, fallback_events = rec, evs
            if en_u:
                target_rec, target_events = rec, evs
                break
        if target_rec is None:
            target_rec, target_events = fallback_rec, fallback_events

    if target_rec is None:
        return {"ok": False, "error": "Aucune manche perdue enregistrée dans logs/rounds.jsonl."}

    mid = str(target_rec.get("match_id") or "")
    rnd = int(target_rec.get("round") or 1)
    mod = normalize_modifier_id(target_rec.get("modifier") or "none")
    our_units = _reconstruct_our_units(target_rec, target_events, rnd)
    enemy_units, enemy_src = _reconstruct_enemy_units(target_rec, target_events, rnd)
    our_items = _extract_items_from_record(target_rec, target_events, rnd)

    our_spec = {
        "units": our_units,
        "items": _resolve_item_indices(our_items, our_units),
        "extra_traits": {},
        "ruler": str(target_rec.get("ruler") or "royale_king"),
        "rounds_lost": int(target_rec.get("loss_bonuses") or 0),
        "undead_kos": 0,
        "num_dummies": 1 if "trait_dummy" in (target_rec.get("rewards_taken") or ()) else 0,
    }
    opp_spec = {
        "units": enemy_units,
        "items": [],
        "extra_traits": {},
        "ruler": "royale_king",
        "rounds_lost": 0,
        "undead_kos": 0,
        "num_dummies": 0,
    }

    opt = optimize_counter_placement(our_spec, opp_spec, match_modifier=mod, n_eval_seeds=n_eval_seeds)
    return {
        "ok": True,
        "round_info": {
            "id": f"{mid}:R{rnd}",
            "match_id": mid,
            "round": rnd,
            "ts": str(target_rec.get("ts") or ""),
            "ruler": str(target_rec.get("ruler") or "royale_king"),
            "modifier": mod,
            "modifier_label": _modifier_label_fr(mod),
            "hp_start": target_rec.get("hp_start"),
            "hp_end": target_rec.get("hp_end"),
            "hp_delta": target_rec.get("hp_delta"),
            "final_place": target_rec.get("final_place"),
            "enemy_source": enemy_src,
            "troop_labels": TROOP_LABELS_FR,
            "item_labels": ITEM_LABELS_FR,
        },
        "enemy_spec": opp_spec,
        "actual": opt["actual"],
        "optimal": opt["optimal"],
        "delta_winrate": opt["delta_winrate"],
        "recommendations": opt["recommendations"],
    }


def main():
    parser = argparse.ArgumentParser(description="Lab Lost-Round Replay & Counter-Placement Optimizer")
    parser.add_argument("--list-lost", action="store_true", help="List recent lost rounds as JSON")
    parser.add_argument("--analyze", action="store_true", help="Analyze & optimize a lost round")
    parser.add_argument("--simulate-custom", type=str, default=None, help="JSON payload {our_spec, enemy_spec, modifier, seeds}")
    parser.add_argument("--match-id", type=str, default=None)
    parser.add_argument("--round", type=int, default=None)
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--seeds", type=int, default=80)
    args = parser.parse_args()

    if args.list_lost:
        print(json.dumps({"rounds": list_lost_rounds(limit=args.limit)}, ensure_ascii=False))
        return
    if args.simulate_custom is not None:
        payload = json.loads(args.simulate_custom)
        res = evaluate_matchup(
            payload["our_spec"],
            payload["enemy_spec"],
            match_modifier=payload.get("modifier", "none"),
            n_seeds=int(payload.get("seeds", args.seeds)),
            seed_base=300001,
        )
        print(json.dumps({"ok": True, "metrics": res}, ensure_ascii=False))
        return
    # Default: analyze
    res = analyze_lost_round(
        match_id=args.match_id,
        round_num=args.round,
        n_eval_seeds=args.seeds,
    )
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
