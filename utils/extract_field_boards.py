"""
Extract recorded round boards from `logs/flight_recorder/` into the Field bank schema.

Reads `manifest.json` + `events.jsonl` snapshots (specifically `tag == "end"` and
any `battle_start` enemy board observations recorded by Lot 4's battle reader)
and normalizes troop names, stars, and modifiers into the same JSON schema as
`data/reference/field_s12.json` so our real `900x1600` tablet matches can enrich
the offline Field opponent pool.
"""

import argparse
import json
from pathlib import Path

from config.modifiers import normalize_modifier_id
from config.unit_costs import unit_costs
from sim.combat_2d import BUILDING_IDS

DEFAULT_FLIGHT_DIR = Path("logs/flight_recorder")
DEFAULT_FIELD_PATH = Path("data/reference/field_s12.json")

_VALID_ENTITIES = frozenset(unit_costs.keys()) | BUILDING_IDS | {"trait_dummy"}


def _estimate_board_power_score(board_rows) -> float:
    """Heuristic raw power used to rank extracted boards into [0, 1] round percentiles."""
    total = 0.0
    for entry in board_rows:
        _, _, name, star, item = entry
        cost = float(unit_costs.get(name, 2))
        st = max(1, min(4, int(star or 1)))
        total += (cost * 0.65 + 1.0) * (1.8 ** (st - 1)) + (1.5 if item else 0.0)
    return total


def extract_session_boards(session_dir: Path, include_own: bool = True, include_enemy: bool = True):
    """Extract canonical Field rows from one flight recorder session directory."""
    manifest_p = session_dir / "manifest.json"
    events_p = session_dir / "events.jsonl"
    if not events_p.is_file():
        return []

    modifier = "none"
    ruler = None
    if manifest_p.is_file():
        try:
            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            modifier = normalize_modifier_id(man.get("modifier"))
            summary = str(man.get("summary") or "")
            if "ruler=" in summary:
                ruler = summary.split("ruler=", 1)[1].split("|", 1)[0].strip()
        except Exception:
            pass

    session_id = f"fr_{session_dir.name}"
    own_by_round = {}
    enemy_by_round = {}

    for line in events_p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        kind = ev.get("kind")
        rnd = int(ev.get("round") or 0)
        payload = ev.get("payload") or {}
        if rnd <= 0:
            continue

        if include_own and kind == "snapshot" and payload.get("tag") == "end":
            onnx_board = payload.get("onnx_board") or []
            board_map = payload.get("board_map") or {}
            units_by_rc = {}
            for u in onnx_board:
                nm = u.get("name")
                if nm == "stab_goblin":
                    nm = "goblin"
                r, c = u.get("row"), u.get("col")
                if nm in _VALID_ENTITIES and r is not None and c is not None:
                    units_by_rc[(int(r), int(c))] = [int(r), int(c), nm, max(1, min(4, int(u.get("star") or 1))), None]
            for rc_str, nm in board_map.items():
                if nm == "stab_goblin":
                    nm = "goblin"
                if nm not in _VALID_ENTITIES or "," not in str(rc_str):
                    continue
                parts = str(rc_str).split(",", 1)
                rc = (int(parts[0]), int(parts[1]))
                if rc not in units_by_rc:
                    units_by_rc[rc] = [rc[0], rc[1], nm, 1, None]
            if units_by_rc:
                own_by_round[rnd] = sorted(units_by_rc.values())

        if include_enemy and kind in ("battle_start_enemy", "enemy_board"):
            enemy_units = payload.get("enemy_units") or payload.get("board") or []
            parsed = []
            for u in enemy_units:
                if isinstance(u, dict):
                    nm = u.get("name")
                    if nm == "stab_goblin":
                        nm = "goblin"
                    if nm in _VALID_ENTITIES and u.get("row") is not None and u.get("col") is not None:
                        parsed.append([
                            int(u["row"]),
                            int(u["col"]),
                            nm,
                            max(1, min(4, int(u.get("star") or 1))),
                            u.get("item"),
                        ])
                elif isinstance(u, (list, tuple)) and len(u) >= 4:
                    nm = "goblin" if u[2] == "stab_goblin" else u[2]
                    if nm in _VALID_ENTITIES:
                        parsed.append([int(u[0]), int(u[1]), nm, max(1, min(4, int(u[3] or 1))), u[4] if len(u) > 4 else None])
            if parsed:
                enemy_by_round[rnd] = sorted(parsed)

    out = []
    for src_tag, by_round in (("enemy", enemy_by_round), ("own", own_by_round)):
        for rnd, board in sorted(by_round.items()):
            out.append({
                "session": f"{session_id}_{src_tag}",
                "match": 0,
                "round": int(rnd),
                "ruler": ruler if src_tag == "own" else None,
                "modifier": modifier,
                "verified": src_tag == "enemy",
                "board": board,
                "scout": [[r, c, nm, st, bool(it)] for r, c, nm, st, it in board],
                "power": _estimate_board_power_score(board),
            })
    return out


def extract_flight_recorder_boards(flight_dir=DEFAULT_FLIGHT_DIR, include_own=True, include_enemy=True):
    """Scan all session folders under `flight_dir` and normalize power into [0, 1] per round."""
    root = Path(flight_dir)
    if not root.is_dir():
        return []
    rows = []
    for sub in sorted(root.iterdir()):
        if sub.is_dir():
            rows.extend(extract_session_boards(sub, include_own=include_own, include_enemy=include_enemy))

    # Convert raw heuristic power into within-round empirical percentiles in [0.05, 0.95]
    by_round = {}
    for row in rows:
        by_round.setdefault(min(8, row["round"]), []).append(row)
    for grp in by_round.values():
        grp.sort(key=lambda x: x["power"])
        n = len(grp)
        for idx, row in enumerate(grp):
            row["power"] = round((idx + 0.5) / max(1, n), 4)
    return rows


def merge_into_field_bank(base_path=DEFAULT_FIELD_PATH, extra_rows=(), output_path=None):
    """Merge extracted rows into a Field bank dict (deduplicated by session+match+round)."""
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))
    existing = list(base.get("rows", []))
    seen = {(r["session"], r.get("match", 0), r["round"]) for r in existing}
    added = 0
    for row in extra_rows:
        key = (row["session"], row.get("match", 0), row["round"])
        if key not in seen:
            seen.add(key)
            existing.append(row)
            added += 1
    merged = dict(base)
    merged["rows"] = existing
    if output_path is not None:
        Path(output_path).write_text(json.dumps(merged, separators=(",", ":")) + "\n", encoding="utf-8")
    return merged, added


def main():
    parser = argparse.ArgumentParser(description="Extract Field boards from logs/flight_recorder/")
    parser.add_argument("--flight-dir", default=str(DEFAULT_FLIGHT_DIR))
    parser.add_argument("--merge-into", default=None, help="Optional output JSON path to write merged Field bank")
    parser.add_argument("--enemy-only", action="store_true")
    args = parser.parse_args()
    rows = extract_flight_recorder_boards(
        args.flight_dir, include_own=not args.enemy_only, include_enemy=True
    )
    print(f"Extracted {len(rows)} board rows from {args.flight_dir}")
    if args.merge_into:
        merged, added = merge_into_field_bank(DEFAULT_FIELD_PATH, rows, output_path=args.merge_into)
        print(f"Merged +{added} new rows -> total {len(merged['rows'])} rows in {args.merge_into}")


if __name__ == "__main__":
    main()
