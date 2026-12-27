"""
Extract recorded round boards from `logs/flight_recorder/` and `logs/rounds.jsonl`
into the Field bank schema (`data/reference/field_s12.json`).

Reads:
1. `logs/flight_recorder/<match_id>/` (`manifest.json` + `events.jsonl` snapshots
   `tag == "end"` and `battle_start_enemy` / `enemy_board` observations).
2. `logs/rounds.jsonl` (per-round live telemetry: `board_map` + `copies` for exact
   stars, and complete `scout_intel.enemy_units` observations).

Normalizes troop names (`stab_goblin -> goblin`), stars (`1..4`), coordinates
(`0..3, 0..4`), modifiers, and calibrates `power` percentiles against the existing
Field bank raw power curve per round so live tablet sessions enrich the offline
Field opponent pool without distorting skill quantiles.
"""

import argparse
import bisect
import json
from pathlib import Path

from config.modifiers import normalize_modifier_id
from config.unit_costs import unit_costs
from sim.combat_2d import BUILDING_IDS

DEFAULT_FLIGHT_DIR = Path("logs/flight_recorder")
DEFAULT_ROUNDS_PATH = Path("logs/rounds.jsonl")
DEFAULT_FIELD_PATH = Path("data/reference/field_s12.json")

_VALID_ENTITIES = frozenset(unit_costs.keys()) | BUILDING_IDS | {"trait_dummy"}


def _star_from_copies(cnt) -> int:
    c = int(cnt or 1)
    if c >= 8:
        return 4
    if c >= 4:
        return 3
    if c >= 2:
        return 2
    return 1


def _estimate_board_power_score(board_rows) -> float:
    """Heuristic raw power used to rank extracted boards into [0, 1] round percentiles."""
    total = 0.0
    for entry in board_rows:
        _, _, name, star, item = entry
        cost = float(unit_costs.get(name, 2))
        st = max(1, min(4, int(star or 1)))
        total += (cost * 0.65 + 1.0) * (1.8 ** (st - 1)) + (1.5 if item else 0.0)
    return total


def _min_complete_units_for_round(rnd: int) -> int:
    """Minimum realistic board size for round `rnd` (filters partial/occluded frames)."""
    cap = min(6, max(2, int(rnd) + 1))
    return max(2, cap - 1)


def _normalize_coord(r, c):
    try:
        ri, ci = int(r), int(c)
    except (TypeError, ValueError):
        return None
    if 0 <= ri <= 3 and 0 <= ci <= 4:
        return ri, ci
    return None


def _normalize_troop(nm):
    if not nm:
        return None
    s = str(nm).strip()
    if s == "stab_goblin":
        s = "goblin"
    return s if s in _VALID_ENTITIES else None


def extract_session_boards(
    session_dir: Path,
    include_own: bool = True,
    include_enemy: bool = True,
    enforce_quality: bool = False,
):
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
            copies_map = payload.get("copies") or {}
            units_by_rc = {}
            for u in onnx_board:
                nm = _normalize_troop(u.get("name"))
                rc = _normalize_coord(u.get("row"), u.get("col"))
                if nm and rc is not None:
                    st = max(1, min(4, int(u.get("star") or 1)))
                    if nm in copies_map:
                        st = max(st, _star_from_copies(copies_map[nm]))
                    units_by_rc[rc] = [rc[0], rc[1], nm, st, None]
            for rc_str, raw_nm in board_map.items():
                nm = _normalize_troop(raw_nm)
                if not nm or "," not in str(rc_str):
                    continue
                parts = str(rc_str).split(",", 1)
                rc = _normalize_coord(parts[0], parts[1])
                if rc is not None and rc not in units_by_rc:
                    st = _star_from_copies(copies_map[nm]) if nm in copies_map else 1
                    units_by_rc[rc] = [rc[0], rc[1], nm, st, None]
            board = sorted(units_by_rc.values())
            if board and (not enforce_quality or (_min_complete_units_for_round(rnd) <= len(board) <= 7)):
                own_by_round[rnd] = board

        if include_enemy and kind in ("battle_start_enemy", "enemy_board"):
            enemy_units = payload.get("enemy_units") or payload.get("board") or []
            parsed = []
            seen_rc = set()
            for u in enemy_units:
                if isinstance(u, dict):
                    nm = _normalize_troop(u.get("name"))
                    rc = _normalize_coord(u.get("row"), u.get("col"))
                    if nm and rc is not None and rc not in seen_rc:
                        seen_rc.add(rc)
                        parsed.append([
                            rc[0],
                            rc[1],
                            nm,
                            max(1, min(4, int(u.get("star") or 1))),
                            u.get("item"),
                        ])
                elif isinstance(u, (list, tuple)) and len(u) >= 4:
                    nm = _normalize_troop(u[2])
                    rc = _normalize_coord(u[0], u[1])
                    if nm and rc is not None and rc not in seen_rc:
                        seen_rc.add(rc)
                        parsed.append([
                            rc[0],
                            rc[1],
                            nm,
                            max(1, min(4, int(u[3] or 1))),
                            u[4] if len(u) > 4 else None,
                        ])
            if parsed and (not enforce_quality or (_min_complete_units_for_round(rnd) <= len(parsed) <= 7)):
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


def extract_rounds_jsonl_boards(
    rounds_path=DEFAULT_ROUNDS_PATH,
    include_own: bool = True,
    include_enemy: bool = True,
    enforce_quality: bool = True,
):
    """Extract complete live boards from `logs/rounds.jsonl` (own + complete scouted enemy)."""
    p = Path(rounds_path)
    if not p.is_file():
        return []

    own_by_key = {}
    enemy_by_key = {}

    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        rnd = int(rec.get("round") or 0)
        if rnd <= 0 or rnd > 12:
            continue
        match_id = str(rec.get("match_id") or "").strip()
        if not match_id:
            ts = str(rec.get("ts") or "")[:10].replace("-", "")
            match_id = f"legacy_{ts or '0'}"
        modifier = normalize_modifier_id(rec.get("modifier"))
        ruler = rec.get("ruler")
        min_u = _min_complete_units_for_round(rnd)

        if include_own:
            board_map = rec.get("board_map") or {}
            copies_map = rec.get("copies") or {}
            units_by_rc = {}
            for rc_str, raw_nm in board_map.items():
                nm = _normalize_troop(raw_nm)
                if not nm or "," not in str(rc_str):
                    continue
                parts = str(rc_str).split(",", 1)
                rc = _normalize_coord(parts[0], parts[1])
                if rc is not None:
                    st = _star_from_copies(copies_map.get(nm, 1))
                    units_by_rc[rc] = [rc[0], rc[1], nm, st, None]
            board = sorted(units_by_rc.values())
            if board and (not enforce_quality or (min_u <= len(board) <= 7)):
                key = (f"live_{match_id}_own", rnd)
                prev = own_by_key.get(key)
                if prev is None or len(board) >= len(prev["board"]):
                    own_by_key[key] = {
                        "session": key[0],
                        "match": 0,
                        "round": rnd,
                        "ruler": ruler,
                        "modifier": modifier,
                        "verified": False,
                        "board": board,
                        "scout": [[r, c, nm, st, False] for r, c, nm, st, _ in board],
                        "power": _estimate_board_power_score(board),
                    }

        if include_enemy:
            si = rec.get("scout_intel") or {}
            enemy_units = si.get("enemy_units") or []
            enemy_count = int(si.get("enemy_count") or len(enemy_units))
            units_by_rc = {}
            for u in enemy_units:
                if not isinstance(u, dict):
                    continue
                nm = _normalize_troop(u.get("name"))
                rc = _normalize_coord(u.get("row"), u.get("col"))
                if nm and rc is not None:
                    st = max(1, min(4, int(u.get("star") or 1)))
                    units_by_rc[rc] = [rc[0], rc[1], nm, st, u.get("item")]
            board = sorted(units_by_rc.values())
            # Require near-complete scout coverage so partial 1-2 unit probes never pollute the bank
            if board and (
                not enforce_quality
                or (min_u <= len(board) <= 7 and len(board) >= max(2, enemy_count - 1))
            ):
                key = (f"live_{match_id}_enemy", rnd)
                prev = enemy_by_key.get(key)
                if prev is None or len(board) >= len(prev["board"]):
                    enemy_by_key[key] = {
                        "session": key[0],
                        "match": 0,
                        "round": rnd,
                        "ruler": None,
                        "modifier": modifier,
                        "verified": True,
                        "board": board,
                        "scout": [[r, c, nm, st, bool(it)] for r, c, nm, st, it in board],
                        "power": _estimate_board_power_score(board),
                    }

    rows = list(enemy_by_key.values()) + list(own_by_key.values())
    rows.sort(key=lambda r: (r["session"], r["round"]))
    return _normalize_within_round_percentiles(rows)


def _normalize_within_round_percentiles(rows):
    by_round = {}
    for row in rows:
        by_round.setdefault(min(8, max(1, int(row["round"]))), []).append(row)
    for grp in by_round.values():
        grp.sort(key=lambda x: float(x["power"]))
        n = len(grp)
        for idx, row in enumerate(grp):
            row["power"] = round((idx + 0.5) / max(1, n), 4)
    return rows


def extract_flight_recorder_boards(
    flight_dir=DEFAULT_FLIGHT_DIR,
    include_own=True,
    include_enemy=True,
    enforce_quality: bool = False,
):
    """Scan all session folders under `flight_dir` and normalize power into [0, 1] per round."""
    root = Path(flight_dir)
    if not root.is_dir():
        return []
    rows = []
    for sub in sorted(root.iterdir()):
        if sub.is_dir():
            rows.extend(
                extract_session_boards(
                    sub,
                    include_own=include_own,
                    include_enemy=include_enemy,
                    enforce_quality=enforce_quality,
                )
            )
    return _normalize_within_round_percentiles(rows)


def _calibrate_power_against_existing(extra_rows, existing_rows):
    """Map each extra row's raw heuristic power onto the existing bank's per-round CDF."""
    ref_raw_by_round = {}
    for row in existing_rows:
        r = min(8, max(1, int(row["round"])))
        ref_raw_by_round.setdefault(r, []).append(_estimate_board_power_score(row["board"]))
    for vals in ref_raw_by_round.values():
        vals.sort()

    calibrated = []
    for row in extra_rows:
        r = min(8, max(1, int(row["round"])))
        raw = _estimate_board_power_score(row["board"])
        ref = ref_raw_by_round.get(r)
        if ref:
            rank = bisect.bisect_left(ref, raw)
            pct = max(0.02, min(0.98, (rank + 0.5) / (len(ref) + 1.0)))
        else:
            pct = max(0.02, min(0.98, float(row.get("power", 0.5))))
        new_row = dict(row)
        new_row["power"] = round(pct, 4)
        calibrated.append(new_row)
    return calibrated


def merge_into_field_bank(
    base_path=DEFAULT_FIELD_PATH,
    extra_rows=(),
    output_path=None,
    min_power_percentile: float = 0.0,
):
    """Merge extracted rows into a Field bank dict (deduplicated by session+match+round).

    Calibrates each new row's `power` against the existing bank's per-round raw power CDF
    so newly extracted tablet boards align seamlessly with existing skill quantiles.
    """
    base = json.loads(Path(base_path).read_text(encoding="utf-8"))
    existing = list(base.get("rows", []))
    seen = {(r["session"], r.get("match", 0), r["round"]) for r in existing}
    calibrated = _calibrate_power_against_existing(extra_rows, existing)
    added = 0
    for row in calibrated:
        if not row.get("verified") and float(row.get("power", 0.0)) < float(min_power_percentile):
            continue
        key = (row["session"], row.get("match", 0), row["round"])
        if key not in seen:
            seen.add(key)
            existing.append(row)
            added += 1
    merged = dict(base)
    merged["rows"] = existing
    if output_path is not None:
        out_p = Path(output_path)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp_p.write_text(json.dumps(merged, separators=(",", ":")) + "\n", encoding="utf-8")
        tmp_p.replace(out_p)
    return merged, added


def sync_live_boards_to_field_bank(
    flight_dir=DEFAULT_FLIGHT_DIR,
    rounds_path=DEFAULT_ROUNDS_PATH,
    field_path=DEFAULT_FIELD_PATH,
    include_own: bool = True,
    include_enemy: bool = True,
    min_power_percentile: float = 0.25,
) -> int:
    """Lightweight post-session hook: merge quality-verified tablet boards into `field_s12.json`."""
    if not Path(field_path).is_file():
        return 0
    rows = []
    if flight_dir and Path(flight_dir).is_dir():
        rows.extend(
            extract_flight_recorder_boards(
                flight_dir,
                include_own=include_own,
                include_enemy=include_enemy,
                enforce_quality=True,
            )
        )
    if rounds_path and Path(rounds_path).is_file():
        rows.extend(
            extract_rounds_jsonl_boards(
                rounds_path,
                include_own=include_own,
                include_enemy=include_enemy,
                enforce_quality=True,
            )
        )
    if not rows:
        return 0
    _, added = merge_into_field_bank(
        field_path,
        rows,
        output_path=None,
        min_power_percentile=min_power_percentile,
    )
    if added > 0:
        merge_into_field_bank(
            field_path,
            rows,
            output_path=field_path,
            min_power_percentile=min_power_percentile,
        )
    return added


def main():
    parser = argparse.ArgumentParser(
        description="Extract Field boards from logs/flight_recorder/ and logs/rounds.jsonl"
    )
    parser.add_argument("--flight-dir", default=str(DEFAULT_FLIGHT_DIR))
    parser.add_argument("--rounds-jsonl", default=str(DEFAULT_ROUNDS_PATH))
    parser.add_argument("--no-rounds-jsonl", action="store_true")
    parser.add_argument("--merge-into", default=None, help="Optional output JSON path to write merged Field bank")
    parser.add_argument("--enemy-only", action="store_true")
    parser.add_argument("--min-power-pct", type=float, default=0.25)
    args = parser.parse_args()

    fr_rows = extract_flight_recorder_boards(
        args.flight_dir,
        include_own=not args.enemy_only,
        include_enemy=True,
        enforce_quality=True,
    )
    rj_rows = (
        []
        if args.no_rounds_jsonl
        else extract_rounds_jsonl_boards(
            args.rounds_jsonl,
            include_own=not args.enemy_only,
            include_enemy=True,
            enforce_quality=True,
        )
    )
    rows = fr_rows + rj_rows
    print(
        f"Extracted {len(rows)} quality-filtered board rows "
        f"(flight_recorder={len(fr_rows)}, rounds_jsonl={len(rj_rows)})"
    )
    if args.merge_into:
        merged, added = merge_into_field_bank(
            DEFAULT_FIELD_PATH,
            rows,
            output_path=args.merge_into,
            min_power_percentile=args.min_power_pct,
        )
        print(f"Merged +{added} new rows -> total {len(merged['rows'])} rows in {args.merge_into}")


if __name__ == "__main__":
    main()
