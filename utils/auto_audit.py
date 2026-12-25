"""
Automated post-match invariant auditor combining `logs/rounds.jsonl` and
`logs/flight_recorder/<match_id>/` (`manifest.json` + `events.jsonl` + JPEGs).

Replaces manual tablet babysitting: evaluates 10 objective P0/P1/P2 invariants
across the latest N matches, computes KPIs (Top 1 / Top 2 / avg place / 0-tap
sell rate), ranks the highest-impact execution bugs, and lists the exact top
annotated JPEG frames for multimodal agent inspection.

Usage:
    python utils/auto_audit.py --last 5
    python utils/auto_audit.py --last 5 --json
    python utils/auto_audit.py --match 20261225_162701_f38b05
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.logging_config import ROUND_LOG_FILE
from config.target_comp import _TIER_OF
from config.unit_roles import troop_role
from core.flight_recorder import DEFAULT_RECORDER_DIR

DEFAULT_BUGS_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "bugs_registry.json",
)

# Maps deterministic auto_audit finding codes to canonical bug IDs in data/bugs_registry.json
_FINDING_TO_BUG_ID = {
    "DEPLOY_BOUNCE_LOOP": "BRD-01",
    "SWAP_FAIL_OR_MAP_DRIFT": "BRD-04",
    "RANGED_ON_FRONTLINE": "BRD-04",
    "MISSED_GREEN_ARROW": "SHP-01",
    "WASTED_ELIXIR_END": "SHP-02",
    "DEAD_BENCH_ROTTING": "SHP-02",
    "SLOW_SELL_BOTTLENECK": "SHP-03",
    "STATE_COPIES_DRIFT": "VIS-04",
    "BAD_ITEM_BEARER": "EQP-01",
    "NET_OR_IDLE_STALL": "NET-01",
}

# Severity order & estimated trophy impact weights for prioritization
_SEV_RANK = {"P0": 0, "P1": 1, "P2": 2}
_IMPACT_WEIGHT = {
    "MISSED_GREEN_ARROW": 9.0,
    "DEPLOY_BOUNCE_LOOP": 9.5,
    "RANGED_ON_FRONTLINE": 8.5,
    "SWAP_FAIL_OR_MAP_DRIFT": 8.0,
    "WASTED_ELIXIR_END": 6.5,
    "SLOW_SELL_BOTTLENECK": 6.0,
    "DEAD_BENCH_ROTTING": 5.0,
    "BAD_ITEM_BEARER": 5.5,
    "ONNX_BOARD_COVERAGE_LOW": 7.5,
    "STATE_COPIES_DRIFT": 4.0,
    "NET_OR_IDLE_STALL": 3.5,
}

_MELEE_OR_TANK_ITEMS = frozenset({
    "equipment_axe",
    "legendary_equipment_axe",
    "equipment_sword",
    "equipment_shield",
    "legendary_equipment_shield",
    "equipment_blessing",
    "equipment_wings",
    "equipment_jar",
    "equipment_potion",
    "equipment_hook",
    "equipment_harpoon",
})
_BACKLINE_ITEMS = frozenset({
    "equipment_cape",
    "equipment_cloak",
    "legendary_equipment_dagger",
    "equipment_lance",
    "legendary_equipment_lance",
})


def _load_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _load_flight_data(recorder_dir, match_ids):
    """Load `{match_id: {"manifest": dict, "events": list, "frames_by_round": dict}}`."""
    data = {}
    if not recorder_dir or not os.path.isdir(recorder_dir):
        return data
    for mid in match_ids:
        mdir = os.path.join(recorder_dir, mid)
        if not os.path.isdir(mdir):
            continue
        manifest = {}
        mpath = os.path.join(mdir, "manifest.json")
        if os.path.isfile(mpath):
            try:
                with open(mpath, encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception:
                manifest = {}
        events = _load_jsonl(os.path.join(mdir, "events.jsonl"))
        frames_by_round = defaultdict(dict)
        for fr in manifest.get("frames", ()):
            r = int(fr.get("round", 0))
            tag = str(fr.get("tag", ""))
            p = fr.get("path")
            if p:
                frames_by_round[r].setdefault(tag, p)
        for ev in events:
            if ev.get("kind") in ("snapshot", "anomaly"):
                r = int(ev.get("round", 0))
                pl = ev.get("payload") or {}
                p = pl.get("path")
                tag = pl.get("tag") or pl.get("code") or ""
                if p and tag:
                    frames_by_round[r].setdefault(tag, p)
        data[mid] = {
            "manifest": manifest,
            "events": events,
            "frames_by_round": frames_by_round,
        }
    return data


def _pick_frame(flight_entry, round_num, preferred_tags):
    if not flight_entry:
        return None
    fmap = flight_entry.get("frames_by_round", {}).get(int(round_num), {})
    for t in preferred_tags:
        if t in fmap and fmap[t]:
            return fmap[t]
    for fallback in ("end", "start"):
        if fallback in fmap and fmap[fallback]:
            return fmap[fallback]
    return next(iter(fmap.values()), None) if fmap else None


def audit_matches(
    rounds_records,
    recorder_dir=DEFAULT_RECORDER_DIR,
    last_matches=5,
    match_id=None,
):
    """Run all 10 objective invariants on the selected matches and return a structured report."""
    # Group rounds by match preserving chronological order
    order = []
    by_match = defaultdict(list)
    for rec in rounds_records or ():
        mid = rec.get("match_id")
        if not mid:
            continue
        if match_id and mid != match_id:
            continue
        if mid not in by_match:
            order.append(mid)
        by_match[mid].append(rec)

    # Also include matches present only in FlightRecorder if rounds_records had none
    if not order and recorder_dir and os.path.isdir(recorder_dir):
        candidates = []
        for entry in os.listdir(recorder_dir):
            full = os.path.join(recorder_dir, entry)
            if os.path.isdir(full) and (not match_id or entry == match_id):
                candidates.append((os.path.getmtime(full), entry))
        candidates.sort(key=lambda x: x[0])
        order = [c[1] for c in candidates]

    if last_matches and last_matches > 0 and not match_id:
        order = order[-last_matches:]

    flight = _load_flight_data(recorder_dir, order)

    findings = []
    match_summaries = []
    total_bench_sells = 0
    zero_tap_sells = 0
    sell_durations_ms = []

    def _add(sev, code, mid, rnd, detail, screenshot=None, impact=None):
        findings.append({
            "severity": sev,
            "code": code,
            "match_id": mid,
            "round": int(rnd),
            "detail": detail,
            "screenshot": screenshot,
            "impact": float(impact if impact is not None else _IMPACT_WEIGHT.get(code, 5.0)),
        })

    for mid in order:
        recs = sorted(by_match.get(mid, ()), key=lambda r: int(r.get("round", 0)))
        fl = flight.get(mid) or {}
        events = fl.get("events", ())
        manifest = fl.get("manifest", {})

        final_place = manifest.get("final_place")
        modifier = manifest.get("modifier")
        for r in recs:
            if r.get("final_place") in (1, 2, 3, 4):
                final_place = r["final_place"]
            if r.get("modifier"):
                modifier = r["modifier"]

        # Track consecutive rounds a 1* off-board troop sits idle on bench
        offboard_1s_streak = Counter()
        clamps_in_match = 0
        net_or_idle_events = 0
        match_sells = 0
        match_0tap = 0
        # Deduplication sets so FlightRecorder + rounds.jsonl never double-count the same round event
        seen_slow_sell_rounds = set()
        seen_green_arrow_rounds = set()

        # 1. Inspect FlightRecorder structured events first
        deploys_by_round_slot = defaultdict(int)
        for ev in events:
            kind = ev.get("kind")
            rnd = int(ev.get("round", 0))
            pl = ev.get("payload") or {}

            if kind == "sell_timing":
                match_sells += 1
                total_bench_sells += 1
                method = pl.get("method", "")
                dur_ms = float(pl.get("duration_ms", 0.0))
                sell_durations_ms.append(dur_ms)
                if method == "0-tap":
                    match_0tap += 1
                    zero_tap_sells += 1
                if dur_ms >= 2000.0:
                    seen_slow_sell_rounds.add(rnd)
                    _add(
                        "P1",
                        "SLOW_SELL_BOTTLENECK",
                        mid,
                        rnd,
                        f"Slow bench sell ({dur_ms/1000.0:.2f}s via {method}, unit={pl.get('unit')}, reason={pl.get('fallback_reason', '')})",
                        screenshot=pl.get("path") or _pick_frame(fl, rnd, ("slow_sell", "end")),
                    )

            elif kind == "anomaly":
                code = str(pl.get("code", ""))
                detail = str(pl.get("detail", ""))
                shot = pl.get("path") or _pick_frame(fl, rnd, (code, "end"))

                if code == "deploy_bounce":
                    slot = pl.get("slot_idx")
                    deploys_by_round_slot[(rnd, slot)] += 1
                    _add(
                        "P0",
                        "DEPLOY_BOUNCE_LOOP",
                        mid,
                        rnd,
                        f"Deploy bounce-back ({detail})",
                        screenshot=shot,
                    )
                elif code == "swap_failed":
                    _add(
                        "P0",
                        "SWAP_FAIL_OR_MAP_DRIFT",
                        mid,
                        rnd,
                        f"Swap failed ({detail})",
                        screenshot=shot,
                    )
                elif code == "skipped_green_arrow":
                    seen_green_arrow_rounds.add(rnd)
                    _add(
                        "P0",
                        "MISSED_GREEN_ARROW",
                        mid,
                        rnd,
                        f"Skipped green merge arrow ({detail})",
                        screenshot=shot,
                    )
                elif code == "item_equipped":
                    item_id = pl.get("item_id", "")
                    bearer = pl.get("bearer", "")
                    b_role = troop_role(bearer) if bearer else ""
                    if (item_id in _MELEE_OR_TANK_ITEMS and b_role == "back") or (
                        item_id in _BACKLINE_ITEMS and b_role == "front"
                    ):
                        _add(
                            "P1",
                            "BAD_ITEM_BEARER",
                            mid,
                            rnd,
                            f"Item role mismatch: {item_id} equipped on {bearer} ({b_role})",
                            screenshot=shot,
                        )
                elif code == "star3_clamp":
                    clamps_in_match += 1
                elif code in ("net_disconnect", "lobby_idle"):
                    net_or_idle_events += 1
                    _add(
                        "P2",
                        "NET_OR_IDLE_STALL",
                        mid,
                        rnd,
                        f"{code}: {detail}",
                        screenshot=shot,
                    )
                elif code == "slow_sell":
                    if rnd not in seen_slow_sell_rounds:
                        seen_slow_sell_rounds.add(rnd)
                        _add(
                            "P1",
                            "SLOW_SELL_BOTTLENECK",
                            mid,
                            rnd,
                            f"Slow sell: {detail}",
                            screenshot=shot,
                        )

            elif kind == "snapshot" and pl.get("tag") == "end":
                bmap = pl.get("board_map") or {}
                onnx_b = pl.get("onnx_board") or []
                shot = pl.get("path")
                # Check ONNX board coverage collapse (e.g. 0-1/6 board units recognized!)
                real_mapped = [v for v in bmap.values() if v and v != "trait_dummy"]
                crop_hits = [u for u in onnx_b if u.get("source") != "yolo"]
                if rnd >= 2 and len(real_mapped) >= 3 and len(crop_hits) < (0.5 * len(real_mapped)):
                    _add(
                        "P1",
                        "ONNX_BOARD_COVERAGE_LOW",
                        mid,
                        rnd,
                        f"ONNX board coverage collapse: {len(crop_hits)}/{len(real_mapped)} mapped troops recognized on end frame",
                        screenshot=shot,
                    )
                # Check ONNX vs board_map drift on final pre-battle frame
                drifts = []
                for u in onnx_b:
                    if u.get("source") == "yolo" or float(u.get("conf", 0.0)) < 0.85:
                        continue
                    pos_k = f"{u.get('row')},{u.get('col')}"
                    mapped = bmap.get(pos_k)
                    if mapped and mapped != "trait_dummy" and mapped != u.get("name"):
                        drifts.append(f"{pos_k}: map={mapped} vs ONNX={u.get('name')}({u.get('conf'):.2f})")
                if drifts:
                    _add(
                        "P0",
                        "SWAP_FAIL_OR_MAP_DRIFT",
                        mid,
                        rnd,
                        f"board_map drift vs high-conf ONNX: {', '.join(drifts[:3])}",
                        screenshot=shot,
                    )

        # 2. Inspect rounds.jsonl telemetry for every round of the match
        for rec in recs:
            rnd = int(rec.get("round", 0))
            copies = rec.get("copies") or {}
            bmap = rec.get("board_map") or {}
            elx_end = rec.get("elixir_end")
            reason = str(rec.get("reason") or "")
            end_shot = _pick_frame(fl, rnd, ("end", "start"))

            # Invariant 1: MISSED_GREEN_ARROW (affordable green arrow skipped for non-merge!)
            if rnd not in seen_green_arrow_rounds:
                for step in rec.get("decision_trace") or ():
                    step_elx = step.get("elixir")
                    if step_elx is None:
                        continue
                    chosen = step.get("choice")
                    tag = str(step.get("tag") or "")
                    shop = step.get("shop") or ()
                    if tag in ("merge", "spear_merge"):
                        continue
                    for entry in shop:
                        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                            continue
                        cname, ccost, cis_merge = entry[0], int(entry[1]), bool(entry[2])
                        if (
                            cis_merge
                            and _TIER_OF.get(cname, "C") != "D"
                            and cname != "spear_goblin"
                            and ccost <= int(step_elx)
                            and chosen != cname
                        ):
                            seen_green_arrow_rounds.add(rnd)
                            _add(
                                "P0",
                                "MISSED_GREEN_ARROW",
                                mid,
                                rnd,
                                f"Affordable green arrow {cname} (cost={ccost}, elx={step_elx}) skipped for {chosen} [{tag}]",
                                screenshot=_pick_frame(fl, rnd, ("skipped_green_arrow", "start", "end")),
                            )
                            break
                    if rnd in seen_green_arrow_rounds:
                        break

            # Invariant 3: RANGED_ON_FRONTLINE
            ranged_front = []
            for pos_k, nm in bmap.items():
                if not nm or nm == "trait_dummy":
                    continue
                if isinstance(pos_k, str) and "," in pos_k:
                    r_idx = int(pos_k.split(",", 1)[0])
                else:
                    continue
                if r_idx <= 1 and troop_role(nm) == "back":
                    ranged_front.append(f"{nm}@({pos_k})")
            if ranged_front:
                _add(
                    "P0",
                    "RANGED_ON_FRONTLINE",
                    mid,
                    rnd,
                    f"Backline unit(s) stranded on row 0-1 at end of deploy: {', '.join(ranged_front)}",
                    screenshot=end_shot,
                )

            # Invariant 2 (rounds.jsonl fallback): DEPLOY_BOUNCE_LOOP / under-fielded
            b_act = rec.get("board_actions") or {}
            if int(b_act.get("deploys", 0)) >= 3 and rnd >= 4:
                _add(
                    "P0",
                    "DEPLOY_BOUNCE_LOOP",
                    mid,
                    rnd,
                    f"Suspicious deploy count ({b_act.get('deploys')}) in R{rnd}",
                    screenshot=_pick_frame(fl, rnd, ("deploy_bounce", "end")),
                )

            # Invariant 5: WASTED_ELIXIR_END
            intentional_hold = (
                "ghost_econ_hold" in reason
                or "surrogate_strong_hold" in reason
                or "saving for loss bonus" in reason
                or "banking" in reason
            )
            if elx_end is not None and rnd >= 3 and not intentional_hold:
                if ("battle_started" in reason and int(elx_end) >= 4) or int(elx_end) >= 5:
                    _add(
                        "P1",
                        "WASTED_ELIXIR_END",
                        mid,
                        rnd,
                        f"Left {elx_end} elixir unspent at R{rnd} end (reason='{reason}')",
                        screenshot=end_shot,
                    )

            # Invariant 7: DEAD_BENCH_ROTTING (>=3 consecutive rounds for same 1* off-board unit)
            board_names = set(bmap.values())
            cur_offboard_1s = {
                nm for nm, cnt in copies.items()
                if cnt == 1 and nm not in board_names and nm != "spear_goblin"
            }
            for nm in list(offboard_1s_streak):
                if nm not in cur_offboard_1s:
                    offboard_1s_streak.pop(nm, None)
            for nm in cur_offboard_1s:
                offboard_1s_streak[nm] += 1
                if rnd >= 4 and offboard_1s_streak[nm] == 3:
                    _add(
                        "P1",
                        "DEAD_BENCH_ROTTING",
                        mid,
                        rnd,
                        f"Off-board 1* '{nm}' sat idle on bench for 3+ consecutive rounds (by R{rnd})",
                        screenshot=end_shot,
                    )

        # Invariant 9: STATE_COPIES_DRIFT (repeated 3* clamps in one match)
        if clamps_in_match >= 2:
            _add(
                "P2",
                "STATE_COPIES_DRIFT",
                mid,
                recs[-1].get("round", 0) if recs else 0,
                f"{clamps_in_match}x 3* verify copy clamps in match (copies tracker over-counting)",
                screenshot=_pick_frame(fl, recs[-1].get("round", 0) if recs else 0, ("end", "start")),
            )

        # Invariant 6 (session/match 0-tap ratio)
        if match_sells >= 3 and (match_0tap / float(match_sells)) < 0.60:
            _add(
                "P1",
                "SLOW_SELL_BOTTLENECK",
                mid,
                recs[-1].get("round", 0) if recs else 0,
                f"Low 0-tap sell rate: {match_0tap}/{match_sells} ({100.0*match_0tap/match_sells:.0f}% < 60%)",
                screenshot=_pick_frame(fl, recs[-1].get("round", 0) if recs else 0, ("slow_sell", "end")),
            )

        match_summaries.append({
            "match_id": mid,
            "final_place": final_place,
            "modifier": modifier,
            "rounds": len(recs),
            "sells": match_sells,
            "zero_tap_sells": match_0tap,
            "has_flight_recorder": bool(fl),
        })

    # Sort findings by severity (P0->P2), then estimated trophy impact
    findings.sort(key=lambda f: (_SEV_RANK.get(f["severity"], 9), -f["impact"], f["match_id"], f["round"]))

    # Select top 5 unique screenshots for multimodal agent inspection
    top_screenshots = []
    seen_shots = set()
    for f in findings:
        sp = f.get("screenshot")
        if sp and sp not in seen_shots and os.path.isfile(sp):
            seen_shots.add(sp)
            top_screenshots.append({
                "severity": f["severity"],
                "code": f["code"],
                "match_id": f["match_id"],
                "round": f["round"],
                "detail": f["detail"],
                "path": sp,
            })
            if len(top_screenshots) >= 5:
                break

    places = [m["final_place"] for m in match_summaries if m["final_place"] in (1, 2, 3, 4)]
    n_placed = len(places)
    kpis = {
        "matches_audited": len(match_summaries),
        "matches_placed": n_placed,
        "top1": sum(1 for p in places if p == 1),
        "top2": sum(1 for p in places if p <= 2),
        "top1_rate": round(sum(1 for p in places if p == 1) / n_placed, 3) if n_placed else 0.0,
        "top2_rate": round(sum(1 for p in places if p <= 2) / n_placed, 3) if n_placed else 0.0,
        "avg_place": round(sum(places) / n_placed, 2) if n_placed else None,
        "total_bench_sells": total_bench_sells,
        "zero_tap_sells": zero_tap_sells,
        "zero_tap_rate": round(zero_tap_sells / total_bench_sells, 3) if total_bench_sells else None,
        "avg_sell_ms": round(sum(sell_durations_ms) / len(sell_durations_ms), 1) if sell_durations_ms else None,
        "counts_by_severity": dict(Counter(f["severity"] for f in findings)),
        "counts_by_code": dict(Counter(f["code"] for f in findings)),
    }

    return {
        "kpis": kpis,
        "matches": match_summaries,
        "findings": findings,
        "top_screenshots": top_screenshots,
    }


def format_report(report):
    k = report["kpis"]
    lines = [
        "=== AUTO-AUDIT REPORT ===",
        (
            f"Matches: {k['matches_audited']} | Top1: {k['top1']}/{k['matches_placed']} "
            f"({k['top1_rate']*100:.0f}%) | Top2: {k['top2']}/{k['matches_placed']} "
            f"({k['top2_rate']*100:.0f}%) | AvgPlace: {k['avg_place']}"
        ),
    ]
    if k["total_bench_sells"] > 0:
        lines.append(
            f"Bench sells: {k['zero_tap_sells']}/{k['total_bench_sells']} 0-tap "
            f"({(k['zero_tap_rate'] or 0)*100:.0f}%) | avg={k['avg_sell_ms']} ms"
        )
    lines.append(
        f"Findings: P0={k['counts_by_severity'].get('P0', 0)} "
        f"P1={k['counts_by_severity'].get('P1', 0)} "
        f"P2={k['counts_by_severity'].get('P2', 0)}"
    )
    if report["findings"]:
        lines.append("\nTop Findings:")
        for idx, f in enumerate(report["findings"][:12], 1):
            shot_str = f" | img={f['screenshot']}" if f.get("screenshot") else ""
            lines.append(
                f"  {idx:2d}. [{f['severity']}] {f['code']} ({f['match_id'][-6:]} R{f['round']}): "
                f"{f['detail']}{shot_str}"
            )
    else:
        lines.append("\nZero invariant violations detected!")
    if report["top_screenshots"]:
        lines.append("\nTop Screenshots to inspect via read_file:")
        for s in report["top_screenshots"]:
            lines.append(f"  - [{s['severity']}] {s['code']} R{s['round']}: {s['path']}")
    return "\n".join(lines)


def sync_bugs_registry(report, registry_path=DEFAULT_BUGS_REGISTRY_PATH, session_label=None):
    """Idempotently sync new audited matches into `data/bugs_registry.json` (atomic write).

    - Tracks `synced_match_ids` so re-running auto-audit on the same matches never double-counts.
    - Increments each triggered bug ID at most +1 per newly audited match and updates `last_seen`.
    - Reopens a previously `fixed` bug to `open` if it recurs on a newly audited match.
    - Prepends a concise session summary row to `sessions`.
    Returns `(updated_bool, new_match_count, touched_bug_ids)`.
    """
    if not registry_path or not os.path.isfile(registry_path):
        return False, 0, []

    with open(registry_path, encoding="utf-8") as f:
        reg = json.load(f)

    synced = list(reg.get("synced_match_ids") or [])
    synced_set = set(synced)
    matches = report.get("matches") or []
    new_matches = [m for m in matches if m.get("match_id") and m["match_id"] not in synced_set]
    if not new_matches:
        return False, 0, []

    new_ids = {m["match_id"] for m in new_matches}
    now = datetime.now()
    full_ts = now.strftime("%Y-%m-%d %H:%M")
    short_ts = now.strftime("%d/%m %H:%M")

    # Count distinct newly audited matches hitting each bug_id
    bug_hits = defaultdict(set)
    for finding in report.get("findings") or ():
        mid = finding.get("match_id")
        if mid not in new_ids:
            continue
        bug_id = _FINDING_TO_BUG_ID.get(finding.get("code"))
        if bug_id:
            bug_hits[bug_id].add(mid)

    touched = []
    for bug in reg.get("bugs") or ():
        bid = bug.get("id")
        hits = len(bug_hits.get(bid, ()))
        if hits > 0:
            bug["occurrences"] = int(bug.get("occurrences", 0)) + hits
            bug["last_seen"] = short_ts
            if bug.get("status") == "fixed":
                bug["status"] = "open"
            touched.append(bid)

    places = [m["final_place"] for m in new_matches if m.get("final_place") in (1, 2, 3, 4)]
    top1 = sum(1 for p in places if p == 1)
    top2 = sum(1 for p in places if p <= 2)
    res_str = (
        f"{top1} Top 1 · {top2} Top 2 ({round(100 * top2 / len(places))} %)"
        if places
        else f"{len(new_matches)} match(s) audité(s)"
    )
    notes = (
        f"Auto-Audit : bugs détectés ({', '.join(sorted(touched))})"
        if touched
        else "Auto-Audit : 0 violation détectée"
    )
    sessions = list(reg.get("sessions") or [])
    sessions.insert(
        0,
        {
            "timestamp": short_ts,
            "label": session_label or f"Auto-Audit ({len(new_matches)} matchs)",
            "result": res_str,
            "notes": notes,
        },
    )
    reg["sessions"] = sessions[:50]

    for m in new_matches:
        synced.append(m["match_id"])
    reg["synced_match_ids"] = synced[-200:]
    reg["updated_at"] = full_ts

    tmp_path = f"{registry_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, registry_path)
    return True, len(new_matches), sorted(touched)


def main():
    parser = argparse.ArgumentParser(description="Automated invariant & visual flight-recorder auditor")
    parser.add_argument("--last", type=int, default=5, help="Audit the last N matches (default: 5)")
    parser.add_argument("--match", type=str, default=None, help="Audit a specific match_id")
    parser.add_argument("--rounds-log", type=str, default=ROUND_LOG_FILE)
    parser.add_argument("--recorder-dir", type=str, default=DEFAULT_RECORDER_DIR)
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    parser.add_argument(
        "--sync-bugs",
        action="store_true",
        help="Sync newly audited matches and triggered bugs into data/bugs_registry.json",
    )
    parser.add_argument(
        "--bugs-registry",
        type=str,
        default=DEFAULT_BUGS_REGISTRY_PATH,
        help="Path to bugs_registry.json when --sync-bugs is enabled",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(DEFAULT_RECORDER_DIR, "last_audit.json"),
        help="Persist full JSON audit report to this path",
    )
    args = parser.parse_args()

    records = _load_jsonl(args.rounds_log)
    report = audit_matches(
        records,
        recorder_dir=args.recorder_dir,
        last_matches=args.last,
        match_id=args.match,
    )
    if args.sync_bugs:
        sync_bugs_registry(report, registry_path=args.bugs_registry)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report(report))


if __name__ == "__main__":
    main()
