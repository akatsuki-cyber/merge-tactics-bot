"""
Post-match EV autopsy CLI for `logs/rounds.jsonl` (P4 — Sim-to-Real loop).

Analyzes every logged round, reconstructs the exact `PoolTracker` state from
`copies` + `scout_intel.enemy_copies`, replays every shop decision in
`decision_trace` against `TurnSearchPlanner` and `DeployPlanner`, and flags:
- Missed instant `3*` or `spear_merge` opportunities.
- Dead-copy buys (chasing a 3rd copy when remaining shared pool = 0).
- Planner divergences (`live` vs `search` / `greedy`).
- Biggest HP losses & scout threat mismatches (helps calibrate `tournament_lab.py`).

Usage:
    python utils/autopsy_rounds.py
    python utils/autopsy_rounds.py --last 3
    python utils/autopsy_rounds.py --planner search --json
    python utils/autopsy_rounds.py --demo
"""

import argparse
from collections import Counter
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.logging_config import ROUND_LOG_FILE
from core.board_state import ShopCard
from core.pool_tracker import PoolTracker
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner


def load_round_records(path=ROUND_LOG_FILE, last_matches=None, match_id=None, planner_filter=None):
    """Load JSONL round records with optional match/planner filters."""
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if match_id and rec.get("match_id") != match_id:
                continue
            if planner_filter and rec.get("planner") != planner_filter:
                continue
            records.append(rec)

    if last_matches is not None and last_matches > 0:
        order = []
        seen = set()
        for rec in records:
            mid = rec.get("match_id", "unknown")
            if mid not in seen:
                seen.add(mid)
                order.append(mid)
        keep = set(order[-last_matches:])
        records = [r for r in records if r.get("match_id", "unknown") in keep]
    return records


def _build_cards(raw_shop):
    cards = []
    for i, entry in enumerate(raw_shop or ()):
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        name = entry[0]
        cost = int(entry[1])
        is_merge = bool(entry[2]) if len(entry) >= 3 else False
        cards.append(ShopCard(name=name, cost=cost, center=(255 + i * 150, 1460), is_merge=is_merge))
    return cards


def analyze_rounds(records):
    """Return structured autopsy KPIs and ranked issue findings."""
    if not records:
        return {
            "rounds": 0,
            "matches": 0,
            "wins": 0,
            "losses": 0,
            "decisions": 0,
            "divergences": 0,
            "findings": [],
            "by_match": {},
            "planners": {},
            "enemy_named_rounds": 0,
        }

    search_planner = TurnSearchPlanner(None, None, ruler_id="royale_king")
    greedy_planner = DeployPlanner(None, None, ruler_id="royale_king")

    findings = []
    planners = Counter()
    by_match = {}
    wins = 0
    losses = 0
    decisions = 0
    divergences = 0
    enemy_named_rounds = 0

    for rec in records:
        mid = rec.get("match_id", "unknown")
        rnd = int(rec.get("round", 0))
        res = rec.get("result", "unknown")
        hp_delta = rec.get("hp_delta")
        planners[rec.get("planner", "unknown")] += 1
        if res == "win":
            wins += 1
        elif res == "loss":
            losses += 1

        m_info = by_match.setdefault(mid, {"rounds": 0, "losses": 0, "hp_lost": 0, "final_place": None, "planner": rec.get("planner", "unknown")})
        m_info["rounds"] += 1
        if res == "loss":
            m_info["losses"] += 1
        if isinstance(hp_delta, (int, float)) and hp_delta < 0:
            m_info["hp_lost"] += int(-hp_delta)
        if rec.get("final_place") in (1, 2, 3, 4):
            m_info["final_place"] = rec["final_place"]

        intel = rec.get("scout_intel") or {}
        if intel.get("enemy_units"):
            enemy_named_rounds += 1

        # Flag heavy damage rounds for Sim-to-Real calibration
        if isinstance(hp_delta, (int, float)) and hp_delta <= -4:
            findings.append({
                "severity": "HIGH",
                "ev_loss": round(float(-hp_delta) * 2.5, 2),
                "match_id": mid,
                "round": rnd,
                "kind": "heavy_hp_loss",
                "detail": f"Perte lourde {hp_delta} PV (elixir_end={rec.get('elixir_end')}, threat={intel.get('enemy_power')}/{intel.get('our_power')})",
            })

        # Reconstruct tracker & approximate RunState at round end for decision replay
        tracker = PoolTracker()
        copies = dict(rec.get("copies") or {})
        opp_copies = dict(intel.get("enemy_copies") or {})
        if opp_copies:
            tracker.update_opponent(f"slot_{intel.get('opp_slot', 0)}", opp_copies)

        for step in rec.get("decision_trace") or ():
            cards = _build_cards(step.get("shop"))
            elixir = step.get("elixir")
            if not cards or elixir is None:
                continue
            decisions += 1
            live_choice = step.get("choice")
            live_tag = step.get("tag")

            step_copies = dict(step.get("copies") if step.get("copies") is not None else copies)
            tracker.update_own(step_copies)
            tracker.update_shop([c.name for c in cards])
            st = RunState(
                round_num=rnd,
                current_hp=int(rec.get("hp_start") or 10),
                pivoted=bool(rec.get("pivoted", rnd >= 2)),
                loss_bonuses=int(rec.get("loss_bonuses", 0)),
                copies=dict(step_copies),
                scout_intel=dict(intel),
                scout_threat_high=bool(rec.get("scout_threat_high", False)),
            )
            s_pick, s_tag = search_planner.choose_action(cards, elixir, st, pool_tracker=tracker)
            s_name = s_pick.name if s_pick is not None else None
            g_pick, _ = greedy_planner.choose_action(cards, elixir, st)
            g_name = g_pick.name if g_pick is not None else None

            if s_name != live_choice:
                divergences += 1
                # Flag high-value divergences explicitly
                if s_tag == "spear_merge":
                    findings.append({
                        "severity": "HIGH",
                        "ev_loss": 8.0,
                        "match_id": mid,
                        "round": rnd,
                        "kind": "missed_spear_merge",
                        "detail": f"spear_goblin fusion manquée (live={live_choice}/{live_tag}, elixir={elixir})",
                    })
                elif s_name and step_copies.get(s_name, 0) == 3 and s_tag == "merge":
                    findings.append({
                        "severity": "HIGH",
                        "ev_loss": 12.0,
                        "match_id": mid,
                        "round": rnd,
                        "kind": "missed_instant_3star",
                        "detail": f"3★ immédiate manquée sur {s_name} (live={live_choice}/{live_tag})",
                    })
                elif live_choice and step_copies.get(live_choice, 0) == 2 and live_tag == "merge":
                    odds = tracker.next_star_odds(live_choice)
                    if not odds["feasible"]:
                        findings.append({
                            "severity": "MED",
                            "ev_loss": 4.5,
                            "match_id": mid,
                            "round": rnd,
                            "kind": "dead_copy_buy",
                            "detail": f"3e copie morte achetée sur {live_choice} (pool restant=0 !)",
                        })
                elif s_name != g_name:
                    findings.append({
                        "severity": "INFO",
                        "ev_loss": 1.0,
                        "match_id": mid,
                        "round": rnd,
                        "kind": "search_vs_greedy_split",
                        "detail": f"live={live_choice} vs search={s_name}({s_tag}) vs greedy={g_name}",
                    })

    findings.sort(key=lambda x: (-float(x.get("ev_loss", 0.0)), x["match_id"], x["round"]))
    top_3_ev = findings[:3]

    return {
        "rounds": len(records),
        "matches": len(by_match),
        "wins": wins,
        "losses": losses,
        "decisions": decisions,
        "divergences": divergences,
        "enemy_named_rounds": enemy_named_rounds,
        "planners": dict(planners),
        "by_match": by_match,
        "top_3_ev_errors": top_3_ev,
        "findings": findings,
    }


def render_report(report):
    """Format a concise CLI autopsy report in French."""
    lines = []
    lines.append("=" * 84)
    lines.append(
        f"AUTOPSIE EV (logs/rounds.jsonl) | {report['matches']} match(s) | "
        f"{report['rounds']} manche(s) | W={report['wins']} L={report['losses']}"
    )
    lines.append("=" * 84)
    if report["rounds"] == 0:
        lines.append("Aucune donnee dans logs/rounds.jsonl (lance une partie tablette ou --demo).")
        return "\n".join(lines)

    div_pct = (100.0 * report["divergences"] / report["decisions"]) if report["decisions"] else 0.0
    lines.append(
        f"  Planners observes      : {report['planners']}\n"
        f"  Decisions rejouees     : {report['decisions']} | divergences vs search : "
        f"{report['divergences']} ({div_pct:.1f}%)\n"
        f"  Manches scout nomme    : {report['enemy_named_rounds']}/{report['rounds']}"
    )
    lines.append("-" * 84)
    lines.append("  RESUME PAR MATCH")
    for mid, m in report["by_match"].items():
        pl = f"#{m['final_place']}" if m["final_place"] else "#?"
        lines.append(
            f"    {mid} | {pl} | planner={m['planner']:6s} | "
            f"R={m['rounds']} L={m['losses']} PV_perdus={m['hp_lost']}"
        )
    lines.append("-" * 84)
    lines.append("  TOP 3 ERREURS EV")
    top3 = report.get("top_3_ev_errors") or []
    if not top3:
        lines.append("    [OK] Aucune erreur majeure detectee.")
    else:
        for idx, f in enumerate(top3, 1):
            lines.append(
                f"    #{idx} [EV~-{float(f.get('ev_loss', 0.0)):4.1f}] {f['match_id']} R{f['round']} | "
                f"{f['kind']} : {f['detail']}"
            )
    if len(report["findings"]) > 3:
        lines.append("-" * 84)
        lines.append("  AUTRES ANOMALIES")
        for f in report["findings"][3:10]:
            lines.append(
                f"    [{f['severity']:4s}] {f['match_id']} R{f['round']} | "
                f"{f['kind']} : {f['detail']}"
            )
    lines.append("=" * 84)
    return "\n".join(lines)


def _demo_records():
    return [
        {
            "match_id": "demo_match_01",
            "planner": "search",
            "round": 4,
            "hp_start": 8,
            "hp_end": 4,
            "hp_delta": -4,
            "result": "loss",
            "final_place": 2,
            "pivoted": True,
            "loss_bonuses": 2,
            "elixir_end": 0,
            "copies": {"valkyrie": 2, "knight": 2, "musketeer": 3},
            "scout_intel": {
                "opp_slot": 1,
                "enemy_power": 18,
                "our_power": 12,
                "enemy_units": [{"name": "valkyrie", "row": 0, "col": 2, "star": 3, "copies": 4}],
                "enemy_copies": {"valkyrie": 4},
            },
            "decision_trace": [
                {
                    "shop": [["valkyrie", 3, False], ["musketeer", 3, True], ["bomber", 2, False]],
                    "elixir": 6,
                    "choice": "valkyrie",
                    "tag": "merge",
                }
            ],
        }
    ]


def main():
    parser = argparse.ArgumentParser(description="EV autopsy tool for logs/rounds.jsonl")
    parser.add_argument("--path", default=ROUND_LOG_FILE)
    parser.add_argument("--last", type=int, default=None, help="only analyze last N matches")
    parser.add_argument("--match", default=None, help="filter to one match_id")
    parser.add_argument("--planner", default=None, help="filter by planner ('greedy' or 'search')")
    parser.add_argument("--json", action="store_true", help="output JSON instead of text report")
    parser.add_argument("--demo", action="store_true", help="run on a built-in demo record")
    args = parser.parse_args()

    records = (
        _demo_records()
        if args.demo
        else load_round_records(
            path=args.path,
            last_matches=args.last,
            match_id=args.match,
            planner_filter=args.planner,
        )
    )
    report = analyze_rounds(records)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_report(report))


if __name__ == "__main__":
    main()
