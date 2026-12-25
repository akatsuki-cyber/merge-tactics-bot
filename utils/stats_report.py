"""
CLI Match Statistics Dashboard for Merge Tactics Bot.

Parses per-match telemetry summaries written by `bot.py` to `logs/matches.log`
and prints a concise performance, economy, synergy, quest-reward, trend, and
diagnostic report (with optional CSV export and filtering).

Examples:
    python utils/stats_report.py
    python utils/stats_report.py --last 10
    python utils/stats_report.py --ruler royale --since 2026-12-16
    python utils/stats_report.py --csv logs/matches_export.csv
    python utils/stats_report.py --demo
"""

import argparse
import ast
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.board_layout import UNKNOWN_REWARD_DIR
from config.logging_config import MATCH_LOG_FILE

TROPHY_BY_PLACE = {1: 30, 2: 15, 3: -10, 4: -25}

_ROSTER_ENTRY_RE = re.compile(r"([a-z0-9_]+)\s+x(\d+)\s+\((\d+)\*\)")
_PAIR_INT_RE = re.compile(r"([a-zA-Z0-9_*+]+)=([+-]?\d+)")

# Synthetic sample log lines used only when `--demo` is explicitly requested
DEMO_LINES = [
    "2026-12-16 01:10:12 | ruler=Royale King (Roi Royal) | dur=242s | R5 | hp=2/10 | loss_bonuses=2 | buys=19 sells=6 | orbs=5 board_moves=3 | 2*+=4 3*=0 | syns=['ace(2)', 'clan(2)', 'tank(2)'] | rewards=['extra_elixir', 'trait_dummy'] | roster: dart_goblin x2 (2*), mega_knight x2 (2*), pekka x2 (2*), valkyrie x2 (2*), dark_prince x1 (1*)",
    "2026-12-16 01:15:40 | ruler=Royale King (Roi Royal) | dur=286s | R6 | hp=4/10 | loss_bonuses=2 | buys=25 sells=10 | orbs=8 board_moves=5 | 2*+=5 3*=1 | syns=['ace(2)', 'noble(2)', 'ranger(2)', 'tank(2)'] | rewards=['extra_elixir', 'troop_copy:musketeer'] | roster: musketeer x4 (3*), mega_knight x2 (2*), princess x2 (2*), dark_prince x2 (2*), knight x2 (2*)",
    "2026-12-16 01:21:05 | ruler=Royale King (Roi Royal) | dur=310s | R7 | hp=1/10 | loss_bonuses=3 | buys=29 sells=12 | orbs=9 board_moves=6 | 2*+=6 3*=2 | syns=['ace(4)', 'clan(2)', 'tank(2)', 'warrior(2)'] | rewards=['equipment', 'troop_copy:valkyrie', 'team_size'] | roster: valkyrie x4 (3*), dark_prince x4 (3*), mega_knight x2 (2*), pekka x2 (2*), archer_queen x2 (2*), giant x2 (2*)",
    "2026-12-16 01:26:18 | ruler=Royale King (Roi Royal) | dur=215s | R5 | hp=1/10 | loss_bonuses=3 | buys=21 sells=8 | orbs=6 board_moves=4 | 2*+=4 3*=1 | syns=['blaster(2)', 'goblin(2)', 'noble(2)'] | rewards=['extra_elixir', 'unlock_2', 'troop_copy:princess'] | roster: princess x4 (3*), dart_goblin x2 (2*), spear_goblin x2 (2*), musketeer x2 (2*), giant_skeleton x2 (2*)",
    "2026-12-16 01:32:04 | ruler=Royale King (Roi Royal) | dur=295s | R6 | hp=3/10 | loss_bonuses=2 | buys=27 sells=11 | orbs=7 board_moves=5 | 2*+=5 3*=2 | syns=['ace(2)', 'clan(2)', 'superstar(2)', 'tank(2)'] | rewards=['extra_elixir', 'troop_copy:mega_knight'] | roster: mega_knight x4 (3*), pekka x4 (3*), archer_queen x2 (2*), valkyrie x2 (2*), dark_prince x2 (2*)",
    "2026-12-16 01:38:22 | ruler=Royale King (Roi Royal) | dur=328s | R7 | hp=5/10 | loss_bonuses=1 | buys=31 sells=14 | orbs=10 board_moves=7 | 2*+=6 3*=2 | syns=['ace(2)', 'noble(4)', 'ranger(2)', 'warrior(2)'] | rewards=['equipment', 'trait_dummy'] | roster: musketeer x4 (3*), golden_knight x4 (3*), princess x2 (2*), mega_knight x2 (2*), dark_prince x2 (2*), knight x2 (2*)",
]


@dataclass
class MatchRecord:
    timestamp: str
    dt: datetime
    ruler: str
    duration_s: int
    round_num: int
    hp: int
    max_hp: int
    loss_bonuses: int
    buys: int
    sells: int
    orbs: int
    board_moves: int
    stars_2plus: int
    stars_3plus: int
    synergies: list
    rewards: list
    roster: list  # [(troop_name, copies, star), ...]
    place: int = None


def _parse_list_field(raw):
    """Parse a Python-formatted list string (or 'none') safely."""
    val = raw.strip()
    if not val or val.lower() == "none":
        return []
    try:
        parsed = ast.literal_eval(val)
        if isinstance(parsed, (list, tuple)):
            return [str(x) for x in parsed]
    except (ValueError, SyntaxError):
        pass
    return [p.strip(" '\"") for p in val.strip("[]").split(",") if p.strip(" '\"")]


def parse_match_line(line):
    """Parse one line from `logs/matches.log` into a MatchRecord, or None if invalid."""
    text = line.strip()
    if not text or text.startswith("#"):
        return None

    parts = [p.strip() for p in text.split("|")]
    if len(parts) < 8:
        return None

    ts_str = parts[0]
    try:
        dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None

    ruler = "unknown"
    duration_s = 0
    round_num = 1
    hp = 10
    max_hp = 10
    loss_bonuses = 0
    buys = 0
    sells = 0
    orbs = 0
    board_moves = 0
    stars_2plus = 0
    stars_3plus = 0
    synergies = []
    rewards = []
    roster = []
    place = None

    for seg in parts[1:]:
        if seg.startswith("ruler="):
            ruler = seg.split("=", 1)[1].strip()
        elif seg.startswith("dur="):
            m = re.search(r"(\d+)", seg)
            if m:
                duration_s = int(m.group(1))
        elif re.fullmatch(r"R\d+", seg):
            round_num = int(seg[1:])
        elif seg.startswith("hp="):
            m = re.search(r"(\d+)/(\d+)", seg)
            if m:
                hp, max_hp = int(m.group(1)), int(m.group(2))
        elif seg.startswith("place="):
            m = re.search(r"(\d+)", seg)
            if m:
                place = int(m.group(1))
        elif seg.startswith("syns="):
            synergies = _parse_list_field(seg.split("=", 1)[1])
        elif seg.startswith("rewards="):
            rewards = _parse_list_field(seg.split("=", 1)[1])
        elif seg.startswith("roster:"):
            body = seg.split(":", 1)[1].strip()
            if body and body.lower() != "nothing bought yet":
                for name, copies, star in _ROSTER_ENTRY_RE.findall(body):
                    roster.append((name, int(copies), int(star)))
        else:
            for key, val in _PAIR_INT_RE.findall(seg):
                num = int(val)
                if key == "loss_bonuses":
                    loss_bonuses = num
                elif key == "buys":
                    buys = num
                elif key == "sells":
                    sells = num
                elif key == "orbs":
                    orbs = num
                elif key == "board_moves":
                    board_moves = num
                elif key == "2*+":
                    stars_2plus = num
                elif key == "3*":
                    stars_3plus = num
                elif key == "place":
                    place = num

    return MatchRecord(
        timestamp=ts_str,
        dt=dt,
        ruler=ruler,
        duration_s=duration_s,
        round_num=round_num,
        hp=hp,
        max_hp=max_hp,
        loss_bonuses=loss_bonuses,
        buys=buys,
        sells=sells,
        orbs=orbs,
        board_moves=board_moves,
        stars_2plus=stars_2plus,
        stars_3plus=stars_3plus,
        synergies=synergies,
        rewards=rewards,
        roster=roster,
        place=place,
    )


def load_matches(path=MATCH_LOG_FILE, ruler=None, since=None, last=None):
    """Load and filter MatchRecord entries from `path`."""
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return filter_matches(
        [r for r in (parse_match_line(ln) for ln in lines) if r is not None],
        ruler=ruler,
        since=since,
        last=last,
    )


def filter_matches(records, ruler=None, since=None, last=None):
    """Apply optional ruler substring, start date (YYYY-MM-DD), and tail-N filters."""
    out = list(records)
    if ruler:
        needle = ruler.strip().lower()
        out = [r for r in out if needle in r.ruler.lower()]
    if since:
        cutoff = datetime.strptime(since.strip(), "%Y-%m-%d")
        out = [r for r in out if r.dt >= cutoff]
    if last is not None and last > 0:
        out = out[-last:]
    return out


def _avg(values):
    return sum(values) / len(values) if values else 0.0


def _fmt_dur(seconds):
    s = int(round(seconds))
    return f"{s // 60}m{s % 60:02d}s"


def _bar(ratio, width=16):
    filled = int(round(max(0.0, min(1.0, ratio)) * width))
    return "#" * filled + "." * (width - filled)


def _norm_reward(rid):
    if rid.startswith("troop_copy:"):
        return "troop_copy"
    for prefix in ("equipment", "trait_emblem", "legendary_equipment"):
        if rid.startswith(prefix + "_"):
            return prefix
    return rid


def _count_unknown_reward_files(unknown_dir=UNKNOWN_REWARD_DIR):
    if not os.path.isdir(unknown_dir):
        return 0
    return sum(1 for name in os.listdir(unknown_dir) if name.lower().endswith(".png"))


def compute_diagnostics(records, unknown_dir=UNKNOWN_REWARD_DIR):
    """Return a list of actionable diagnostic notes from the parsed matches."""
    if not records:
        return []
    n = len(records)
    alerts = []

    unknown_picks = sum(1 for r in records for rw in r.rewards if rw == "unknown")
    unknown_files = _count_unknown_reward_files(unknown_dir)
    if unknown_picks > 0 or unknown_files > 0:
        alerts.append(
            f"[QUETE] {unknown_picks} choix 'unknown' dans les logs "
            f"({unknown_files} icone(s) en attente dans {unknown_dir}) -> a labelliser."
        )

    avg_orbs = _avg([r.orbs for r in records])
    if avg_orbs < 2.0:
        alerts.append(
            f"[ORBES] Moyenne faible ({avg_orbs:.1f}/match) -> verifier ORB_ARENA_RECT / ORB_RANGES."
        )

    avg_sells = _avg([r.sells for r in records])
    if avg_sells < 1.0:
        alerts.append(
            f"[VENTES] Tres peu de ventes ({avg_sells:.1f}/match) -> verifier le bouton Vender / drag."
        )

    avg_moves = _avg([r.board_moves for r in records])
    if n >= 3 and avg_moves < 0.3:
        alerts.append(
            f"[PLATEAU] Quasi aucun deplacement BoardManager ({avg_moves:.1f}/match) -> verifier detection banc/plateau."
        )

    avg_2star = _avg([r.stars_2plus for r in records])
    if avg_2star < 3.0:
        alerts.append(
            f"[FUSIONS] Moyenne 2*+ faible ({avg_2star:.2f}/match) -> verifier reconnaissance cartes/elixir."
        )

    if not alerts:
        alerts.append("[OK] Aucune anomalie detectee : economie, orbes, ventes, fusions et quetes sains.")
    return alerts


def export_csv(records, out_path):
    """Export parsed MatchRecords to a UTF-8 CSV file."""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [
        "timestamp", "ruler", "duration_s", "round_num", "hp", "max_hp",
        "place", "loss_bonuses", "buys", "sells", "orbs", "board_moves",
        "stars_2plus", "stars_3plus", "synergies_count", "synergies",
        "rewards_count", "rewards", "roster",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({
                "timestamp": r.timestamp,
                "ruler": r.ruler,
                "duration_s": r.duration_s,
                "round_num": r.round_num,
                "hp": r.hp,
                "max_hp": r.max_hp,
                "place": r.place if r.place is not None else "",
                "loss_bonuses": r.loss_bonuses,
                "buys": r.buys,
                "sells": r.sells,
                "orbs": r.orbs,
                "board_moves": r.board_moves,
                "stars_2plus": r.stars_2plus,
                "stars_3plus": r.stars_3plus,
                "synergies_count": len(r.synergies),
                "synergies": "; ".join(r.synergies),
                "rewards_count": len(r.rewards),
                "rewards": "; ".join(r.rewards),
                "roster": ", ".join(f"{n} x{c} ({s}*)" for n, c, s in r.roster),
            })


def render_report(records, source_label=MATCH_LOG_FILE, recent_limit=10, unknown_dir=UNKNOWN_REWARD_DIR):
    """Format the full CLI dashboard report as a string."""
    sep = "=" * 92
    sub = "-" * 92
    if not records:
        return (
            f"{sep}\n"
            f"MERGE TACTICS BOT - TABLEAU DE BORD STATISTIQUES ({source_label})\n"
            f"{sep}\n"
            f"Aucun match enregistre pour l'instant.\n"
            f"Lance une partie avec `scripts\\lancer_1_partie.bat` ou le dashboard, puis relance ce rapport\n"
            f"(ou essaie `python utils/stats_report.py --demo` pour voir un apercu).\n"
            f"{sep}"
        )

    n = len(records)
    lines = [
        sep,
        f"MERGE TACTICS BOT - TABLEAU DE BORD STATISTIQUES ({n} match(s) | source: {source_label})",
        f"Periode : {records[0].timestamp}  ->  {records[-1].timestamp}",
        sep,
    ]

    # --- 1. Global KPIs ---
    avg_dur = _avg([r.duration_s for r in records])
    avg_rnd = _avg([r.round_num for r in records])
    min_rnd = min(r.round_num for r in records)
    max_rnd = max(r.round_num for r in records)
    avg_hp = _avg([r.hp for r in records])
    avg_buys = _avg([r.buys for r in records])
    avg_sells = _avg([r.sells for r in records])
    sell_ratio = (100.0 * avg_sells / avg_buys) if avg_buys > 0 else 0.0
    avg_lb = _avg([r.loss_bonuses for r in records])
    avg_orbs = _avg([r.orbs for r in records])
    avg_moves = _avg([r.board_moves for r in records])
    avg_2s = _avg([r.stars_2plus for r in records])
    avg_3s = _avg([r.stars_3plus for r in records])
    avg_syns = _avg([len(r.synergies) for r in records])
    avg_q = _avg([len(r.rewards) for r in records])
    q1_pct = 100.0 * sum(1 for r in records if len(r.rewards) >= 1 or r.hp <= 7) / n
    q2_pct = 100.0 * sum(1 for r in records if len(r.rewards) >= 2 or r.hp <= 4) / n
    q3_pct = 100.0 * sum(1 for r in records if len(r.rewards) >= 3 or r.hp <= 1) / n

    rulers_cnt = Counter(r.ruler for r in records)
    rulers_str = ", ".join(f"{k} ({v})" for k, v in rulers_cnt.most_common())

    lines += [
        "1. VUE D'ENSEMBLE & EXECUTION",
        sub,
        f"  Ruler(s)            : {rulers_str}",
        f"  Duree moyenne       : {_fmt_dur(avg_dur)} | Manche moy. : R{avg_rnd:.2f} (min R{min_rnd}, max R{max_rnd})",
        f"  PV finaux moyens    : {avg_hp:.2f}/10 | Bonus Commission Royale : {avg_lb:.2f}/match",
        f"  Quetes atteintes    : {avg_q:.2f} prises/match (Q1={q1_pct:4.0f}% | Q2={q2_pct:4.0f}% | Q3={q3_pct:4.0f}%)",
        f"  Economie            : {avg_buys:.1f} achats / {avg_sells:.1f} ventes ({sell_ratio:.0f}% ratio ventes)",
        f"  Vision & Plateau    : {avg_orbs:.1f} orbes/match | {avg_moves:.1f} deplacements plateau/match",
        f"  Puissance finale    : {avg_2s:.2f} troupes 2*+ | {avg_3s:.2f} troupes 3* | {avg_syns:.2f} synergies actives",
    ]

    placed = [r.place for r in records if r.place in TROPHY_BY_PLACE]
    if placed:
        top1 = 100.0 * sum(1 for p in placed if p == 1) / len(placed)
        top2 = 100.0 * sum(1 for p in placed if p <= 2) / len(placed)
        avg_pl = _avg(placed)
        net_tr = sum(TROPHY_BY_PLACE[p] for p in placed)
        lines.append(
            f"  Classement ({len(placed):d} m.) : Top1={top1:5.1f}% | Top2={top2:5.1f}% | "
            f"Place={avg_pl:.2f} | Troph.={net_tr:+d} ({net_tr / len(placed):+.1f}/m)"
        )

    # Round distribution
    rnd_counts = Counter(r.round_num for r in records)
    rnd_line = "  Manches atteintes   : " + "  ".join(
        f"R{k}:{v}" for k, v in sorted(rnd_counts.items())
    )
    lines.append(rnd_line)

    # --- 2. Trend comparison (second half vs first half) when >= 6 matches ---
    if n >= 6:
        mid = n // 2
        early, late = records[:mid], records[mid:]
        lines += [
            "",
            f"2. PROGRESSION (derniers {len(late)} matchs vs premiers {len(early)} matchs)",
            sub,
            f"  Manche moy.  : R{_avg([r.round_num for r in early]):.2f} -> R{_avg([r.round_num for r in late]):.2f} "
            f"({_avg([r.round_num for r in late]) - _avg([r.round_num for r in early]):+.2f})",
            f"  Troupes 2*+  : {_avg([r.stars_2plus for r in early]):.2f} -> {_avg([r.stars_2plus for r in late]):.2f} "
            f"({_avg([r.stars_2plus for r in late]) - _avg([r.stars_2plus for r in early]):+.2f}) | "
            f"3* : {_avg([r.stars_3plus for r in early]):.2f} -> {_avg([r.stars_3plus for r in late]):.2f} "
            f"({_avg([r.stars_3plus for r in late]) - _avg([r.stars_3plus for r in early]):+.2f})",
            f"  Synergies    : {_avg([len(r.synergies) for r in early]):.2f} -> {_avg([len(r.synergies) for r in late]):.2f} "
            f"({_avg([len(r.synergies) for r in late]) - _avg([len(r.synergies) for r in early]):+.2f}) | "
            f"Orbes : {_avg([r.orbs for r in early]):.1f} -> {_avg([r.orbs for r in late]):.1f}",
        ]

    # --- 3. Synergies, Top Troops & Quest Rewards ---
    syn_counter = Counter(s for r in records for s in r.synergies)
    troop_presence = Counter()
    troop_high_star = Counter()
    troop_3star = Counter()
    for r in records:
        seen = set()
        for name, _, star in r.roster:
            if name not in seen:
                troop_presence[name] += 1
                seen.add(name)
            if star >= 2:
                troop_high_star[name] += 1
            if star >= 3:
                troop_3star[name] += 1

    reward_counter = Counter(_norm_reward(rw) for r in records for rw in r.rewards)

    lines += ["", "3. SYNERGIES, TROUPES & RECOMPENSES DE QUETES", sub]
    if syn_counter:
        lines.append("  Top synergies actives :")
        for syn, cnt in syn_counter.most_common(8):
            pct = 100.0 * cnt / n
            lines.append(f"    {syn:16s} [{_bar(cnt / n, 14)}] {cnt:3d}/{n} ({pct:5.1f}%)")
    else:
        lines.append("  Top synergies actives : aucune")

    if troop_presence:
        lines.append("  Top troupes en fin de match :")
        for troop, cnt in troop_presence.most_common(8):
            pct = 100.0 * cnt / n
            s2 = troop_high_star[troop]
            s3 = troop_3star[troop]
            lines.append(
                f"    {troop:18s} [{_bar(cnt / n, 14)}] {cnt:3d}/{n} ({pct:5.1f}%) | 2*+:{s2:2d}  3*:{s3:2d}"
            )

    if reward_counter:
        total_rw = sum(reward_counter.values())
        lines.append(f"  Recompenses de quetes prises ({total_rw} au total) :")
        for rw, cnt in reward_counter.most_common():
            pct = 100.0 * cnt / total_rw
            lines.append(f"    {rw:22s} [{_bar(cnt / total_rw, 14)}] {cnt:3d} ({pct:5.1f}%)")
    else:
        lines.append("  Recompenses de quetes prises : aucune")

    # --- 4. Actionable Diagnostics ---
    lines += ["", "4. DIAGNOSTICS AUTOMATIQUES", sub]
    for alert in compute_diagnostics(records, unknown_dir=unknown_dir):
        lines.append(f"  {alert}")

    # --- 5. Recent Match History ---
    recent = records[-recent_limit:]
    lines += [
        "",
        f"5. DERNIERS MATCHS ({len(recent)}/{n})",
        sub,
        f"  {'Date':16s} | {'R':2s} | {'PV':5s} | {'Duree':6s} | {'A/V':5s} | {'Orb':3s} | {'2*/3*':5s} | {'Syn':3s} | Recompenses",
        "  " + "-" * 88,
    ]
    for r in reversed(recent):
        rw_str = ", ".join(r.rewards) if r.rewards else "-"
        if len(rw_str) > 34:
            rw_str = rw_str[:31] + "..."
        lines.append(
            f"  {r.timestamp[5:16]:16s} | R{r.round_num:<1d} | {r.hp:2d}/{r.max_hp:<2d} | "
            f"{_fmt_dur(r.duration_s):6s} | {r.buys:2d}/{r.sells:<2d} | {r.orbs:3d} | "
            f"{r.stars_2plus:2d}/{r.stars_3plus:<2d} | {len(r.synergies):3d} | {rw_str}"
        )

    lines.append(sep)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Merge Tactics bot CLI statistics dashboard")
    parser.add_argument("--file", default=MATCH_LOG_FILE, help=f"Path to matches log (default: {MATCH_LOG_FILE})")
    parser.add_argument("--last", type=int, default=None, help="Analyze only the last N matches")
    parser.add_argument("--ruler", default=None, help="Filter by ruler name substring (e.g. royale)")
    parser.add_argument("--since", default=None, help="Filter matches on or after YYYY-MM-DD")
    parser.add_argument("--recent", type=int, default=10, help="Number of recent matches to list (default: 10)")
    parser.add_argument("--csv", dest="csv_out", default=None, help="Export filtered matches to CSV")
    parser.add_argument("--demo", action="store_true", help="Show a preview dashboard using sample matches")
    args = parser.parse_args(argv)

    if args.demo:
        records = filter_matches(
            [parse_match_line(ln) for ln in DEMO_LINES],
            ruler=args.ruler,
            since=args.since,
            last=args.last,
        )
        source = "DEMO (exemples synthetiques)"
    else:
        records = load_matches(args.file, ruler=args.ruler, since=args.since, last=args.last)
        source = args.file

    print(render_report(records, source_label=source, recent_limit=args.recent))

    if args.csv_out and records:
        export_csv(records, args.csv_out)
        print(f"CSV exporte -> {args.csv_out} ({len(records)} ligne(s))")


if __name__ == "__main__":
    main()
