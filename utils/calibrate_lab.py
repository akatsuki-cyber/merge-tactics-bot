"""
Sim-to-Real calibration reporter comparing `logs/rounds.jsonl` vs `tournament_lab.py` (Lot E).

Takes real (or `--demo`) round records that include `scout_intel.enemy_units`
and `result` (`win`/`loss`), reconstructs:
1. Our deployed lineup capped to the round's team cap (`min(6, round+1)`),
   sorted by `(star, cost)` so bench warmers don't inflate our simulated power.
2. The opponent's full lineup for partial SIFT scouts (`enemy_named < enemy_count`),
   using exact integer partitioning of `enemy_power - named_power` (`sum(star^2)`)
   to infer the star levels of unnamed enemy units and populate neutral mid-tier
   filler troops so `tournament_lab.py` is calibrated on equal team sizes & power.

Reports both exact-scout metrics (when available) and power-matched completed
metrics across all real rounds, plus a per-round (`R4/R5/R6`) breakdown and
worst mispredictions to guide `sim/tournament_lab.py` parameter tuning.

Usage:
    python utils/calibrate_lab.py
    python utils/calibrate_lab.py --demo
    python utils/calibrate_lab.py --path logs/rounds.jsonl --json
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.logging_config import ROUND_LOG_FILE
from config.unit_costs import unit_costs
from core.placement_solver import simulate_layout_2d
from sim.tournament_lab import simulate_battle

# Neutral, representative mid-tier pool for filling unnamed partial-scout slots
_FILLER_POOL = (
    "knight",
    "valkyrie",
    "musketeer",
    "dark_prince",
    "pekka",
    "archer",
    "bomber",
    "giant",
    "firecracker",
    "mini_pekka",
)


def _copies_to_field(copies_map, team_cap=7):
    """Convert tracked copies into the strongest deployed `(name, star)` units up to `team_cap`."""
    out = []
    for name, cnt in (copies_map or {}).items():
        rem = int(cnt)
        # Take highest-star primary copy first; avoid stacking 0-synergy duplicates
        # ahead of distinct synergy units.
        primary = True
        for star, need in ((4, 8), (3, 4), (2, 2), (1, 1)):
            while rem >= need:
                out.append((name, star, primary))
                primary = False
                rem -= need
    out.sort(key=lambda x: (not x[2], -x[1], -unit_costs.get(x[0], 3), x[0]))
    return [(name, star) for name, star, _ in out[: max(1, int(team_cap))]]


def infer_unnamed_stars(rem_n, rem_power):
    """Infer `rem_n` integer star levels in `{1, 2, 3}` whose `sum(s^2)` best matches `rem_power`."""
    if rem_n <= 0:
        return []
    stars = []
    power_left = max(rem_n, int(rem_power))
    for i in range(rem_n):
        slots_after = rem_n - i - 1
        # Keep at least 1 power (1^2) per remaining slot
        avail = power_left - slots_after
        if avail >= 9:
            s = 3
        elif avail >= 4:
            s = 2
        else:
            s = 1
        stars.append(s)
        power_left -= s * s
    return stars


def complete_enemy_field(enemy_units, enemy_count=None, enemy_power=None):
    """Build power-matched enemy lineup `(name, star)` combining named SIFT hits + inferred fillers."""
    named = [(eu["name"], int(eu.get("star", 1))) for eu in (enemy_units or ()) if eu.get("name")]
    if not named:
        return [], False
    total_n = max(len(named), int(enemy_count or len(named)))
    if total_n <= len(named):
        return named, False

    named_power = sum(s * s for _, s in named)
    rem_n = total_n - len(named)
    total_power = int(enemy_power) if enemy_power is not None else (named_power + rem_n * 2)
    rem_power = max(rem_n, total_power - named_power)
    filler_stars = infer_unnamed_stars(rem_n, rem_power)

    used = {n for n, _ in named}
    fillers = [n for n in _FILLER_POOL if n not in used]
    completed = list(named)
    for idx, star in enumerate(filler_stars):
        fname = fillers[idx % len(fillers)] if fillers else _FILLER_POOL[idx % len(_FILLER_POOL)]
        completed.append((fname, star))
    return completed, True


def _empty_mods():
    return {"equipments": [], "extra_traits": {}, "undead_kos": 0, "num_dummies": 0}


def calibrate_records(records, sim_trials=11):
    """Compute accuracy, MAE, bias, per-round breakdown, and worst cases across round records."""
    evaluated = []
    for rec in records:
        result = rec.get("result")
        hp_delta = rec.get("hp_delta")
        intel = rec.get("scout_intel") or {}
        enemy_units = intel.get("enemy_units") or []
        if result not in ("win", "loss") or not enemy_units:
            continue
        # Legacy logs before the #2 elimination fix recorded final #2 rounds as
        # win (hp_delta=0) because the top HP bar vanishes on the results screen.
        if rec.get("final_place") in (2, 3, 4) and result == "win" and hp_delta == 0:
            result = "loss"

        actual_win = (result == "win")
        # Elimination rounds (#3/#4) may have hp_delta==0 when top HP bar vanished;
        # use actual loss >= 1 (fallback to hp_start if final_place in (3,4)).
        if isinstance(hp_delta, (int, float)) and hp_delta < 0:
            actual_dmg = int(-hp_delta)
        elif actual_win:
            actual_dmg = 0
        else:
            actual_dmg = max(1, int(rec.get("hp_start") or 2))

        rnd = int(rec.get("round", 1))
        team_cap = min(6, rnd + 1) + (1 if "team_size" in (rec.get("rewards_taken") or ()) else 0)
        our_field = _copies_to_field(rec.get("copies"), team_cap=team_cap)
        raw_enemy = [(eu["name"], int(eu.get("star", 1))) for eu in enemy_units if eu.get("name")]
        if not our_field or not raw_enemy:
            continue

        enemy_count = int(intel.get("enemy_count") or len(raw_enemy))
        enemy_power = intel.get("enemy_power")
        enemy_field, partial_scout = complete_enemy_field(
            enemy_units, enemy_count=enemy_count, enemy_power=enemy_power
        )

        # Lab ensemble prediction (using power-matched completed enemy field!)
        wins = 0
        exp_dmg = 0.0
        for trial in range(sim_trials):
            w, surv, *_ = simulate_battle(
                our_field, _empty_mods(), rec.get("ruler", "royale_king"), int(rec.get("loss_bonuses", 0)),
                enemy_field, _empty_mods(), "standard", 0, random.Random(1000 + rnd * 31 + trial),
            )
            if w == "A":
                wins += 1
            elif w == "B":
                exp_dmg += (1 + surv)
        win_prob = wins / sim_trials
        pred_win = win_prob >= 0.5
        pred_dmg = exp_dmg / sim_trials

        # 2D placement micro-sim sanity check (also power-matched when partial)
        our_lay = {tuple(int(x) for x in k.split(",")): v for k, v in (rec.get("board_map") or {}).items() if "," in k}
        our_stars = {n: s for n, s in our_field}
        enemy_lay = {(int(eu.get("row", 0)), int(eu.get("col", 2))): eu["name"] for eu in enemy_units if eu.get("name")}
        enemy_stars = {n: s for n, s in enemy_field}
        # Place inferred fillers on open enemy hexes for fair 2D micro-sim comparison
        for idx, (fname, _fstar) in enumerate(enemy_field[len(raw_enemy):]):
            for r_try in (0, 1, 2):
                placed = False
                for c_try in range(5):
                    if (r_try, c_try) not in enemy_lay:
                        enemy_lay[(r_try, c_try)] = fname
                        placed = True
                        break
                if placed:
                    break
        sim2d_win = simulate_layout_2d(our_lay, our_stars, enemy_lay, enemy_stars)["win"] if our_lay else None

        err = pred_dmg - actual_dmg
        evaluated.append({
            "match_id": rec.get("match_id", "unknown"),
            "round": rnd,
            "actual_win": actual_win,
            "pred_win": pred_win,
            "win_prob": round(win_prob, 3),
            "sim2d_win": sim2d_win,
            "actual_dmg": actual_dmg,
            "pred_dmg": round(pred_dmg, 2),
            "dmg_error": round(err, 2),
            "abs_error": round(abs(err), 2),
            "enemy_named": len(raw_enemy),
            "enemy_count": enemy_count,
            "enemy_power": enemy_power,
            "our_power": intel.get("our_power"),
            "partial_scout": partial_scout,
        })

    n = len(evaluated)
    if n == 0:
        return {
            "n": 0,
            "n_exact": 0,
            "n_partial": 0,
            "accuracy": None,
            "exact_accuracy": None,
            "sim2d_accuracy": None,
            "mae_dmg": None,
            "bias_dmg": None,
            "by_round": {},
            "worst": [],
            "items": [],
        }

    exact_items = [e for e in evaluated if not e["partial_scout"]]
    acc = 100.0 * sum(1 for e in evaluated if e["pred_win"] == e["actual_win"]) / n
    exact_acc = (
        100.0 * sum(1 for e in exact_items if e["pred_win"] == e["actual_win"]) / len(exact_items)
        if exact_items
        else None
    )
    mae = sum(e["abs_error"] for e in evaluated) / n
    bias = sum(e["dmg_error"] for e in evaluated) / n
    sim2d_items = [e for e in evaluated if e["sim2d_win"] is not None]
    sim2d_acc = (
        100.0 * sum(1 for e in sim2d_items if e["sim2d_win"] == e["actual_win"]) / len(sim2d_items)
        if sim2d_items
        else None
    )
    by_round = {}
    for rnd in sorted({e["round"] for e in evaluated}):
        grp = [e for e in evaluated if e["round"] == rnd]
        by_round[f"R{rnd}"] = {
            "n": len(grp),
            "accuracy": round(100.0 * sum(1 for e in grp if e["pred_win"] == e["actual_win"]) / len(grp), 1),
            "mae_dmg": round(sum(e["abs_error"] for e in grp) / len(grp), 2),
            "bias_dmg": round(sum(e["dmg_error"] for e in grp) / len(grp), 2),
            "actual_wr": round(100.0 * sum(1 for e in grp if e["actual_win"]) / len(grp), 1),
            "pred_wr": round(100.0 * sum(e["win_prob"] for e in grp) / len(grp), 1),
        }
    worst = sorted(evaluated, key=lambda e: -e["abs_error"])[:6]
    return {
        "n": n,
        "n_exact": len(exact_items),
        "n_partial": n - len(exact_items),
        "accuracy": round(acc, 1),
        "exact_accuracy": round(exact_acc, 1) if exact_acc is not None else None,
        "sim2d_accuracy": round(sim2d_acc, 1) if sim2d_acc is not None else None,
        "mae_dmg": round(mae, 2),
        "bias_dmg": round(bias, 2),
        "by_round": by_round,
        "worst": worst,
        "items": evaluated,
    }


def _demo_records():
    return [
        {
            "match_id": "demo_cal_1",
            "ruler": "royale_king",
            "round": 4,
            "result": "loss",
            "hp_delta": -3,
            "loss_bonuses": 2,
            "copies": {"knight": 2, "archer": 2, "musketeer": 1},
            "board_map": {"0,1": "knight", "3,0": "archer", "3,4": "musketeer"},
            "scout_intel": {
                "enemy_units": [
                    {"name": "mega_knight", "row": 0, "col": 2, "star": 2},
                    {"name": "valkyrie", "row": 0, "col": 3, "star": 2},
                    {"name": "archer_queen", "row": 3, "col": 4, "star": 2},
                ]
            },
        },
        {
            "match_id": "demo_cal_1",
            "ruler": "royale_king",
            "round": 5,
            "result": "win",
            "hp_delta": 0,
            "loss_bonuses": 3,
            "copies": {"pekka": 4, "musketeer": 4, "knight": 2, "giant": 2},
            "board_map": {"0,1": "pekka", "0,3": "giant", "3,0": "musketeer"},
            "scout_intel": {
                "enemy_units": [
                    {"name": "knight", "row": 0, "col": 2, "star": 1},
                    {"name": "archer", "row": 3, "col": 0, "star": 1},
                ]
            },
        },
    ]


def render_calibration(report):
    lines = ["=" * 78, "CALIBRATION SIM-TO-REAL (tournament_lab.py vs logs/rounds.jsonl)", "=" * 78]
    if report["n"] == 0:
        lines.append("Aucune manche exploitable (besoin de `result` + `scout_intel.enemy_units`).")
        return "\n".join(lines)
    exact_str = (
        f"{report['exact_accuracy']:.1f}% ({report['n_exact']})"
        if report.get("exact_accuracy") is not None
        else f"n/a (0/{report['n']})"
    )
    lines.append(
        f"  Manches calibrees   : {report['n']} (exact={report.get('n_exact', report['n'])}, "
        f"partiel complete={report.get('n_partial', 0)})\n"
        f"  Accuracy Lab W/L    : {report['accuracy']:.1f}% (exact: {exact_str}) | 2D Micro-Sim : "
        f"{report['sim2d_accuracy'] if report['sim2d_accuracy'] is not None else 'n/a'}%\n"
        f"  Erreur degats (MAE) : {report['mae_dmg']:.2f} PV | Biais signe : {report['bias_dmg']:+.2f} PV"
    )
    if report.get("by_round"):
        lines.append("-" * 78)
        lines.append("  PAR MANCHE (reel vs labo complete par puissance)")
        for rk, rv in report["by_round"].items():
            lines.append(
                f"    {rk:3s} (n={rv['n']:2d}) | Acc={rv['accuracy']:5.1f}% | "
                f"WR reel={rv['actual_wr']:5.1f}% vs lab={rv['pred_wr']:5.1f}% | "
                f"MAE={rv['mae_dmg']:.2f} | biais={rv['bias_dmg']:+.2f}"
            )
    lines.append("-" * 78)
    lines.append("  PIRES ECARTS")
    for w in report["worst"]:
        scout_tag = (
            f" [scout {w['enemy_named']}/{w['enemy_count']} p={w.get('enemy_power')}]"
            if w.get("partial_scout")
            else ""
        )
        lines.append(
            f"  {w['match_id']} R{w['round']} | reel={'W' if w['actual_win'] else 'L'}(-{w['actual_dmg']}) "
            f"vs lab={w['win_prob']*100:4.0f}%(-{w['pred_dmg']:.1f}) | err={w['dmg_error']:+.2f}{scout_tag}"
        )
    lines.append("=" * 78)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Calibrate tournament_lab.py against logs/rounds.jsonl")
    parser.add_argument("--path", default=ROUND_LOG_FILE)
    parser.add_argument("--trials", type=int, default=11)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        records = _demo_records()
    elif os.path.exists(args.path):
        with open(args.path, encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]
    else:
        records = []

    report = calibrate_records(records, sim_trials=max(1, args.trials))
    print(json.dumps(report, indent=2) if args.json else render_calibration(report))


if __name__ == "__main__":
    main()
