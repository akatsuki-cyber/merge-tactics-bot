"""
Aggregate and validate structured competitive video research lots (`data/meta_research/lot_*.json`).

Weights `S12_post_dec8` evidence above `S12_pre_dec8`, filters leader-specific rules
for Royale King (`applicable_to_royale_king`), and prints a Markdown summary of
consensus tier deltas, quest deltas, Royale King invariant rules, and Sim-to-Real gaps.

Usage:
    python utils/meta_research_report.py [--dir data/meta_research]
"""

import argparse
from collections import defaultdict
import glob
import json
import os
import sys

SEASON_WEIGHT = {
    "S12_post_dec8": 2.0,
    "S12_pre_dec8": 1.0,
    "S11_or_older": 0.5,
    "unknown": 0.5,
}
CONF_WEIGHT = {"high": 1.0, "medium": 0.6, "low": 0.3}
VALID_TIERS = {"S", "A", "B", "C", "D"}
VALID_CATEGORIES = {
    "economy",
    "lose_streak",
    "bench_management",
    "cycling",
    "pivot",
    "placement",
    "scouting",
    "pool_denial",
    "1v1_endgame",
}


def load_lots(research_dir):
    paths = sorted(glob.glob(os.path.join(research_dir, "lot_*.json")))
    lots = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        validate_lot(data, path)
        lots.append((path, data))
    return lots


def validate_lot(data, source="<memory>"):
    if not isinstance(data, dict) or "videos" not in data:
        raise ValueError(f"{source}: missing top-level 'videos' array")
    for idx, video in enumerate(data["videos"]):
        meta = video.get("video_meta") or {}
        if meta.get("flux") not in ("A", "B"):
            raise ValueError(f"{source}: video[{idx}] invalid flux {meta.get('flux')!r}")
        for td in video.get("tier_deltas", ()):
            if td.get("current_tier") not in VALID_TIERS or td.get("proposed_tier") not in VALID_TIERS:
                raise ValueError(f"{source}: video[{idx}] invalid tier delta {td}")
        for rule in video.get("invariant_rules", ()):
            if rule.get("category") not in VALID_CATEGORIES:
                raise ValueError(f"{source}: video[{idx}] invalid rule category {rule.get('category')!r}")


def aggregate_lots(lots):
    tier_votes = defaultdict(lambda: {"weight": 0.0, "current": "", "proposals": defaultdict(float), "sources": []})
    rk_rules = []
    excluded_rules = []
    quest_choices = []
    discrepancies = []
    experiments = []

    for _, lot in lots:
        lot_num = lot.get("lot")
        for exp in lot.get("top_ab_experiments", ()):
            experiments.append((lot_num, exp))
        for video in lot.get("videos", ()):
            meta = video["video_meta"]
            season = meta.get("season_tag", "unknown")
            s_w = SEASON_WEIGHT.get(season, 0.5)
            channel = meta.get("channel") or meta.get("title", "unknown")

            for td in video.get("tier_deltas", ()):
                w = s_w * CONF_WEIGHT.get(td.get("confidence", "low"), 0.3)
                entry = tier_votes[td["unit_id"]]
                entry["current"] = td["current_tier"]
                entry["weight"] += w
                entry["proposals"][td["proposed_tier"]] += w
                entry["sources"].append(f"{channel}@{td.get('evidence_timestamp', '?')}({season})")

            for qd in video.get("quest_deltas", ()):
                quest_choices.append((season, channel, qd))

            for rule in video.get("invariant_rules", ()):
                rec = (season, channel, rule)
                if rule.get("applicable_to_royale_king", False):
                    rk_rules.append(rec)
                else:
                    excluded_rules.append(rec)

            for disc in video.get("sim_to_real_discrepancies", ()):
                discrepancies.append((season, channel, disc))

    return {
        "tier_votes": tier_votes,
        "rk_rules": rk_rules,
        "excluded_rules": excluded_rules,
        "quest_choices": quest_choices,
        "discrepancies": discrepancies,
        "experiments": experiments,
    }


def format_markdown(lots, agg):
    lines = [
        f"# Meta Research Consensus ({len(lots)} lot(s))",
        "",
        "## Consensus Tier Deltas (weighted S12_post_dec8 > S12_pre_dec8)",
        "| Unit | Current | Proposed | Score | Sources |",
        "|---|---:|---:|---:|---|",
    ]
    ranked_tiers = sorted(
        agg["tier_votes"].items(),
        key=lambda kv: -kv[1]["weight"],
    )
    for unit_id, info in ranked_tiers:
        best_tier = max(info["proposals"].items(), key=lambda kv: kv[1])[0]
        lines.append(
            f"| `{unit_id}` | {info['current']} | **{best_tier}** | {info['weight']:.2f} | {', '.join(info['sources'])} |"
        )

    lines.extend([
        "",
        f"## Royale King Rules ({len(agg['rk_rules'])} applicable, {len(agg['excluded_rules'])} leader-specific excluded)",
    ])
    for season, channel, rule in agg["rk_rules"]:
        lines.append(
            f"- **[{rule['category']}]** (`{rule['bot_target_module']}`, {channel}@{rule.get('evidence_timestamp', '?')}, {season}): {rule['rule']}"
        )

    lines.extend(["", f"## Top A/B Experiments ({len(agg['experiments'])})"])
    for lot_num, exp in agg["experiments"]:
        lines.append(f"- **Lot {lot_num} / `{exp['id']}`** ({exp['target_file']}): {exp['hypothesis']}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Aggregate Merge Tactics meta research JSON lots.")
    parser.add_argument(
        "--dir",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "meta_research"),
        help="Directory containing lot_*.json files.",
    )
    args = parser.parse_args()
    lots = load_lots(args.dir)
    if not lots:
        print(f"No lot_*.json files found in {args.dir}", file=sys.stderr)
        return 1
    agg = aggregate_lots(lots)
    print(format_markdown(lots, agg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
