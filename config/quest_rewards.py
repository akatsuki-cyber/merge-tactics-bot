"""
Ruler Quest rewards of the current season (Season 12).

Season 12 removed the quest orbs: at each quest milestone the game offers two
rewards and you pick one. The bot plays a narrow comp and merges a lot, so the
ranking below favours elixir income and copies of the troops it already runs.

Scores are the bot's own preference, not the game's value. Data:
https://mergetactics.gg/updates/season-12-launch (checked 2026-12-09).
"""

from config.target_comp import LOCKED_TROOPS, _TIER_OF

# milestone tier -> reward id -> (label, preference score)
# A higher score wins when the two offers of the panel are compared.
#
# Scores below were validated on `sim/tournament_lab.py` (official Season 12
# rules: 4 Elixir/round, random 2-cost T1 troop copy, 45/35/15/5 T3 troop copy):
# - Causal forced-quest tournament (n=600 mixed):
#     Tier 1: extra_elixir (+10.18) > steady_income (+8.64) > unlock_1 (+8.47)
#             > equipment (+7.84) > troop_copy_1 (+7.38, z=-3.00)
#     Tier 2: troop_copy_2 (+9.29) ~= trait_dummy (+9.12) > unlock_2 (+8.39)
#             > merge_elixir (+7.53) >> trait_emblem (+4.45, z=-7.30)
#     Tier 3: team_size (+7.82) ~= unlock_3 (+7.81) ~= legendary_equipment (+7.75)
#             ~= troop_copy_3 (+7.64)
# - Unseen confirmation (n=1,000 seeds 80000..80999 vs prior order):
#     mixed: +0.24 +/- 0.52 troph/m (z=+0.46) | legacy: +0.14 +/- 0.49 (z=+0.29)
# Note: equipment combat effects remain provisional in `tournament_lab.py`.
REWARD_TIERS = {
    1: {
        "extra_elixir": ("+3 elixir", 60),
        "steady_income": ("+1 elixir at round start for 5 rounds", 50),
        "unlock_1": ("random new 1-Star troop, unlocked in the shop", 40),
        "equipment": ("random equipment", 30),
        "troop_copy_1": ("1-Star copy of a troop", 20),
    },
    2: {
        "troop_copy_2": ("2-Star copy of a troop on your board", 60),
        "trait_dummy": ("trait dummy with 2 random traits", 50),
        "unlock_2": ("random new 2-Star troop, unlocked in the shop", 40),
        "merge_elixir": ("+1 elixir for the next 10 merges", 30),
        "trait_emblem": ("random trait emblem", 20),
    },
    3: {
        "team_size": ("+1 team size", 60),
        "troop_copy_3": ("3-Star copy of a troop", 50),
        "legendary_equipment": ("random legendary equipment", 40),
        "unlock_3": ("random new 3-Star troop, unlocked in the shop", 30),
    },
}


def _lookup_tier_score(reward_id, tier=None, tier_scores=None):
    """Look up preference score for `reward_id` using `tier_scores` override or REWARD_TIERS."""
    table = tier_scores if tier_scores is not None else REWARD_TIERS

    def _extract(entry):
        return entry[1] if isinstance(entry, tuple) else entry

    if tier is not None and tier in table and reward_id in table[tier]:
        return _extract(table[tier][reward_id])

    scores = [
        _extract(options[reward_id])
        for options in table.values()
        if reward_id in options
    ]
    return max(scores) if scores else -1


def score(tier, reward_id, tier_scores=None):
    """Preference score of one reward, or -1 for a reward the bot does not know"""
    table = tier_scores if tier_scores is not None else REWARD_TIERS
    entry = table.get(tier, {}).get(reward_id)
    if entry is None:
        return -1
    return entry[1] if isinstance(entry, tuple) else entry


def score_any(
    reward_id,
    plan=None,
    owned=None,
    tier=None,
    tier_scores=None,
    copies=None,
    round_num=None,
    hp=None,
):
    """Score a reward id (tier-aware, star-completion-aware, and context-aware).

    Supports dynamic `troop_copy:<troop_name>` ids recognised by SIFT and
    variant template prefixes (e.g. `equipment_potion`, `trait_emblem_tank`).
    Optional context (`round_num`, `hp`) refines delayed vs instant income:
    when late or low HP, `steady_income` (+1/round x5) loses value vs `+3` now.
    When `tier` is given (1, 2, or 3), `troop_copy:<name>` inherits the exact
    tier's `troop_copy_<tier>` (or `unlock_<tier>` for Season 12 locked troops)
    preference score adjusted by exact star-upgrade math:
    - Already 3* (`copies >= 4`) and reward cannot reach 4* (`copies + gain < 8`):
      heavy penalty (-25) because 4* is nearly impossible late-game and a 5th/6th
      copy just clogs a bench slot!
    - Completes an instant 4* (`copies + gain >= 8`): +15 bonus.
    - Completes an instant 3* (`copies < 4 <= copies + gain`): +12 bonus.
    - Completes an instant 2* (`copies == 1 and gain == 1`): +5 bonus.
    """
    if not reward_id:
        return -1

    if reward_id.startswith("troop_copy:"):
        troop = reward_id.split(":", 1)[1]
        owned_set = set(owned or ()) | (set(copies.keys()) if copies else set())
        cur_copies = copies.get(troop, 0) if copies else (1 if troop in owned_set else 0)
        if tier is not None:
            key = f"unlock_{tier}" if troop in LOCKED_TROOPS else f"troop_copy_{tier}"
            base = _lookup_tier_score(key, tier=tier, tier_scores=tier_scores)
            if base < 0:
                base = 35
            gain = 1 if tier == 1 else (2 if tier == 2 else 4)
            adj = 0.0
            if cur_copies >= 4:
                # Already 3*: only worth taking if this reward finishes 4* (8 copies)!
                if cur_copies + gain >= 8:
                    adj += 15.0
                else:
                    adj -= 35.0
            else:
                if cur_copies > 0 and cur_copies + gain >= 4:
                    adj += 12.0  # Instant 3* power spike!
                elif cur_copies == 1 and gain == 1:
                    adj += 5.0   # Instant 2* merge!
                elif troop in owned_set:
                    adj += 2.0
                if plan and troop in plan:
                    adj += 1.0
            if _TIER_OF.get(troop) in ("C", "D"):
                adj -= 3.0
            return base + adj

        # Backward-compatible tier-agnostic fallback
        if cur_copies >= 4:
            return 15
        if owned_set and troop in owned_set:
            return 52 if (plan and troop in plan) else 46
        if plan and troop in plan:
            return 48
        return 32

    # Direct match first, then prefix fallback for multi-icon reward families
    lookup_ids = [reward_id]
    for prefix in ("equipment", "trait_emblem", "legendary_equipment"):
        if reward_id.startswith(prefix + "_"):
            lookup_ids.append(prefix)

    best = -1
    for rid in lookup_ids:
        val = _lookup_tier_score(rid, tier=tier, tier_scores=tier_scores)
        if val > best:
            best = val

    if best >= 0 and reward_id == "steady_income" and (
        (round_num is not None and round_num >= 4)
        or (hp is not None and hp <= 4)
    ):
        best -= 15
    return best


def choose_ids(
    reward_ids,
    plan=None,
    owned=None,
    tier=None,
    tier_scores=None,
    copies=None,
    round_num=None,
    hp=None,
):
    """Preferred of the reward ids found on a panel, or None if none is known"""
    known = [
        reward_id
        for reward_id in reward_ids
        if score_any(
            reward_id,
            plan=plan,
            owned=owned,
            tier=tier,
            tier_scores=tier_scores,
            copies=copies,
            round_num=round_num,
            hp=hp,
        ) >= 0
    ]
    if not known:
        return None
    return max(
        known,
        key=lambda rid: score_any(
            rid,
            plan=plan,
            owned=owned,
            tier=tier,
            tier_scores=tier_scores,
            copies=copies,
            round_num=round_num,
            hp=hp,
        ),
    )


def choose(tier, options, tier_scores=None):
    """Best of the two offered rewards, or None for an empty offer.

    `options` are reward ids of the open panel; unknown ids score -1, so a
    reward the season added after this file was written never wins by default.
    """
    known = [option for option in options if score(tier, option, tier_scores=tier_scores) >= 0]
    if not known:
        return None
    return max(known, key=lambda option: score(tier, option, tier_scores=tier_scores))
