"""
Optional Clash Royale official API battle-log fetcher for trophy cross-check (Lot E).

Reads `CR_API_TOKEN` from environment variables (never hardcoded!). Pure stdlib
(`urllib.request`), fully mockable offline in unit tests.
"""

import json
import os
import urllib.parse
import urllib.request

CR_API_BASE = "https://api.clashroyale.com/v1"


def normalize_tag(tag):
    """Normalize a player tag (`#abc123` -> `%23ABC123`)."""
    cleaned = (tag or "").strip().upper().lstrip("#")
    if not cleaned:
        raise ValueError("player tag must not be empty")
    return urllib.parse.quote(f"#{cleaned}", safe="")


def fetch_battlelog(player_tag, token=None, timeout=10.0, opener=None):
    """Fetch battle log entries for `player_tag` from the official Clash Royale API."""
    api_token = token if token is not None else os.environ.get("CR_API_TOKEN", "")
    if not api_token:
        raise RuntimeError("Missing CR_API_TOKEN environment variable")
    url = f"{CR_API_BASE}/players/{normalize_tag(player_tag)}/battlelog"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Accept": "application/json",
        },
    )
    fn = opener if opener is not None else urllib.request.urlopen
    with fn(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_trophy_deltas(battlelog):
    """Extract compact `(battleTime, type, trophyChange)` tuples from a battle log."""
    rows = []
    for entry in battlelog or ():
        if not isinstance(entry, dict):
            continue
        team = entry.get("team") or []
        change = team[0].get("trophyChange") if (team and isinstance(team[0], dict)) else None
        rows.append({
            "battle_time": entry.get("battleTime", ""),
            "type": entry.get("type", ""),
            "trophy_change": change,
        })
    return rows


def infer_place_from_trophy_delta(delta):
    """Map standard Season 12 trophy deltas back to approximate `#1..#4` placement."""
    if delta is None:
        return None
    if delta >= 22:
        return 1
    if delta >= 5:
        return 2
    if delta >= -17:
        return 3
    return 4
