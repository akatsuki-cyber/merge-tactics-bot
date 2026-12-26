# Experimental tournament simulator

> **Update (Stockfish P2–P4)**: A unified **2D Hex combat engine** (`dt = 0.1 s`, `8×5` hex arena, all 12 Season 12 traits incl. Goblin combat elixir, all 12 carrier-bound items, 5 rulers) is now available in [`sim/combat_2d.py`](combat_2d.py) with a 1:1 native Rust implementation in [`sim_fastfight/`](../sim_fastfight/) bridged via [`sim/fastfight_bridge.py`](fastfight_bridge.py). `tournament_lab.py` remains the fast 4-player macro benchmark harness.

`tournament_lab.py` is an isolated fork of `tournament.py`. It imports the
project's current strategy and season configuration, but changing or running the
lab does not edit the live bot or the original simulator.

Run a short deterministic match:

```powershell
.\.venv\Scripts\python.exe -c "from config.strategy_weights import CHAMPION_WEIGHTS; from sim.tournament_lab import play_4player_lobby; print(play_4player_lobby(123, CHAMPION_WEIGHTS))"
```

Run its focused tests:

```powershell
.\.venv\Scripts\python.exe tests\test_tournament_lab.py
```

The default `opponent_mode="mixed"` samples three distinct policies from a
small, reproducible archetype pool. Use `opponent_mode="legacy"` to compare
against the original fixed Barbarian King, Spirit Empress, and mirror lineup.
opponent policies are synthetic baselines, not observed human-player data.
Call `opponent_archetypes()` to inspect the built-in pool, or pass a sequence
of `OpponentArchetype` values as `opponent_pool` to `play_4player_lobby()` or
`evaluate_config()` to test custom policies.

The fork separates random streams for shop draws, starting troops, player
pairings, quests, and each battle. This reduces accidental changes to later
random events when one strategy makes a different number of purchases or
attacks. Candidate comparisons still share the finite troop pool, so a change
in one player's purchases can legitimately affect later shops.

## Research and model status

Research checked on 2026-12-16. The lab now uses official Season 12 rules where
published, but several combat inputs remain provisional. Tournament rankings
are simulator-relative, not evidence of real-match strength.

**Official rules used**

- [Supercell Support: Merge Tactics](https://support.clashroyale.com/hc/en-us/articles/59170853623195-Merge-Tactics)
  documents the four-player round flow, three-card shop, shared pool, merge
  refund, bench behavior, quest rewards, and trait effects. It reports 4
  Golden Elixir per round; this lab follows that value.
- [Supercell Season 12 launch notes](https://supercell.com/en/games/clashroyale/blog/release-notes/merge-tactics-season-12/)
  document the Season 12 roster, quest reward cost odds, troop abilities,
  ruler quests, and Spirit Empress merge bonus.
- [Supercell Season 12 balance update](https://supercell.com/en/games/clashroyale/blog/release-notes/merge-tactics-season-12-balance-changes/)
  overrides the older Ace values with 8/15/30% damage and lifesteal, changes
  Mini P.E.K.K.A's pancake trigger to 12/10/8/6 seconds, and clarifies that
  Undead stacks only count enemies defeated by that player.

The simulator encodes the published trait percentages and timings, Tier 1/2/3
troop reward rules, and the per-cost pool counts below. The official support
page says 4 Elixir per round, while a community guide reports 5; this source
conflict is unresolved, so the lab follows Supercell Support. Its 5-Elixir
starting balance remains an assumption, not a verified Season 12 rule.

**Community data and limitations**

- [SeeMeta troop database](https://seemeta.com/en/merge-tactics/troops) and
  [SeeMeta guide](https://seemeta.com/en/merge-tactics/guide) report 8 copies
  for 2-Elixir troops, 6 for 3-Elixir troops, and 4 for 4/5-Elixir troops, plus
  a random 2-Elixir starting troop. These values are community-sourced, not
  confirmed in Supercell's support article.
- SeeMeta's troop page was updated on 2026-12-16 but explicitly marks many
  profiles as out of date after balance changes. It is not a reliable complete
  stat sheet for bulk import.
- [MTGG's troop database](https://mergetactics.gg/troops) exposes more
  per-star statistics, but its site notice prohibits using its content to
  train, fine-tune, or develop AI/ML models without written permission. Those
  values were therefore not copied into this simulator.

Base troop HP, damage, attack speed, per-star scaling, equipment effects,
some troop abilities, and exact hex geometry are still manually encoded and
unverified. Goblin trait Orbs/units are not simulated; the prior implementation
incorrectly represented that trait as Golden Elixir, so the fake payout was
removed. Random league modifiers are also omitted rather than approximated
with invented probabilities. The rankings need real-match logs and verified
combat data before being treated as strategic advice. Existing strategy weights
and quest preference scores were not retuned after these rule corrections.
