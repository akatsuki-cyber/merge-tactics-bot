"""
Ruler strategy profiles for Merge Tactics.

Each ruler changes the optimal early-game economy and pivot timing:
- `royale_king`: Royal Commission grants +4 to +8 Golden Elixir on each round
  loss and his Ruler Quest progresses from early losses/HP lost. Top players
  play a controlled-loss opening (Rounds 1-2: keep board minimal so losses are
  narrow without bleeding massive HP, bank elixir, skip off-plan filler), then
  pivot aggressively on Round 3+ with the accumulated elixir spike, quest
  rewards, and active buy-merge-sell shop cycling.
- `standard`: Generic tempo profile that spends from Round 1 with active
  selling and shop cycling.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RulerProfile:
    id: str
    label: str
    # Controlled early-loss parameters (Royale King: lose 3/6/9 HP for quests +
    # Royal Commission +4..+8 Golden Elixir per round loss)
    controlled_loss_rounds: int = 0
    target_loss_bonuses: int = 0
    loss_phase_max_buys_r1: int = 6
    loss_phase_max_buys_r2: int = 6
    loss_phase_r1_max_cost: int = 5
    loss_phase_elixir_floor: int = 0
    pivot_elixir_trigger: int = 12
    loss_bonus_delta_min: int = 7
    # Economy, selling & shop cycling parameters
    mid_game_reserve: int = 2
    late_game_round: int = 5
    all_in_hp_threshold: int = 3
    max_cycle_buys_per_round: int = 5
    rich_high_cost_cycle_mid: int = 8
    rich_high_cost_cycle_late: int = 5
    enable_active_selling: bool = True
    enable_shop_cycling: bool = True


RULERS = {
    "royale_king": RulerProfile(
        id="royale_king",
        label="Royale King (Roi Royal)",
        # Validated on 3,000 unseen 4-player lobbies in Simulator v2:
        # 1 controlled cheap buy (<=3 cost) on R1 caps early HP bleed while
        # still triggering Royal Commission + Quest #1, pivoting hard on R2
        # with disciplined cycling (max 3/round) and All-In survival at HP<=4.
        controlled_loss_rounds=1,
        target_loss_bonuses=1,
        loss_phase_max_buys_r1=1,
        loss_phase_max_buys_r2=14,
        loss_phase_r1_max_cost=3,
        loss_phase_elixir_floor=2,
        pivot_elixir_trigger=10,
        loss_bonus_delta_min=7,
        mid_game_reserve=2,
        late_game_round=5,
        all_in_hp_threshold=4,
        max_cycle_buys_per_round=3,
        rich_high_cost_cycle_mid=8,
        rich_high_cost_cycle_late=5,
        enable_active_selling=True,
        enable_shop_cycling=True,
    ),
    "barbarian_king": RulerProfile(
        id="barbarian_king",
        label="Barbarian King (Roi Barbare)",
        controlled_loss_rounds=0,
        target_loss_bonuses=0,
        loss_phase_max_buys_r1=14,
        loss_phase_max_buys_r2=14,
        loss_phase_r1_max_cost=5,
        loss_phase_elixir_floor=0,
        pivot_elixir_trigger=0,
        mid_game_reserve=2,
        late_game_round=5,
        all_in_hp_threshold=4,
        max_cycle_buys_per_round=4,
        rich_high_cost_cycle_mid=8,
        rich_high_cost_cycle_late=5,
        enable_active_selling=True,
        enable_shop_cycling=True,
    ),
    "spirit_empress": RulerProfile(
        id="spirit_empress",
        label="Spirit Empress (Impératrice Spirituelle)",
        # Fusion Foresight (+1 elixir/merge, capped 5/round) rewards active rolling!
        controlled_loss_rounds=0,
        target_loss_bonuses=0,
        loss_phase_max_buys_r1=14,
        loss_phase_max_buys_r2=14,
        loss_phase_r1_max_cost=5,
        loss_phase_elixir_floor=0,
        pivot_elixir_trigger=0,
        mid_game_reserve=1,
        late_game_round=5,
        all_in_hp_threshold=4,
        max_cycle_buys_per_round=6,
        rich_high_cost_cycle_mid=7,
        rich_high_cost_cycle_late=5,
        enable_active_selling=True,
        enable_shop_cycling=True,
    ),
    "dagger_duchess": RulerProfile(
        id="dagger_duchess",
        label="Dagger Duchess (Duchesse des Dagues)",
        # Early-win quest rewards aggressive R1 tempo with zero reserve.
        controlled_loss_rounds=0,
        target_loss_bonuses=0,
        loss_phase_max_buys_r1=14,
        loss_phase_max_buys_r2=14,
        loss_phase_r1_max_cost=5,
        loss_phase_elixir_floor=0,
        pivot_elixir_trigger=0,
        mid_game_reserve=0,
        late_game_round=4,
        all_in_hp_threshold=4,
        max_cycle_buys_per_round=5,
        rich_high_cost_cycle_mid=7,
        rich_high_cost_cycle_late=4,
        enable_active_selling=True,
        enable_shop_cycling=True,
    ),
    "elixir_loong": RulerProfile(
        id="elixir_loong",
        label="Elixir Loong (Dragon d'Élixir)",
        # +1 team cap (up to 7) & +1 elixir/round, win-streak quest progression.
        controlled_loss_rounds=0,
        target_loss_bonuses=0,
        loss_phase_max_buys_r1=14,
        loss_phase_max_buys_r2=14,
        loss_phase_r1_max_cost=5,
        loss_phase_elixir_floor=0,
        pivot_elixir_trigger=0,
        mid_game_reserve=1,
        late_game_round=5,
        all_in_hp_threshold=4,
        max_cycle_buys_per_round=5,
        rich_high_cost_cycle_mid=8,
        rich_high_cost_cycle_late=5,
        enable_active_selling=True,
        enable_shop_cycling=True,
    ),
    "goblin_queen": RulerProfile(
        id="goblin_queen",
        label="Goblin Queen (Reine des Gobelins)",
        # Generates bonus Goblin copies on KOs -> high merge tempo & active cycling.
        controlled_loss_rounds=0,
        target_loss_bonuses=0,
        loss_phase_max_buys_r1=14,
        loss_phase_max_buys_r2=14,
        loss_phase_r1_max_cost=5,
        loss_phase_elixir_floor=0,
        pivot_elixir_trigger=0,
        mid_game_reserve=1,
        late_game_round=5,
        all_in_hp_threshold=4,
        max_cycle_buys_per_round=6,
        rich_high_cost_cycle_mid=7,
        rich_high_cost_cycle_late=5,
        enable_active_selling=True,
        enable_shop_cycling=True,
    ),
    "standard": RulerProfile(
        id="standard",
        label="Standard",
        controlled_loss_rounds=0,
        target_loss_bonuses=0,
        loss_phase_max_buys_r1=14,
        loss_phase_max_buys_r2=14,
        loss_phase_r1_max_cost=5,
        loss_phase_elixir_floor=0,
        pivot_elixir_trigger=0,
        loss_bonus_delta_min=7,
        mid_game_reserve=2,
        late_game_round=5,
        max_cycle_buys_per_round=5,
        rich_high_cost_cycle_mid=8,
        rich_high_cost_cycle_late=5,
        enable_active_selling=True,
        enable_shop_cycling=True,
    ),
}

DEFAULT_RULER = "royale_king"
_RULER_ALIASES = {"empress": "spirit_empress"}


def get_ruler(ruler_id=None):
    """Return the RulerProfile for `ruler_id`, defaulting to DEFAULT_RULER."""
    key = (ruler_id or DEFAULT_RULER).strip().lower()
    key = _RULER_ALIASES.get(key, key)
    if key not in RULERS:
        valid = ", ".join(sorted(RULERS))
        raise ValueError(f"Unknown ruler '{ruler_id}'. Valid options: {valid}")
    return RULERS[key]
