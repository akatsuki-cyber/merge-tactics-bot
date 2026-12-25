"""
Tunable mathematical decision weights for Merge Tactics DeployPlanner.

Centralizes all scoring, economy, cycling, and Royale King curve parameters
so the offline 4-player tournament optimizer (`sim/tournament.py`) can
benchmark and optimize the exact same logic used in live play.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyWeights:
    # Dynamic new-card scoring weights
    w_threshold: float = 10.0      # Bonus per 2/4/6 trait threshold newly completed
    w_carry_link: float = 2.5      # Bonus per trait shared with our 2*/3* carries
    w_board_link: float = 1.0      # Bonus per trait shared with any active unit
    w_plan: float = 1.5            # Bonus for troops in the initial Season 12 plan
    w_tier: float = 1.2            # Multiplier for Season 12 tier score (S=3, A=2, B=1)
    w_cost_penalty: float = 0.15   # Tie-break cost penalty (negative favors high-cost carries)
    w_goblin_econ: float = 4.0     # Early-game (R1-R3) bonus for completing 2 Goblin
    min_new_score: float = 3.0     # Minimum score to buy a non-synergy new troop

    # Economy, cycling & All-In thresholds
    mid_game_reserve: int = 2      # Elixir reserve when cycling in healthy mid-game
    late_game_round: int = 5       # Round at which late-game frenzy starts (reserve=0)
    all_in_hp_threshold: int = 3   # HP at or below which All-In survival mode activates
    max_cycle_buys: int = 5        # Max cycle buys per round (healthy)
    rich_high_cost_mid: int = 8    # Elixir floor to unblock all-4/5-cost shop in mid-game
    rich_high_cost_late: int = 5   # Elixir floor to unblock all-4/5-cost shop in late-game

    # Royale King early curve
    rk_loss_rounds: int = 1        # Number of early rounds in controlled-loss opening
    rk_r1_max_buys: int = 1        # Max buys in Round 1 during controlled-loss
    rk_r1_max_cost: int = 3        # Max troop cost in Round 1 during controlled-loss
    rk_pivot_elixir: int = 10      # Elixir threshold that locks pivot immediately

    # Merge-to-3* & selling discipline
    chase_3star_bonus: float = 0.0 # Extra priority for buying 3rd/4th copy toward 3*
    sell_weak_c_merges: bool = True

    # Lot 1 A/B hooks (all default to exact baseline behavior until z >= 2.5 promotion)
    w_threshold_4_mult: float = 1.0        # Superlinear multiplier for 4-trait thresholds (exp_01)
    w_contested_trait_pen: float = 0.0     # PoolTracker contestation penalty for R2-R4 pivots (exp_01)
    rk_enable_r4_double_orb_tank: bool = False  # R4 7->1 HP double-orb curve with lethal guard (exp_05)


# Baseline weights prior to tournament optimization
BASELINE_WEIGHTS = StrategyWeights()

# Tournament Champion v2 weights validated on 3,000 unseen 4-player lobbies
# in Simulator v2 (29 exact Season 12 troop stats & abilities, Dec 8 trait
# balance, Barbarian King + Spirit Empress + Mirror RK meta lobbies, exact
# Ruler Quests 2.0):
#   v1 Champion + old quests : Top1=28.0% | Top2=59.6% | Place=2.28 | Trophies=+6.77
#   Baseline    + old quests : Top1=28.6% | Top2=62.4% | Place=2.22 | Trophies=+7.98
#   v2 Champion + opt quests : Top1=31.4% | Top2=64.2% | Place=2.16 | Trophies=+9.06
#   (+2.29 trophies/match, z=+4.9 over v1; +1.08 trophies/match, z=+3.1 over old quests!)
# Key mathematical findings on realistic Season 12 v2 combat:
#   1. Controlled 1-buy R1 (`rk_r1_max_buys=1, rk_r1_max_cost=3`) prevents heavy
#      4-5 HP R1 bleed against Barbarian King / Spirit Empress while still losing
#      R1 cleanly for Royal Commission + Quest #1.
#   2. Finish 2* board carries before chasing 3* (`chase_3star_bonus=0.0`) and
#      maintain a balanced 2-elixir reserve (`mid_game_reserve=2`) with disciplined
#      cycle cap (`max_cycle_buys=3`) and earlier survival All-In (`all_in_hp_threshold=4`).
#   3. Pair with tournament-optimized tier-aware Ruler Quests (`config/quest_rewards.py`):
#      immediate tempo & board power (extra_elixir / equipment / troop_copy_2 /
#      trait_dummy / troop_copy_3 / team_size) vastly outperforms slow delayed economy.
CHAMPION_WEIGHTS = StrategyWeights(
    w_threshold=10.0,
    w_carry_link=2.5,
    w_board_link=1.0,
    w_plan=1.5,
    w_tier=1.2,
    w_cost_penalty=0.15,
    w_goblin_econ=4.0,
    min_new_score=3.0,
    mid_game_reserve=2,
    late_game_round=5,
    all_in_hp_threshold=4,
    max_cycle_buys=3,
    rich_high_cost_mid=8,
    rich_high_cost_late=5,
    rk_loss_rounds=1,
    rk_r1_max_buys=1,
    rk_r1_max_cost=3,
    rk_pivot_elixir=10,
    chase_3star_bonus=0.0,
    sell_weak_c_merges=True,
)

# P3 CMA-ES gen1_es_1797868765 promoted on calibrated tournament_lab.py:
#   Holdout (n=1,500)        : +6.24 -> +8.49 (+2.25 +/- 0.54, z=+4.20, hof=+0.93)
#   Fresh mixed  (n=2,000)   : +8.71 -> +10.11 (Top2 63.8% -> 67.4%, z=+2.92)
#   Fresh league (n=2,000)   : +7.35 ->  +8.79 (Top2 60.1% -> 63.2%, z=+3.13)
GEN1_CMA_WEIGHTS = StrategyWeights(
    w_threshold=8.0495,
    w_carry_link=1.0,
    w_board_link=0.4443,
    w_plan=1.2677,
    w_tier=2.7175,
    w_cost_penalty=0.6071,
    w_goblin_econ=3.7562,
    min_new_score=3.0191,
    mid_game_reserve=1,
    late_game_round=5,
    all_in_hp_threshold=6,
    max_cycle_buys=7,
    rich_high_cost_mid=11,
    rich_high_cost_late=4,
    rk_loss_rounds=1,
    rk_r1_max_buys=1,
    rk_r1_max_cost=3,
    rk_pivot_elixir=11,
    chase_3star_bonus=0.1978,
    sell_weak_c_merges=True,
)

# Active weights used by live DeployPlanner / TurnSearchPlanner
ACTIVE_WEIGHTS = GEN1_CMA_WEIGHTS
