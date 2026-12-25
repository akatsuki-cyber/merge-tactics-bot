"""
Core game logic for the Merge Tactics bot.

A deploy phase is the only moment with real decisions: spend the elixir on the
shop while preferring duplicates (a duplicate merges and refunds one elixir) and
the card that completes a trait. The vision side lives in BoardReader, the
decision rules in DeployPlanner, and this class keeps the per-match state.
"""

import logging

from config.rulers import DEFAULT_RULER
from core.board_state import BoardReader
from core.expectimax_planner import ExpectimaxPlanner
from core.strategy import DeployPlanner, RunState
from core.turn_search import TurnSearchPlanner

logger = logging.getLogger(__name__)

PLANNER_MODES = ("greedy", "search", "expectimax")
DEFAULT_PLANNER_MODE = "expectimax"

_PLANNER_MAP = {
    "greedy": DeployPlanner,
    "search": TurnSearchPlanner,
    "expectimax": ExpectimaxPlanner,
}


class GameLogic:
    def __init__(
        self,
        adb_controller,
        image_processor,
        ruler_id=DEFAULT_RULER,
        planner_mode=DEFAULT_PLANNER_MODE,
        dataset_collector=None,
    ):
        if planner_mode not in PLANNER_MODES:
            raise ValueError(
                f"Unknown planner_mode '{planner_mode}'. Valid options: {', '.join(PLANNER_MODES)}"
            )
        self.adb = adb_controller
        self.image_processor = image_processor
        self.reader = BoardReader(image_processor)
        self.planner_mode = planner_mode
        planner_cls = _PLANNER_MAP[planner_mode]
        self.planner = planner_cls(
            self.reader,
            self.adb,
            ruler_id=ruler_id,
            dataset_collector=dataset_collector,
        )
        self.run_state = RunState()

    def start_run(self):
        """Forget the troops and round counters of the previous match"""
        self.run_state = RunState()
        if hasattr(self.planner, "pool_tracker"):
            self.planner.pool_tracker.reset()
        logger.info(f"[RUN] new match state | ruler: {self.planner.ruler.label}")

    def on_new_round(self):
        """Advance round state when a battle phase transitions to deploy."""
        self.run_state.next_round()
        pt = getattr(self.planner, "pool_tracker", None)
        if pt is not None and hasattr(pt, "prune_stale_opponents"):
            pruned = pt.prune_stale_opponents(self.run_state.round_num, max_age=2)
            if pruned:
                logger.info(f"[POOL] pruned stale opponent snapshots: {pruned}")
        logger.info(
            f"[RUN] round {self.run_state.round_num} "
            f"(loss bonuses={self.run_state.loss_bonuses})"
        )

    def deploy_phase(self, screen, orb_collector=None):
        """Play one deploy pass and return a summary of what happened"""
        return self.planner.play(screen, self.run_state, orb_collector=orb_collector)

    def phase(self, screen):
        return self.reader.phase(screen)
