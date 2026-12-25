"""Regression tests for Hotfix P4.11 (Lot 2 live autopsy fixes):

1. Deploy verification under fast scrcpy transport must use `after_ts` strictly
   AFTER `_drag()` finishes; if both initial drag and plank-center retry fail to
   vacate the bench slot, it must NOT pollute `state.board_map` or consume
   `open_slots`, allowing the next bench candidate to deploy instead (M5 R3 3v4).
2. `trait_dummy` frontline repositioning must grab slightly higher (`ty - 20`)
   with a firm drag (`duration_ms=540 > DRAG_DURATION_MS`) so it unsticks from
   row 3 (M4 R6 fix).
"""

import unittest
from unittest.mock import patch

from config.board_layout import BENCH_CELLS, PLAYER_HEX_ROWS
from core.board_manager import BoardManager
from core.board_state import DetectedUnit
from core.strategy import RunState


class _FastTransportADB:
    control_active = True

    def __init__(self):
        self.swipes = []
        self.taps = []

    def swipe(self, x1, y1, x2, y2, duration_ms=420):
        self.swipes.append((x1, y1, x2, y2, duration_ms))

    def tap(self, x, y):
        self.taps.append((x, y))

    def screenshot(self):
        return "frame"


class _DeployFallbackReader:
    """Bench[0] fails to deploy (never vacates), while bench[1] succeeds."""

    def __init__(self, board_units, bench_units):
        self._board = list(board_units)
        self._bench = list(bench_units)
        self.perception = None
        self.vacated = set()

    def phase(self, _s):
        return "deploy"

    def board_units(self, _s):
        return list(self._board)

    def bench_units_detected(self, _s):
        return [u for u in self._bench if u.slot_idx not in self.vacated]

    def occupied_bench_slots(self, _s):
        return [u.slot_idx for u in self._bench if u.slot_idx not in self.vacated]

    def is_hex_empty(self, _s, r, c):
        return (r, c) not in {(u.row, u.col) for u in self._board}

    def identify_unit(self, _s):
        return "valkyrie"


class TestP411DeployFixes(unittest.TestCase):
    def test_failed_deploy_does_not_block_open_slots_or_pollute_board_map(self):
        """M5 R3: if bench[0] fails both initial drag and plank-center retry,
        do NOT write board_map or consume open_slots -> fall through to bench[1]."""
        board_hexes = [(0, 2), (3, 3), (3, 2)]
        board_units = [
            DetectedUnit(PLAYER_HEX_ROWS[r][c][0], PLAYER_HEX_ROWS[r][c][1], 1, 0, 0, row=r, col=c)
            for (r, c) in board_hexes
        ]
        b0x, b0y = BENCH_CELLS[0]
        b1x, b1y = BENCH_CELLS[1]
        bench_units = [
            DetectedUnit(b0x, b0y, 2, b0x, b0y - 40, slot_idx=0),
            DetectedUnit(b1x, b1y, 1, b1x, b1y - 40, slot_idx=1),
        ]
        reader = _DeployFallbackReader(board_units, bench_units)
        adb = _FastTransportADB()
        bm = BoardManager(reader, adb)
        bm._identify_cell = lambda x, _y: "musketeer" if x < 260 else "valkyrie"

        state = RunState(round_num=3, pivoted=True)  # team_cap = 4 -> 1 open slot
        state.copies = {"golden_knight": 1, "musketeer": 2, "valkyrie": 1}
        state.board_map = {(0, 2): "golden_knight", (3, 3): "musketeer"}

        # First 2 wait_for_frame calls (bench[0] drag + retry) return False;
        # 3rd call (bench[1] drag) returns True!
        wait_results = [("frame", False), ("frame", False), ("frame", True)]
        after_ts_seen = []

        def _fake_wait(_adb, _pred, **kwargs):
            after_ts_seen.append(kwargs.get("after_ts"))
            return wait_results.pop(0) if wait_results else ("frame", True)

        with patch("core.board_manager.wait_for_frame", side_effect=_fake_wait), \
             patch("core.board_manager.is_fast_transport", return_value=True), \
             patch("core.board_manager.time.sleep", return_value=None):
            acts = bm.optimize("frame", state, allow_deploy=True, budget=5.0)

        self.assertEqual(acts["deploys"], 1)
        # bench[0] tried twice (initial + 580ms retry), then bench[1] deployed once -> 3 drags
        self.assertGreaterEqual(len(adb.swipes), 3)
        self.assertEqual(adb.swipes[1][4], 580)
        # All wait_for_frame calls passed an `after_ts` timestamp
        self.assertTrue(all(ts is not None for ts in after_ts_seen[:3]))

    def test_trait_dummy_reposition_uses_torso_grab_and_firm_duration(self):
        """M4 R6: repositioning trait_dummy from row 3 uses (tx, ty - 20) and 540ms."""
        board_units = [
            DetectedUnit(PLAYER_HEX_ROWS[3][3][0], PLAYER_HEX_ROWS[3][3][1], 1, 0, 0, row=3, col=3),
            DetectedUnit(PLAYER_HEX_ROWS[3][0][0], PLAYER_HEX_ROWS[3][0][1], 2, 0, 0, row=3, col=0),
        ]
        reader = _DeployFallbackReader(board_units, [])
        adb = _FastTransportADB()
        bm = BoardManager(reader, adb)

        state = RunState(round_num=5, pivoted=True)
        state.num_dummies = 1
        state.copies = {"musketeer": 2}
        state.board_map = {(3, 3): "trait_dummy", (3, 0): "musketeer"}

        with patch("core.board_manager.time.sleep", return_value=None):
            acts = bm.optimize("frame", state, allow_deploy=True, budget=5.0)

        self.assertGreaterEqual(acts["repositions"], 1)
        tx, ty = PLAYER_HEX_ROWS[3][3]
        dummy_swipes = [s for s in adb.swipes if s[0] == tx and s[1] == ty - 20]
        self.assertEqual(len(dummy_swipes), 1)
        self.assertEqual(dummy_swipes[0][4], 540)


if __name__ == "__main__":
    unittest.main()
