import json
import logging
import unittest
from types import SimpleNamespace

import numpy as np

from bot import MergeTacticsBot
from core.strategy import RunState


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class TestObserveCoachMode(unittest.TestCase):
    def test_normalize_observe_frame_resizes_native_resolution(self):
        native_1080p = np.zeros((1920, 1080, 3), dtype=np.uint8)
        norm = MergeTacticsBot._normalize_observe_frame(native_1080p)
        self.assertEqual(norm.shape, (1600, 900, 3))

        already = np.zeros((1600, 900, 3), dtype=np.uint8)
        same = MergeTacticsBot._normalize_observe_frame(already)
        self.assertIs(same, already)

    def test_hydrate_observe_state_populates_copies_and_board_map(self):
        state = RunState()
        perc = {
            "board": [
                {"name": "knight", "star": 2, "row": 0, "col": 2},
                {"name": "musketeer", "star": 3, "row": 3, "col": 0},
            ],
            "bench": [
                {"name": "knight", "star": 1},
            ],
        }
        MergeTacticsBot._hydrate_observe_state(state, perc, hp=8, all_hps=[8, 10, 6, 4])
        self.assertEqual(state.copies["knight"], 3)
        self.assertEqual(state.copies["musketeer"], 4)
        self.assertEqual(state.board_map[(0, 2)], "knight")
        self.assertEqual(state.board_map[(3, 0)], "musketeer")
        self.assertEqual(state.current_hp, 8)
        self.assertEqual(state.lobby_hps, [8, 10, 6, 4])

    def test_observe_emits_json_with_zero_inputs(self):
        fake_bot = MergeTacticsBot.__new__(MergeTacticsBot)
        fake_bot._last_phase = None

        taps = []
        swipes = []
        calls = {"n": 0}

        class _FakeADB:
            def connect(self):
                return True

            def screenshot(self):
                calls["n"] += 1
                return np.zeros((1920, 1080, 3), dtype=np.uint8)

            def tap(self, *a, **kw):
                taps.append(a)

            def swipe(self, *a, **kw):
                swipes.append(a)

        card = SimpleNamespace(name="knight", cost=2, is_merge=True)
        state = RunState()
        state.round_num = 3

        class _FakePerception:
            enabled = True

            def perceive_own(self, _screen, _reader):
                return {
                    "board": [{"name": "musketeer", "star": 2, "row": 0, "col": 1}],
                    "bench": [{"name": "knight", "star": 1}],
                }

        class _FakeReader:
            perception = _FakePerception()

            def player_hp(self, _s):
                return 9

            def all_players_hp(self, _s):
                return [9, 10, 7, 5]

            def shop_cards(self, _s):
                return [card]

            def board_units(self, _s):
                return [(0, 1, "2*")]

            def bench_units_detected(self, _s):
                return [(0, "1*")]

        class _FakePlanner:
            def choose_action(self, cards, elx, st):
                # Hydrated state must contain knight from bench before choosing
                assert st.copies.get("knight", 0) >= 1
                return cards[0], "merge"

        fake_bot.adb = _FakeADB()
        fake_bot.image_processor = SimpleNamespace(read_elixir=lambda *_a, **_kw: 6)
        fake_bot.game_logic = SimpleNamespace(
            reader=_FakeReader(),
            planner=_FakePlanner(),
            run_state=state,
            phase=lambda _s: "deploy",
            on_new_round=lambda: None,
        )
        fake_bot._stop_requested = lambda: calls["n"] >= 1

        import bot as bot_mod

        handler = _ListHandler()
        bot_mod.logger.addHandler(handler)
        try:
            fake_bot.observe(duration=5.0, poll_s=0.01)
        finally:
            bot_mod.logger.removeHandler(handler)

        self.assertEqual(len(taps), 0)
        self.assertEqual(len(swipes), 0)
        json_lines = [m for m in handler.messages if "[OBSERVE_JSON]" in m]
        self.assertEqual(len(json_lines), 1)
        payload = json.loads(json_lines[0].split("[OBSERVE_JSON]", 1)[1].strip())
        self.assertEqual(payload["phase"], "deploy")
        self.assertEqual(payload["rec_action"], "buy")
        self.assertEqual(payload["rec_unit"], "knight")
        self.assertIn("musketeer", payload["placement_tip"] or "")


if __name__ == "__main__":
    unittest.main()
