"""Unit tests for Lot 4 — Anti-Hallucination Guards, Battle-Start Enemy Reader & Post-Match Trophy OCR."""

import glob
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from core.battle_board_reader import read_battle_start_enemy_board
from core.board_state import BoardReader
from core.flight_recorder import FlightRecorder
from core.image_processing import ImageProcessor
from core.state_grounding import (
    OcclusionTrackGuard,
    reserve_deployment_needed,
    verify_item_removal_evidence,
    verify_sale_evidence,
)
from core.strategy import RunState
from utils.extract_field_boards import extract_session_boards


def _draw_7seg_digit(canvas, digit: str, x: int, y: int, w: int = 16, h: int = 28, color=(255, 255, 255)):
    """Draw a clean bold 7-segment digit onto a BGR image for deterministic OCR tests."""
    segs = {
        "0": (1, 0, 1, 1, 1, 1, 1),
        "1": (0, 0, 0, 0, 1, 0, 1),
        "2": (1, 1, 1, 0, 1, 1, 0),
        "3": (1, 1, 1, 0, 1, 0, 1),
        "4": (0, 1, 0, 1, 1, 0, 1),
        "5": (1, 1, 1, 1, 0, 0, 1),
        "6": (1, 1, 1, 1, 0, 1, 1),
        "7": (1, 0, 0, 0, 1, 0, 1),
        "8": (1, 1, 1, 1, 1, 1, 1),
        "9": (1, 1, 1, 1, 1, 0, 1),
    }[digit]
    t = 4
    mid = y + h // 2 - t // 2
    if digit == "1":
        cv2.rectangle(canvas, (x + w // 2 - 2, y), (x + w // 2 + 2, y + h), color, -1)
        return
    if segs[0]:
        cv2.rectangle(canvas, (x, y), (x + w, y + t), color, -1)
    if segs[1]:
        cv2.rectangle(canvas, (x, mid), (x + w, mid + t), color, -1)
    if segs[2]:
        cv2.rectangle(canvas, (x, y + h - t), (x + w, y + h), color, -1)
    if segs[3]:
        cv2.rectangle(canvas, (x, y), (x + t, mid + t), color, -1)
    if segs[4]:
        cv2.rectangle(canvas, (x + w - t, y), (x + w, mid + t), color, -1)
    if segs[5]:
        cv2.rectangle(canvas, (x, mid), (x + t, y + h), color, -1)
    if segs[6]:
        cv2.rectangle(canvas, (x + w - t, mid), (x + w, y + h), color, -1)


class TestLot4VisionAndTelemetry(unittest.TestCase):
    def test_visual_evidence_guards_prevent_phantom_sales_and_vacancies(self):
        # Multi-ruler deploy reserve protection
        self.assertTrue(reserve_deployment_needed(board_count=4, bench_count=1, team_cap=5))
        self.assertFalse(reserve_deployment_needed(board_count=5, bench_count=1, team_cap=5))
        self.assertFalse(reserve_deployment_needed(board_count=4, bench_count=2, team_cap=5))

        # Sale requires BOTH elixir refund AND slot vacancy (or settle timeout)
        self.assertFalse(verify_sale_evidence("knight", 1, 5, 5, slot_still_occupied=False))
        self.assertFalse(verify_sale_evidence("knight", 1, 5, 6, slot_still_occupied=True, elapsed_s=0.1))
        self.assertTrue(verify_sale_evidence("knight", 1, 5, 6, slot_still_occupied=False))
        self.assertTrue(verify_sale_evidence("knight", 1, 5, 6, slot_still_occupied=True, elapsed_s=0.50))

        # Item removal evidence
        self.assertTrue(verify_item_removal_evidence(True, False, True))
        self.assertFalse(verify_item_removal_evidence(True, False, False))

        # Short-window occlusion guard keeps unit alive <= 0.6s, expires > 0.6s
        guard = OcclusionTrackGuard(window_s=0.60)
        m1 = guard.update({(0, 2): ("knight", 2)}, now_ts=10.0)
        self.assertEqual(m1[(0, 2)], ("knight", 2))
        self.assertEqual(guard.obscured, set())

        m2 = guard.update({}, now_ts=10.35)
        self.assertEqual(m2[(0, 2)], ("knight", 2))
        self.assertIn((0, 2), guard.obscured)

        m3 = guard.update({}, now_ts=11.0)
        self.assertNotIn((0, 2), m3)
        self.assertEqual(guard.obscured, set())

    def test_battle_start_enemy_reader_handles_shields_and_banner_glare(self):
        # Synthetic 900x1600 arena with 2 enemy units:
        # 1) Shielded tank on row 0 col 2: red HP bar split by white shield segment!
        # 2) Row 0 col 0 unit overlapped by yellow-green combat-start banner glare!
        frame = np.full((1600, 900, 3), (50, 125, 65), dtype=np.uint8)
        # Unit 1: [red 22px][white 16px][red 14px] at x=430, y=790
        frame[790:798, 430:452] = (20, 20, 235)   # BGR red
        frame[790:798, 452:468] = (245, 245, 245) # BGR white shield
        frame[790:798, 468:482] = (20, 20, 235)   # BGR red
        # Unit 2: red bar at x=200, y=795 with yellow-green banner glare immediately above
        frame[783:794, 195:265] = (40, 225, 190)  # BGR yellow-green banner glare
        frame[795:803, 200:250] = (25, 25, 235)   # BGR red

        units = read_battle_start_enemy_board(frame)
        self.assertEqual(len(units), 2)
        shielded = [u for u in units if u.has_shield]
        glared = [u for u in units if u.banner_glare]
        self.assertEqual(len(shielded), 1)
        self.assertEqual(shielded[0].col, 2)
        self.assertEqual(len(glared), 1)
        self.assertEqual(glared[0].col, 0)

    def test_results_trophy_delta_parses_signed_pill_and_scoreboard(self):
        br = BoardReader(ImageProcessor())
        # Synthetic 900x1600 laurel trophy pill with "+30"
        canvas_pos = np.full((1600, 900, 3), (30, 30, 30), dtype=np.uint8)
        # Draw dark pill in [650:735, 360:560]
        cv2.rectangle(canvas_pos, (370, 660), (550, 725), (15, 15, 15), -1)
        # '+' sign at (415, 680)
        cv2.rectangle(canvas_pos, (412, 691), (428, 695), (255, 255, 255), -1)
        cv2.rectangle(canvas_pos, (418, 685), (422, 701), (255, 255, 255), -1)
        _draw_7seg_digit(canvas_pos, "3", 436, 678)
        _draw_7seg_digit(canvas_pos, "0", 460, 678)
        self.assertEqual(br.results_trophy_delta(canvas_pos), 30)

        # Synthetic 900x1600 laurel trophy pill with "-25"
        canvas_neg = np.full((1600, 900, 3), (30, 30, 30), dtype=np.uint8)
        cv2.rectangle(canvas_neg, (370, 660), (550, 725), (15, 15, 15), -1)
        # '-' horizontal bar at (410, 691)
        cv2.rectangle(canvas_neg, (410, 691), (428, 695), (255, 255, 255), -1)
        _draw_7seg_digit(canvas_neg, "2", 436, 678)
        _draw_7seg_digit(canvas_neg, "5", 460, 678)
        self.assertEqual(br.results_trophy_delta(canvas_neg), -25)

        # Real Spanish-UI Page 1 layout: gold star icon [386..442] + chunky Supercell '-' (9x8) + '8'
        canvas_real = np.full((1600, 900, 3), (30, 30, 30), dtype=np.uint8)
        cv2.rectangle(canvas_real, (355, 640), (555, 712), (12, 12, 12), -1)
        # Gold diamond star on left side of pill (BGR gold ~ (40, 195, 245))
        cv2.rectangle(canvas_real, (392, 654), (436, 698), (40, 195, 245), -1)
        # Chunky 9x8 minus right of star
        cv2.rectangle(canvas_real, (468, 669), (476, 676), (255, 255, 255), -1)
        _draw_7seg_digit(canvas_real, "8", 482, 656, w=26, h=34)
        self.assertEqual(br.results_trophy_delta(canvas_real), -8)

    def test_run_state_match_summary_includes_trophy_delta(self):
        st = RunState(round_num=6, final_place=3, trophy_delta=-8)
        line = st.match_summary("Royale King")
        self.assertIn("place=3", line)
        self.assertIn("trophies=-8", line)

    def test_zero_false_positives_on_real_flight_recorder_deploy_frames(self):
        br = BoardReader(ImageProcessor())
        real_imgs = sorted(glob.glob("logs/flight_recorder/*/R*_start.jpg"))[:5]
        for p in real_imgs:
            im = cv2.imread(p)
            if im is None:
                continue
            self.assertEqual(im.shape[:2], (1600, 900))
            # Deploy frames must NOT trigger false post-match placement or trophy delta
            summary = br.results_summary(im)
            self.assertIsNone(summary["place"], f"False results_placement on deploy frame {p}")
            self.assertIsNone(summary["trophy_delta"], f"False trophy_delta on deploy frame {p}")

    def test_flight_recorder_battle_start_enemy_feeds_field_extractor(self):
        with tempfile.TemporaryDirectory() as tmp:
            fr = FlightRecorder(base_dir=tmp, enabled=True)
            st = RunState(round_num=4, modifier="ultimo_esfuerzo")
            st.match_id = "test_battle_enemy_01"
            fr.start_match(st.match_id, modifier=st.modifier)
            fr.record_battle_start_enemy(
                st,
                [
                    {"row": 0, "col": 2, "name": "knight", "star": 2, "has_shield": True},
                    {"row": 3, "col": 0, "name": "musketeer", "star": 3, "has_shield": False},
                ],
            )
            fr.finish_match(st, summary_line="ruler=Royale King | R4")
            fr.close()

            rows = extract_session_boards(Path(tmp) / st.match_id, include_own=False, include_enemy=True)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["round"], 4)
            self.assertTrue(rows[0]["verified"])
            self.assertEqual(len(rows[0]["board"]), 2)

    def test_battle_enemy_unit_to_dict_serializes_numpy_ints(self):
        import json
        from core.battle_board_reader import BattleEnemyUnit

        u = BattleEnemyUnit(
            row=np.int32(0),
            col=np.int32(2),
            star=np.int32(3),
            x=np.int32(450),
            y=np.int32(810),
            bar_x=np.int32(420),
            bar_y=np.int32(780),
            bar_w=np.int32(64),
            has_shield=np.bool_(True),
            banner_glare=np.bool_(False),
        )
        encoded = json.dumps(u.to_dict())
        parsed = json.loads(encoded)
        self.assertEqual(parsed["row"], 0)
        self.assertEqual(parsed["col"], 2)
        self.assertTrue(parsed["has_shield"])

    def test_lab_replay_analyzes_and_optimizes_lost_round(self):
        import json
        from utils.lab_replay import analyze_lost_round, list_lost_rounds

        with tempfile.TemporaryDirectory() as tmp:
            rounds_path = Path(tmp) / "rounds.jsonl"
            rec = {
                "match_id": "lab_test_01",
                "round": 4,
                "ts": "2026-12-26 17:22:00",
                "ruler": "royale_king",
                "modifier": "bebida_monstruosa",
                "hp_start": 5,
                "hp_end": 0,
                "hp_delta": -5,
                "final_place": 3,
                "result": "loss",
                "loss_bonuses": 2,
                "rewards_taken": ["equipment_sword"],
                "copies": {"pekka": 2, "bandit": 1, "firecracker": 4, "knight": 2},
                "board_map": {"0,1": "pekka", "0,2": "bandit", "3,2": "firecracker", "3,0": "knight"},
                "scout_intel": {
                    "enemy_units": [
                        {"name": "dark_prince", "star": 3, "row": 0, "col": 2},
                        {"name": "mega_knight", "star": 2, "row": 0, "col": 3},
                        {"name": "archer", "star": 2, "row": 3, "col": 2},
                    ]
                },
            }
            rounds_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

            lost = list_lost_rounds(limit=5, rounds_path=rounds_path, flight_dir=Path(tmp))
            self.assertEqual(len(lost), 1)
            self.assertTrue(lost[0]["has_enemy_board"])

            res = analyze_lost_round(
                match_id="lab_test_01",
                round_num=4,
                n_eval_seeds=12,
                rounds_path=rounds_path,
                flight_dir=Path(tmp),
            )
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(res["optimal"]["metrics"]["winrate"], res["actual"]["metrics"]["winrate"])
            self.assertTrue(len(res["recommendations"]) >= 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
