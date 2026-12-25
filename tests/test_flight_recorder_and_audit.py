"""Unit tests for FlightRecorder, Auto-Audit (10 invariants), and pre-position 0-tap resync."""

import json
import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

from core.board_manager import BoardManager
from core.board_state import DetectedUnit
from core.flight_recorder import FlightRecorder
from core.strategy import RunState
from core.yolo_vision import PerceivedUnit
from utils.auto_audit import audit_matches, format_report


class TestFlightRecorderAndAudit(unittest.TestCase):
    def test_flight_recorder_async_writes_jpeg_events_manifest_and_rotates(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = FlightRecorder(base_dir=tmp, enabled=True, keep_last_matches=2)
            frame = np.full((1600, 900, 3), (60, 120, 60), dtype=np.uint8)
            try:
                for idx in range(3):
                    mid = f"20261225_17000{idx}_m{idx}"
                    st = RunState(match_id=mid, round_num=3, current_hp=7)
                    st.copies = {"princess": 1, "mega_knight": 2}
                    st.board_map = {(0, 1): "princess", (0, 2): "mega_knight"}
                    rec.start_match(mid, modifier="invita_la_casa")
                    snap = rec.record_round_snapshot(frame, st, tag="end", extra={"elixir": 6})
                    anom = rec.record_anomaly_frame(frame, st, "deploy_bounce", "bench[1]->(0,2)")
                    rec.finish_match(state=st, summary_line=f"place={idx+1}")
                    rec.flush(timeout=3.0)
                    time.sleep(0.03)  # ensure distinct mtimes for rotation order
                    self.assertIsNotNone(snap)
                    self.assertTrue(os.path.isfile(snap))
                    self.assertIsNotNone(anom)
                    self.assertTrue(os.path.isfile(anom))

                # Rotation kept only the 2 newest match directories
                kept = sorted(d for d in os.listdir(tmp) if os.path.isdir(os.path.join(tmp, d)))
                self.assertEqual(len(kept), 2)
                self.assertNotIn("20261225_170000_m0", kept)

                # Latest match has valid manifest.json, events.jsonl, and readable JPEG
                latest_dir = os.path.join(tmp, "20261225_170002_m2")
                with open(os.path.join(latest_dir, "manifest.json"), encoding="utf-8") as f:
                    man = json.load(f)
                self.assertEqual(man["match_id"], "20261225_170002_m2")
                self.assertEqual(man["anomaly_counts"].get("deploy_bounce"), 1)
                img = cv2.imread(os.path.join(latest_dir, "R3_end.jpg"))
                self.assertIsNotNone(img)
                self.assertEqual(img.shape[:2], (1600, 900))
            finally:
                rec.close()

    def test_auto_audit_flags_all_10_invariants_and_ranks_p0_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            mid = "20261225_171000_audit1"
            rec = FlightRecorder(base_dir=tmp, enabled=True, keep_last_matches=5)
            frame = np.full((1600, 900, 3), (40, 80, 40), dtype=np.uint8)
            try:
                st = RunState(match_id=mid, round_num=6, current_hp=4)
                st.final_place = 2
                st.board_map = {(0, 1): "princess", (0, 2): "mega_knight"}
                rec.start_match(mid, modifier="el_banco_de_pandora")
                rec.record_round_snapshot(
                    frame,
                    st,
                    tag="end",
                    extra={
                        "elixir": 7,
                        "onnx_board": [
                            {"name": "boss_bandit", "star": 2, "conf": 0.92, "row": 0, "col": 2, "source": "crop"}
                        ],
                    },
                )
                rec.record_anomaly_frame(frame, st, "deploy_bounce", "skeleton_king bench[1]->(0,2)", extra={"slot_idx": 1})
                rec.record_anomaly_frame(frame, st, "swap_failed", "boss_bandit bench[1]->(3,0)")
                rec.record_anomaly_frame(frame, st, "item_equipped", "equipment_axe->musketeer", extra={"item_id": "equipment_axe", "bearer": "musketeer"})
                rec.record_anomaly_frame(frame, st, "star3_clamp", "musketeer 4->3")
                rec.record_anomaly_frame(frame, st, "star3_clamp", "bandit 4->3")
                rec.record_anomaly_frame(frame, st, "net_disconnect", "TM=0.99")
                for i in range(3):
                    rec.record_event(
                        mid,
                        6,
                        "sell_timing",
                        {"unit": "mega_knight", "slot_idx": i, "method": "button", "duration_ms": 2600.0},
                    )
                rec.finish_match(state=st, summary_line="place=2")
                rec.flush(timeout=3.0)
            finally:
                rec.close()

            # Synthetic 4 rounds triggering MISSED_GREEN_ARROW, RANGED_ON_FRONTLINE,
            # WASTED_ELIXIR_END, and DEAD_BENCH_ROTTING (3 consecutive rounds off-board 1*)
            rounds = [
                {
                    "match_id": mid,
                    "round": 3,
                    "board_map": {"0,2": "mega_knight"},
                    "copies": {"mega_knight": 2, "boss_bandit": 1},
                    "elixir_end": 1,
                    "reason": "nothing affordable",
                    "decision_trace": [],
                },
                {
                    "match_id": mid,
                    "round": 4,
                    "board_map": {"0,2": "mega_knight"},
                    "copies": {"mega_knight": 2, "boss_bandit": 1},
                    "elixir_end": 1,
                    "reason": "nothing affordable",
                    "decision_trace": [],
                },
                {
                    "match_id": mid,
                    "round": 5,
                    "board_map": {"0,1": "princess", "0,2": "mega_knight"},
                    "copies": {"mega_knight": 2, "boss_bandit": 1, "princess": 1},
                    "elixir_end": 7,
                    "reason": "battle_started",
                    "final_place": 2,
                    "decision_trace": [
                        {
                            "elixir": 7,
                            "tag": "synergy",
                            "choice": "skeleton_king",
                            "shop": [["golden_knight", 5, True], ["skeleton_king", 5, False]],
                        }
                    ],
                },
            ]

            report = audit_matches(rounds, recorder_dir=tmp, last_matches=5)
            codes = {f["code"] for f in report["findings"]}
            expected = {
                "MISSED_GREEN_ARROW",
                "DEPLOY_BOUNCE_LOOP",
                "RANGED_ON_FRONTLINE",
                "SWAP_FAIL_OR_MAP_DRIFT",
                "WASTED_ELIXIR_END",
                "SLOW_SELL_BOTTLENECK",
                "DEAD_BENCH_ROTTING",
                "BAD_ITEM_BEARER",
                "STATE_COPIES_DRIFT",
                "NET_OR_IDLE_STALL",
            }
            self.assertTrue(expected.issubset(codes), f"Missing invariants: {expected - codes}")
            # Findings must be sorted P0 -> P1 -> P2
            sevs = [f["severity"] for f in report["findings"]]
            self.assertEqual(sevs, sorted(sevs, key=lambda s: {"P0": 0, "P1": 1, "P2": 2}[s]))
            # Top screenshots should contain existing JPEG paths
            self.assertGreaterEqual(len(report["top_screenshots"]), 1)
            for s in report["top_screenshots"]:
                self.assertTrue(os.path.isfile(s["path"]))
            # Text report renders cleanly
            txt = format_report(report)
            self.assertIn("AUTO-AUDIT REPORT", txt)
            self.assertIn("MISSED_GREEN_ARROW", txt)

    def test_pre_position_resync_prevents_princess_pushed_to_frontline(self):
        """Screen-truth 0-tap guard: if board_map wrongly says (3,0)=boss_bandit after a failed
        swap while ONNX sees princess (conf=0.91), resync corrects board_map before positioning!"""
        reader = MagicMock()
        reader.perception = MagicMock()
        reader.perception.enabled = True
        reader.perception.perceive_own.return_value = {
            "board": [
                PerceivedUnit(
                    name="princess",
                    star=1,
                    confidence=0.91,
                    zone="board",
                    x=222,
                    y=1188,
                    row=3,
                    col=0,
                    source="crop",
                )
            ],
            "bench": [],
        }
        bm = BoardManager(reader=reader, adb=MagicMock())
        state = RunState(round_num=4, pivoted=True)
        state.copies = {"princess": 1, "boss_bandit": 3, "musketeer": 2}
        state.board_map = {(3, 0): "boss_bandit", (3, 1): "musketeer"}

        fixes = bm._resync_board_map_before_positioning(screen=object(), state=state)
        self.assertEqual(fixes, 1)
        self.assertEqual(state.board_map[(3, 0)], "princess")


if __name__ == "__main__":
    unittest.main()
