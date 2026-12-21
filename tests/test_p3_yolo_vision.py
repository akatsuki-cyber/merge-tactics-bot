"""Unit tests for P3 zero-tap ONNX perception, ground-truth reconciliation & dataset collector."""

import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from core.board_manager import BoardManager
from core.board_state import DetectedUnit
from core.dataset_collector import AutoDatasetCollector
from core.pool_tracker import PoolTracker
from core.state_grounding import reconcile_state_with_perception
from core.strategy import RunState
from core.yolo_vision import (
    CANONICAL_CLASSES,
    PerceivedUnit,
    UnitCropClassifier,
    YoloBoardDetector,
    ZeroTapPerception,
    extract_unit_crop,
)


class _StubRunner:
    def __init__(self, fn):
        self.backend = "onnxruntime-stub"
        self.ready = True
        self._fn = fn

    def run(self, tensor_nchw):
        return self._fn(tensor_nchw)


class TestP3ZeroTapPerception(unittest.TestCase):
    def test_extract_unit_crop_handles_edges_and_exact_size(self):
        img = np.full((1600, 900, 3), 120, dtype=np.uint8)
        crop_center = extract_unit_crop(img, 450, 950, size=96)
        crop_edge = extract_unit_crop(img, 10, 15, size=96)
        self.assertEqual(crop_center.shape, (96, 96, 3))
        self.assertEqual(crop_edge.shape, (96, 96, 3))

    def test_unit_crop_classifier_batched_inference_and_margin_filter(self):
        clf = UnitCropClassifier(model_path=None)
        n_cls = len(CANONICAL_CLASSES)
        idx_knight = CANONICAL_CLASSES.index("knight")
        idx_aq = CANONICAL_CLASSES.index("archer_queen")

        def _fake_logits(batch):
            out = np.zeros((batch.shape[0], n_cls), dtype=np.float32)
            # Unit 0: confident knight
            out[0, idx_knight] = 8.0
            # Unit 1: ambiguous tie -> rejected by min_margin / min_conf
            out[1, idx_knight] = 2.0
            out[1, idx_aq] = 1.9
            # Unit 2: confident archer_queen
            out[2, idx_aq] = 7.5
            return out

        clf.runner = _StubRunner(_fake_logits)
        screen = np.zeros((1600, 900, 3), dtype=np.uint8)
        det = [
            DetectedUnit(272, 958, 2, 242, 830, row=0, col=0),
            DetectedUnit(368, 958, 1, 338, 830, row=0, col=1),
            DetectedUnit(420, 1188, 3, 390, 1060, row=3, col=2),
        ]
        res = clf.classify_units(screen, det, zone="board")
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0].name, "knight")
        self.assertEqual((res[0].row, res[0].col, res[0].star), (0, 0, 2))
        self.assertEqual(res[1].name, "archer_queen")
        self.assertEqual((res[1].row, res[1].col, res[1].star), (3, 2, 3))

    def test_yolo_board_detector_decodes_v8_tensor_and_zones(self):
        det = YoloBoardDetector(model_path=None, imgsz=640, conf_threshold=0.45)
        n_cls = len(CANONICAL_CLASSES)
        idx_dp = CANONICAL_CLASSES.index("dark_prince")
        idx_fc = CANONICAL_CLASSES.index("firecracker")

        # Letterbox mapping for 900x1600 -> 640x640: scale=0.4, pad_x=140, pad_y=0
        def _fake_v8(blob):
            # Shape (1, 4 + C, 2)
            preds = np.zeros((1, 4 + n_cls, 2), dtype=np.float32)
            # Box 0: friendly board hex(0,0) = (272, 958) -> lb_x = 272*0.4+140 = 248.8, lb_y = 958*0.4 = 383.2
            preds[0, 0:4, 0] = [248.8, 376.0, 40.0, 48.0]
            preds[0, 4 + idx_dp, 0] = 0.92
            # Box 1: bench slot 0 = (214, 1295) -> lb_x = 214*0.4+140 = 225.6, lb_y = 1295*0.4 = 518.0
            preds[0, 0:4, 1] = [225.6, 510.0, 36.0, 44.0]
            preds[0, 4 + idx_fc, 1] = 0.88
            return preds

        det.runner = _StubRunner(_fake_v8)
        screen = np.zeros((1600, 900, 3), dtype=np.uint8)

        class _R:
            def board_units(self, s):
                return [DetectedUnit(272, 958, 3, 242, 830, row=0, col=0)]

            def bench_units_detected(self, s):
                return [DetectedUnit(214, 1295, 2, 184, 1215, slot_idx=0)]

        units = det.detect_units(screen, reader=_R(), enemy_view=False)
        self.assertEqual(len(units), 2)
        by_zone = {u.zone: u for u in units}
        self.assertEqual(by_zone["board"].name, "dark_prince")
        self.assertEqual((by_zone["board"].row, by_zone["board"].col, by_zone["board"].star), (0, 0, 3))
        self.assertEqual(by_zone["bench"].name, "firecracker")
        self.assertEqual((by_zone["bench"].slot_idx, by_zone["bench"].star), (0, 2))

    def test_state_grounding_full_reconciliation_fixes_pandora_and_phantoms(self):
        st = RunState(round_num=4, pivoted=True)
        # Simulated drift: pekka overcounted x8, phantom knight x2, missed archer_queen 2* & musketeer 1*
        st.copies = {"pekka": 8, "knight": 2}
        perceived = {
            "board": [
                PerceivedUnit("pekka", 2, 0.95, "board", 272, 958, row=0, col=0),
                PerceivedUnit("archer_queen", 2, 0.91, "board", 420, 1188, row=3, col=2),
            ],
            "bench": [
                PerceivedUnit("musketeer", 1, 0.88, "bench", 214, 1295, slot_idx=0),
            ],
        }
        info = reconcile_state_with_perception(
            st, perceived, total_board_detected=2, total_bench_detected=1
        )
        self.assertEqual(info["mode"], "full")
        self.assertEqual(st.copies, {"pekka": 2, "archer_queen": 2, "musketeer": 1})
        self.assertEqual(st.board_map[(0, 0)], "pekka")
        self.assertEqual(st.board_map[(3, 2)], "archer_queen")

    def test_state_grounding_partial_coverage_is_upward_only(self):
        st = RunState(round_num=4, pivoted=True)
        st.copies = {"knight": 2, "valkyrie": 1}
        perceived = {
            "board": [PerceivedUnit("musketeer", 2, 0.93, "board", 420, 1188, row=3, col=2)],
            "bench": [],
        }
        # Only 1 of 4 slots recognized -> partial mode must NOT delete knight/valkyrie!
        info = reconcile_state_with_perception(
            st, perceived, total_board_detected=3, total_bench_detected=1
        )
        self.assertEqual(info["mode"], "partial")
        self.assertEqual(st.copies["knight"], 2)
        self.assertEqual(st.copies["valkyrie"], 1)
        self.assertEqual(st.copies["musketeer"], 2)

    def test_board_manager_zero_tap_scout_names_all_6_enemies_with_zero_card_taps(self):
        class _ADB:
            def __init__(self):
                self.taps = []

            def tap(self, x, y):
                self.taps.append((x, y))

            def screenshot(self):
                return "shot"

        class _Perception:
            enabled = True

            def perceive_enemy(self, screen, reader):
                return [
                    PerceivedUnit("knight", 3, 0.96, "enemy", 260, 720, row=0, col=0),
                    PerceivedUnit("valkyrie", 2, 0.92, "enemy", 360, 720, row=0, col=1),
                    PerceivedUnit("giant", 2, 0.89, "enemy", 460, 720, row=0, col=2),
                    PerceivedUnit("musketeer", 3, 0.95, "enemy", 260, 620, row=2, col=0),
                    PerceivedUnit("firecracker", 2, 0.91, "enemy", 460, 620, row=2, col=2),
                    PerceivedUnit("archer_queen", 2, 0.94, "enemy", 560, 620, row=2, col=4),
                ]

        class _Reader:
            def __init__(self):
                self.perception = _Perception()

            def deploy_time_ratio(self, s):
                return 0.85

            def top_bar_matchup(self, s):
                return {
                    "self_slot": 0,
                    "self_center": (110, 70),
                    "opp_slot": 1,
                    "opp_center": (335, 70),
                    "dead_slots": [],
                }

            def board_units(self, s):
                return [DetectedUnit(272, 958, 2, 242, 830, row=0, col=0)]

            def enemy_units_detected(self, s):
                return [DetectedUnit(260 + i * 60, 720, 2, 230 + i * 60, 600, row=0, col=i % 5) for i in range(6)]

            def identify_unit(self, s):
                raise AssertionError("SIFT tap should NOT be called when zero-tap ONNX succeeds!")

        adb = _ADB()
        bm = BoardManager(_Reader(), adb)
        pt = PoolTracker()
        st = RunState(round_num=5, pivoted=True)
        intel = bm.scout_next_opponent("init", st, pool_tracker=pt)

        self.assertIsNotNone(intel)
        self.assertEqual(len(intel["enemy_units"]), 6)
        # Only 2 taps total: opp_center + self_center (0 enemy unit card taps!)
        self.assertEqual(adb.taps, [(335, 70), (110, 70)])
        self.assertEqual(pt.opponent_copies["slot_1"]["knight"], 4)
        self.assertEqual(pt.opponent_copies["slot_1"]["musketeer"], 4)
        self.assertEqual(pt.opponent_copies["slot_1"]["archer_queen"], 2)

    def test_auto_dataset_collector_saves_crops_yolo_labels_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            col = AutoDatasetCollector(root_dir=tmp, enabled=True)
            img = np.full((1600, 900, 3), 90, dtype=np.uint8)

            ok1 = col.record_unit(
                img, "musketeer", 420, 1188, zone="board", match_id="m1", round_num=3, pos_key=(3, 2)
            )
            # Duplicate of same (match, round, zone, pos, name) -> skipped!
            ok_dup = col.record_unit(
                img, "musketeer", 420, 1188, zone="board", match_id="m1", round_num=3, pos_key=(3, 2)
            )
            ok2 = col.record_unit(
                img, "knight", 272, 958, zone="board", match_id="m1", round_num=3, pos_key=(0, 0)
            )
            self.assertTrue(ok1)
            self.assertFalse(ok_dup)
            self.assertTrue(ok2)

            st = col.stats()
            self.assertEqual(st["total_crops"], 2)
            self.assertEqual(st["classes_covered"], 2)
            self.assertEqual(st["yolo_frames"], 1)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "classes.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "yolo", "data.yaml")))

            lbl_path = os.path.join(tmp, "yolo", "labels", "m1_R3_board.txt")
            with open(lbl_path, encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            self.assertEqual(len(lines), 2)
            for line in lines:
                parts = line.split()
                self.assertEqual(len(parts), 5)
                self.assertTrue(0 <= int(parts[0]) < len(CANONICAL_CLASSES))
                for val in map(float, parts[1:]):
                    self.assertTrue(0.0 < val < 1.0)

    def test_zero_tap_perception_disabled_gracefully_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = ZeroTapPerception(
                yolo_path=os.path.join(tmp, "missing_yolo.onnx"),
                crop_path=os.path.join(tmp, "missing_crop.onnx"),
            )
            self.assertFalse(p.enabled)
            self.assertEqual(p.perceive_own(None, None), {"board": [], "bench": []})
            self.assertEqual(p.perceive_enemy(None, None), [])


if __name__ == "__main__":
    unittest.main()
