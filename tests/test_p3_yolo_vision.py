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

    def test_perceive_enemy_deduplicates_crop_and_yolo_across_row_boundary(self):
        p = ZeroTapPerception(yolo_path=None, crop_path=None)

        class _CropStub:
            ready = True

            def classify_units(self, screen, dets, zone="enemy"):
                return [
                    PerceivedUnit("musketeer", 2, 0.94, "enemy", 420, 1160, row=3, col=2, source="crop"),
                ]

        class _YoloStub:
            ready = True

            def detect_units(self, screen, reader=None, enemy_view=True, bar_lookup=None):
                return [
                    # Same physical musketeer shifted 35px up into row=2 -> MUST deduplicate!
                    PerceivedUnit("musketeer", 2, 0.89, "enemy", 425, 1125, row=2, col=2, source="yolo"),
                    # Unclassified second enemy bar at (580, 960) -> MUST anchor and keep!
                    PerceivedUnit("boss_bandit", 1, 0.86, "enemy", 575, 970, row=0, col=3, source="yolo"),
                    # Faraway background ghost not near any detected bar -> MUST drop!
                    PerceivedUnit("archer", 1, 0.82, "enemy", 200, 620, row=3, col=0, source="yolo"),
                ]

        class _Reader:
            def enemy_units_detected(self, s):
                return [
                    DetectedUnit(420, 1160, 2, 390, 1032, row=3, col=2),
                    DetectedUnit(580, 960, 1, 550, 832, row=0, col=3),
                ]

        p.crop_classifier = _CropStub()
        p.yolo_detector = _YoloStub()
        res = p.perceive_enemy("frame", _Reader())
        names = sorted(u.name for u in res)
        self.assertEqual(names, ["boss_bandit", "musketeer"])
        self.assertEqual(len(res), 2)

    def test_yolo_row3_boundary_and_empty_slot_ghost_filter(self):
        det = YoloBoardDetector(model_path=None, imgsz=640, conf_threshold=0.78)
        n_cls = len(CANONICAL_CLASSES)
        idx_musk = CANONICAL_CLASSES.index("musketeer")
        idx_gob = CANONICAL_CLASSES.index("goblin")

        def _fake_v8(blob):
            preds = np.zeros((1, 4 + n_cls, 2), dtype=np.float32)
            # Box 0: Row-3 unit whose feet cy=1226 (< 1242) -> must stay on board, NOT bench!
            # y_center=1216 -> y0=1176, y1=1256 -> cy=1176 + 0.65*80 = 1228
            preds[0, 0:4, 0] = [420 * 0.4 + 140, 1216 * 0.4, 36.0, 32.0]
            preds[0, 4 + idx_musk, 0] = 0.91
            # Box 1: Ghost YOLO box on empty bench slot 2 (x=399, cy=1295)
            preds[0, 0:4, 1] = [399 * 0.4 + 140, 1280 * 0.4, 36.0, 40.0]
            preds[0, 4 + idx_gob, 1] = 0.85
            return preds

        det.runner = _StubRunner(_fake_v8)
        screen = np.zeros((1600, 900, 3), dtype=np.uint8)
        units = det.detect_units(screen, reader=None, enemy_view=False)
        by_name = {u.name: u for u in units}
        self.assertEqual(by_name["musketeer"].zone, "board")
        self.assertEqual(by_name["musketeer"].row, 3)

        # ZeroTapPerception.perceive_own must drop YOLO ghosts on empty bench/hexes
        p = ZeroTapPerception(yolo_path=None, crop_path=None)
        p.yolo_detector = det

        class _EmptyReader:
            def board_units(self, s):
                return []

            def bench_units_detected(self, s):
                return []

            def is_hex_empty(self, s, r, c):
                return (r, c) != (3, 2)

            def occupied_bench_slots(self, s):
                return []

        own = p.perceive_own(screen, _EmptyReader())
        self.assertEqual([u.name for u in own["board"]], ["musketeer"])
        self.assertEqual(own["bench"], [])

    def test_grounding_protects_trait_dummy_and_isolates_pandora_yolo(self):
        # 1) Trait dummy hex must never be overwritten or counted into copies,
        #    and num_dummies must be subtracted from expected_total so full sync works!
        st = RunState(round_num=4, pivoted=True, num_dummies=1)
        st.copies = {"knight": 2, "musketeer": 2}
        st.board_map = {(0, 0): "knight", (0, 2): "trait_dummy", (3, 2): "musketeer"}
        perceived = {
            "board": [
                PerceivedUnit("knight", 2, 0.95, "board", 272, 958, row=0, col=0, source="crop"),
                # Misclassified dummy sprite -> must be ignored!
                PerceivedUnit("pekka", 1, 0.91, "board", 464, 958, row=0, col=2, source="crop"),
                PerceivedUnit("musketeer", 2, 0.94, "board", 420, 1188, row=3, col=2, source="crop"),
            ],
            "bench": [],
        }
        res = reconcile_state_with_perception(
            st, perceived, total_board_detected=3, total_bench_detected=0
        )
        self.assertEqual(res["mode"], "full")
        self.assertEqual(st.board_map[(0, 2)], "trait_dummy")
        self.assertNotIn("pekka", st.copies)
        self.assertEqual(st.copies, {"knight": 2, "musketeer": 2})

        # 2) Pandora: raw YOLO bench hit must NOT trigger slot-level deletion or pollute cache,
        #    and low-conf / heavily occluded Pandora frame must NOT full-sync wipe roster!
        st_p = RunState(round_num=4, pivoted=True)
        st_p.modifier = "el_banco_de_pandora"
        st_p.copies = {"knight": 2, "musketeer": 2, "pekka": 1, "valkyrie": 2}
        st_p._last_bench_slot_names = {0: "pekka"}
        perceived_yolo = {
            "board": [PerceivedUnit("knight", 2, 0.80, "board", 272, 958, row=0, col=0, source="crop")],
            "bench": [PerceivedUnit("goblin", 1, 0.88, "bench", 214, 1295, slot_idx=0, source="yolo")],
        }
        res_p = reconcile_state_with_perception(
            st_p, perceived_yolo, total_board_detected=1, total_bench_detected=1
        )
        self.assertEqual(res_p["mode"], "partial")
        self.assertEqual(st_p.copies["pekka"], 1)
        self.assertEqual(st_p.copies["valkyrie"], 2)
        self.assertEqual(st_p._last_bench_slot_names[0], "pekka")

        # 3) Partial sync brand-new troop requires >=0.85 on ALL contributing detections
        st_n = RunState(round_num=5, pivoted=True)
        st_n.copies = {"knight": 2}
        perceived_noisy = {
            "board": [
                PerceivedUnit("musketeer", 2, 0.88, "board", 420, 1188, row=3, col=2, source="crop"),
                PerceivedUnit("musketeer", 1, 0.74, "board", 321, 1188, row=3, col=1, source="crop"),
            ],
            "bench": [],
        }
        reconcile_state_with_perception(
            st_n, perceived_noisy, total_board_detected=5, total_bench_detected=1
        )
        self.assertNotIn("musketeer", st_n.copies)

    def test_board_state_tall_bench_unit_isolation_and_deploy_timer_glitch(self):
        from core.board_state import BoardReader

        reader = BoardReader(image_processor=None, perception=ZeroTapPerception(yolo_path=None, crop_path=None))

        # 1) Tall 2* bench unit with bar at y=1148 (above PLAYER_BENCH_BAR_RECT=1165):
        #    board_units must reject it (body y=1276 > row 3 + 58), while bench_units_detected
        #    must read its exact 2* silver badge instead of falling back to 1*!
        frame = np.full((1600, 900, 3), (30, 150, 30), dtype=np.uint8)
        # Fill wooden bench strip with empty-wood color so slots 1..4 read as empty wood
        wood_bgr = cv2.cvtColor(np.uint8([[[15, 120, 175]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[1248:1345, 168:630] = wood_bgr
        # Draw non-wood pixels on bench[0] (175..255, 1255..1335) so occupied_bench_slots sees it
        frame[1255:1335, 175:255] = (40, 40, 180)
        # Draw friendly cyan health bar for bench[0] at x=190..240, y=1148..1160
        cyan_bgr = cv2.cvtColor(np.uint8([[[102, 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame[1148:1160, 190:240] = cyan_bgr
        # Draw 2* silver badge left of bar at x=156..182, y=1142..1166
        frame[1142:1166, 156:182] = (220, 220, 220)

        self.assertEqual(reader.board_units(frame), [])
        bench = reader.bench_units_detected(frame)
        self.assertEqual(len(bench), 1)
        self.assertEqual(bench[0].slot_idx, 0)
        self.assertEqual(bench[0].star, 2)

        # 1b) Neighbor bar bleed guard: occluded slot 1 (cx=307) must NOT inherit
        #     slot 0's 2* bar at x=190..240, nor slot 2's 3* bar shifted to x=355..405 (bx=380)!
        frame_nb = np.full((1600, 900, 3), (30, 150, 30), dtype=np.uint8)
        frame_nb[1248:1345, 168:630] = wood_bgr
        # Slot 1 (268..348) occupied with occluded bar; Slot 2 (360..440) has 3* bar at y=1168
        frame_nb[1255:1335, 268:348] = (40, 40, 180)
        frame_nb[1255:1335, 360:440] = (40, 40, 180)
        # Slot 2 bar at x=354..394 (center bx=374, within 307+65=372..no, put bx=365 -> within 65px of 307, nearest to 399!)
        frame_nb[1166:1178, 345:385] = cyan_bgr  # bx=365 -> |365-399|=34 < |365-307|=58 -> belongs to slot 2!
        gold_bgr = cv2.cvtColor(np.uint8([[[25, 220, 240]]]), cv2.COLOR_HSV2BGR)[0, 0]
        frame_nb[1160:1184, 310:340] = gold_bgr
        bench_nb = {u.slot_idx: u.star for u in reader.bench_units_detected(frame_nb)}
        self.assertEqual(bench_nb.get(2), 3)
        self.assertEqual(bench_nb.get(1), 1)  # MUST remain 1*, never spoofed as 3* by slot 2!

        # 2) deploy_time_ratio ignores stray bottom-right cyan artifact
        timer_frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        timer_frame[1582:1600, 0:180] = cyan_bgr  # 20% left-anchored bar
        timer_frame[1582:1600, 880:895] = cyan_bgr  # stray right-edge cyan noise
        ratio = reader.deploy_time_ratio(timer_frame)
        self.assertIsNotNone(ratio)
        self.assertAlmostEqual(ratio, 180 / 900.0, delta=0.02)

        # 3) enemy_units_detected deduplicates split red bars within 42px
        enemy_frame = np.zeros((1600, 900, 3), dtype=np.uint8)
        red_bgr = cv2.cvtColor(np.uint8([[[2, 230, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
        # Two adjacent bar fragments 26px apart on same unit -> must merge into 1 enemy!
        enemy_frame[700:710, 380:415] = red_bgr
        enemy_frame[700:710, 417:452] = red_bgr
        enemies = reader.enemy_units_detected(enemy_frame)
        self.assertEqual(len(enemies), 1)


if __name__ == "__main__":
    unittest.main()
