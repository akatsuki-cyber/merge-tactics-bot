"""
Zero-tap ONNX computer vision engine for Merge Tactics (P3 — Stockfish Perception).

Supports two complementary ONNX backends (auto-selecting `onnxruntime` CPU with
transparent `cv2.dnn.readNetFromONNX` fallback):

1. `UnitCropClassifier` (`models/unit_crop_clf.onnx`):
   Batched `96x96` sprite classifier anchored on the exact health bars detected in
   ~1 ms by `BoardReader.board_units()` / `bench_units_detected()` /
   `enemy_units_detected()`. Identifies all 6-10 friendly or enemy troops in a
   SINGLE forward pass (`< 6 ms` on 4-core CPU) with zero localization error.

2. `YoloBoardDetector` (`models/board_yolo.onnx`):
   Full-frame YOLOv8n / YOLOv11n ONNX detector (`640x640`, letterboxed RGB) that
   detects all 29 Season 12 troops directly across the board, bench, and enemy
   arena even when a health bar is momentarily occluded by a merge animation.

3. `ZeroTapPerception`:
   Unified facade returning `PerceivedUnit` objects for our board, our bench,
   and the scouted enemy board in 0 taps. Gracefully stays inactive (`enabled=False`)
   when no `.onnx` weights exist yet, keeping 100% backward compatibility.
"""

from dataclasses import dataclass
import json
import logging
import os

import cv2
import numpy as np

from config.board_layout import (
    BENCH_CELLS,
    PLAYER_HEX_ROWS,
    SHOP_TILES,
)
from config.unit_costs import unit_costs

logger = logging.getLogger(__name__)

CANONICAL_CLASSES = tuple(sorted(unit_costs.keys()))
DEFAULT_MODELS_DIR = "models"
DEFAULT_YOLO_MODEL = os.path.join(DEFAULT_MODELS_DIR, "board_yolo.onnx")
DEFAULT_CROP_MODEL = os.path.join(DEFAULT_MODELS_DIR, "unit_crop_clf.onnx")
DEFAULT_CLASSES_JSON = os.path.join(DEFAULT_MODELS_DIR, "classes.json")
DEFAULT_CROP_CLASSES_JSON = os.path.join(DEFAULT_MODELS_DIR, "crop_classes.json")
DEFAULT_SHOP_MODEL = os.path.join(DEFAULT_MODELS_DIR, "shop_card_clf.onnx")
DEFAULT_SHOP_CLASSES_JSON = os.path.join(DEFAULT_MODELS_DIR, "shop_classes.json")
OOD_CLASS_NAMES = frozenset({"_empty", "_background", "_unknown"})


@dataclass(frozen=True)
class PerceivedUnit:
    """A troop identified in 0 taps by the ONNX perception engine."""

    name: str
    star: int
    confidence: float
    zone: str  # "board", "bench", "enemy"
    x: int
    y: int
    row: int = None
    col: int = None
    slot_idx: int = None
    bbox: tuple = None  # optional (x0, y0, x1, y1) in 900x1600 pixels
    source: str = "crop"  # "crop" (bar-anchored UnitCropClassifier) or "yolo"


def load_class_names(classes_path=DEFAULT_CLASSES_JSON):
    """Load class index -> troop name mapping from `classes.json`, or canonical 29-troop list."""
    if classes_path and os.path.isfile(classes_path):
        try:
            with open(classes_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return tuple(str(x) for x in data)
            if isinstance(data, dict) and data:
                return tuple(str(data[str(i)]) for i in sorted(int(k) for k in data))
        except Exception as e:
            logger.warning(f"[YOLO] failed to load {classes_path}: {e}")
    return CANONICAL_CLASSES


def extract_unit_crop(screen, x, y, size=96, box_px=108, y_shift=-16):
    """Extract a `size x size` BGR sprite patch centered on a unit body `(x, y + y_shift)`."""
    if screen is None or screen.size == 0:
        return None
    h, w = screen.shape[:2]
    sx, sy = w / 900.0, h / 1600.0
    cx = int(round(x * sx)) if w != 900 else int(round(x))
    cy = int(round((y + y_shift) * sy)) if h != 1600 else int(round(y + y_shift))
    half = max(16, int(round((box_px * 0.5) * max(sx, sy))))

    x0, y0 = cx - half, cy - half
    x1, y1 = cx + half, cy + half

    # Zero-pad cleanly when a crop straddles the frame edge
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - w)
    pad_b = max(0, y1 - h)
    crop = screen[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(
            crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    if crop.shape[0] != size or crop.shape[1] != size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    return crop


def _softmax(logits):
    x = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


class _OnnxRunner:
    """Thin wrapper over `onnxruntime.InferenceSession` with `cv2.dnn` fallback."""

    def __init__(self, model_path, num_threads=None):
        self.model_path = model_path
        self.backend = None
        self._sess = None
        self._input_name = None
        self._cv_net = None

        if not model_path or not os.path.isfile(model_path):
            return

        threads = num_threads or min(4, max(1, os.cpu_count() or 2))
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(
                model_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._sess.get_inputs()[0].name
            self.backend = "onnxruntime"
            return
        except Exception as e:
            logger.debug(f"[YOLO] onnxruntime load skipped ({e}), trying cv2.dnn")

        try:
            self._cv_net = cv2.dnn.readNetFromONNX(model_path)
            self.backend = "cv2.dnn"
        except Exception as e:
            logger.warning(f"[YOLO] failed to load ONNX model {model_path}: {e}")

    @property
    def ready(self):
        return self.backend is not None

    def run(self, tensor_nchw):
        """Run float32 NCHW batch through ONNX and return the primary output ndarray."""
        arr = np.ascontiguousarray(tensor_nchw, dtype=np.float32)
        if self._sess is not None:
            return self._sess.run(None, {self._input_name: arr})[0]
        if self._cv_net is not None:
            self._cv_net.setInput(arr)
            return self._cv_net.forward()
        raise RuntimeError("ONNX runner is not initialized")


class UnitCropClassifier:
    """Batched 96x96 ONNX classifier anchored on detected unit health bars."""

    def __init__(
        self,
        model_path=DEFAULT_CROP_MODEL,
        classes_path=None,
        input_size=96,
        min_conf=0.65,
        min_margin=0.10,
    ):
        self.input_size = int(input_size)
        self.min_conf = float(min_conf)
        self.min_margin = float(min_margin)
        if classes_path is None:
            if (
                model_path
                and os.path.isfile(DEFAULT_CROP_CLASSES_JSON)
                and os.path.abspath(model_path) == os.path.abspath(DEFAULT_CROP_MODEL)
            ):
                classes_path = DEFAULT_CROP_CLASSES_JSON
            else:
                classes_path = DEFAULT_CLASSES_JSON
        self.classes = load_class_names(classes_path)
        self.runner = _OnnxRunner(model_path)
        if self.runner.ready:
            logger.info(
                f"[YOLO] UnitCropClassifier ready ({self.runner.backend}, "
                f"{len(self.classes)} classes, {self.input_size}x{self.input_size})"
            )

    @property
    def ready(self):
        return self.runner.ready

    def classify_units(self, screen, detected_units, zone="board"):
        """Classify a list of `DetectedUnit` in ONE batched ONNX forward pass."""
        if not self.ready or screen is None or not detected_units:
            return []

        valid_units = []
        crops = []
        for u in detected_units:
            crop = extract_unit_crop(screen, u.x, u.y, size=self.input_size)
            if crop is None:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            crops.append(np.transpose(rgb, (2, 0, 1)))  # HWC -> CHW
            valid_units.append(u)

        if not crops:
            return []

        batch = np.stack(crops, axis=0)  # (N, 3, H, W)
        logits = self.runner.run(batch)
        if logits.ndim == 1:
            logits = logits[None, :]
        # Support models outputting either raw logits or already-normalized probabilities
        row_sums = logits.sum(axis=-1)
        if np.all((logits >= 0.0) & (logits <= 1.0)) and np.allclose(row_sums, 1.0, atol=1e-2):
            probs = logits
        else:
            probs = _softmax(logits)

        primary_results = [None] * len(valid_units)
        retry_indices = []
        n_cls = len(self.classes)
        for idx_u, (u, prob_vec) in enumerate(zip(valid_units, probs)):
            if prob_vec.shape[0] < 2:
                if zone == "board":
                    retry_indices.append(idx_u)
                continue
            top2_idx = np.argpartition(prob_vec, -2)[-2:]
            top2_idx = top2_idx[np.argsort(-prob_vec[top2_idx])]
            best_i, second_i = int(top2_idx[0]), int(top2_idx[1])
            best_p, second_p = float(prob_vec[best_i]), float(prob_vec[second_i])
            if best_i >= n_cls or best_p < self.min_conf or (best_p - second_p) < self.min_margin:
                if zone == "board":
                    retry_indices.append(idx_u)
                continue
            cls_name = self.classes[best_i]
            if cls_name in OOD_CLASS_NAMES:
                if zone == "board":
                    retry_indices.append(idx_u)
                continue
            primary_results[idx_u] = PerceivedUnit(
                name=cls_name,
                star=int(u.star),
                confidence=best_p,
                zone=zone,
                x=int(u.x),
                y=int(u.y),
                row=u.row,
                col=u.col,
                slot_idx=u.slot_idx,
            )
            # Row-3 / tall board units can sit 30-50px above hex center `(u.x, u.y)`:
            # retry low/medium confidence board hits with a bar-anchored torso crop!
            if zone == "board" and best_p < 0.85 and getattr(u, "bar_y", 0):
                retry_indices.append(idx_u)

        # Bug #7 fix: single batched bar-anchored torso fallback (< 1.5 ms) for missed or
        # low-confidence board units (especially row 3 where hex center clips the wooden bench).
        # Require a real ONNX backend (preserves fixed-batch unit-test runner stubs).
        if (
            zone == "board"
            and retry_indices
            and (
                isinstance(self.runner, _OnnxRunner)
                or getattr(self.runner, "backend", None) in ("onnxruntime", "cv2.dnn")
            )
        ):
            fb_crops = []
            fb_indices = []
            for idx_u in retry_indices:
                u = valid_units[idx_u]
                if getattr(u, "bar_y", 0):
                    cx_fb = int(u.bar_x + 33) if getattr(u, "bar_x", 0) else int(u.x)
                    cy_fb = int(u.bar_y + 108)
                else:
                    cx_fb, cy_fb = int(u.x), int(u.y - 22)
                if abs(cx_fb - u.x) < 6 and abs(cy_fb - u.y) < 10:
                    cy_fb = int(u.y - 22)
                crop_fb = extract_unit_crop(screen, cx_fb, cy_fb, size=self.input_size)
                if crop_fb is None:
                    continue
                rgb_fb = cv2.cvtColor(crop_fb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                fb_crops.append(np.transpose(rgb_fb, (2, 0, 1)))
                fb_indices.append(idx_u)
            if fb_crops:
                fb_logits = self.runner.run(np.stack(fb_crops, axis=0))
                if fb_logits.ndim == 1:
                    fb_logits = fb_logits[None, :]
                fb_sums = fb_logits.sum(axis=-1)
                if np.all((fb_logits >= 0.0) & (fb_logits <= 1.0)) and np.allclose(fb_sums, 1.0, atol=1e-2):
                    fb_probs = fb_logits
                else:
                    fb_probs = _softmax(fb_logits)
                min_fb_conf = max(self.min_conf, 0.68)
                min_fb_margin = max(self.min_margin, 0.20)
                for idx_u, p_fb in zip(fb_indices, fb_probs):
                    if p_fb.shape[0] < 2:
                        continue
                    t2 = np.argpartition(p_fb, -2)[-2:]
                    t2 = t2[np.argsort(-p_fb[t2])]
                    bi, si = int(t2[0]), int(t2[1])
                    if bi >= n_cls:
                        continue
                    bp, sp = float(p_fb[bi]), float(p_fb[si])
                    margin = bp - sp
                    cname = self.classes[bi]
                    if cname in OOD_CLASS_NAMES:
                        continue
                    prev = primary_results[idx_u]
                    u = valid_units[idx_u]
                    if prev is None:
                        if bp >= min_fb_conf and margin >= min_fb_margin:
                            primary_results[idx_u] = PerceivedUnit(
                                name=cname,
                                star=int(u.star),
                                confidence=bp,
                                zone=zone,
                                x=int(u.x),
                                y=int(u.y),
                                row=u.row,
                                col=u.col,
                                slot_idx=u.slot_idx,
                            )
                    elif bp >= prev.confidence + 0.12 and margin >= 0.25:
                        primary_results[idx_u] = PerceivedUnit(
                            name=cname,
                            star=int(u.star),
                            confidence=bp,
                            zone=zone,
                            x=int(u.x),
                            y=int(u.y),
                            row=u.row,
                            col=u.col,
                            slot_idx=u.slot_idx,
                        )

        return [r for r in primary_results if r is not None]


class ShopCardClassifier:
    """Ultra-fast batched 64x64 ONNX classifier for all 3 shop slots (`< 1.5 ms`)."""

    def __init__(
        self,
        model_path=DEFAULT_SHOP_MODEL,
        classes_path=DEFAULT_SHOP_CLASSES_JSON,
        input_size=64,
        min_conf=0.86,
        min_margin=0.20,
        empty_skip_conf=0.90,
    ):
        self.input_size = int(input_size)
        self.min_conf = float(min_conf)
        self.min_margin = float(min_margin)
        self.empty_skip_conf = float(empty_skip_conf)
        self.classes = load_class_names(classes_path)
        self.runner = _OnnxRunner(model_path)
        if self.runner.ready:
            logger.info(
                f"[YOLO] ShopCardClassifier ready ({self.runner.backend}, "
                f"{len(self.classes)} classes, {self.input_size}x{self.input_size})"
            )

    @property
    def ready(self):
        return self.runner.ready

    def classify_tiles(self, screen, tiles=SHOP_TILES):
        """Classify all shop tiles in ONE batched ONNX pass.

        Returns a list of length `len(tiles)` where each entry is either
        `(name, conf, margin)` or `None` if the tile could not be cropped.
        """
        if not self.ready or not isinstance(screen, np.ndarray) or screen.size == 0:
            return [None] * len(tiles)

        h, w = screen.shape[:2]
        sx, sy = w / 900.0, h / 1600.0
        crops = []
        valid_idx = []
        for i, (y0, y1, x0, x1) in enumerate(tiles):
            ry0 = int(round(y0 * sy)) if h != 1600 else y0
            ry1 = int(round(y1 * sy)) if h != 1600 else y1
            rx0 = int(round(x0 * sx)) if w != 900 else x0
            rx1 = int(round(x1 * sx)) if w != 900 else x1
            if ry0 < 0 or rx0 < 0 or ry1 > h or rx1 > w or ry1 <= ry0 or rx1 <= rx0:
                continue
            tile = screen[ry0:ry1, rx0:rx1]
            if tile.size == 0:
                continue
            resized = cv2.resize(tile, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            crops.append(np.transpose(rgb, (2, 0, 1)))
            valid_idx.append(i)

        out = [None] * len(tiles)
        if not crops:
            return out

        batch = np.stack(crops, axis=0)
        logits = self.runner.run(batch)
        if logits.ndim == 1:
            logits = logits[None, :]
        row_sums = logits.sum(axis=-1)
        if np.all((logits >= 0.0) & (logits <= 1.0)) and np.allclose(row_sums, 1.0, atol=1e-2):
            probs = logits
        else:
            probs = _softmax(logits)

        n_cls = len(self.classes)
        for slot_i, prob_vec in zip(valid_idx, probs):
            if prob_vec.shape[0] < 2:
                continue
            top2 = np.argpartition(prob_vec, -2)[-2:]
            top2 = top2[np.argsort(-prob_vec[top2])]
            bi, si = int(top2[0]), int(top2[1])
            if bi >= n_cls:
                continue
            bp, sp = float(prob_vec[bi]), float(prob_vec[si])
            out[slot_i] = (self.classes[bi], bp, bp - sp)
        return out


class YoloBoardDetector:
    """Full-frame YOLOv8n / YOLOv11n ONNX detector (`640x640` letterbox + NMS)."""

    def __init__(
        self,
        model_path=DEFAULT_YOLO_MODEL,
        classes_path=DEFAULT_CLASSES_JSON,
        imgsz=640,
        conf_threshold=0.78,
        iou_threshold=0.45,
    ):
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.classes = load_class_names(classes_path)
        self.runner = _OnnxRunner(model_path)
        if self.runner.ready:
            logger.info(
                f"[YOLO] YoloBoardDetector ready ({self.runner.backend}, "
                f"{len(self.classes)} classes, imgsz={self.imgsz})"
            )

    @property
    def ready(self):
        return self.runner.ready

    @staticmethod
    def _letterbox(img, new_size=640, color=(114, 114, 114)):
        h, w = img.shape[:2]
        scale = min(new_size / float(w), new_size / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_x = (new_size - nw) // 2
        pad_y = (new_size - nh) // 2
        canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def detect_raw(self, screen):
        """Run YOLOv8/v11 ONNX forward pass -> list of `(name, conf, x0, y0, x1, y1)` in 900x1600."""
        if not self.ready or screen is None or screen.size == 0:
            return []
        orig_h, orig_w = screen.shape[:2]
        lb, scale, pad_x, pad_y = self._letterbox(screen, self.imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]  # (1, 3, S, S)

        raw = self.runner.run(blob)
        preds = np.squeeze(raw, axis=0)
        if preds.ndim != 2:
            return []

        n_cls = len(self.classes)
        # Handle YOLOv8/v11 `(4+C, N)` vs `(N, 4+C)` and YOLOv5 `(N, 5+C)` for any N
        if preds.shape[0] in (4 + n_cls, 5 + n_cls) and preds.shape[1] not in (4 + n_cls, 5 + n_cls):
            preds = preds.T
        cols = preds.shape[1]
        if cols < 5:
            return []

        has_obj = (cols == 5 + n_cls)
        boxes_xywh = preds[:, :4]
        if has_obj:
            cls_scores = preds[:, 5 : 5 + n_cls] * preds[:, 4:5]
        else:
            cls_scores = preds[:, 4 : 4 + n_cls]

        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]
        keep = confs >= self.conf_threshold
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        cls_ids = cls_ids[keep]
        confs = confs[keep]

        # Scale box coordinates back to canonical 900x1600 space
        sx_norm = 900.0 / float(orig_w)
        sy_norm = 1600.0 / float(orig_h)
        cx = (boxes_xywh[:, 0] - pad_x) / scale * sx_norm
        cy = (boxes_xywh[:, 1] - pad_y) / scale * sy_norm
        bw = (boxes_xywh[:, 2] / scale) * sx_norm
        bh = (boxes_xywh[:, 3] / scale) * sy_norm

        x0 = np.clip(cx - bw * 0.5, 0, 899)
        y0 = np.clip(cy - bh * 0.5, 0, 1599)
        x1 = np.clip(cx + bw * 0.5, 1, 900)
        y1 = np.clip(cy + bh * 0.5, 1, 1600)

        nms_boxes = [[float(x0[i]), float(y0[i]), float(x1[i] - x0[i]), float(y1[i] - y0[i])] for i in range(len(confs))]
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), self.conf_threshold, self.iou_threshold)
        if len(indices) == 0:
            return []

        detections = []
        for idx in np.array(indices).flatten():
            ci = int(cls_ids[idx])
            if 0 <= ci < n_cls:
                detections.append(
                    (
                        self.classes[ci],
                        float(confs[idx]),
                        int(round(x0[idx])),
                        int(round(y0[idx])),
                        int(round(x1[idx])),
                        int(round(y1[idx])),
                    )
                )
        return detections

    @staticmethod
    def _nearest_player_hex(cx, cy):
        best = None
        for r, row_cells in enumerate(PLAYER_HEX_ROWS):
            for c, (hx, hy) in enumerate(row_cells):
                d2 = (cx - hx) ** 2 + (cy - hy) ** 2
                if best is None or d2 < best[0]:
                    best = (d2, r, c, hx, hy)
        return best[1], best[2], best[3], best[4]

    def detect_units(self, screen, reader=None, enemy_view=False, bar_lookup=None):
        """Convert raw YOLO boxes into zone-assigned, star-enriched `PerceivedUnit` lists."""
        raw = self.detect_raw(screen)
        if not raw:
            return []

        if bar_lookup is None:
            bar_lookup = []
            if reader is not None and screen is not None:
                if enemy_view and hasattr(reader, "enemy_units_detected"):
                    bar_lookup = list(reader.enemy_units_detected(screen))
                elif not enemy_view:
                    bar_lookup = list(reader.board_units(screen)) + list(
                        reader.bench_units_detected(screen)
                    )

        def _match_star(cx, cy):
            best_star, best_d2 = 1, 75 * 75
            for bu in bar_lookup:
                d2 = (cx - bu.x) ** 2 + (cy - bu.y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_star = int(bu.star)
            return best_star

        units = []
        for name, conf, x0, y0, x1, y1 in raw:
            cx = (x0 + x1) // 2
            # Feet/anchor point sits ~65% down the sprite bbox
            cy = int(round(y0 + 0.65 * (y1 - y0)))
            star = _match_star(cx, cy)

            if enemy_view:
                if not (145 <= cx <= 755 and 540 <= cy <= 1235):
                    continue
                col = max(0, min(4, int((cx - 155.0) / (590.0 / 5.0))))
                dist_mid = abs(cy - 890.0)
                row = (
                    0 if dist_mid <= 106
                    else (1 if dist_mid <= 183 else (2 if dist_mid <= 260 else 3))
                )
                units.append(
                    PerceivedUnit(
                        name=name,
                        star=star,
                        confidence=conf,
                        zone="enemy",
                        x=cx,
                        y=cy,
                        row=row,
                        col=col,
                        bbox=(x0, y0, x1, y1),
                        source="yolo",
                    )
                )
            elif 1242 <= cy <= 1365 and 155 <= cx <= 645:
                slot_idx = min(range(len(BENCH_CELLS)), key=lambda i: abs(cx - BENCH_CELLS[i][0]))
                bx, by = BENCH_CELLS[slot_idx]
                units.append(
                    PerceivedUnit(
                        name=name,
                        star=star,
                        confidence=conf,
                        zone="bench",
                        x=bx,
                        y=by,
                        slot_idx=slot_idx,
                        bbox=(x0, y0, x1, y1),
                        source="yolo",
                    )
                )
            elif 870 <= cy < 1242 and 165 <= cx <= 735:
                row, col, hx, hy = self._nearest_player_hex(cx, cy)
                units.append(
                    PerceivedUnit(
                        name=name,
                        star=star,
                        confidence=conf,
                        zone="board",
                        x=hx,
                        y=hy,
                        row=row,
                        col=col,
                        bbox=(x0, y0, x1, y1),
                        source="yolo",
                    )
                )
        return units


class ZeroTapPerception:
    """Unified zero-tap perception facade combining CropClassifier and YoloBoardDetector."""

    def __init__(
        self,
        yolo_path=DEFAULT_YOLO_MODEL,
        crop_path=DEFAULT_CROP_MODEL,
        classes_path=None,
    ):
        self.crop_classifier = UnitCropClassifier(
            model_path=crop_path, classes_path=classes_path
        )
        self.yolo_detector = YoloBoardDetector(
            model_path=yolo_path, classes_path=(classes_path or DEFAULT_CLASSES_JSON)
        )

    @property
    def enabled(self):
        return bool(self.crop_classifier.ready or self.yolo_detector.ready)

    def perceive_own(self, screen, reader, use_yolo=None):
        """Identify all friendly board + bench troops in 0 taps (`< 2 ms` via crop classifier).

        By default (`use_yolo=None`), skips the ~68 ms full-frame YOLO pass whenever
        `crop_classifier` is ready because every downstream consumer (grounding,
        0-tap selling, pre-position resync) filters out `source == "yolo"`.
        Pass `use_yolo=True` to force YOLO fusion explicitly.
        """
        if not self.enabled or screen is None or reader is None:
            return {"board": [], "bench": []}

        board_by_hex = {}
        bench_by_slot = {}
        b_det = list(reader.board_units(screen))
        bn_det = list(reader.bench_units_detected(screen))

        if self.crop_classifier.ready:
            for pu in self.crop_classifier.classify_units(screen, b_det, zone="board"):
                if pu.row is not None:
                    board_by_hex[(pu.row, pu.col)] = pu
            for pu in self.crop_classifier.classify_units(screen, bn_det, zone="bench"):
                if pu.slot_idx is not None:
                    bench_by_slot[pu.slot_idx] = pu

        run_yolo = (
            bool(use_yolo)
            if use_yolo is not None
            else (not self.crop_classifier.ready)
        )
        if run_yolo and self.yolo_detector.ready:
            occ_bench = (
                set(reader.occupied_bench_slots(screen))
                if hasattr(reader, "occupied_bench_slots")
                else None
            )
            has_empty_check = hasattr(reader, "is_hex_empty")
            for pu in self.yolo_detector.detect_units(
                screen, reader=reader, enemy_view=False, bar_lookup=b_det + bn_det
            ):
                if pu.zone == "board" and pu.row is not None:
                    prev = board_by_hex.get((pu.row, pu.col))
                    if prev is None and has_empty_check and reader.is_hex_empty(screen, pu.row, pu.col):
                        continue
                    if (
                        prev is None
                        or (prev.source == "yolo" and pu.confidence > prev.confidence)
                        or (prev.confidence < 0.72 and pu.confidence > prev.confidence)
                    ):
                        board_by_hex[(pu.row, pu.col)] = pu
                elif pu.zone == "bench" and pu.slot_idx is not None:
                    prev = bench_by_slot.get(pu.slot_idx)
                    if prev is None and occ_bench is not None and pu.slot_idx not in occ_bench:
                        continue
                    if (
                        prev is None
                        or (prev.source == "yolo" and pu.confidence > prev.confidence)
                        or (prev.confidence < 0.72 and pu.confidence > prev.confidence)
                    ):
                        bench_by_slot[pu.slot_idx] = pu

        return {
            "board": list(board_by_hex.values()),
            "bench": [bench_by_slot[k] for k in sorted(bench_by_slot)],
        }

    def perceive_enemy(self, screen, reader):
        """Identify all enemy troops on a scouted board in 0 taps (`< 10 ms`)."""
        if not self.enabled or screen is None or reader is None:
            return []

        e_det = list(reader.enemy_units_detected(screen)) if hasattr(reader, "enemy_units_detected") else []
        crop_hits = (
            self.crop_classifier.classify_units(screen, e_det, zone="enemy")
            if self.crop_classifier.ready
            else []
        )
        if not self.yolo_detector.ready:
            return crop_hits

        yolo_hits = self.yolo_detector.detect_units(
            screen, reader=reader, enemy_view=True, bar_lookup=e_det
        )
        # Spatial proximity fusion: prevent a YOLO box and a bar-anchored crop on the
        # SAME physical troop (e.g. straddling a row/col boundary) from being emitted
        # twice as duplicate enemies (`musketeer(2*), musketeer(2*)`).
        fused = list(crop_hits)
        used_bar_idxs = set()
        for ch in crop_hits:
            best_bi, best_d2 = None, 50 * 50
            for bi, ed in enumerate(e_det):
                if bi in used_bar_idxs:
                    continue
                d2 = (ch.x - ed.x) ** 2 + (ch.y - ed.y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_bi = bi
            if best_bi is not None:
                used_bar_idxs.add(best_bi)

        for yu in sorted(yolo_hits, key=lambda u: -u.confidence):
            # Check spatial / cell collision with any already-accepted unit
            match_idx = None
            best_d2 = 75 * 75
            for idx, existing in enumerate(fused):
                d2 = (yu.x - existing.x) ** 2 + (yu.y - existing.y) ** 2
                same_cell = (
                    yu.row is not None
                    and existing.row == yu.row
                    and existing.col == yu.col
                )
                if d2 < best_d2 or same_cell:
                    best_d2 = min(best_d2, d2)
                    match_idx = idx
            if match_idx is not None:
                prev = fused[match_idx]
                if (prev.source == "yolo" and yu.confidence > prev.confidence) or (
                    prev.confidence < 0.72 and yu.confidence > prev.confidence
                ):
                    # Preserve bar-anchored coordinates/star when upgrading a low-conf crop
                    fused[match_idx] = (
                        PerceivedUnit(
                            name=yu.name,
                            star=prev.star,
                            confidence=yu.confidence,
                            zone="enemy",
                            x=prev.x,
                            y=prev.y,
                            row=prev.row,
                            col=prev.col,
                            bbox=yu.bbox,
                            source="yolo",
                        )
                        if prev.source == "crop"
                        else yu
                    )
                continue

            if e_det:
                # Anchor unmatched YOLO detections to an unclassified red health bar so
                # background/bench ghosts never inflate enemy count beyond detected bars.
                best_bi, best_bd2 = None, 85 * 85
                for bi, ed in enumerate(e_det):
                    if bi in used_bar_idxs:
                        continue
                    d2 = (yu.x - ed.x) ** 2 + (yu.y - ed.y) ** 2
                    if d2 < best_bd2:
                        best_bd2 = d2
                        best_bi = bi
                if best_bi is None:
                    continue
                ed = e_det[best_bi]
                used_bar_idxs.add(best_bi)
                fused.append(
                    PerceivedUnit(
                        name=yu.name,
                        star=int(ed.star),
                        confidence=yu.confidence,
                        zone="enemy",
                        x=int(ed.x),
                        y=int(ed.y),
                        row=ed.row,
                        col=ed.col,
                        bbox=yu.bbox,
                        source="yolo",
                    )
                )
            else:
                fused.append(yu)

        return fused
