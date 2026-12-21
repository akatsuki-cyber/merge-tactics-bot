"""
Zero-effort SIFT auto-labeled dataset collector for P3 (UnitCropClassifier + YOLOv8n/v11n).

During normal live matches (`--collect-dataset`), whenever SIFT confirms a
troop's exact identity via its unit info panel (on our board, bench, or enemy
board), we already hold:
  1. The clean pre-tap 900x1600 frame (no panel occlusion!)
  2. The unit's exact body center `(x, y)`
  3. The SIFT-verified Season 12 troop class name (`0..28`)

This module saves:
  - `dataset/crops/<troop>/<match>_R<r>_<zone>_<seq>.png` (96x96 RGB sprite crop)
  - `dataset/yolo/images/<frame_id>.jpg` + `dataset/yolo/labels/<frame_id>.txt`
  - `dataset/classes.json` & `dataset/yolo/data.yaml`

Zero manual bounding-box annotation required!
"""

import json
import logging
import os

import cv2
import numpy as np

from core.yolo_vision import CANONICAL_CLASSES, extract_unit_crop

logger = logging.getLogger(__name__)

DEFAULT_DATASET_DIR = "dataset"
YOLO_BOX_W_PX = 104.0
YOLO_BOX_H_PX = 122.0


class AutoDatasetCollector:
    """Collects SIFT-verified sprite crops and YOLO labels during live play."""

    def __init__(
        self,
        root_dir=DEFAULT_DATASET_DIR,
        crop_size=96,
        enabled=True,
        max_samples_per_match=80,
    ):
        self.root_dir = root_dir
        self.crop_size = int(crop_size)
        self.enabled = bool(enabled)
        self.max_samples_per_match = int(max_samples_per_match)
        self.class_to_id = {name: i for i, name in enumerate(CANONICAL_CLASSES)}
        self._seen_keys = set()
        self._match_counts = {}
        self._frame_labels = {}  # frame_id -> (image_path, label_path, set of label lines)
        self._seq = 0

        if self.enabled:
            self._ensure_layout()

    def _ensure_layout(self):
        os.makedirs(os.path.join(self.root_dir, "crops"), exist_ok=True)
        os.makedirs(os.path.join(self.root_dir, "yolo", "images"), exist_ok=True)
        os.makedirs(os.path.join(self.root_dir, "yolo", "labels"), exist_ok=True)
        classes_path = os.path.join(self.root_dir, "classes.json")
        if not os.path.isfile(classes_path):
            with open(classes_path, "w", encoding="utf-8") as f:
                json.dump(list(CANONICAL_CLASSES), f, indent=2)
        yaml_path = os.path.join(self.root_dir, "yolo", "data.yaml")
        if not os.path.isfile(yaml_path):
            self._write_yolo_yaml(yaml_path)

    @staticmethod
    def _write_yolo_yaml(yaml_path):
        lines = [
            "path: .",
            "train: images",
            "val: images",
            f"nc: {len(CANONICAL_CLASSES)}",
            "names:",
        ]
        for idx, name in enumerate(CANONICAL_CLASSES):
            lines.append(f"  {idx}: {name}")
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def record_unit(
        self,
        clean_screen,
        name,
        x,
        y,
        zone="board",
        match_id="live",
        round_num=1,
        pos_key=None,
        frame_key=None,
    ) -> bool:
        """Record one SIFT-verified troop crop + YOLO bounding box from `clean_screen`."""
        if not self.enabled or not isinstance(clean_screen, np.ndarray):
            return False
        if name not in self.class_to_id:
            return False
        if self._match_counts.get(match_id, 0) >= self.max_samples_per_match:
            return False

        pkey = pos_key if pos_key is not None else (int(x) // 20, int(y) // 20)
        dedup_key = (match_id, int(round_num), zone, pkey, name)
        if dedup_key in self._seen_keys:
            return False
        self._seen_keys.add(dedup_key)

        crop = extract_unit_crop(clean_screen, x, y, size=self.crop_size)
        if crop is None:
            return False

        self._seq += 1
        crop_dir = os.path.join(self.root_dir, "crops", name)
        os.makedirs(crop_dir, exist_ok=True)
        crop_path = os.path.join(
            crop_dir, f"{match_id}_R{int(round_num)}_{zone}_{self._seq:04d}.png"
        )
        cv2.imwrite(crop_path, crop)

        # Also emit full-frame YOLO annotation (accumulating labels sharing `frame_key`)
        h, w = clean_screen.shape[:2]
        fid = frame_key or f"{match_id}_R{int(round_num)}_{zone}"
        img_path = os.path.join(self.root_dir, "yolo", "images", f"{fid}.jpg")
        lbl_path = os.path.join(self.root_dir, "yolo", "labels", f"{fid}.txt")
        if fid not in self._frame_labels:
            cv2.imwrite(img_path, clean_screen, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            self._frame_labels[fid] = (img_path, lbl_path, set())

        sx, sy = w / 900.0, h / 1600.0
        cx_px = float(x) * sx if w != 900 else float(x)
        cy_px = (float(y) - 16.0) * sy if h != 1600 else (float(y) - 16.0)
        xc = max(0.01, min(0.99, cx_px / float(w)))
        yc = max(0.01, min(0.99, cy_px / float(h)))
        bw = min(0.40, (YOLO_BOX_W_PX * sx) / float(w))
        bh = min(0.40, (YOLO_BOX_H_PX * sy) / float(h))
        cid = self.class_to_id[name]
        lbl_line = f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        self._frame_labels[fid][2].add(lbl_line)
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(self._frame_labels[fid][2])) + "\n")

        self._match_counts[match_id] = self._match_counts.get(match_id, 0) + 1
        return True

    def stats(self):
        """Return dataset summary: total crops, YOLO frames, and per-class counts."""
        crops_root = os.path.join(self.root_dir, "crops")
        per_class = {}
        if os.path.isdir(crops_root):
            for name in CANONICAL_CLASSES:
                cdir = os.path.join(crops_root, name)
                if os.path.isdir(cdir):
                    cnt = sum(
                        1 for f in os.listdir(cdir) if f.lower().endswith((".png", ".jpg"))
                    )
                    if cnt > 0:
                        per_class[name] = cnt
        yolo_img_dir = os.path.join(self.root_dir, "yolo", "images")
        yolo_frames = (
            sum(1 for f in os.listdir(yolo_img_dir) if f.lower().endswith((".png", ".jpg")))
            if os.path.isdir(yolo_img_dir)
            else 0
        )
        return {
            "total_crops": sum(per_class.values()),
            "classes_covered": len(per_class),
            "classes_total": len(CANONICAL_CLASSES),
            "yolo_frames": yolo_frames,
            "per_class": per_class,
        }
