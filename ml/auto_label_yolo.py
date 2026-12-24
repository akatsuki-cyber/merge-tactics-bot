"""
Densify & clean `dataset/yolo/` labels using the high-precision UnitCropClassifier ONNX
and build a leak-free match-grouped 85/15 train/val split (`train.txt` / `val.txt`).

Why: SIFT auto-collection only taps 1-3 troops per frame (~2.7 boxes/frame), leaving
the remaining troops unlabeled (which hurts YOLO recall). Running our 98.1%-precision
`models/unit_crop_clf.onnx` across all 305 full frames fills in every visible friendly
and enemy troop while fixing stale-bench SIFT labels (conf >= 0.90 disagreement).
"""

import glob
import os
import random
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.board_state import BoardReader
from core.image_processing import ImageProcessor
from core.yolo_vision import CANONICAL_CLASSES

CLASS_TO_ID = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}


def _iou(b1, b2):
    """IoU between two normalized (cx, cy, w, h) boxes."""
    x1a, y1a = b1[0] - b1[2] / 2.0, b1[1] - b1[3] / 2.0
    x2a, y2a = b1[0] + b1[2] / 2.0, b1[1] + b1[3] / 2.0
    x1b, y1b = b2[0] - b2[2] / 2.0, b2[1] - b2[3] / 2.0
    x2b, y2b = b2[0] + b2[2] / 2.0, b2[1] + b2[3] / 2.0
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / max(1e-9, union)


def densify_yolo_dataset(
    dataset_dir=os.path.join(ROOT, "dataset", "yolo"),
    add_conf=0.75,
    fix_conf=0.90,
):
    ip = ImageProcessor()
    reader = BoardReader(ip)
    if not reader.perception.enabled:
        raise RuntimeError("UnitCropClassifier ONNX is not ready in models/")

    img_dir = os.path.join(dataset_dir, "images")
    lbl_dir = os.path.join(dataset_dir, "labels")
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if not imgs:
        raise RuntimeError(f"No .jpg images in {img_dir}")

    boxes_before = 0
    boxes_after = 0
    added_boxes = 0
    fixed_boxes = 0
    covered_classes = set()

    for img_path in imgs:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        existing = []
        if os.path.isfile(lbl_path):
            with open(lbl_path, encoding="utf-8") as f:
                for ln in f:
                    parts = ln.strip().split()
                    if len(parts) == 5:
                        cid = int(parts[0])
                        bx = [float(p) for p in parts[1:]]
                        existing.append([cid, bx])
        boxes_before += len(existing)

        # Detect all visible friendly + enemy troops with 98.1%-precision ONNX
        is_enemy_frame = "_enemy_" in stem
        perceived = []
        if is_enemy_frame:
            perceived.extend(reader.perception.perceive_enemy(img, reader))
        else:
            own = reader.perception.perceive_own(img, reader)
            perceived.extend(own.get("board", ()))
            perceived.extend(own.get("bench", ()))

        for pu in perceived:
            cid = CLASS_TO_ID.get(pu.name)
            if cid is None:
                continue
            cx = max(0.0, min(1.0, float(pu.x) / float(w)))
            cy = max(0.0, min(1.0, float(pu.y - 16.0) / float(h)))
            bw = min(1.0, 108.0 / float(w))
            bh = min(1.0, 108.0 / float(h))
            cand_box = [cx, cy, bw, bh]

            # Match against existing boxes
            best_i, best_iou = -1, 0.0
            for i, (_, ex_box) in enumerate(existing):
                ov = _iou(cand_box, ex_box)
                if ov > best_iou:
                    best_iou = ov
                    best_i = i

            if best_i >= 0 and best_iou >= 0.35:
                # Correct stale-bench SIFT label if ONNX disagrees with very high confidence
                if existing[best_i][0] != cid and pu.confidence >= fix_conf:
                    existing[best_i][0] = cid
                    fixed_boxes += 1
            elif pu.confidence >= add_conf:
                existing.append([cid, cand_box])
                added_boxes += 1

        with open(lbl_path, "w", encoding="utf-8") as f:
            for cid, bx in existing:
                covered_classes.add(cid)
                f.write(f"{cid} {bx[0]:.6f} {bx[1]:.6f} {bx[2]:.6f} {bx[3]:.6f}\n")
        boxes_after += len(existing)

    # Leak-free match-grouped 85/15 split (`YYYYMMDD_HHMMSS_hash` prefix)
    by_match = {}
    for img_path in imgs:
        bn = os.path.basename(img_path)
        parts = bn.split("_")
        mid = "_".join(parts[:3]) if len(parts) >= 3 else bn
        by_match.setdefault(mid, []).append(f"./images/{bn}")

    mids = sorted(by_match.keys())
    rng = random.Random(42)
    rng.shuffle(mids)
    n_val_m = max(1, int(round(len(mids) * 0.15)))
    val_mids = set(mids[:n_val_m])

    train_list, val_list = [], []
    for mid in sorted(by_match.keys()):
        target = val_list if mid in val_mids else train_list
        target.extend(sorted(by_match[mid]))

    with open(os.path.join(dataset_dir, "train.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(train_list) + "\n")
    with open(os.path.join(dataset_dir, "val.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(val_list) + "\n")

    yaml_lines = [
        "path: .",
        "train: train.txt",
        "val: val.txt",
        f"nc: {len(CANONICAL_CLASSES)}",
        "names:",
    ]
    for i, name in enumerate(CANONICAL_CLASSES):
        yaml_lines.append(f"  {i}: {name}")
    with open(os.path.join(dataset_dir, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(yaml_lines) + "\n")

    print(
        f"[YOLO-PREP] {len(imgs)} frames ({len(train_list)} train / {len(val_list)} val across "
        f"{len(mids)} matches) | boxes: {boxes_before} -> {boxes_after} "
        f"(+{added_boxes} pseudo-labeled, {fixed_boxes} stale SIFT fixed) | "
        f"avg {boxes_after / len(imgs):.2f} boxes/frame | classes={len(covered_classes)}/29"
    )


if __name__ == "__main__":
    densify_yolo_dataset()
