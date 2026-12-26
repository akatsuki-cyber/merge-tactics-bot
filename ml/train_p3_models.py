"""
P3 Training, Export & ONNX CPU Benchmark Tooling for Merge Tactics Bot.

Usage:
    python ml/train_p3_models.py --mode status
    python ml/train_p3_models.py --mode crop --epochs 35
    python ml/train_p3_models.py --mode yolo --weights yolo11n.pt --epochs 80
    python ml/train_p3_models.py --mode colab-bundle
    python ml/train_p3_models.py --mode bench
"""

import argparse
import json
import os
import random
import sys
import time
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.board_layout import BENCH_CELLS, PLAYER_HEX_ROWS
from core.dataset_collector import AutoDatasetCollector, DEFAULT_DATASET_DIR
from core.yolo_vision import (
    CANONICAL_CLASSES,
    DEFAULT_CLASSES_JSON,
    DEFAULT_CROP_CLASSES_JSON,
    DEFAULT_CROP_MODEL,
    DEFAULT_MODELS_DIR,
    DEFAULT_YOLO_MODEL,
    OOD_CLASS_NAMES,
    UnitCropClassifier,
    YoloBoardDetector,
    extract_unit_crop,
)

OOD_BG_CLASS = "_background"
CROP_CLASSES_30 = tuple(CANONICAL_CLASSES) + (OOD_BG_CLASS,)


def cmd_status(dataset_dir):
    collector = AutoDatasetCollector(root_dir=dataset_dir, enabled=False)
    st = collector.stats()
    print("=" * 72)
    print(f"P3 DATASET STATUS ({os.path.abspath(dataset_dir)})")
    print("=" * 72)
    print(
        f"  Sprite crops (96x96) : {st['total_crops']} across "
        f"{st['classes_covered']}/{st['classes_total']} Season 12 classes"
    )
    print(f"  YOLO full frames     : {st['yolo_frames']}")
    missing = [c for c in CANONICAL_CLASSES if c not in st["per_class"]]
    if st["per_class"]:
        top = sorted(st["per_class"].items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        print("  Top classes          :", ", ".join(f"{k}:{v}" for k, v in top))
    if missing:
        print(f"  Missing ({len(missing):2d})         :", ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else ""))
    print("-" * 72)
    print("  Recommended minimums:")
    print("    - UnitCropClassifier ONNX : >= 15 crops/class (~400+ total) -> trains in ~60s")
    print("    - YOLOv8n/v11n ONNX       : >= 250 annotated frames -> trains in ~3 min on Colab T4")
    print("=" * 72)


def _infer_zone_from_filename(fname):
    low = fname.lower()
    if "_board_" in low:
        return "board"
    if "_enemy_" in low:
        return "enemy"
    if "_bench_" in low:
        return "bench"
    return "other"


def _extract_group_id(fname):
    base = os.path.splitext(os.path.basename(fname))[0]
    if "_R" in base:
        return base.split("_R", 1)[0]
    parts = base.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else base


def _harvest_yolo_and_ood_crops(dataset_dir, max_ood=340):
    """Extract ALL board/enemy/bench crops from `dataset/yolo/` + real empty `_background` crops.

    Unlocks hundreds of SIFT-verified board crops stored in `dataset/yolo/labels/`
    that were not duplicated in `dataset/crops/`, plus real empty hex/bench OOD
    negatives so `UnitCropClassifier` rejects empty tiles cleanly.
    """
    cache_dir = os.path.join(dataset_dir, "crops_3zone_cache")
    manifest = os.path.join(cache_dir, "manifest.json")
    if os.path.isfile(manifest):
        try:
            with open(manifest, encoding="utf-8") as f:
                data = json.load(f)
            if data and len(data.get("items", [])) >= 100:
                return data["items"]
        except Exception:
            pass

    img_dir = os.path.join(dataset_dir, "yolo", "images")
    lbl_dir = os.path.join(dataset_dir, "yolo", "labels")
    if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
        return []

    os.makedirs(cache_dir, exist_ok=True)
    items = []
    ood_count = 0
    seq = 0
    rng = random.Random(123)

    for lbl_name in sorted(os.listdir(lbl_dir)):
        if not lbl_name.endswith(".txt"):
            continue
        stem = os.path.splitext(lbl_name)[0]
        img_path = os.path.join(img_dir, stem + ".jpg")
        if not os.path.isfile(img_path):
            img_path = os.path.join(img_dir, stem + ".png")
        if not os.path.isfile(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        gid = _extract_group_id(stem)

        pts_occupied = []
        with open(os.path.join(lbl_dir, lbl_name), encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            if not (0 <= cid < len(CANONICAL_CLASSES)):
                continue
            xc = float(parts[1]) * 900.0
            yc_box = float(parts[2]) * 1600.0
            # Reverse AutoDatasetCollector's `cy_px = y - 16.0` for exact live alignment!
            ux, uy = xc, yc_box + 16.0
            pts_occupied.append((ux, uy))
            zone = "enemy" if yc_box < 820.0 else ("board" if yc_box < 1230.0 else "bench")
            crop = extract_unit_crop(img, ux, uy, size=96)
            if crop is None:
                continue
            seq += 1
            cls_name = CANONICAL_CLASSES[cid]
            cdir = os.path.join(cache_dir, cls_name)
            os.makedirs(cdir, exist_ok=True)
            out_p = os.path.join(cdir, f"{stem}_{zone}_{seq:05d}.png")
            cv2.imwrite(out_p, crop)
            items.append({"path": out_p, "label": cls_name, "zone": zone, "group": gid})

        # Sample 1-2 truly empty arena grass hexes (no label within 85px and green grass) for OOD
        if ood_count < max_ood and h == 1600 and w == 900:
            cand_hexes = [(hx, hy) for row in PLAYER_HEX_ROWS for (hx, hy) in row]
            rng.shuffle(cand_hexes)
            for hx, hy in cand_hexes:
                if ood_count >= max_ood:
                    break
                if any(abs(hx - ox) < 85 and abs(hy - oy) < 85 for ox, oy in pts_occupied):
                    continue
                patch = img[max(0, hy - 28) : min(h, hy + 28), max(0, hx - 28) : min(w, hx + 28)]
                if patch.size == 0:
                    continue
                hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                grass = cv2.inRange(hsv_p, (30, 80, 90), (65, 255, 255))
                if float((grass > 0).mean()) < 0.85:
                    continue
                crop = extract_unit_crop(img, hx, hy, size=96)
                if crop is None:
                    continue
                seq += 1
                ood_count += 1
                cdir = os.path.join(cache_dir, OOD_BG_CLASS)
                os.makedirs(cdir, exist_ok=True)
                out_p = os.path.join(cdir, f"{stem}_ood_{seq:05d}.png")
                cv2.imwrite(out_p, crop)
                items.append({"path": out_p, "label": OOD_BG_CLASS, "zone": "ood", "group": gid})
                break

    with open(manifest, "w", encoding="utf-8") as f:
        json.dump({"items": items}, f, indent=2)
    return items


def _eval_onnx_on_samples(clf, samples, classes_list):
    """Evaluate a `UnitCropClassifier` on `[(path, cid, zone)]` per-zone."""
    import collections

    per_zone = collections.defaultdict(lambda: [0, 0, 0, 0])  # [n, top1_ok, hi_ok, hi_tot]
    for path, cid, zone in samples:
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (clf.input_size, clf.input_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        batch = np.transpose(rgb, (2, 0, 1))[None, ...]
        logits = clf.runner.run(batch)[0]
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        top2 = np.argpartition(probs, -2)[-2:]
        top2 = top2[np.argsort(-probs[top2])]
        bi, si = int(top2[0]), int(top2[1])
        bp, sp = float(probs[bi]), float(probs[si])
        pred_name = clf.classes[bi] if bi < len(clf.classes) else "_unknown"
        true_name = classes_list[cid]
        accepted = (bp >= clf.min_conf and (bp - sp) >= clf.min_margin and pred_name not in OOD_CLASS_NAMES)
        per_zone[zone][0] += 1
        if true_name == OOD_BG_CLASS:
            # For OOD empty tiles, success means NOT accepting a troop hallucination!
            if not accepted:
                per_zone[zone][1] += 1
        else:
            if pred_name == true_name:
                per_zone[zone][1] += 1
            if accepted:
                per_zone[zone][3] += 1
                if pred_name == true_name:
                    per_zone[zone][2] += 1
    return dict(per_zone)


def cmd_train_crop(dataset_dir, epochs=40, batch_size=48, lr=1.2e-3, include_yolo=True):
    """Train a 3-zone balanced depthwise-separable CNN with OOD rejection & promotion gate."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    except ImportError:
        print("[ERROR] PyTorch is required for `--mode crop`.")
        print("        Either install `torch` locally or run `--mode colab-bundle` for free Colab T4!")
        return 1

    crops_root = os.path.join(dataset_dir, "crops")
    class_to_id = {c: i for i, c in enumerate(CROP_CLASSES_30)}
    samples = []  # (path, cid, zone, group)

    for name in CANONICAL_CLASSES:
        cid = class_to_id[name]
        cdir = os.path.join(crops_root, name)
        if not os.path.isdir(cdir):
            continue
        for fname in sorted(os.listdir(cdir)):
            if fname.lower().endswith((".png", ".jpg")):
                samples.append(
                    (
                        os.path.join(cdir, fname),
                        cid,
                        _infer_zone_from_filename(fname),
                        _extract_group_id(fname),
                    )
                )

    if include_yolo:
        extra = _harvest_yolo_and_ood_crops(dataset_dir)
        for it in extra:
            if it["label"] in class_to_id:
                samples.append((it["path"], class_to_id[it["label"]], it["zone"], it["group"]))

    if len(samples) < 40:
        print(f"[ERROR] Only {len(samples)} crops found in {crops_root}. Collect more with `--collect-dataset`!")
        return 1

    # Match-group stratified split (82/18) so identical-match frames NEVER leak across train/val,
    # while ensuring rare classes with >=2 samples appear in val too.
    groups = sorted({g for _, _, _, g in samples})
    rng = random.Random(42)
    rng.shuffle(groups)
    n_val_g = max(1, int(round(len(groups) * 0.18)))
    val_groups = set(groups[:n_val_g])

    train_samples = [(p, c, z) for p, c, z, g in samples if g not in val_groups]
    val_samples = [(p, c, z) for p, c, z, g in samples if g in val_groups]

    import collections
    z_tr = collections.Counter(z for _, _, z in train_samples)
    z_va = collections.Counter(z for _, _, z in val_samples)
    print(
        f"[P3] 3-zone dataset split: {len(train_samples)} train {dict(z_tr)} / "
        f"{len(val_samples)} held-out val {dict(z_va)} ({len(groups) - n_val_g}/{n_val_g} match groups)"
    )

    # Zone-balanced + class-balanced sample weights so board & enemy crops are never drowned by bench!
    zone_target = {"board": 0.42, "enemy": 0.18, "bench": 0.30, "ood": 0.10, "other": 0.05}
    cls_counts = np.zeros(len(CROP_CLASSES_30), dtype=np.float32)
    for _, cid, _ in train_samples:
        cls_counts[cid] += 1.0
    sample_weights = []
    for _, cid, z in train_samples:
        zw = zone_target.get(z, 0.10) / max(1, z_tr[z])
        cw = 1.0 / np.sqrt(max(1.0, float(cls_counts[cid])))
        sample_weights.append(zw * cw)

    # Pre-create peripheral border mask for wood/grass background randomization
    border_mask = np.zeros((96, 96), dtype=np.float32)
    border_mask[:16, :] = 1.0
    border_mask[-16:, :] = 1.0
    border_mask[:, :16] = 1.0
    border_mask[:, -16:] = 1.0
    border_mask = cv2.GaussianBlur(border_mask, (15, 15), 0)[..., None]

    # Preload 96x96 uint8 crops into RAM (~27 KB each -> ~80 MB total, 10x faster epochs!)
    train_mem = []
    for p, c, z in train_samples:
        im = cv2.imread(p)
        if im is not None:
            train_mem.append((cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA), c, z))
    val_mem = []
    for p, c, z in val_samples:
        im = cv2.imread(p)
        if im is not None:
            val_mem.append((cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA), c, z))

    class _CropDS(Dataset):
        def __init__(self, items, augment=False):
            self.items = items
            self.augment = augment

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            img, cid, zone = self.items[idx]
            img = img.copy()
            if self.augment:
                if random.random() < 0.5:
                    img = cv2.flip(img, 1)
                # Domain randomization: blend peripheral background toward grass green or bench wood
                # so the CNN learns pure troop morphology instead of memorizing background color!
                if zone != "ood" and random.random() < 0.45:
                    if random.random() < 0.65:
                        # Arena grass green (BGR)
                        bg_col = np.array(
                            [random.uniform(35, 80), random.uniform(135, 195), random.uniform(75, 130)],
                            dtype=np.float32,
                        )
                    else:
                        # Wooden bench brown (BGR)
                        bg_col = np.array(
                            [random.uniform(45, 95), random.uniform(100, 150), random.uniform(135, 185)],
                            dtype=np.float32,
                        )
                    mix = random.uniform(0.35, 0.72) * border_mask
                    img = np.clip(img.astype(np.float32) * (1.0 - mix) + bg_col * mix, 0, 255).astype(np.uint8)
                alpha = random.uniform(0.82, 1.18)
                beta = random.uniform(-14, 14)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                # Shift + mild scale simulates hex-center vs health-bar alignment variance!
                scale = random.uniform(0.88, 1.12)
                dx, dy = random.randint(-8, 8), random.randint(-8, 8)
                M = cv2.getRotationMatrix2D((48.0, 48.0), random.uniform(-6.0, 6.0), scale)
                M[0, 2] += dx
                M[1, 2] += dy
                img = cv2.warpAffine(img, M, (96, 96), borderMode=cv2.BORDER_REFLECT_101)
                if random.random() < 0.20:
                    img = cv2.GaussianBlur(img, (3, 3), 0)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1)))
            return tensor, cid

    class _FastUnitNet(nn.Module):
        """Compact ~240k-param depthwise-separable ConvNet (< 4 ms / batch of 10 on CPU)."""

        def __init__(self, num_classes):
            super().__init__()

            def dw_block(c_in, c_out, stride=2):
                return nn.Sequential(
                    nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
                    nn.BatchNorm2d(c_in),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(c_in, c_out, 1, bias=False),
                    nn.BatchNorm2d(c_out),
                    nn.ReLU(inplace=True),
                )

            self.features = nn.Sequential(
                nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                dw_block(24, 48, stride=2),
                dw_block(48, 96, stride=2),
                dw_block(96, 160, stride=2),
                dw_block(160, 224, stride=2),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.22), nn.Linear(224, num_classes))

        def forward(self, x):
            return self.head(self.features(x))

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _FastUnitNet(len(CROP_CLASSES_30)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights[: len(train_mem)]),
        num_samples=max(len(train_mem), 2400),
        replacement=True,
    )
    train_dl = DataLoader(_CropDS(train_mem, augment=True), batch_size=batch_size, sampler=sampler)
    val_dl = DataLoader(_CropDS(val_mem, augment=False), batch_size=batch_size, shuffle=False)
    val_zones = [z for _, _, z in val_mem]

    best_score = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        all_preds, all_confs, all_y = [], [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device)
                probs = torch.softmax(model(xb), dim=1)
                confs, preds = probs.max(dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_confs.extend(confs.cpu().tolist())
                all_y.extend(yb.tolist())
        z_ok = collections.Counter()
        z_tot = collections.Counter()
        for pr, yt, zn in zip(all_preds, all_y, val_zones):
            z_tot[zn] += 1
            if pr == yt:
                z_ok[zn] += 1
        acc_board = z_ok["board"] / max(1, z_tot["board"])
        acc_bench = z_ok["bench"] / max(1, z_tot["bench"])
        acc_enemy = z_ok["enemy"] / max(1, z_tot["enemy"]) if z_tot["enemy"] else acc_board
        acc_ood = z_ok["ood"] / max(1, z_tot["ood"]) if z_tot["ood"] else 1.0
        # Balanced multi-zone objective heavily weighting live board recognition!
        bal_score = 0.45 * acc_board + 0.25 * acc_bench + 0.15 * acc_enemy + 0.15 * acc_ood
        if bal_score >= best_score:
            best_score = bal_score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs:
            print(
                f"  epoch {ep:2d}/{epochs} | board={100*acc_board:5.1f}% | "
                f"bench={100*acc_bench:5.1f}% | enemy={100*acc_enemy:5.1f}% | "
                f"ood={100*acc_ood:5.1f}% | bal={100*bal_score:5.1f}%"
            )

    os.makedirs(DEFAULT_MODELS_DIR, exist_ok=True)
    cand_model = os.path.join(DEFAULT_MODELS_DIR, "unit_crop_clf_cand.onnx")
    cand_classes = os.path.join(DEFAULT_MODELS_DIR, "crop_classes_cand.json")
    model.load_state_dict(best_state)
    model.to("cpu").eval()
    dummy = torch.randn(1, 3, 96, 96)
    export_kwargs = dict(
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=12,
    )
    try:
        torch.onnx.export(model, dummy, cand_model, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, cand_model, **export_kwargs)
    with open(cand_classes, "w", encoding="utf-8") as f:
        json.dump(list(CROP_CLASSES_30), f, indent=2)

    # Strict held-out A/B gate against existing production model (never regress!)
    cand_clf = UnitCropClassifier(model_path=cand_model, classes_path=cand_classes)
    cand_eval = _eval_onnx_on_samples(cand_clf, val_samples, CROP_CLASSES_30)
    print(f"[P3-GATE] Candidate held-out eval: {cand_eval}")

    promote = True
    if os.path.isfile(DEFAULT_CROP_MODEL):
        old_clf = UnitCropClassifier(model_path=DEFAULT_CROP_MODEL)
        old_eval = _eval_onnx_on_samples(old_clf, val_samples, CROP_CLASSES_30)
        print(f"[P3-GATE] Existing  held-out eval: {old_eval}")
        old_b = old_eval.get("board", [1, 0])[1] / max(1, old_eval.get("board", [1, 0])[0])
        new_b = cand_eval.get("board", [1, 0])[1] / max(1, cand_eval.get("board", [1, 0])[0])
        old_bn = old_eval.get("bench", [1, 0])[1] / max(1, old_eval.get("bench", [1, 0])[0])
        new_bn = cand_eval.get("bench", [1, 0])[1] / max(1, cand_eval.get("bench", [1, 0])[0])
        old_ood = old_eval.get("ood", [1, 0])[1] / max(1, old_eval.get("ood", [1, 0])[0])
        new_ood = cand_eval.get("ood", [1, 0])[1] / max(1, cand_eval.get("ood", [1, 0])[0])
        print(
            f"[P3-GATE] Delta board: {100*old_b:.1f}%->{100*new_b:.1f}% | "
            f"bench: {100*old_bn:.1f}%->{100*new_bn:.1f}% | "
            f"ood_rej: {100*old_ood:.1f}%->{100*new_ood:.1f}%"
        )
        # Promote only if board improves (or ties with better OOD) and bench doesn't drop > 3%
        promote = (new_b >= old_b - 0.005) and (new_bn >= old_bn - 0.035) and (
            (new_b > old_b) or (new_ood > old_ood + 0.05)
        )

    if promote:
        import shutil
        shutil.move(cand_model, DEFAULT_CROP_MODEL)
        shutil.move(cand_classes, DEFAULT_CROP_CLASSES_JSON)
        # Keep `models/classes.json` cleanly at 29 canonical classes for board_yolo.onnx
        if not os.path.isfile(DEFAULT_CLASSES_JSON):
            with open(DEFAULT_CLASSES_JSON, "w", encoding="utf-8") as f:
                json.dump(list(CANONICAL_CLASSES), f, indent=2)
        print(f"[OK] Promoted 3-zone balanced {DEFAULT_CROP_MODEL} + {DEFAULT_CROP_CLASSES_JSON}")
    else:
        print(f"[KEEP] Existing {DEFAULT_CROP_MODEL} retained; candidate kept at {cand_model} for inspection.")
    return 0


def cmd_train_yolo(dataset_dir, weights="yolo11n.pt", epochs=80, imgsz=640):
    """Fine-tune YOLOv8n/v11n via `ultralytics` and export `models/board_yolo.onnx`."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] `ultralytics` is not installed locally.")
        print("        Run `--mode colab-bundle` to train YOLOv11n in 3 minutes on free Colab T4 GPU!")
        return 1

    yaml_path = os.path.join(os.path.abspath(dataset_dir), "yolo", "data.yaml")
    if not os.path.isfile(yaml_path):
        print(f"[ERROR] Missing {yaml_path}. Collect live frames first with `--collect-dataset`.")
        return 1

    # Ultralytics resolves `path: .` against CWD instead of `data.yaml`'s folder:
    # write a resolved copy pointing explicitly to the absolute `dataset/yolo` dir.
    yolo_root = os.path.dirname(yaml_path)
    with open(yaml_path, encoding="utf-8") as f:
        raw_yaml = f.read()
    resolved_lines = []
    for ln in raw_yaml.splitlines():
        if ln.strip().startswith("path:"):
            resolved_lines.append(f"path: {yolo_root.replace(os.sep, '/')}")
        else:
            resolved_lines.append(ln)
    resolved_yaml = os.path.join(yolo_root, "_resolved_data.yaml")
    with open(resolved_yaml, "w", encoding="utf-8") as f:
        f.write("\n".join(resolved_lines) + "\n")

    import torch

    is_cuda = torch.cuda.is_available()
    model = YOLO(weights)
    model.train(
        data=resolved_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=16 if is_cuda else 8,
        workers=2 if is_cuda else 0,
        patience=15,
        project=os.path.abspath(os.path.join("ml", "runs")),
        name="p3_board",
        exist_ok=True,
    )
    try:
        onnx_out = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=True)
    except Exception:
        onnx_out = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=False)
    os.makedirs(DEFAULT_MODELS_DIR, exist_ok=True)
    import shutil

    shutil.copy2(onnx_out, DEFAULT_YOLO_MODEL)
    with open(DEFAULT_CLASSES_JSON, "w", encoding="utf-8") as f:
        json.dump(list(CANONICAL_CLASSES), f, indent=2)
    print(f"[OK] Exported {DEFAULT_YOLO_MODEL}")
    return 0


def cmd_colab_bundle(dataset_dir):
    """Package dataset + training script + Colab notebook for free T4 GPU training."""
    os.makedirs("ml", exist_ok=True)
    nb_path = os.path.join("ml", "colab_train_p3.ipynb")
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"name": "Merge Tactics P3 — Train CropClassifier + YOLO11n ONNX"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Merge Tactics Bot — P3 ONNX Training (Colab T4 GPU)\n",
                    "1. Upload `p3_colab_bundle.zip` in the left Files pane.\n",
                    "2. Run all cells (~2-4 minutes on free T4 GPU).\n",
                    "3. Download `unit_crop_clf.onnx`, `board_yolo.onnx`, and `classes.json` into `merge-tactics-bot/models/`.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip -q install ultralytics onnx onnxslim\n",
                    "!unzip -oq p3_colab_bundle.zip -d /content/p3\n",
                    "%cd /content/p3\n",
                    "!python ml/train_p3_models.py --mode status\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. Train fast 96x96 UnitCropClassifier ONNX (< 6 ms CPU)\n",
                    "!python ml/train_p3_models.py --mode crop --epochs 40\n",
                    "# 2. Train full-frame YOLO11n ONNX (when >= 150 frames collected)\n",
                    "!python ml/train_p3_models.py --mode yolo --weights yolo11n.pt --epochs 80 --imgsz 640\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from google.colab import files\n",
                    "import os\n",
                    "for p in ('models/unit_crop_clf.onnx', 'models/board_yolo.onnx', 'models/classes.json'):\n",
                    "    if os.path.isfile(p):\n",
                    "        files.download(p)\n",
                ],
            },
        ],
    }
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)

    zip_path = os.path.join("ml", "p3_colab_bundle.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (
            "ml/train_p3_models.py",
            "core/yolo_vision.py",
            "core/dataset_collector.py",
            "config/unit_costs.py",
            "config/board_layout.py",
        ):
            zf.write(rel.replace("/", os.sep), rel)
        if os.path.isdir(dataset_dir):
            for dirpath, _, filenames in os.walk(dataset_dir):
                for fn in filenames:
                    full = os.path.join(dirpath, fn)
                    arc = os.path.relpath(full, ".").replace("\\", "/")
                    zf.write(full, arc)
    print(f"[OK] Generated {nb_path} and {zip_path}")
    return 0


def cmd_bench():
    """Benchmark loaded ONNX models on local CPU."""
    dummy_screen = np.random.randint(0, 255, (1600, 900, 3), dtype=np.uint8)
    clf = UnitCropClassifier()
    det = YoloBoardDetector()
    if not clf.ready and not det.ready:
        print("[INFO] No ONNX weights found in `models/` yet.")
        print("       Run with `--collect-dataset` during live matches, then `--mode crop` or `--mode colab-bundle`.")
        return 0
    if clf.ready:
        batch = np.random.rand(10, 3, clf.input_size, clf.input_size).astype(np.float32)
        for _ in range(5):
            clf.runner.run(batch)
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            clf.runner.run(batch)
            times.append((time.perf_counter() - t0) * 1000.0)
        print(
            f"[BENCH] UnitCropClassifier (batch=10, {clf.runner.backend}): "
            f"mean={np.mean(times):.2f} ms | p95={np.percentile(times, 95):.2f} ms"
        )
    if det.ready:
        for _ in range(3):
            det.detect_raw(dummy_screen)
        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            det.detect_raw(dummy_screen)
            times.append((time.perf_counter() - t0) * 1000.0)
        print(
            f"[BENCH] YoloBoardDetector (640x640, {det.runner.backend}): "
            f"mean={np.mean(times):.2f} ms | p95={np.percentile(times, 95):.2f} ms"
        )
    return 0


def main():
    parser = argparse.ArgumentParser(description="P3 ONNX Vision training & benchmark CLI")
    parser.add_argument(
        "--mode",
        choices=("status", "crop", "yolo", "colab-bundle", "bench"),
        default="status",
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if args.mode == "status":
        cmd_status(args.dataset)
    elif args.mode == "crop":
        sys.exit(cmd_train_crop(args.dataset, epochs=args.epochs, batch_size=args.batch_size))
    elif args.mode == "yolo":
        sys.exit(cmd_train_yolo(args.dataset, weights=args.weights, epochs=args.epochs, imgsz=args.imgsz))
    elif args.mode == "colab-bundle":
        sys.exit(cmd_colab_bundle(args.dataset))
    elif args.mode == "bench":
        sys.exit(cmd_bench())


if __name__ == "__main__":
    main()
