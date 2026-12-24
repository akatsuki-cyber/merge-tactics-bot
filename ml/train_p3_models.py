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

from core.dataset_collector import AutoDatasetCollector, DEFAULT_DATASET_DIR
from core.yolo_vision import (
    CANONICAL_CLASSES,
    DEFAULT_CLASSES_JSON,
    DEFAULT_CROP_MODEL,
    DEFAULT_MODELS_DIR,
    DEFAULT_YOLO_MODEL,
    UnitCropClassifier,
    YoloBoardDetector,
)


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


def cmd_train_crop(dataset_dir, epochs=35, batch_size=32, lr=1e-3):
    """Train a compact depthwise-separable CNN on `dataset/crops/` and export ONNX."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError:
        print("[ERROR] PyTorch is required for `--mode crop`.")
        print("        Either install `torch` locally or run `--mode colab-bundle` for free Colab T4!")
        return 1

    crops_root = os.path.join(dataset_dir, "crops")
    samples = []
    class_to_id = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    for name, cid in class_to_id.items():
        cdir = os.path.join(crops_root, name)
        if not os.path.isdir(cdir):
            continue
        for fname in sorted(os.listdir(cdir)):
            if fname.lower().endswith((".png", ".jpg")):
                samples.append((os.path.join(cdir, fname), cid))

    if len(samples) < 40:
        print(f"[ERROR] Only {len(samples)} crops found in {crops_root}. Collect more with `--collect-dataset`!")
        return 1

    # Stratified per-class split (85/15) so every class with >=2 crops is
    # guaranteed to appear in both train and validation!
    by_cls = {}
    for item in samples:
        by_cls.setdefault(item[1], []).append(item)
    rng = random.Random(42)
    train_samples, val_samples = [], []
    for cid, items in sorted(by_cls.items()):
        rng.shuffle(items)
        if len(items) == 1:
            train_samples.extend(items)
        else:
            n_val = max(1, int(round(len(items) * 0.15)))
            val_samples.extend(items[:n_val])
            train_samples.extend(items[n_val:])
    rng.shuffle(train_samples)
    print(
        f"[P3] Dataset split: {len(train_samples)} train / {len(val_samples)} val "
        f"across {len(by_cls)}/{len(CANONICAL_CLASSES)} classes"
    )

    # Capped inverse-sqrt class weights to handle 5..73 crop imbalance cleanly
    cls_counts = np.zeros(len(CANONICAL_CLASSES), dtype=np.float32)
    for _, cid in train_samples:
        cls_counts[cid] += 1.0
    weights_np = np.ones(len(CANONICAL_CLASSES), dtype=np.float32)
    nz = cls_counts > 0
    if nz.any():
        med = float(np.median(cls_counts[nz]))
        raw_w = np.sqrt(med / np.maximum(cls_counts, 1.0))
        weights_np[nz] = np.clip(raw_w[nz], 0.6, 2.5)

    class _CropDS(Dataset):
        def __init__(self, items, augment=False):
            self.items = items
            self.augment = augment

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            path, cid = self.items[idx]
            img = cv2.imread(path)
            img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
            if self.augment:
                if random.random() < 0.5:
                    img = cv2.flip(img, 1)
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-12, 12)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                dx, dy = random.randint(-5, 5), random.randint(-5, 5)
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                img = cv2.warpAffine(img, M, (96, 96), borderMode=cv2.BORDER_REFLECT_101)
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
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(224, num_classes))

        def forward(self, x):
            return self.head(self.features(x))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _FastUnitNet(len(CANONICAL_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.from_numpy(weights_np).to(device),
        label_smoothing=0.05,
    )

    train_dl = DataLoader(_CropDS(train_samples, augment=True), batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(_CropDS(val_samples, augment=False), batch_size=batch_size, shuffle=False)

    best_acc = -1.0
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
        correct = total = hi_conf_ok = hi_conf_tot = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                probs = torch.softmax(logits, dim=1)
                confs, preds = probs.max(dim=1)
                correct += int((preds == yb).sum().item())
                total += int(yb.numel())
                hi = confs >= 0.72
                hi_conf_ok += int(((preds == yb) & hi).sum().item())
                hi_conf_tot += int(hi.sum().item())
        acc = correct / max(1, total)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs:
            hc_str = f"{100.0*hi_conf_ok/hi_conf_tot:.1f}% ({hi_conf_tot}/{total})" if hi_conf_tot else "0%"
            print(
                f"  epoch {ep:2d}/{epochs} | val_acc={acc*100:.1f}% "
                f"(best={best_acc*100:.1f}%) | conf>=0.72 prec={hc_str}"
            )

    os.makedirs(DEFAULT_MODELS_DIR, exist_ok=True)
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
        torch.onnx.export(model, dummy, DEFAULT_CROP_MODEL, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, DEFAULT_CROP_MODEL, **export_kwargs)
    with open(DEFAULT_CLASSES_JSON, "w", encoding="utf-8") as f:
        json.dump(list(CANONICAL_CLASSES), f, indent=2)
    print(f"[OK] Exported {DEFAULT_CROP_MODEL} (val_acc={best_acc*100:.1f}%)")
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
