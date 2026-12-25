"""One-Step Dataset Preparation and YOLO Training Pipeline.

Usage:
    python scripts/train_from_raw.py
    python scripts/train_from_raw.py --images dataset/raw_images --epochs 40
"""
import argparse
import json
import os
import random
import shutil
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.ocr_engine import OcrEngine
from app.parser import parse
from app.barcode import read_barcodes
from app import preprocess

CLASS_MODEL = 0
CLASS_SERIAL = 1
CLASS_BRAND = 2
CLASS_STICKER = 3

CLASS_NAMES = {
    0: "model_box",
    1: "serial_box",
    2: "brand_box",
    3: "sticker_box"
}


def box_to_yolo(box, img_w, img_h):
    """Converts (x1, y1, x2, y2) pixel box to normalized (cx, cy, w, h)."""
    x1, y1, x2, y2 = box
    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(x1 + 1, min(img_w, x2))
    y2 = max(y1 + 1, min(img_h, y2))

    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    return f"{cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def find_best_orientation(img, ocr):
    """Finds optimal rotation (0, 90, 270, 180) for reading the label."""
    best_res, best_lines, best_rot, best_angle = None, [], img, 0
    best_score = -1.0

    for angle in (0, 90, 270, 180):
        rot = preprocess.rotate(img, angle)
        lines = ocr.read(rot)
        res = parse(lines, read_barcodes(rot))
        score = (res.model_conf or 0.0) + (res.serial_conf or 0.0)
        if score > best_score:
            best_res, best_lines, best_rot, best_angle = res, lines, rot, angle
            best_score = score
            if res.model and res.serial and min(res.model_conf, res.serial_conf) >= 0.75:
                break

    return best_rot, best_lines, best_res, best_angle


def prepare_dataset(raw_dir: str, dataset_dir: str, val_split: float = 0.2):
    """Cleans dataset dir, auto-annotates raw images, and splits train/val."""
    print(f"\n[1/4] Scanning raw photos in: {raw_dir}")
    if not os.path.exists(raw_dir):
        raise FileNotFoundError(f"Raw images directory not found: {raw_dir}")

    files = [
        f for f in sorted(os.listdir(raw_dir))
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]
    if not files:
        raise ValueError(f"No image files found in {raw_dir}")

    print(f"Found {len(files)} raw photos.")

    cache_dir = os.path.join(dataset_dir, "annotated_cache")
    os.makedirs(cache_dir, exist_ok=True)
    ocr = None  # Lazy-init only if there are uncached/new images

    # Clean existing train / val directories (fast copy from cache)
    print("[2/4] Preparing dataset train/val directories...")
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            p = os.path.join(dataset_dir, split, sub)
            if os.path.exists(p):
                shutil.rmtree(p)
            os.makedirs(p, exist_ok=True)

    # Determine train / val partition
    random.seed(42)
    shuffled = list(files)
    random.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_split)) if len(shuffled) > 2 else 1
    val_set = set(shuffled[:n_val])

    annotated_count = 0
    cached_hits = 0
    total_boxes = 0

    print(f"[3/4] Auto-annotating new photos (train: {len(files) - len(val_set)}, val: {len(val_set)})...")
    for i, fname in enumerate(files, 1):
        src_path = os.path.join(raw_dir, fname)
        stem = os.path.splitext(fname)[0]
        split = "val" if fname in val_set else "train"
        dst_img = os.path.join(dataset_dir, split, "images", fname)
        dst_lbl = os.path.join(dataset_dir, split, "labels", stem + ".txt")

        meta_path = os.path.join(raw_dir, stem + ".meta.json")
        meta_sig = str(os.path.getmtime(meta_path)) if os.path.exists(meta_path) else "none"
        cache_img = os.path.join(cache_dir, stem + ".jpg")
        cache_lbl = os.path.join(cache_dir, stem + ".txt")
        cache_sig = os.path.join(cache_dir, stem + ".sig")

        # Fast path: reuse already-annotated upright image & YOLO label
        if os.path.exists(cache_img) and os.path.exists(cache_lbl) and os.path.exists(cache_sig):
            with open(cache_sig, "r", encoding="utf-8") as sf:
                if sf.read().strip() == meta_sig:
                    shutil.copy2(cache_img, dst_img)
                    shutil.copy2(cache_lbl, dst_lbl)
                    with open(cache_lbl, "r", encoding="utf-8") as lf:
                        n_boxes = sum(1 for _ in lf)
                    if n_boxes:
                        annotated_count += 1
                        total_boxes += n_boxes
                    cached_hits += 1
                    print(f"  [{i}/{len(files)}] {fname} -> {split} (cached, boxes={n_boxes})")
                    continue

        img = cv2.imread(src_path)
        if img is None:
            print(f"  [{i}/{len(files)}] Could not read {fname}, skipping.")
            continue

        if ocr is None:
            print("  Initializing OCR engine for new/uncached images...")
            ocr = OcrEngine()

        # Rotate to best orientation
        upright_img, lines, res, angle = find_best_orientation(img, ocr)
        ih, iw = upright_img.shape[:2]

        # Override with SaaS ground-truth metadata if provided via /training/ingest
        meta_path = os.path.join(raw_dir, os.path.splitext(fname)[0] + ".meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    meta = json.load(mf)
                if meta.get("model"):
                    res.model = meta["model"]
                if meta.get("serial"):
                    res.serial = meta["serial"]
                if meta.get("brand"):
                    res.brand = meta["brand"]
            except Exception:
                pass

        bboxes = []
        min_x, min_y, max_x, max_y = iw, ih, 0, 0

        # Extract bboxes from OCR lines
        for line in lines:
            t = line.text.upper()
            box = line.box
            min_x = min(min_x, box[0])
            min_y = min(min_y, box[1])
            max_x = max(max_x, box[2])
            max_y = max(max_y, box[3])

            # Check model match
            if res.model:
                m_tokens = res.model.upper().split()
                if any(tok in t for tok in m_tokens if len(tok) >= 4):
                    bboxes.append((CLASS_MODEL, box))
                    continue

            # Check serial match
            if res.serial:
                s_clean = res.serial.upper().replace("-", "")
                t_clean = t.replace("-", "")
                if s_clean in t_clean or t_clean in s_clean:
                    bboxes.append((CLASS_SERIAL, box))
                    continue

            # Check brand match
            if res.brand and res.brand.upper() in t:
                bboxes.append((CLASS_BRAND, box))
                continue

        # Add sticker bounding box if text lines were detected
        if max_x > min_x and max_y > min_y:
            pad_x = int((max_x - min_x) * 0.05)
            pad_y = int((max_y - min_y) * 0.05)
            sticker_box = (
                max(0, min_x - pad_x),
                max(0, min_y - pad_y),
                min(iw, max_x + pad_x),
                min(ih, max_y + pad_y)
            )
            bboxes.append((CLASS_STICKER, sticker_box))

        # Save upright image & label to cache and split dir
        cv2.imwrite(cache_img, upright_img)
        with open(cache_lbl, "w", encoding="utf-8") as lf:
            for cid, box in bboxes:
                lf.write(f"{cid} {box_to_yolo(box, iw, ih)}\n")
        with open(cache_sig, "w", encoding="utf-8") as sf:
            sf.write(meta_sig)

        shutil.copy2(cache_img, dst_img)
        shutil.copy2(cache_lbl, dst_lbl)

        if bboxes:
            annotated_count += 1
            total_boxes += len(bboxes)

        print(f"  [{i}/{len(files)}] {fname} -> {split} (new, rot={angle}deg, boxes={len(bboxes)}, brand={res.brand or 'N/A'}, model={res.model or 'N/A'}, serial={res.serial or 'N/A'})")

    # Generate data.yaml with absolute paths
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    data_yaml = f"""path: {os.path.abspath(dataset_dir)}
train: train/images
val: val/images

names:
  0: model_box
  1: serial_box
  2: brand_box
  3: sticker_box
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(data_yaml)

    print(f"\nAuto-annotation complete: {annotated_count}/{len(files)} images labeled ({cached_hits} from cache, {len(files) - cached_hits} newly annotated, {total_boxes} total boxes).")
    print(f"Dataset config created at: {yaml_path}")
    return yaml_path


def train_detector(data_yaml: str, epochs: int = 40, imgsz: int = 640, device: str = "", from_scratch: bool = False):
    """Invokes training in a separate process to guarantee clean PyTorch DLL memory isolation."""
    import subprocess
    train_script = os.path.join(os.path.dirname(__file__), "train_detector.py")
    cmd = [
        sys.executable,
        train_script,
        "--data", data_yaml,
        "--epochs", str(epochs),
        "--imgsz", str(imgsz),
    ]
    existing_model = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "label_detector.pt"))
    if not from_scratch and os.path.exists(existing_model):
        cmd.extend(["--base-model", existing_model])
        print(f"Fine-tuning from existing model: {existing_model}")
    if device:
        cmd.extend(["--device", device])

    print(f"\n[4/4] Starting YOLO Training ({epochs} epochs, imgsz={imgsz})...")
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="One-Step Auto-Annotation & YOLO Training from Raw Images")
    ap.add_argument("--images", default="", help="Path to raw images folder (defaults to dataset/raw_images or raw_images)")
    ap.add_argument("--dataset", default="dataset", help="Output dataset path (default: dataset)")
    ap.add_argument("--epochs", type=int, default=40, help="Training epochs (default: 40)")
    ap.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640)")
    ap.add_argument("--val-split", type=float, default=0.2, help="Validation split fraction (default: 0.2)")
    ap.add_argument("--device", default="", help="Device: '0' for GPU or 'cpu' (defaults to auto)")
    ap.add_argument("--from-scratch", action="store_true", help="Train from base yolov8n.pt instead of fine-tuning existing model")
    args = ap.parse_args()

    # Auto-resolve raw images folder
    raw_dir = args.images
    if not raw_dir:
        candidates = [
            os.path.join("dataset", "raw_images"),
            "raw_images",
            os.path.join("..", "dataset", "raw_images")
        ]
        for c in candidates:
            if os.path.exists(c) and any(f.lower().endswith((".jpg", ".png", ".jpeg")) for f in os.listdir(c)):
                raw_dir = c
                break

    if not raw_dir or not os.path.exists(raw_dir):
        print(f"Error: Could not locate raw images folder. Please specify with --images <folder>")
        sys.exit(1)

    yaml_path = prepare_dataset(raw_dir, args.dataset, val_split=args.val_split)
    train_detector(yaml_path, epochs=args.epochs, imgsz=args.imgsz, device=args.device, from_scratch=args.from_scratch)


if __name__ == "__main__":
    main()
