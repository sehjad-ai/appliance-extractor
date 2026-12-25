"""Auto-annotation tool: Uses existing OCR + Parser to bootstrap YOLO bounding box labels.

Usage:
  python scripts/auto_annotate.py --images ./my_photos --out ./dataset
"""
import argparse
import os
import random
import shutil
import sys
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.ocr_engine import OcrEngine
from app.parser import parse, build_rows

CLASS_MODEL = 0
CLASS_SERIAL = 1
CLASS_BRAND = 2


def convert_xyxy_to_yolo(box, img_w, img_h):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = max(0.01, (x2 - x1) / img_w)
    h = max(0.01, (y2 - y1) / img_h)
    return f"{cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="Folder containing raw appliance photos")
    ap.add_argument("--out", default="dataset", help="Output directory for YOLO dataset")
    ap.add_argument("--val-split", type=float, default=0.2, help="Fraction of images for validation")
    args = ap.parse_args()

    ocr = OcrEngine()
    files = [f for f in sorted(os.listdir(args.images)) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    if not files:
        print(f"No images found in {args.images}")
        return

    random.shuffle(files)
    n_val = max(1, int(len(files) * args.val_split))
    val_set = set(files[:n_val])

    for split in ["train", "val"]:
        os.makedirs(os.path.join(args.out, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.out, split, "labels"), exist_ok=True)

    annotated_count = 0
    for f in files:
        split = "val" if f in val_set else "train"
        src_path = os.path.join(args.images, f)
        img = cv2.imread(src_path)
        if img is None:
            continue

        ih, iw = img.shape[:2]
        lines = ocr.read(img)
        res = parse(lines)

        bboxes = []
        for line in lines:
            t = line.text.upper()
            if res.model and res.model.upper() in t:
                bboxes.append((CLASS_MODEL, line.box))
            elif res.serial and res.serial.upper() in t:
                bboxes.append((CLASS_SERIAL, line.box))
            elif res.brand and res.brand.upper() in t:
                bboxes.append((CLASS_BRAND, line.box))

        if bboxes:
            annotated_count += 1
            dst_img = os.path.join(args.out, split, "images", f)
            dst_lbl = os.path.join(args.out, split, "labels", os.path.splitext(f)[0] + ".txt")

            shutil.copy2(src_path, dst_img)
            with open(dst_lbl, "w", encoding="utf-8") as out_f:
                for cid, box in bboxes:
                    out_f.write(f"{cid} {convert_xyxy_to_yolo(box, iw, ih)}\n")

    yaml_content = f"""path: {os.path.abspath(args.out)}
train: train/images
val: val/images

names:
  0: model_box
  1: serial_box
  2: brand_box
  3: sticker_box
"""
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"Auto-annotated {annotated_count} of {len(files)} photos into {args.out}.")
    print(f"You can now review or adjust annotations using Label Studio or Roboflow, then train!")


if __name__ == "__main__":
    main()
