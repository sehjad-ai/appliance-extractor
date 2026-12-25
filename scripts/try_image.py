"""Quick test without the API server.
Usage: python scripts/try_image.py photo1.jpg photo2.jpg ...
   or: python scripts/try_image.py folder_with_photos
"""
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.pipeline import Extractor  # noqa: E402

EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def collect(args):
    files = []
    for a in args:
        if os.path.isdir(a):
            files += [os.path.join(a, f) for f in sorted(os.listdir(a)) if f.lower().endswith(EXT)]
        else:
            files.append(a)
    return files


def main():
    files = collect(sys.argv[1:])
    if not files:
        print(__doc__)
        return
    print("Loading OCR (first run downloads models, needs internet once)...")
    ex = Extractor()
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"\n{f}: cannot read image")
            continue
        r = ex.run(img)
        print(f"\n== {os.path.basename(f)} ==")
        print(f"  status : {r['status']}")
        if r.get("brand"):
            print(f"  brand  : {r['brand']}")
        print(f"  model  : {r['model']}  ({r['model_confidence']})")
        print(f"  serial : {r['serial']}  ({r['serial_confidence']})")
        if r["product_code"]:
            print(f"  product code: {r['product_code']}")
        if r["notes"]:
            print(f"  notes  : {'; '.join(r['notes'])}")


if __name__ == "__main__":
    main()
