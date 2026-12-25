"""Generates realistic synthetic appliance label dataset with YOLO bounding box annotations.

Labels classes:
  0: model_box
  1: serial_box
  2: brand_box
  3: sticker_box
"""
import argparse
import os
import random
import cv2
import numpy as np

BRANDS_DATA = [
    ("SAMSUNG", ["WW80T504DAX/TL", "RT28T3722S8/HL", "QA65QN90AAKLXL", "AR18BY5YAWZ"],
                ["0B4Y3NMX100123W", "B3QW4567890123", "08X13PNA700142A"]),
    ("LG",      ["FHP1210Z3O", "65QNED82BXA", "GLT2216XZDS", "AS-Q19CNXE"],
                ["607PFVC066743", "609PLMP475995", "601PAZQ242981"]),
    ("SONY",    ["KD-55X80K", "XR-65A80J", "SA-WS20R", "WH-1000XM5"],
                ["5001234", "6002345", "1234567", "7009812"]),
    ("BOSCH",   ["WAJ2426AIN/01", "SMS66GI01I/03", "KDN43VL20I/01"],
                ["FD0103001234", "FD9912004567", "0103001234"]),
    ("WHIRLPOOL", ["IF INV CNV 278", "WHI-71089", "360 BLOOMWASH PRO"],
                  ["IN2204123456", "CY1908001234", "CS2301987654"]),
    ("VOLTAS",  ["183V VECTRA PRISM", "185V VERTIS EMERALD"],
                ["2210045678", "2109001234", "2308009876"]),
    ("DAIKIN",  ["FTKM50U", "FTKF50TV", "ATKL50TV"],
                ["E0123456", "R0198765", "00123456"]),
]

SPECS = [
    "230 V ~ 50 Hz 1650 W",
    "220-240 V ~ 50/60 Hz 215 W",
    "REFRIGERANT : R32 550g",
    "IPX4 WATERPROOF RATED",
    "MADE IN INDIA"
]


def create_sample_sticker(brand, model, serial, canvas_w=800, canvas_h=600):
    """Draws a sticker on a realistic background canvas and returns (img, bboxes)."""
    # Background (e.g. appliance metallic or plastic chassis)
    bg_color = random.choice([(40, 40, 40), (210, 215, 220), (180, 185, 190), (60, 60, 65)])
    canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)

    # Sticker placement
    margin = random.randint(30, 60)
    st_x1 = margin + random.randint(0, 40)
    st_y1 = margin + random.randint(0, 30)
    st_w = canvas_w - st_x1 - margin - random.randint(0, 40)
    st_h = canvas_h - st_y1 - margin - random.randint(0, 30)
    st_x2 = st_x1 + st_w
    st_y2 = st_y1 + st_h

    # Sticker background (white, silver, or light grey)
    sticker_color = random.choice([(255, 255, 255), (245, 245, 245), (235, 238, 240)])
    cv2.rectangle(canvas, (st_x1, st_y1), (st_x2, st_y2), sticker_color, -1)
    cv2.rectangle(canvas, (st_x1, st_y1), (st_x2, st_y2), (120, 120, 120), 2)  # border

    bboxes = []  # list of (cls_id, x1, y1, x2, y2)
    bboxes.append((3, st_x1, st_y1, st_x2, st_y2))  # class 3: sticker_box

    text_color = (15, 15, 15)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Brand logo/text
    b_text = brand
    b_y = st_y1 + 45
    cv2.putText(canvas, b_text, (st_x1 + 25, b_y), font, 0.9, text_color, 2)
    (tw, th), _ = cv2.getTextSize(b_text, font, 0.9, 2)
    bboxes.append((2, st_x1 + 20, b_y - th - 5, st_x1 + 30 + tw, b_y + 10))

    # 2. Model text & box
    m_y = b_y + 60
    m_kw = random.choice(["MODEL : ", "MODEL NO. : ", "MODEL NAME : "])
    m_full = f"{m_kw}{model}"
    cv2.putText(canvas, m_full, (st_x1 + 25, m_y), font, 0.8, text_color, 2)
    (kw_w, _), _ = cv2.getTextSize(m_kw, font, 0.8, 2)
    (val_w, val_h), _ = cv2.getTextSize(model, font, 0.8, 2)
    val_x1 = st_x1 + 25 + kw_w
    bboxes.append((0, val_x1 - 5, m_y - val_h - 5, val_x1 + val_w + 10, m_y + 10))

    # 3. Serial text & box
    s_y = m_y + 65
    s_kw = random.choice(["SERIAL NO. : ", "S/N : ", "S.NO. : ", "SER. NO. : "])
    s_full = f"{s_kw}{serial}"
    cv2.putText(canvas, s_full, (st_x1 + 25, s_y), font, 0.8, text_color, 2)
    (skw_w, _), _ = cv2.getTextSize(s_kw, font, 0.8, 2)
    (sval_w, sval_h), _ = cv2.getTextSize(serial, font, 0.8, 2)
    sval_x1 = st_x1 + 25 + skw_w
    bboxes.append((1, sval_x1 - 5, s_y - sval_h - 5, sval_x1 + sval_w + 10, s_y + 10))

    # 4. Dummy Specifications & barcode lines
    spec1 = random.choice(SPECS)
    cv2.putText(canvas, spec1, (st_x1 + 25, s_y + 55), font, 0.6, (60, 60, 60), 1)

    # Simulated barcode rectangle
    bar_y = s_y + 85
    if bar_y + 35 < st_y2:
        cv2.rectangle(canvas, (st_x1 + 30, bar_y), (st_x1 + 250, bar_y + 35), (20, 20, 20), -1)

    # Add slight gaussian noise or lighting gradient
    noise = np.random.normal(0, 4, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return canvas, bboxes


def convert_to_yolo(bbox, img_w, img_h):
    cls_id, x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def generate_dataset(out_dir: str = "dataset", train_count: int = 70, val_count: int = 20):
    for split, count in [("train", train_count), ("val", val_count)]:
        img_dir = os.path.join(out_dir, split, "images")
        lbl_dir = os.path.join(out_dir, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        for i in range(count):
            brand, models, serials = random.choice(BRANDS_DATA)
            model = random.choice(models)
            serial = random.choice(serials)

            img, bboxes = create_sample_sticker(brand, model, serial)
            ih, iw = img.shape[:2]

            img_name = f"{split}_{i:04d}.jpg"
            lbl_name = f"{split}_{i:04d}.txt"

            cv2.imwrite(os.path.join(img_dir, img_name), img)

            with open(os.path.join(lbl_dir, lbl_name), "w", encoding="utf-8") as f:
                for b in bboxes:
                    f.write(convert_to_yolo(b, iw, ih) + "\n")

    # Generate data.yaml
    yaml_content = f"""path: {os.path.abspath(out_dir)}
train: train/images
val: val/images

names:
  0: model_box
  1: serial_box
  2: brand_box
  3: sticker_box
"""
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"Generated synthetic YOLO dataset: {train_count} train, {val_count} val images.")
    print(f"Dataset config written to {yaml_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset", help="Output directory for YOLO dataset")
    ap.add_argument("--train", type=int, default=70, help="Number of training images")
    ap.add_argument("--val", type=int, default=20, help="Number of validation images")
    args = ap.parse_args()

    generate_dataset(out_dir=args.out, train_count=args.train, val_count=args.val)


if __name__ == "__main__":
    main()
