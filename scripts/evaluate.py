"""Measure accuracy on your labelled images.

truth.csv columns: filename,model,serial   (leave serial empty if label has none)
Usage: python scripts/evaluate.py --images ./photos --truth truth.csv
"""
import argparse
import csv
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.pipeline import Extractor  # noqa: E402


def norm(v):
    return (v or "").strip().upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", default="eval_results.csv")
    a = ap.parse_args()

    ex = Extractor()
    rows = list(csv.DictReader(open(a.truth, newline="", encoding="utf-8")))
    stats = dict(n=0, model=0, serial=0, both=0, ok=0, ok_wrong=0)
    status_count, out = {}, []

    for t in rows:
        img = cv2.imread(os.path.join(a.images, t["filename"]))
        if img is None:
            print("cannot read", t["filename"])
            continue
        r = ex.run(img)
        m_ok = norm(r["model"]) == norm(t["model"])
        s_ok = norm(r["serial"]) == norm(t["serial"])
        stats["n"] += 1
        stats["model"] += m_ok
        stats["serial"] += s_ok
        stats["both"] += m_ok and s_ok
        status_count[r["status"]] = status_count.get(r["status"], 0) + 1
        if r["status"] == "ok":
            stats["ok"] += 1
            stats["ok_wrong"] += not (m_ok and s_ok)   # dangerous: confident but wrong
        if not (m_ok and s_ok):
            print(f"MISS {t['filename']}: model {r['model']!r} vs {t['model']!r} | "
                  f"serial {r['serial']!r} vs {t['serial']!r} | {r['status']}")
        out.append({**t, "got_model": r["model"], "got_serial": r["serial"],
                    "status": r["status"], "model_conf": r["model_confidence"],
                    "serial_conf": r["serial_confidence"]})

    n = max(stats["n"], 1)
    print(f"\nImages: {stats['n']}")
    print(f"Model exact:  {stats['model'] / n:.1%}")
    print(f"Serial exact: {stats['serial'] / n:.1%}")
    print(f"Both exact:   {stats['both'] / n:.1%}")
    print(f"Status counts: {status_count}")
    if stats["ok"]:
        print(f"Wrong among status=ok: {stats['ok_wrong']} of {stats['ok']} "
              f"(this number should be ~0; raise OK_THRESHOLD if not)")
    if out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
        print("Details written to", a.out)


if __name__ == "__main__":
    main()
