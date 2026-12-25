"""Glue: quality check -> preprocess -> detector (YOLO) / OCR (+barcode) -> parse."""
import os

os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

try:
    import torch  # Preload torch runtime before PaddlePaddle to prevent Windows DLL collision
    torch.set_num_threads(4)
except Exception:
    pass

import threading
import time

from . import preprocess
from .barcode import read_barcodes
from .brands import registry
from .detector import (
    CLASS_BRAND,
    CLASS_MODEL,
    CLASS_SERIAL,
    CLASS_STICKER,
    LabelDetector,
)
from .parser import parse

OK_THRESHOLD = 0.75      # both fields must reach this to be status "ok"
EARLY_EXIT_CONF = 0.60   # exit as soon as both model+serial exceed this
ANGLES = (0, 90, 270, 180)


class Extractor:
    def __init__(self, ocr=None, detector=None):
        if detector is None:
            detector = LabelDetector()
        self.detector = detector

        if ocr is None:
            from .ocr_engine import OcrEngine
            ocr = OcrEngine()
        self.ocr = ocr
        self.lock = threading.Lock()   # PaddleOCR is not thread-safe

    def reload_detector(self):
        """Hot-reloads the YOLO detector weights from disk safely."""
        new_detector = LabelDetector()
        with self.lock:
            self.detector = new_detector

    def _try_yolo_fast_path(self, work, quality: dict, brand_hint: str | None = None) -> dict | None:
        """Runs YOLO field detection + targeted crop OCR when high-confidence boxes exist.
        Returns full extraction dict only if both model and serial pass OK_THRESHOLD;
        otherwise returns None so the caller falls back to full-frame multi-angle OCR."""
        if not self.detector or not self.detector.is_available():
            return None

        dets = self.detector.detect(work, conf_thresh=0.50)
        model_dets = [d for d in dets if d.cls_id == CLASS_MODEL]
        serial_dets = [d for d in dets if d.cls_id == CLASS_SERIAL]
        if not model_dets or not serial_dets:
            return None

        brand_dets = [d for d in dets if d.cls_id == CLASS_BRAND]
        selected = brand_dets[:1] + model_dets[:1] + serial_dets[:1]

        lines = []
        with self.lock:
            for det in selected:
                crop = LabelDetector.crop_box(work, det.box, padding_ratio=0.15)
                if crop is not None:
                    lines.extend(self.ocr.read(crop))

        if not lines:
            return None

        barcodes = read_barcodes(work)
        res = parse(lines, barcodes, brand_hint=brand_hint)
        m_conf = res.model_conf or 0.0
        s_conf = res.serial_conf or 0.0

        if not (res.model and res.serial and min(m_conf, s_conf) >= OK_THRESHOLD):
            return None

        notes = [n for n in res.notes if n not in ("model not found", "serial not found")]
        if quality["poor"]:
            notes.append("image looks blurry or dark; a clearer photo may help")

        return {
            "status": "ok",
            "needs_review": False,
            "model": res.model,
            "serial": res.serial,
            "product_code": res.product_code,
            "brand": res.brand,
            "model_confidence": round(m_conf, 2),
            "serial_confidence": round(s_conf, 2),
            "rotation_used": 0,
            "quality": quality,
            "notes": notes,
        }

    def run(self, img, brand_hint: str | None = None) -> dict:
        t0 = time.time()
        quality = preprocess.assess(img)
        work = preprocess.prepare(img)

        fast_res = self._try_yolo_fast_path(work, quality, brand_hint=brand_hint)
        if fast_res is not None:
            fast_res["elapsed_ms"] = int((time.time() - t0) * 1000)
            return fast_res

        # Fast Adaptive Multi-Angle OCR Pipeline (fallback when YOLO fast path doesn't reach OK_THRESHOLD)
        best_res = None
        best_angle = 0
        best_model = None
        best_model_conf = 0.0
        best_serial = None
        best_serial_conf = 0.0
        best_product_code = None
        best_brand = None
        accumulated_notes = []

        for angle in ANGLES:
            rot = preprocess.rotate(work, angle)
            with self.lock:
                lines = self.ocr.read(rot)
            barcodes = read_barcodes(rot)
            res = parse(lines, barcodes, brand_hint=brand_hint)

            # Update best model if higher confidence found
            if res.model and (res.model_conf or 0.0) > best_model_conf:
                best_model = res.model
                best_model_conf = res.model_conf
                best_angle = angle
                if res.brand and not best_brand:
                    best_brand = res.brand

            # Update best serial if higher confidence found
            if res.serial and (res.serial_conf or 0.0) > best_serial_conf:
                best_serial = res.serial
                best_serial_conf = res.serial_conf
                best_angle = angle
                if res.brand and not best_brand:
                    best_brand = res.brand

            if res.product_code and not best_product_code:
                best_product_code = res.product_code
            if res.brand and not best_brand:
                best_brand = res.brand
            for n in res.notes:
                if n not in accumulated_notes:
                    accumulated_notes.append(n)

            # Keep reference to the most comprehensive result
            if best_res is None or ((res.model_conf or 0.0) + (res.serial_conf or 0.0)) > ((best_res.model_conf or 0.0) + (best_res.serial_conf or 0.0)):
                best_res = res

            # Early exit: both model and serial found
            if best_model and best_serial:
                break

            # After angle 270 (checked 0, 90, 270): if at least one field found, stop (180 is rare)
            if angle == 270 and (best_model or best_serial):
                break

        found = bool(best_model or best_serial)
        both_ok = bool(best_model and best_serial and
                       min(best_model_conf, best_serial_conf) >= OK_THRESHOLD)
        if both_ok:
            status = "ok"
        elif found:
            status = "low_confidence"
        else:
            status = "poor_image" if quality["poor"] else "not_found"

        notes = list(accumulated_notes)
        if best_model and "model not found" in notes:
            notes.remove("model not found")
        if best_serial and "serial not found" in notes:
            notes.remove("serial not found")
        if quality["poor"]:
            notes.append("image looks blurry or dark; a clearer photo may help")

        return {
            "status": status,
            "needs_review": status != "ok",
            "model": best_model,
            "serial": best_serial,
            "product_code": best_product_code,
            "brand": best_brand or (best_res.brand if best_res else None),
            "model_confidence": round(best_model_conf, 2),
            "serial_confidence": round(best_serial_conf, 2),
            "rotation_used": best_angle,
            "quality": quality,
            "notes": notes,
            "elapsed_ms": int((time.time() - t0) * 1000),
        }
