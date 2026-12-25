"""YOLO-based label and field detector.

Detects:
  Class 0: model_box
  Class 1: serial_box
  Class 2: brand_box
  Class 3: sticker_box

Supports both ONNX Runtime (fast, lightweight CPU deployment) and PyTorch (.pt).
"""
import os
from dataclasses import dataclass
import cv2
import numpy as np

# Class index definitions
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


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2) in pixels


class LabelDetector:
    def __init__(self, model_path: str | None = None):
        """Initializes detector with an ONNX or PyTorch model if available."""
        self.model_path = model_path
        self.session = None
        self.yolo_model = None

        if not self.model_path:
            # Look in standard models directory and select the newest trained model
            base_dir = os.path.join(os.path.dirname(__file__), "..", "models")
            onnx_path = os.path.join(base_dir, "label_detector.onnx")
            pt_path = os.path.join(base_dir, "label_detector.pt")
            
            candidates = []
            if os.path.exists(pt_path):
                candidates.append((os.path.getmtime(pt_path), pt_path))
            if os.path.exists(onnx_path):
                candidates.append((os.path.getmtime(onnx_path), onnx_path))
            
            if candidates:
                candidates.sort(key=lambda c: c[0], reverse=True)
                self.model_path = candidates[0][1]

        if self.model_path and os.path.exists(self.model_path):
            self._load_model()

    def _load_model(self):
        if self.model_path.endswith(".onnx"):
            try:
                import onnxruntime as ort
                self.session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
            except Exception as e:
                print(f"[Detector] Failed to load ONNX model: {e}")
        elif self.model_path.endswith(".pt"):
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(self.model_path)
            except Exception as e:
                print(f"[Detector] Failed to load PyTorch model: {e}")

    def is_available(self) -> bool:
        """Returns True if a trained detector model is loaded."""
        return self.session is not None or self.yolo_model is not None

    def detect(self, img: np.ndarray, conf_thresh: float = 0.35) -> list[Detection]:
        """Runs inference on image and returns list of Detections."""
        if not self.is_available() or img is None:
            return []

        h, w = img.shape[:2]
        detections = []

        if self.yolo_model is not None:
            results = self.yolo_model.predict(img, conf=conf_thresh, imgsz=640, verbose=False)
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = max(0, xyxy[0]), max(0, xyxy[1]), min(w, xyxy[2]), min(h, xyxy[3])
                    detections.append(Detection(cls_id, CLASS_NAMES.get(cls_id, f"class_{cls_id}"), round(conf, 2), (x1, y1, x2, y2)))

        # ONNX Runtime inference
        elif self.session is not None:
            input_meta = self.session.get_inputs()[0]
            inp_shape = input_meta.shape
            imgsz = inp_shape[2] if len(inp_shape) == 4 and isinstance(inp_shape[2], int) else 640

            # Preprocess letterbox
            scale = min(imgsz / h, imgsz / w)
            nh, nw = int(h * scale), int(w * scale)
            resized = cv2.resize(img, (nw, nh))
            canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
            pad_x = (imgsz - nw) // 2
            pad_y = (imgsz - nh) // 2
            canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

            blob = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            outputs = self.session.run(None, {input_meta.name: blob})
            preds = outputs[0]  # Shape: (1, 4 + num_classes, num_anchors)

            if preds.shape[1] < preds.shape[2]:
                preds = preds.transpose(0, 2, 1)
            preds = preds[0]

            boxes_xywh = preds[:, :4]
            scores = preds[:, 4:]
            class_ids = np.argmax(scores, axis=1)
            confidences = np.max(scores, axis=1)

            mask = confidences >= conf_thresh
            boxes_xywh = boxes_xywh[mask]
            confidences = confidences[mask]
            class_ids = class_ids[mask]

            # Convert xywh to xyxy and adjust for padding & scale
            boxes = []
            for xywh in boxes_xywh:
                cx, cy, bw, bh = xywh
                x1 = (cx - bw / 2 - pad_x) / scale
                y1 = (cy - bh / 2 - pad_y) / scale
                x2 = (cx + bw / 2 - pad_x) / scale
                y2 = (cy + bh / 2 - pad_y) / scale
                boxes.append([max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))])

            indices = cv2.dnn.NMSBoxes(boxes, [float(c) for c in confidences], conf_thresh, 0.45)
            for idx in indices:
                i = idx[0] if isinstance(idx, (list, tuple, np.ndarray)) else idx
                cid = int(class_ids[i])
                detections.append(Detection(
                    cls_id=cid,
                    cls_name=CLASS_NAMES.get(cid, f"class_{cid}"),
                    confidence=round(float(confidences[i]), 2),
                    box=tuple(boxes[i])
                ))

        # Sort and keep top 2 highest-scoring detections per class
        detections.sort(key=lambda d: d.confidence, reverse=True)
        by_class = {}
        filtered = []
        for d in detections:
            count = by_class.get(d.cls_id, 0)
            if count < 2:
                filtered.append(d)
                by_class[d.cls_id] = count + 1
        return filtered

    @staticmethod
    def crop_box(img: np.ndarray, box: tuple, padding_ratio: float = 0.08) -> np.ndarray | None:
        """Crops a bounding box with slight margin to avoid clipping character edges.
        Returns None if box is invalid or crop has width/height < 10."""
        if img is None or not hasattr(img, "shape") or img.size == 0:
            return None
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            return None
        bw, bh = x2 - x1, y2 - y1
        if bw < 5 or bh < 5:
            return None
        pad_w = int(bw * padding_ratio)
        pad_h = int(bh * padding_ratio)

        x1_pad = max(0, x1 - pad_w)
        y1_pad = max(0, y1 - pad_h)
        x2_pad = min(w, x2 + pad_w)
        y2_pad = min(h, y2 + pad_h)
        if x2_pad <= x1_pad or y2_pad <= y1_pad:
            return None

        crop = img[y1_pad:y2_pad, x1_pad:x2_pad]
        if crop.shape[0] < 10 or crop.shape[1] < 10:
            return None
        return crop
