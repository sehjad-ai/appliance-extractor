"""PaddleOCR wrapper supporting both PaddleOCR 2.7.x (local) and 3.x (Colab/Python 3.13)."""
import os
from .parser import OcrLine


class OcrEngine:
    def __init__(self):
        import paddleocr
        from paddleocr import PaddleOCR

        major = int(str(getattr(paddleocr, "__version__", "2.7.0")).split(".")[0])
        self._is_v3 = major >= 3 or hasattr(PaddleOCR, "predict")

        if self._is_v3:
            # Disable oneDNN/MKL-DNN on Paddle 3.x PIR executor (prevents ConvertPirAttribute2RuntimeAttribute NotImplementedError)
            os.environ.setdefault("FLAGS_use_mkldnn", "0")
            try:
                self.engine = PaddleOCR(
                    lang="en",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                    enable_mkldnn=False,
                )
            except TypeError:
                try:
                    self.engine = PaddleOCR(lang="en", enable_mkldnn=False)
                except TypeError:
                    self.engine = PaddleOCR(lang="en")
        else:
            self.engine = PaddleOCR(
                use_angle_cls=False,
                lang="en",
                show_log=False,
                cpu_threads=4,
                rec_batch_num=24,
                det_limit_side_len=736,
                det_limit_type="max",
            )

    def read(self, img) -> list:
        if img is None or not hasattr(img, "shape") or img.size == 0:
            return []
        if img.shape[0] < 10 or img.shape[1] < 10:
            return []

        try:
            if self._is_v3:
                result = self.engine.predict(img)
                return self._parse_v3(result)
            result = self.engine.ocr(img, cls=False)
            return self._parse_v2(result)
        except (SystemExit, Exception) as e:
            print(f"[OCR] engine error: {e}")
            return []

    @staticmethod
    def _parse_v2(result) -> list:
        lines = []
        for page in result or []:
            for item in page or []:
                box, (text, score) = item
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                lines.append(OcrLine(text, float(score), (min(xs), min(ys), max(xs), max(ys))))
        return lines

    @staticmethod
    def _parse_v3(result) -> list:
        lines = []
        for page in result or []:
            data = page.json["res"] if hasattr(page, "json") and isinstance(page.json, dict) and "res" in page.json else page
            texts = data.get("rec_texts") or []
            scores = data.get("rec_scores") or []
            polys = data.get("rec_polys") or data.get("dt_polys") or []
            for idx, text in enumerate(texts):
                score = float(scores[idx]) if idx < len(scores) else 0.0
                if idx < len(polys) and len(polys[idx]) > 0:
                    poly = polys[idx]
                    xs = [float(p[0]) for p in poly]
                    ys = [float(p[1]) for p in poly]
                    box = (min(xs), min(ys), max(xs), max(ys))
                else:
                    box = (0.0, 0.0, 0.0, 0.0)
                lines.append(OcrLine(str(text), score, box))
        return lines
