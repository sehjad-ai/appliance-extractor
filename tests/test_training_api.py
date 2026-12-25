import json
import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app.training_manager import TrainingManager, count_raw_images, ingest_training_image


def _make_png_bytes() -> bytes:
    img = np.zeros((40, 80, 3), dtype=np.uint8)
    cv2.putText(img, "TEST", (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class TestTrainingManager(unittest.TestCase):
    def test_ingest_and_deduplicate_with_metadata(self):
        data = _make_png_bytes()
        with tempfile.TemporaryDirectory() as tmpdir:
            res1 = ingest_training_image(
                data=data,
                filename="label.png",
                model="AS-Q19CNXE",
                serial="607PAEB049092",
                brand="LG",
                raw_dir=tmpdir,
            )
            self.assertEqual(res1["status"], "accepted")
            self.assertFalse(res1["duplicate"])
            self.assertEqual(res1["total_images"], 1)

            meta_path = os.path.join(tmpdir, f"{res1['image_id']}.meta.json")
            self.assertTrue(os.path.exists(meta_path))
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["model"], "AS-Q19CNXE")
            self.assertEqual(meta["serial"], "607PAEB049092")
            self.assertEqual(meta["brand"], "LG")

            res2 = ingest_training_image(data=data, filename="label.png", raw_dir=tmpdir)
            self.assertTrue(res2["duplicate"])
            self.assertEqual(res2["image_id"], res1["image_id"])
            self.assertEqual(res2["total_images"], 1)
            self.assertEqual(count_raw_images(tmpdir), 1)

    def test_ingest_rejects_invalid_image(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                ingest_training_image(data=b"not an image", filename="bad.jpg", raw_dir=tmpdir)

    def test_training_manager_empty_and_single_flight(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = TrainingManager(raw_dir=tmpdir, log_path=os.path.join(tmpdir, "train.log"))
            self.assertEqual(mgr.get_status()["state"], "idle")

            with self.assertRaises(ValueError):
                mgr.start_training(epochs=10)

            ingest_training_image(data=_make_png_bytes(), filename="a.png", raw_dir=tmpdir)
            with patch("app.training_manager.threading.Thread") as mock_thread:
                res = mgr.start_training(epochs=10, device="cpu")
                self.assertEqual(res["status"], "started")
                self.assertEqual(res["images_count"], 1)
                mock_thread.return_value.start.assert_called_once()

                with self.assertRaises(RuntimeError):
                    mgr.start_training(epochs=10, device="cpu")


if __name__ == "__main__":
    unittest.main()

