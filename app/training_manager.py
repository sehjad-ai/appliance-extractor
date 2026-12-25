"""Training data ingestion and background YOLO training manager."""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from typing import Callable

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
MAX_BYTES = 10 * 1024 * 1024

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_RAW_DIR = os.path.join(_BASE_DIR, "dataset", "raw_images")
DEFAULT_LOG_PATH = os.path.join(_BASE_DIR, "runs", "train_api.log")


def count_raw_images(raw_dir: str = DEFAULT_RAW_DIR) -> int:
    """Returns number of image files currently in raw_dir."""
    if not os.path.exists(raw_dir):
        return 0
    return sum(1 for f in os.listdir(raw_dir) if f.lower().endswith(IMAGE_EXTS))


def _resolve_ext(filename: str | None) -> str:
    if filename:
        ext = os.path.splitext(filename)[1].lower()
        if ext in IMAGE_EXTS:
            return ext
    return ".jpg"


def _find_existing_by_hash(raw_dir: str, sha256_hex: str) -> str | None:
    for ext in IMAGE_EXTS:
        candidate = os.path.join(raw_dir, f"{sha256_hex}{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


def ingest_training_image(
    data: bytes,
    filename: str | None = None,
    model: str | None = None,
    serial: str | None = None,
    brand: str | None = None,
    raw_dir: str = DEFAULT_RAW_DIR,
) -> dict:
    """Validates, deduplicates (SHA-256), and stores an image + optional metadata for training."""
    if len(data) > MAX_BYTES:
        raise ValueError("image larger than 10 MB")

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("file is not a readable image")

    os.makedirs(raw_dir, exist_ok=True)
    sha256_hex = hashlib.sha256(data).hexdigest()
    existing = _find_existing_by_hash(raw_dir, sha256_hex)
    duplicate = existing is not None

    if not duplicate:
        ext = _resolve_ext(filename)
        img_path = os.path.join(raw_dir, f"{sha256_hex}{ext}")
        with open(img_path, "wb") as f:
            f.write(data)
    else:
        img_path = existing

    # Save or update optional ground-truth metadata from SaaS
    meta_clean = {
        k: v.strip()
        for k, v in (("model", model), ("serial", serial), ("brand", brand))
        if v and v.strip()
    }
    if meta_clean:
        meta_clean["received_at"] = int(time.time())
        meta_path = os.path.join(raw_dir, f"{sha256_hex}.meta.json")
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(meta_clean, mf, indent=2)

    return {
        "status": "accepted",
        "image_id": sha256_hex,
        "duplicate": duplicate,
        "total_images": count_raw_images(raw_dir),
    }


class TrainingManager:
    """Manages single-flight background YOLO training subprocesses."""

    def __init__(self, raw_dir: str = DEFAULT_RAW_DIR, log_path: str = DEFAULT_LOG_PATH):
        self.raw_dir = raw_dir
        self.log_path = log_path
        self._lock = threading.Lock()
        self._state = "idle"
        self._started_at: int | None = None
        self._finished_at: int | None = None
        self._epochs: int | None = None
        self._device: str | None = None
        self._error: str | None = None

    def get_status(self) -> dict:
        with self._lock:
            return {
                "state": self._state,
                "total_raw_images": count_raw_images(self.raw_dir),
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "epochs": self._epochs,
                "device": self._device,
                "error": self._error,
                "log_path": self.log_path,
            }

    def start_training(
        self,
        epochs: int = 50,
        device: str = "cpu",
        on_complete: Callable[[], None] | None = None,
    ) -> dict:
        if epochs < 1 or epochs > 300:
            raise ValueError("epochs must be between 1 and 300")

        img_count = count_raw_images(self.raw_dir)
        if img_count == 0:
            raise ValueError("no images available in raw_images directory")

        with self._lock:
            if self._state == "running":
                raise RuntimeError("training job is already running")
            self._state = "running"
            self._started_at = int(time.time())
            self._finished_at = None
            self._epochs = epochs
            self._device = device
            self._error = None

        thread = threading.Thread(
            target=self._run_job,
            args=(epochs, device, on_complete),
            daemon=True,
        )
        thread.start()

        return {
            "status": "started",
            "images_count": img_count,
            "epochs": epochs,
            "device": device,
        }

    def _run_job(self, epochs: int, device: str, on_complete: Callable[[], None] | None):
        script_path = os.path.join(_BASE_DIR, "scripts", "train_from_raw.py")
        dataset_dir = os.path.join(_BASE_DIR, "dataset")
        cmd = [
            sys.executable,
            script_path,
            "--images", self.raw_dir,
            "--dataset", dataset_dir,
            "--epochs", str(epochs),
            "--device", device,
        ]

        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        try:
            with open(self.log_path, "w", encoding="utf-8") as log_f:
                proc = subprocess.run(
                    cmd,
                    cwd=_BASE_DIR,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if proc.returncode == 0:
                if on_complete is not None:
                    on_complete()
                with self._lock:
                    self._state = "completed"
                    self._finished_at = int(time.time())
            else:
                with self._lock:
                    self._state = "failed"
                    self._finished_at = int(time.time())
                    self._error = f"training exited with code {proc.returncode}; see {self.log_path}"
        except Exception as exc:
            with self._lock:
                self._state = "failed"
                self._finished_at = int(time.time())
                self._error = str(exc)

