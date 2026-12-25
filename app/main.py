"""FastAPI service. Run: uvicorn app.main:app --host 0.0.0.0 --port 8000"""
import os

# Prevent OpenMP busy-wait thread contention between PyTorch and PaddlePaddle on Windows CPU
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

try:
    import torch  # Preload torch runtime before PaddlePaddle loads to avoid Windows DLL symbol collision
    torch.set_num_threads(4)
except Exception:
    pass

import hashlib
import secrets
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from .pipeline import Extractor
from .training_manager import TrainingManager, ingest_training_image

MAX_BYTES = 10 * 1024 * 1024
API_KEY = os.getenv("EXTRACTOR_API_KEY")      # set this in production

# In-memory LRU cache for instant 0ms responses on repeated or identical image uploads
_CACHE_MAX_ITEMS = 500
_RESULT_CACHE = OrderedDict()
_CACHE_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.extractor = Extractor()          # load models once at startup
    app.state.training_manager = TrainingManager()
    try:
        # Pre-warm both detection and recognition engines with realistic text
        dummy = np.zeros((100, 300, 3), dtype=np.uint8)
        cv2.putText(dummy, "MODEL ABC-123 SERIAL 987654", (5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        app.state.extractor.ocr.read(dummy)
    except Exception:
        pass
    yield


app = FastAPI(title="Appliance label extractor", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def check_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and not (x_api_key and secrets.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(401, "invalid or missing X-API-Key")


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Appliance label extractor</h1><p>Visit <a href='/docs'>/docs</a> for API.</p>"


@app.get("/health")
def health():
    return {"status": "up"}


@app.post("/extract", dependencies=[Depends(check_key)])
def extract(file: UploadFile = File(...), brand_hint: str | None = None):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 10 MB")

    # Fast cache check (0ms response if identical image was uploaded before)
    h = hashlib.sha256(data).hexdigest()
    cache_key = f"{h}:{brand_hint or ''}"
    with _CACHE_LOCK:
        if cache_key in _RESULT_CACHE:
            _RESULT_CACHE.move_to_end(cache_key)
            cached_res = dict(_RESULT_CACHE[cache_key])
            cached_res["cached"] = True
            cached_res["elapsed_ms"] = 0
            return cached_res

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "file is not a readable image")
    try:
        res = app.state.extractor.run(img, brand_hint=brand_hint)
        with _CACHE_LOCK:
            _RESULT_CACHE[cache_key] = res
            if len(_RESULT_CACHE) > _CACHE_MAX_ITEMS:
                _RESULT_CACHE.popitem(last=False)
        return res
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Extraction failed: {str(e)}")


@app.post("/training/ingest", status_code=202, dependencies=[Depends(check_key)])
def training_ingest(
    file: UploadFile = File(...),
    model: str | None = Form(default=None),
    serial: str | None = Form(default=None),
    brand: str | None = Form(default=None),
):
    data = file.file.read(MAX_BYTES + 1)
    try:
        return ingest_training_image(
            data=data,
            filename=file.filename,
            model=model,
            serial=serial,
            brand=brand,
        )
    except ValueError as e:
        code = 413 if "larger than 10 MB" in str(e) else 400
        raise HTTPException(code, str(e))


@app.post("/training/start", status_code=202, dependencies=[Depends(check_key)])
def training_start(epochs: int = 50, device: str = "cpu"):
    def _on_done():
        app.state.extractor.reload_detector()
        with _CACHE_LOCK:
            _RESULT_CACHE.clear()

    try:
        return app.state.training_manager.start_training(
            epochs=epochs,
            device=device,
            on_complete=_on_done,
        )
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/training/status", dependencies=[Depends(check_key)])
def training_status():
    status = app.state.training_manager.get_status()
    det = app.state.extractor.detector
    status["detector_available"] = bool(det and det.is_available())
    status["detector_model_path"] = det.model_path if det else None
    return status


@app.post("/training/reload", dependencies=[Depends(check_key)])
def training_reload():
    app.state.extractor.reload_detector()
    with _CACHE_LOCK:
        _RESULT_CACHE.clear()
    det = app.state.extractor.detector
    return {
        "status": "reloaded",
        "detector_available": bool(det and det.is_available()),
        "detector_model_path": det.model_path if det else None,
    }
