---
title: Appliance Label Extractor
sdk: gradio
sdk_version: 5.49.1
app_file: space.py
---

# Appliance label extractor (offline)

Upload a photo of an appliance sticker, get the **model number** and **serial number** as JSON.
The Gradio app runs the OCR and extraction pipeline directly in the Hugging Face Space.

## Public deployment

The frontend is hosted on GitHub Pages and calls this public Gradio Space for extraction. To deploy:

1. Create a Hugging Face access token with write access, then add it to the GitHub repository as an Actions secret named `HF_TOKEN`.
2. In the repository's Actions variables, add `HF_DEPLOY_ENABLED` with value `true`.
3. Run the **Deploy API to Hugging Face Space** workflow from the Actions tab. It creates a public Gradio Space named `appliance-extractor-api` under the token owner and deploys the app. Future pushes to `main` that change the app will deploy automatically.

Hugging Face currently requires PRO to run Gradio Spaces on free `cpu-basic` hardware. A free account cannot host this backend; the workflow will report this restriction if Space creation is rejected.

The public Space URL is `https://sehjad-tambadia-appliance-extractor-api.hf.space` if the Space is deployed on a plan that supports it. The GitHub Pages site never defaults to localhost; configure its Backend API URL field with the active hosted Gradio URL.

## Temporary no-card option

Hugging Face's free plan cannot host this Gradio service. If you do not have a payment card, open the [temporary Google Colab notebook](https://colab.research.google.com/github/sehjad-ai/appliance-extractor/blob/main/colab.ipynb) and run its cells. Use the `gradio.live` link it prints directly, or paste it into the Backend API URL field on the GitHub Pages site. The Colab session and link are temporary and stop when the runtime disconnects.

## Run locally

Use **Python 3.10 or 3.11** (PaddlePaddle 2.6 does not support 3.12 yet).

Windows (Command Prompt):
```bat
cd appliance-extractor
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Linux / Mac:
```bash
cd appliance-extractor
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Step 1: try your photos from the command line**
```bash
python scripts/try_image.py photo1.jpg photo2.jpg
python scripts/try_image.py my_photos_folder
```
The first run downloads the OCR models (internet needed once). After that it works fully offline.

**Step 2: start the API server**
```bash
set EXTRACTOR_API_KEY=change-me          (Windows)
export EXTRACTOR_API_KEY=change-me       (Linux / Mac)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Then open http://localhost:8000/docs in a browser to upload an image and try `/extract`.

```bash
python space.py
```

Response:
```json
{"status": "ok", "needs_review": false,
 "model": "FHP1210Z3O", "serial": "607PFVC066743",
 "product_code": null, "brand": "LG",
 "model_confidence": 0.88, "serial_confidence": 0.93,
 "rotation_used": 0, "quality": {"blur_score": 212.4, "brightness": 118.0, "poor": false},
 "notes": [], "elapsed_ms": 1840}
```

`status`: `ok` | `low_confidence` | `poor_image` | `not_found`.
Show the admin editable fields. Only `ok` should be shown as pre-filled without a warning;
never auto-approve a payment from this output.

## Test the parser (no install needed)

```bash
python -m unittest discover -s tests -v
```

## Measure accuracy on your own images

Create `truth.csv` (`filename,model,serial`; empty serial if the label has none), then:

```bash
pip install -r requirements.txt
python scripts/evaluate.py --images ./photos --truth truth.csv
```

Watch the line "Wrong among status=ok". It should be about 0. If not, raise
`OK_THRESHOLD` in `app/pipeline.py`.

## Layout

| File | Purpose |
|---|---|
| `app/parser.py` | Multi-brand field extractor orchestrator (serial, model, product code, brand) |
| `app/brands/` | Modular Brand Profiles (LG, Samsung, Sony, Bosch/Siemens, Whirlpool, Panasonic, Daikin, Dell, Apple, Generic) |
| `app/brands/registry.py` | Global brand registry & detection catalog (40+ electronics brands) |
| `app/preprocess.py` | Blur/dark check, resize, contrast boost, rotation |
| `app/ocr_engine.py` | PaddleOCR wrapper (fully offline once cached) |
| `app/barcode.py` | Optional barcode decode, used to confirm the serial |
| `app/pipeline.py` | Runs everything, tries 4 rotations, sets status |
| `app/main.py` | FastAPI endpoints `/extract`, `/health` (supports optional `brand_hint`) |
| `scripts/try_image.py` | Test photos from the command line |
| `scripts/evaluate.py` | Accuracy report on a labelled set |
| `tests/test_parser.py` | Unit test suite for LG labels & error handling |
| `tests/test_multibrand.py` | Unit test suite for Samsung, Sony, Bosch, Siemens, Whirlpool, Panasonic, Daikin, Voltas, Dell, and generic labels |

## Multi-Brand Architecture

- **Automatic Brand Recognition**: Identifies the brand early from sticker headers/logos and signature formatting.
- **Specialized Brand Profiles**:
  - **LG**: 13-character serial (`3 digits + 4 letters + 6 digits`) with lookalike character auto-correction (`O/0`, `I/1`, `S/5`, `B/8`).
  - **Samsung**: 14/15-character and 11-character serials; handles product codes and model suffixes (`/TL`, `/XL`).
  - **Sony**: 7-digit serials, audio/video model prefixes (`KD-`, `XR-`, `SA-`, `WH-`).
  - **Bosch & Siemens**: German `E-Nr` models (`WAJ.../01`) and `FD` manufacturing date serials.
  - **Whirlpool**: Prefix serials (`IN...`, `CY...`) and multi-word appliance models (`IF INV CNV 278`).
  - **Panasonic & Daikin**: Split AC, inverter, and appliance models with alphanumeric serials.
  - **Dell & Computing**: 7-character Service Tags (`7X2K9M1`), Apple Model IDs (`AXXXX`), Lenovo MTM.
- **Universal Fallback Engine**: Accurately extracts models and serials from any unlisted or unbranded electronic device using spatial keyword layout recognition and noise filtering.
- **API Brand Hint**: Clients can optionally provide `?brand_hint=Samsung` to `/extract` to prioritize brand-specific rules.

## Train Your Own Model (YOLO Detection + Focused OCR)

Instead of relying on regex rules alone, you can train a lightweight YOLO model to detect `model_box`, `serial_box`, `brand_box`, and `sticker_box` directly:

### 1. Auto-Annotate Real Photos (Bootstrap)
If you have a folder of raw appliance photos, auto-generate initial YOLO `.txt` bounding boxes:
```bash
python scripts/auto_annotate.py --images ./my_photos --out ./dataset
```
*(You can review or adjust the generated bounding boxes in Label Studio or Roboflow).*

### 2. Or Generate a Synthetic Dataset for Quick Testing
```bash
python scripts/generate_synthetic_dataset.py --train 100 --val 20 --out ./dataset
```

### 3. Train the Detector
Fine-tune a lightweight YOLO model and export to ONNX:
```bash
python scripts/train_detector.py --data dataset/data.yaml --epochs 40 --imgsz 640
```
The trained model is automatically saved to `models/label_detector.onnx`.

### 4. Automatic Pipeline Activation
Once `models/label_detector.onnx` is present:
- The pipeline automatically detects and crops `model_box` and `serial_box` for focused, high-precision OCR without surrounding clutter.
- If the detector is absent or misses a field, the pipeline automatically falls back to the universal multi-brand rule engine.
