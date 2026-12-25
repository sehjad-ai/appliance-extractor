"""Train YOLO model for appliance model and serial number detection.

Usage:
  python scripts/train_detector.py --data dataset/data.yaml --epochs 30 --imgsz 640
"""
import argparse
import os
import shutil


def train_yolo(data_yaml: str, epochs: int = 30, imgsz: int = 640, base_model: str = "yolov8n.pt", device: str = "", export_onnx: bool = False):
    from ultralytics import YOLO

    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)

    print(f"Loading base model: {base_model}...")
    model = YOLO(base_model)

    print(f"Starting training on {data_yaml} for {epochs} epochs...")
    train_args = {
        "data": data_yaml,
        "epochs": epochs,
        "imgsz": imgsz,
        "plots": True,
        "save": True,
    }
    if device:
        train_args["device"] = device

    results = model.train(**train_args)

    best_pt = os.path.join(model.trainer.save_dir, "weights", "best.pt")
    target_pt = os.path.join(models_dir, "label_detector.pt")
    if os.path.exists(best_pt):
        tmp_pt = target_pt + ".tmp"
        shutil.copy2(best_pt, tmp_pt)
        os.replace(tmp_pt, target_pt)
        print(f"Copied best PyTorch weights to {target_pt}")

    # Optional ONNX export (disabled by default: protobuf 3.20.2 required by PaddlePaddle does not support ultralytics ONNX export)
    if export_onnx:
        print("Exporting trained model to ONNX...")
        try:
            exported_path = model.export(format="onnx", imgsz=imgsz)
            target_onnx = os.path.join(models_dir, "label_detector.onnx")
            if os.path.exists(exported_path):
                shutil.copy2(exported_path, target_onnx)
                print(f"Successfully exported ONNX model to {target_onnx}")
        except Exception as e:
            print(f"ONNX export skipped: {e}")

    print("\nTraining complete! Saved PyTorch detector to models/label_detector.pt.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/data.yaml", help="Path to data.yaml dataset config")
    ap.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    ap.add_argument("--imgsz", type=int, default=640, help="Image size for training")
    ap.add_argument("--base-model", default="yolov8n.pt", help="Base pretrained weights (yolov8n.pt, yolov11n.pt)")
    ap.add_argument("--device", default="", help="Device: 'cpu', '0', etc. Defaults to auto-detect")
    ap.add_argument("--export-onnx", action="store_true", help="Also attempt ONNX export (requires newer protobuf)")
    args = ap.parse_args()

    train_yolo(
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        base_model=args.base_model,
        device=args.device,
        export_onnx=args.export_onnx,
    )


if __name__ == "__main__":
    main()
