"""Fine-tune a COCO-pretrained YOLOv8 model (transfer learning)."""
import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/merged/data.yaml")
    ap.add_argument("--model", default="yolov8s.pt", help="pretrained weights (yolov8s.pt baseline, yolov8n.pt light)")
    ap.add_argument("--name", default="yolov8s", help="run name; best weights copied to weights/<name>.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--freeze", type=int, default=10, help="freeze first N layers (backbone); 0 = fine-tune all")
    ap.add_argument("--scale", type=float, default=0.5, help="scale augmentation (0.9 shrinks objects a lot)")
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                freeze=a.freeze or None, scale=a.scale, project="runs", name=a.name, exist_ok=True,
                patience=15, seed=0, plots=True)

    best = Path(model.trainer.best)   # Ultralytics knows where it saved the best weights
    Path("weights").mkdir(exist_ok=True)
    shutil.copy2(best, Path("weights") / f"{a.name}.pt")
    print(f"\nSaved weights/{a.name}.pt")


if __name__ == "__main__":
    main()
