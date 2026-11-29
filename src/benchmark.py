"""Edge-optimisation benchmark: FPS (CPU & GPU), mAP and model size for every variant.

Variants compared against the FP32 baseline:
  * FP16 (GPU)                      - half precision
  * lightweight backbone (--light)  - e.g. YOLOv8n vs YOLOv8s
  * pruned (global L1, unstructured)
  * ONNX FP32 / ONNX INT8 (static post-training quantization, CPU)

python src/benchmark.py --baseline weights/yolov8s.pt --light weights/yolov8n.pt
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import yaml
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------- helpers
def val_images(data_yaml, n):
    cfg = yaml.safe_load(Path(data_yaml).read_text())
    d = Path(cfg.get("path", Path(data_yaml).parent)) / cfg["val"]
    files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
    return files[:n]


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    img = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = img
    return canvas


def size_mb(path):
    return Path(path).stat().st_size / 1e6


def time_fps(model, imgs, device, half=False, imgsz=640, warmup=10, runs=100):
    sync = (lambda: torch.cuda.synchronize()) if device != "cpu" else (lambda: None)
    for i in range(warmup):
        model.predict(imgs[i % len(imgs)], imgsz=imgsz, device=device, half=half, verbose=False)
    sync()
    t0 = time.perf_counter()
    for i in range(runs):
        model.predict(imgs[i % len(imgs)], imgsz=imgsz, device=device, half=half, verbose=False)
    sync()
    return runs / (time.perf_counter() - t0)


def eval_map(path, data, device, imgsz, onnx):
    m = YOLO(path, task="detect")
    r = m.val(data=data, imgsz=imgsz, device=device, batch=1 if onnx else 16,
              verbose=False, plots=False)
    return float(r.box.map50)


# ---------------------------------------------------------------- variants
def export_onnx(pt, imgsz):
    return YOLO(pt).export(format="onnx", imgsz=imgsz, opset=17, dynamic=False, simplify=False)


class Calib(CalibrationDataReader):
    def __init__(self, onnx_path, files, imgsz):
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.name, self.imgsz, self.it = sess.get_inputs()[0].name, imgsz, iter(files)

    def get_next(self):
        f = next(self.it, None)
        if f is None:
            return None
        img = letterbox(cv2.imread(str(f)), self.imgsz)[:, :, ::-1]          # BGR -> RGB
        x = np.ascontiguousarray(img.transpose(2, 0, 1), np.float32)[None] / 255.0
        return {self.name: x}


def quantize_int8(onnx_fp32, files, imgsz):
    """Static INT8 post-training quantization of Conv layers (detect-head maths stays FP32)."""
    out = str(Path(onnx_fp32).with_name(Path(onnx_fp32).stem + "_int8.onnx"))
    quantize_static(onnx_fp32, out, Calib(onnx_fp32, files, imgsz),
                    quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv"],
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    return out


def prune_model(pt, amount):
    """Global L1 unstructured pruning of all Conv2d weights. Returns (path, sparsity)."""
    y = YOLO(pt)
    convs = [(m, "weight") for m in y.model.modules() if isinstance(m, nn.Conv2d)]
    prune.global_unstructured(convs, pruning_method=prune.L1Unstructured, amount=amount)
    zeros = total = 0
    for m, _ in convs:
        prune.remove(m, "weight")
        zeros += int((m.weight == 0).sum())
        total += m.weight.numel()
    out = str(Path(pt).with_name(Path(pt).stem + f"_pruned{int(amount * 100)}.pt"))
    y.save(out)
    return out, zeros / total


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--light", help="weights of the lightweight-backbone model")
    ap.add_argument("--data", default="data/merged/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--prune", type=float, default=0.3)
    ap.add_argument("--calib-images", type=int, default=64)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    gpu = torch.cuda.is_available()
    ort_gpu = "CUDAExecutionProvider" in ort.get_available_providers()
    files = val_images(a.data, max(a.calib_images, 32))
    imgs = [cv2.imread(str(f)) for f in files[:32]]
    map_dev = "0" if gpu else "cpu"

    print("Exporting ONNX + INT8 ...")
    onnx32 = onnx8 = pruned = None
    try:
        onnx32 = export_onnx(a.baseline, a.imgsz)
        onnx8 = quantize_int8(onnx32, files[:a.calib_images], a.imgsz)
    except Exception as e:
        print(f"  ONNX / INT8 step failed ({e}); continuing with the other variants")
    try:
        print(f"Pruning {a.prune:.0%} ...")
        pruned, sparsity = prune_model(a.baseline, a.prune)
        print(f"  actual conv sparsity: {sparsity:.1%}")
    except Exception as e:
        print(f"  pruning failed ({e}); continuing")

    cpu, g = ["cpu"], (["0"] if gpu else [])
    variants = [("Baseline FP32", a.baseline, False, cpu + g, False)]
    if gpu:
        variants.append(("FP16", a.baseline, False, g, True))
    if a.light:
        variants.append(("Lightweight backbone FP32", a.light, False, cpu + g, False))
    if pruned:
        variants.append((f"Pruned {int(a.prune * 100)}% (unstructured)", pruned, False, cpu + g, False))
    if onnx32:
        variants.append(("ONNX FP32", onnx32, True, cpu + (g if ort_gpu else []), False))
    if onnx8:
        variants.append(("ONNX INT8 (static PTQ)", onnx8, True, cpu, False))

    rows = []
    for name, path, is_onnx, devs, half in variants:
        try:
            m50 = eval_map(path, a.data, "cpu" if is_onnx else map_dev, a.imgsz, is_onnx)
        except Exception as e:  # keep going if one variant fails
            print(f"  mAP failed for {name}: {e}")
            m50 = float("nan")
        model = YOLO(path, task="detect")
        for dev in devs:
            try:
                fps = time_fps(model, imgs, dev, half, a.imgsz, runs=a.runs)
            except Exception as e:
                print(f"  FPS failed for {name} on {dev}: {e}")
                fps = float("nan")
            rows.append({"variant": name, "device": "CPU" if dev == "cpu" else "GPU",
                         "fps": round(fps, 1), "map50": round(m50, 4), "size_mb": round(size_mb(path), 1)})
            print(f"{name:34s} {rows[-1]['device']}  {fps:7.1f} FPS  mAP50={m50:.3f}  {size_mb(path):.1f} MB")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    with open(out / "benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| Variant | Device | FPS | mAP@0.5 | Size (MB) |", "|---|---|---|---|---|"]
    md += [f"| {r['variant']} | {r['device']} | {r['fps']} | {r['map50']} | {r['size_mb']} |" for r in rows]
    (out / "benchmark.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md) + f"\n\nSaved {out}/benchmark.csv and {out}/benchmark.md")


if __name__ == "__main__":
    main()
