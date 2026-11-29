"""Detect cones / barriers / stop signs and annotate each with its distance.

python src/infer.py --weights weights/yolov8s.pt --source samples/        # folder of images
python src/infer.py --weights weights/yolov8s.pt --source video.mp4
python src/infer.py --weights weights/yolov8s.pt --source 0 --show        # webcam

Focal length (pick one, best first):
  --focal-px F                      value from calibration (distance.focal_px_from_calibration)
  --focal-mm F --sensor-mm S        real camera specs
  --hfov DEG                        horizontal field of view (default 70)
"""
import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from distance import (estimate_distance, focal_px_from_fov, focal_px_from_mm)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}
COLORS = {"cone": (0, 140, 255), "barrier": (0, 200, 0), "stop sign": (0, 0, 255)}


def get_focal_px(a, width):
    if a.focal_px:
        return a.focal_px
    if a.focal_mm and a.sensor_mm:
        return focal_px_from_mm(a.focal_mm, width, a.sensor_mm)
    return focal_px_from_fov(width, a.hfov)


def annotate(frame, result, f_px):
    names = result.names
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        label = names[int(box.cls[0])]
        d = estimate_distance(label, y2 - y1, f_px)
        text = f"{label.title()}, {d:.1f}m" if d is not None else label.title()
        color = COLORS.get(label, (255, 255, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(y1 - th - bl - 4, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 4, top + th + bl + 4), color, -1)
        cv2.putText(frame, text, (x1 + 2, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def run_frame(model, frame, a):
    res = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
    return annotate(frame, res, get_focal_px(a, frame.shape[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help=".pt or .onnx")
    ap.add_argument("--source", required=True, help="image, folder, video file, or webcam index")
    ap.add_argument("--out", default="results")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--focal-px", type=float)
    ap.add_argument("--focal-mm", type=float)
    ap.add_argument("--sensor-mm", type=float)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    model = YOLO(a.weights, task="detect")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    p = Path(a.source)
    if a.source.isdigit() or p.suffix.lower() in VID_EXT:
        cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else str(p))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        name = "webcam" if a.source.isdigit() else p.stem
        writer = cv2.VideoWriter(str(out / f"{name}_annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
        n, t0 = 0, time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = run_frame(model, frame, a)
            writer.write(frame)
            n += 1
            if a.show:
                cv2.imshow("detections", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        cap.release()
        writer.release()
        print(f"{n} frames, {n / (time.perf_counter() - t0):.1f} FPS -> {out}/{name}_annotated.mp4")
    else:
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
        for f in files:
            frame = cv2.imread(str(f))
            if frame is None:
                print("skip (unreadable):", f)
                continue
            cv2.imwrite(str(out / f"{f.stem}_annotated.jpg"), run_frame(model, frame, a))
            print("saved", out / f"{f.stem}_annotated.jpg")


if __name__ == "__main__":
    main()
