"""Extra credit - Epipolar geometry: metric depth from a rectified stereo pair.

For a rectified pair the epipolar lines are horizontal, so matching is a 1-D search along
each row and  Z = f * B / d  (derivation in docs/epipolar_geometry.md).

python src/stereo_depth.py --left L.png --right R.png --focal-px 700 --baseline-m 0.12
python src/stereo_depth.py --left L.png --right R.png --focal-px 700 --baseline-m 0.12 \
       --weights weights/yolov8s.pt        # depth of every detected object from stereo
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def compute_disparity(left_gray, right_gray, num_disp=128, block=5):
    """Semi-global block matching. Returns disparity in pixels (NaN where invalid)."""
    num_disp = int(np.ceil(num_disp / 16) * 16)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block,
        P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0
    disp[disp <= 0] = np.nan
    return disp


def depth_from_disparity(disp, f_px, baseline_m):
    """Z = f * B / d."""
    return f_px * baseline_m / disp


def depth_error(Z, f_px, baseline_m, disp_err_px=1.0):
    """First-order error: dZ = Z^2 / (f B) * dd  (error grows with the square of depth)."""
    return Z ** 2 * disp_err_px / (f_px * baseline_m)


def box_depth(depth, box, shrink=0.3):
    """Median depth over the central part of a box (robust to background pixels at edges)."""
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * shrink / 2, (y2 - y1) * shrink / 2
    roi = depth[int(y1 + dy):int(y2 - dy), int(x1 + dx):int(x2 - dx)]
    return float(np.nanmedian(roi)) if roi.size and np.isfinite(roi).any() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--focal-px", type=float, required=True)
    ap.add_argument("--baseline-m", type=float, required=True)
    ap.add_argument("--num-disp", type=int, default=128)
    ap.add_argument("--weights")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    L, R = cv2.imread(a.left), cv2.imread(a.right)
    disp = compute_disparity(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY),
                             cv2.cvtColor(R, cv2.COLOR_BGR2GRAY), a.num_disp)
    depth = depth_from_disparity(disp, a.focal_px, a.baseline_m)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    vis = np.nan_to_num(np.clip(depth, 0, 30) / 30 * 255).astype(np.uint8)
    cv2.imwrite(str(out / "stereo_depth.png"), cv2.applyColorMap(vis, cv2.COLORMAP_TURBO))

    if a.weights:
        from ultralytics import YOLO
        res = YOLO(a.weights, task="detect").predict(L, imgsz=640, conf=a.conf, verbose=False)[0]
        for b in res.boxes:
            box = b.xyxy[0].tolist()
            z = box_depth(depth, box)
            label = res.names[int(b.cls[0])].title()
            txt = f"{label}, {z:.1f}m (stereo)" if z else label
            cv2.rectangle(L, tuple(int(v) for v in box[:2]), tuple(int(v) for v in box[2:]), (0, 200, 0), 2)
            cv2.putText(L, txt, (int(box[0]), max(int(box[1]) - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 200, 0), 2, cv2.LINE_AA)
            print(txt)
        cv2.imwrite(str(out / "stereo_annotated.jpg"), L)
    print("saved", out / "stereo_depth.png")


if __name__ == "__main__":
    main()
