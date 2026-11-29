"""Extra credit - Homography / perspective transform: bird's-eye view (BEV).

Pick 4 points on the ground plane in the image (a road-shaped trapezoid) in this order:
    top-left (far), top-right (far), bottom-right (near), bottom-left (near)
and tell the script the real size of that ground patch. The homography H maps image
pixels on the ground plane to metric top-down coordinates. Each detected object's
ground-contact point (bottom-centre of its box) is projected through H to get its
lateral offset and forward distance.

python src/bev.py --source samples/road.jpg --pick --width-m 6 --length-m 15 --near-m 3
python src/bev.py --source video.mp4 --src-points "540,420,740,420,1100,700,180,700" \
                  --weights weights/yolov8s.pt
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

COLORS = {"cone": (0, 140, 255), "barrier": (0, 200, 0), "stop sign": (0, 0, 255)}


def default_src(w, h):
    """Rough trapezoid - ONLY a starting guess; calibrate with --pick or --src-points."""
    return np.float32([[0.40 * w, 0.60 * h], [0.60 * w, 0.60 * h],
                       [0.95 * w, 0.95 * h], [0.05 * w, 0.95 * h]])


def ground_homography(src, width_m, length_m, px_per_m):
    """Homography from image pixels to a top-down view of size (W, H) px."""
    W, H = int(round(width_m * px_per_m)), int(round(length_m * px_per_m))
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    return cv2.getPerspectiveTransform(np.float32(src), dst), (W, H)


def pixel_to_ground(M, pt, size, px_per_m, near_m):
    """Image pixel on the ground plane -> (lateral_m, forward_m, (bev_x, bev_y)).

    forward_m is measured from the camera: the near edge of the patch lies near_m ahead.
    lateral_m > 0 means to the right of the patch centre line.
    """
    W, H = size
    x, y = cv2.perspectiveTransform(np.float32([[pt]]), M)[0, 0]
    return (x - W / 2) / px_per_m, near_m + (H - y) / px_per_m, (float(x), float(y))


def pick_points(img):
    pts = []

    def cb(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow("pick 4 ground points")
    cv2.setMouseCallback("pick 4 ground points", cb)
    print("Click: top-left(far), top-right(far), bottom-right(near), bottom-left(near). ESC to abort.")
    while len(pts) < 4:
        vis = img.copy()
        for p in pts:
            cv2.circle(vis, p, 6, (0, 0, 255), -1)
        cv2.imshow("pick 4 ground points", vis)
        if cv2.waitKey(30) == 27:
            raise SystemExit("aborted")
    cv2.destroyAllWindows()
    arr = np.float32(pts)
    print('Reuse with: --src-points "' + ",".join(str(int(v)) for v in arr.ravel()) + '"')
    return arr


def make_bev(frame, M, size, px_per_m, near_m, objects):
    """Warp frame to top-down and draw objects [(label, lateral_m, forward_m, (bx, by))]."""
    W, H = size
    bev = cv2.warpPerspective(frame, M, (W, H))
    for fwd in range(int(np.ceil(near_m)), int(near_m + H / px_per_m) + 1):
        if fwd % 5 == 0:
            y = int(H - (fwd - near_m) * px_per_m)
            cv2.line(bev, (0, y), (W, y), (255, 255, 255), 1)
            cv2.putText(bev, f"{fwd}m", (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.drawMarker(bev, (W // 2, H - 4), (255, 255, 0), cv2.MARKER_TRIANGLE_UP, 14, 2)  # robot side
    for label, lat, fwd, (bx, by) in objects:
        if 0 <= bx < W and 0 <= by < H:
            c = COLORS.get(label, (255, 255, 0))
            cv2.circle(bev, (int(bx), int(by)), 7, c, -1)
            cv2.putText(bev, f"{label.title()} {fwd:.1f}m", (int(bx) + 9, int(by) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
    return bev


def side_by_side(frame, bev, height=540):
    f = cv2.resize(frame, (int(frame.shape[1] * height / frame.shape[0]), height))
    b = cv2.resize(bev, (int(bev.shape[1] * height / bev.shape[0]), height))
    return np.hstack([f, b])


def process(frame, M, size, a, model):
    objs = []
    if model is not None:
        res = model.predict(frame, imgsz=640, conf=a.conf, verbose=False)[0]
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            label = res.names[int(box.cls[0])]
            lat, fwd, bxy = pixel_to_ground(M, ((x1 + x2) / 2, y2), size, a.px_per_m, a.near_m)
            objs.append((label, lat, fwd, bxy))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), COLORS.get(label, (255, 255, 0)), 2)
    cv2.polylines(frame, [a.src.astype(np.int32)], True, (255, 255, 0), 2)  # show the ground patch
    return side_by_side(frame, make_bev(frame, M, size, a.px_per_m, a.near_m, objs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="image or video file")
    ap.add_argument("--weights", help="optional detector; if given, objects are projected onto the BEV")
    ap.add_argument("--src-points", help='8 numbers "x,y,..." TL,TR,BR,BL of the ground patch')
    ap.add_argument("--pick", action="store_true", help="click the 4 points on the first frame")
    ap.add_argument("--width-m", type=float, default=6.0)
    ap.add_argument("--length-m", type=float, default=15.0)
    ap.add_argument("--near-m", type=float, default=3.0, help="camera-to-near-edge distance of the patch")
    ap.add_argument("--px-per-m", type=float, default=40.0)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    p = Path(a.source)
    is_img = p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    cap = None if is_img else cv2.VideoCapture(str(p))
    first = cv2.imread(str(p)) if is_img else cap.read()[1]
    if first is None:
        raise SystemExit(f"cannot read {p}")
    h, w = first.shape[:2]

    if a.pick:
        a.src = pick_points(first)
    elif a.src_points:
        a.src = np.float32([float(v) for v in a.src_points.split(",")]).reshape(4, 2)
    else:
        a.src = default_src(w, h)
        print("WARNING: using a default trapezoid - calibrate with --pick or --src-points.")
    M, size = ground_homography(a.src, a.width_m, a.length_m, a.px_per_m)

    model = None
    if a.weights:
        from ultralytics import YOLO
        model = YOLO(a.weights, task="detect")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    if is_img:
        cv2.imwrite(str(out / f"{p.stem}_bev.jpg"), process(first, M, size, a, model))
        print("saved", out / f"{p.stem}_bev.jpg")
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vis = process(frame, M, size, a, model)
        if writer is None:
            writer = cv2.VideoWriter(str(out / f"{p.stem}_bev.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     cap.get(cv2.CAP_PROP_FPS) or 30, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
    writer.release()
    print("saved", out / f"{p.stem}_bev.mp4")


if __name__ == "__main__":
    main()
