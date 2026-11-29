"""Extra credit - Optical flow: track cones (and other objects) across frames.

Detector runs every N frames; in between, Lucas-Kanade optical flow moves each box.
Camera ego-motion is estimated from background flow and subtracted, so a cone that is
merely passing by because the robot moves is NOT flagged - only genuinely moving ones are.

python src/flow.py --weights weights/yolov8s.pt --source video.mp4 --classes cone
"""
import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from distance import estimate_distance, focal_px_from_fov

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Track:
    def __init__(self, tid, label, box, gray):
        self.id, self.label = tid, label
        self.trail = deque(maxlen=40)
        self.vel = np.zeros(2)          # px/frame, relative to background (ego-motion removed)
        self.since_det = 0
        self.refresh(box, gray)

    def refresh(self, box, gray):
        """Reset box from a detection and re-seed the tracked feature points inside it."""
        self.box = np.array(box, dtype=np.float32)
        self.since_det = 0
        x1, y1, x2, y2 = (int(v) for v in self.box)
        mask = np.zeros_like(gray)
        mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 255
        pts = cv2.goodFeaturesToTrack(gray, 30, 0.01, 4, mask=mask)
        if pts is None:                 # textureless: fall back to centre + inset corners
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = (x2 - x1) / 4, (y2 - y1) / 4
            pts = np.float32([[cx, cy], [cx - dx, cy - dy], [cx + dx, cy - dy],
                              [cx - dx, cy + dy], [cx + dx, cy + dy]]).reshape(-1, 1, 2)
        self.pts = pts.astype(np.float32)

    @property
    def center(self):
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


class Tracker:
    def __init__(self, move_thresh=1.5, max_age=15, iou_thresh=0.3):
        self.tracks, self.next_id = [], 0
        self.move_thresh, self.max_age, self.iou_thresh = move_thresh, max_age, iou_thresh

    def _ego_motion(self, prev, gray):
        """Median background flow on a grid, ignoring points inside tracked boxes."""
        h, w = gray.shape
        ys, xs = np.mgrid[20:h - 20:40, 20:w - 20:40]
        pts = np.float32(np.stack([xs.ravel(), ys.ravel()], 1))
        keep = [not any(t.box[0] <= x <= t.box[2] and t.box[1] <= y <= t.box[3] for t in self.tracks)
                for x, y in pts]
        pts = pts[keep].reshape(-1, 1, 2)
        if len(pts) < 4:
            return np.zeros(2)
        new, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **LK)
        good = st.ravel() == 1
        if good.sum() < 4:
            return np.zeros(2)
        return np.median((new[good] - pts[good]).reshape(-1, 2), axis=0)

    def update(self, prev_gray, gray, dets=None):
        """dets: list of (label, (x1, y1, x2, y2)) on detection frames, else None."""
        h, w = gray.shape
        if prev_gray is not None and self.tracks:
            ego = self._ego_motion(prev_gray, gray)
            for t in self.tracks:
                t.since_det += 1
                new, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, t.pts, None, **LK)
                good = st.ravel() == 1
                if good.sum() >= 2:
                    d = np.median((new[good] - t.pts[good]).reshape(-1, 2), axis=0)
                    t.box += np.float32([d[0], d[1], d[0], d[1]])
                    t.pts = new[good].reshape(-1, 1, 2)
                    t.vel = 0.7 * t.vel + 0.3 * (d - ego)     # smoothed relative velocity
                t.trail.append(t.center)

        if dets is not None:
            unmatched = list(range(len(dets)))
            for t in self.tracks:
                best, bi = 0.0, None
                for i in unmatched:
                    if dets[i][0] == t.label:
                        v = iou(t.box, dets[i][1])
                        if v > best:
                            best, bi = v, i
                if bi is not None and best >= self.iou_thresh:
                    t.refresh(dets[bi][1], gray)
                    unmatched.remove(bi)
            for i in unmatched:
                self.tracks.append(Track(self.next_id, dets[i][0], dets[i][1], gray))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.since_det <= self.max_age
                       and 0 <= t.center[0] < w and 0 <= t.center[1] < h]
        return self.tracks

    def is_moving(self, t):
        return float(np.linalg.norm(t.vel)) > self.move_thresh


def draw(frame, tracker, f_px):
    for t in tracker.tracks:
        x1, y1, x2, y2 = (int(v) for v in t.box)
        moving = tracker.is_moving(t)
        color = (0, 0, 255) if moving else (0, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        d = estimate_distance(t.label, y2 - y1, f_px)
        txt = f"#{t.id} {t.label.title()}" + (f", {d:.1f}m" if d else "") + (" MOVING" if moving else "")
        cv2.putText(frame, txt, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if len(t.trail) > 1:
            cv2.polylines(frame, [np.int32(t.trail)], False, color, 2)
        cx, cy = (int(v) for v in t.center)
        cv2.arrowedLine(frame, (cx, cy), (int(cx + 8 * t.vel[0]), int(cy + 8 * t.vel[1])), (255, 0, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="video file or webcam index")
    ap.add_argument("--classes", nargs="+", default=["cone"])
    ap.add_argument("--detect-every", type=int, default=5)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--move-thresh", type=float, default=1.5, help="px/frame relative to background")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights, task="detect")
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f_px = focal_px_from_fov(w, a.hfov)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    name = "webcam" if a.source.isdigit() else Path(a.source).stem
    writer = cv2.VideoWriter(str(out / f"{name}_flow.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             cap.get(cv2.CAP_PROP_FPS) or 30, (w, h))
    tracker, prev, n, moving_ids = Tracker(a.move_thresh), None, 0, set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dets = None
        if n % a.detect_every == 0:
            res = model.predict(frame, imgsz=640, conf=a.conf, verbose=False)[0]
            dets = [(res.names[int(b.cls[0])], tuple(b.xyxy[0].tolist())) for b in res.boxes
                    if res.names[int(b.cls[0])] in a.classes]
        tracker.update(prev, gray, dets)
        moving_ids |= {t.id for t in tracker.tracks if tracker.is_moving(t)}
        writer.write(draw(frame, tracker, f_px))
        prev, n = gray, n + 1
    writer.release()
    print(f"{n} frames; {tracker.next_id} objects tracked; moving ids: {sorted(moving_ids) or 'none'}")
    print("saved", out / f"{name}_flow.mp4")


if __name__ == "__main__":
    main()
