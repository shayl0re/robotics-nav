"""Ground-truth sanity checks for the extra-credit modules (synthetic data, known answers).

Writes results/extra/{stereo,bev,flow}_synthetic.png and prints measured vs true values.
python tests/make_extra_demos.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bev import ground_homography, pixel_to_ground
from flow import Tracker, draw
from stereo_depth import compute_disparity, depth_from_disparity

OUT = ROOT / "results" / "extra"
OUT.mkdir(parents=True, exist_ok=True)


def label(img, text, y=28):
    cv2.rectangle(img, (0, y - 22), (img.shape[1], y + 8), (0, 0, 0), -1)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def texture(h, w, seed):
    img = np.random.default_rng(seed).integers(0, 255, (h, w), dtype=np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 1.2)


# ---------------------------------------------------------------- 1. epipolar geometry / stereo
def stereo_demo():
    f_px, B = 700.0, 0.12
    d_bg, d_fg = 12, 30                                   # disparities (px) of background / near object
    L = texture(480, 640, 1)
    R = np.roll(L, -d_bg, axis=1)
    x1, y1, x2, y2 = 220, 140, 420, 340                   # near object
    R[y1:y2, x1 - d_fg:x2 - d_fg] = L[y1:y2, x1:x2]
    disp = compute_disparity(L, R, num_disp=64)
    Z = depth_from_disparity(disp, f_px, B)
    z_fg = float(np.nanmedian(Z[y1 + 40:y2 - 40, x1 + 40:x2 - 40]))
    z_bg = float(np.nanmedian(Z[20:100, 40:600]))
    t_fg, t_bg = f_px * B / d_fg, f_px * B / d_bg
    print(f"[stereo] f={f_px:.0f}px B={B}m | near object: measured {z_fg:.2f} m, true {t_fg:.2f} m"
          f" | background: measured {z_bg:.2f} m, true {t_bg:.2f} m")
    vis = np.nan_to_num(np.clip(Z, 0, 10) / 10 * 255).astype(np.uint8)
    cmap = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    panel = np.hstack([cv2.cvtColor(L, cv2.COLOR_GRAY2BGR), cmap])
    label(panel, f"left image (synthetic)  |  depth Z=fB/d: near {z_fg:.2f}m (true {t_fg:.2f}), far {z_bg:.2f}m (true {t_bg:.2f})")
    cv2.imwrite(str(OUT / "stereo_synthetic.png"), panel)
    return abs(z_fg - t_fg), abs(z_bg - t_bg)


# ---------------------------------------------------------------- 2. homography / bird's-eye view
def bev_demo():
    ppm, width_m, length_m, near_m = 40, 6.0, 15.0, 3.0
    W, H = int(width_m * ppm), int(length_m * ppm)
    top = np.zeros((H, W, 3), np.uint8)                    # ground checkerboard, 1 m squares
    for r in range(int(length_m)):
        for c in range(int(width_m)):
            top[r * ppm:(r + 1) * ppm, c * ppm:(c + 1) * ppm] = (200, 200, 200) if (r + c) % 2 else (90, 90, 90)
    # camera view of that ground plane: a fixed perspective ("ground truth" camera)
    src = np.float32([[270, 200], [370, 200], [600, 450], [40, 450]])   # TL, TR, BR, BL in the image
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    cam = cv2.warpPerspective(top, cv2.getPerspectiveTransform(dst, src), (640, 480))
    # object standing at a known ground position (lateral +1.0 m, 9.0 m ahead of the camera)
    lat_true, fwd_true = 1.0, 9.0
    bx, by = W / 2 + lat_true * ppm, H - (fwd_true - near_m) * ppm
    px = cv2.perspectiveTransform(np.float32([[[bx, by]]]), cv2.getPerspectiveTransform(dst, src))[0, 0]
    cv2.circle(cam, (int(px[0]), int(px[1])), 6, (0, 0, 255), -1)
    # now recover with the project's own code
    M, size = ground_homography(src, width_m, length_m, ppm)
    bev = cv2.warpPerspective(cam, M, size)
    lat, fwd, _ = pixel_to_ground(M, (float(px[0]), float(px[1])), size, ppm, near_m)
    print(f"[bev] object ground position: recovered lateral {lat:+.2f} m, forward {fwd:.2f} m"
          f" (true {lat_true:+.2f} m, {fwd_true:.2f} m)")
    cam_vis = cam.copy()
    cv2.polylines(cam_vis, [src.astype(np.int32)], True, (255, 255, 0), 2)
    left = label(cam_vis, "camera view (perspective)")
    right = label(cv2.resize(bev, (int(W * 480 / H), 480)), "BEV")
    cv2.imwrite(str(OUT / "bev_synthetic.png"), np.hstack([left, right]))
    return abs(lat - lat_true), abs(fwd - fwd_true)


# ---------------------------------------------------------------- 3. optical flow tracking
def flow_demo():
    def run(shift_per_frame, obj_dx):
        bg, patch = texture(480, 640, 2), texture(60, 60, 3)
        tracker, prev, shift, gray = Tracker(), None, 0, None
        for i in range(14):
            x = 200 + obj_dx * i
            f = bg.copy()
            f[200:260, x:x + 60] = patch
            gray = np.roll(f, shift, axis=1)
            dets = [("cone", (x + shift, 200, x + shift + 60, 260))] if i == 0 else None
            tracker.update(prev, gray, dets)
            prev, shift = gray, shift + shift_per_frame
        frame = draw(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), tracker, f_px=700)
        t = tracker.tracks[0]
        return frame, tracker.is_moving(t), float(np.linalg.norm(t.vel))
    a, mov_a, va = run(0, 5)
    b, mov_b, vb = run(4, 0)
    print(f"[flow] cone moving, camera still : flagged MOVING={mov_a} (relative speed {va:.1f} px/frame)")
    print(f"[flow] cone still, camera panning: flagged MOVING={mov_b} (relative speed {vb:.1f} px/frame)")
    label(a, "cone moves, camera still -> MOVING")
    label(b, "cone still, camera pans -> not moving")
    cv2.imwrite(str(OUT / "flow_synthetic.png"), np.hstack([a, b]))
    return mov_a, mov_b


if __name__ == "__main__":
    ez = stereo_demo()
    eb = bev_demo()
    mv = flow_demo()
    assert max(ez) < 0.3, ez
    assert max(eb) < 0.05, eb
    assert mv == (True, False), mv
    print("all synthetic ground-truth checks passed; images in", OUT)
