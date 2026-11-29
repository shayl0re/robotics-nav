"""Synthetic tests for the extra-credit modules (no dataset / model / GPU needed)."""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bev import ground_homography, pixel_to_ground
from flow import Tracker
from stereo_depth import box_depth, compute_disparity, depth_error, depth_from_disparity


def texture(h=480, w=640, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w), dtype=np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 1.2)


# ---- homography / BEV
def test_bev_corners_and_forward_distance():
    src = [[300, 200], [500, 200], [700, 450], [100, 450]]
    M, (W, H) = ground_homography(src, width_m=6, length_m=15, px_per_m=40)
    assert (W, H) == (240, 600)
    lat, fwd, _ = pixel_to_ground(M, (300, 200), (W, H), 40, near_m=3)   # far-left corner
    assert math.isclose(lat, -3, abs_tol=1e-3) and math.isclose(fwd, 18, abs_tol=1e-3)
    lat, fwd, _ = pixel_to_ground(M, (700, 450), (W, H), 40, near_m=3)   # near-right corner
    assert math.isclose(lat, 3, abs_tol=1e-3) and math.isclose(fwd, 3, abs_tol=1e-3)


# ---- stereo
def test_stereo_depth_matches_f_B_over_d():
    left = texture(seed=1)
    d_true = 20
    right = np.roll(left, -d_true, axis=1)                 # x_R = x_L - d
    disp = compute_disparity(left, right, num_disp=64)
    d_med = float(np.nanmedian(disp[100:380, 150:550]))
    assert abs(d_med - d_true) < 1.0, d_med
    Z = depth_from_disparity(disp, f_px=700, baseline_m=0.12)
    z = box_depth(Z, (150, 100, 550, 380))
    assert abs(z - 700 * 0.12 / d_true) < 0.3, z
    assert math.isclose(depth_error(5.0, 700, 0.12, 1.0), 25 / 84, rel_tol=1e-9)


# ---- optical flow tracker
def make_frame(bg, patch, x, y, shift=0):
    f = bg.copy()
    f[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
    return np.roll(f, shift, axis=1)


def run(shift_per_frame, obj_dx):
    bg, patch = texture(seed=2), texture(60, 60, seed=3)
    tracker, prev, shift = Tracker(), None, 0
    for i in range(12):
        x = 200 + obj_dx * i
        gray = make_frame(bg, patch, x, 200, shift)
        dets = [("cone", (x + shift, 200, x + shift + 60, 260))] if i == 0 else None
        tracker.update(prev, gray, dets)
        prev, shift = gray, shift + shift_per_frame
    return tracker


def test_flow_moving_object_static_camera():
    t = run(shift_per_frame=0, obj_dx=5)
    tr = t.tracks[0]
    assert abs((tr.box[0] - 200) - 55) < 6, tr.box          # moved ~ 11 frames * 5 px
    assert t.is_moving(tr), tr.vel


def test_flow_static_object_moving_camera_not_flagged():
    t = run(shift_per_frame=4, obj_dx=0)
    tr = t.tracks[0]
    assert not t.is_moving(tr), tr.vel                      # ego-motion removed


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all extra-credit tests passed")
