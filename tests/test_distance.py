import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distance import (estimate_distance, focal_px_from_calibration,
                      focal_px_from_fov, focal_px_from_mm)


def test_fov_focal():
    assert math.isclose(focal_px_from_fov(1280, 90), 640, rel_tol=1e-9)  # 90 deg -> f = W/2


def test_mm_focal():
    assert math.isclose(focal_px_from_mm(4.0, 1920, 6.4), 1200, rel_tol=1e-9)


def test_distance_roundtrip():
    f = focal_px_from_calibration(box_h_px=140, known_dist_m=3.5, real_h_m=0.70)
    assert math.isclose(estimate_distance("cone", 140, f), 3.5, rel_tol=1e-9)
    assert math.isclose(estimate_distance("cone", 70, f), 7.0, rel_tol=1e-9)  # 2x far -> half height


def test_unknown_or_degenerate():
    assert estimate_distance("dog", 100, 1000) is None
    assert estimate_distance("cone", 0, 1000) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all distance tests passed")
