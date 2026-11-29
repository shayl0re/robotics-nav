"""Pinhole-camera distance estimation.

For an upright object of known real height H (m) that appears h pixels tall:

        Z = f_px * H / h

where f_px is the focal length expressed in pixels.
"""
import math

# Assumed real-world heights in metres (state these assumptions in the report).
REAL_HEIGHTS_M = {
    "cone": 0.70,       # standard 70 cm road cone
    "barrier": 1.00,    # typical road barrier / barricade height
    "stop sign": 0.75,  # 30-inch stop sign (sign face height)
}


def focal_px_from_fov(img_width_px: float, hfov_deg: float = 70.0) -> float:
    """f_px = (W / 2) / tan(HFOV / 2). Use when only the field of view is known."""
    return (img_width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def focal_px_from_mm(f_mm: float, img_width_px: float, sensor_width_mm: float) -> float:
    """f_px = f_mm * W_px / sensor_width_mm (uses real camera specs)."""
    return f_mm * img_width_px / sensor_width_mm


def focal_px_from_calibration(box_h_px: float, known_dist_m: float, real_h_m: float) -> float:
    """Calibrate from one photo: object of height real_h_m at known_dist_m appears box_h_px tall."""
    return box_h_px * known_dist_m / real_h_m


def estimate_distance(label: str, box_h_px: float, f_px: float):
    """Distance in metres, or None if the class has no known height / box is degenerate."""
    h_real = REAL_HEIGHTS_M.get(label.lower())
    if h_real is None or box_h_px <= 1:
        return None
    return f_px * h_real / box_h_px
