"""Copy-paste augmentation for cones.

The cone dataset consists of close-up crops whose boxes cover the whole image, so a model
trained on it never learns to find a SMALL cone inside a street scene. This script builds
realistic training images by pasting cone crops (feathered edges, random size / position /
brightness / flip) onto real street scenes taken from the barrier dataset, with exact boxes.
Only the train split is touched; validation stays untouched.

python src/synth_cones.py --data data/merged --n 1500 --preview 6
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def read_labels(p):
    return [l.split() for l in p.read_text().splitlines() if len(l.split()) >= 5]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_crop(img_path, row):
    im = cv2.imread(str(img_path))
    if im is None:
        return None
    H, W = im.shape[:2]
    x, y, w, h = (float(v) for v in row[1:5])
    x1, y1 = max(int((x - w / 2) * W), 0), max(int((y - h / 2) * H), 0)
    x2, y2 = min(int((x + w / 2) * W), W), min(int((y + h / 2) * H), H)
    c = im[y1:y2, x1:x2]
    if c.shape[0] < 24 or c.shape[1] < 12:
        return None
    m = int(0.08 * min(c.shape[:2]))                  # trim edge pixels (rotation borders live here)
    c = c[m:c.shape[0] - m, m:c.shape[1] - m]
    if c.shape[0] < 20 or c.shape[1] < 10:
        return None
    if (c.max(axis=2) < 25).mean() > 0.03:            # black padding from rotation augmentation
        return None
    return c


def paste(bg, crop, taken, rng):
    """Paste one cone crop; returns its pixel box (x1, y1, x2, y2) or None."""
    H, W = bg.shape[:2]
    ch = min(int(rng.uniform(0.05, 0.35) * H), int(1.5 * crop.shape[0]))   # avoid blurry upscaling
    cw = int(ch * crop.shape[1] / crop.shape[0])
    if ch < 16 or cw < 8 or cw > 0.5 * W:
        return None
    for _ in range(10):
        x1 = rng.randint(0, W - cw)
        y1 = rng.randint(int(0.3 * H), H - ch)       # cones stand on the ground: lower part
        box = (x1, y1, x1 + cw, y1 + ch)
        if all(iou(box, t) < 0.05 for t in taken):
            break
    else:
        return None
    patch = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        patch = patch[:, ::-1]
    patch = np.clip(patch.astype(np.float32) * rng.uniform(0.7, 1.3), 0, 255)
    # oval, feathered mask: no rectangular paste border, crop background fades into the scene
    m = np.zeros((ch, cw), np.float32)
    cv2.ellipse(m, (cw // 2, ch // 2), (max(1, int(0.46 * cw)), max(1, int(0.48 * ch))), 0, 0, 360, 1.0, -1)
    k = 2 * max(1, int(0.12 * min(ch, cw))) + 1
    alpha = cv2.GaussianBlur(m, (k, k), 0)[..., None]
    roi = bg[y1:y1 + ch, x1:x1 + cw].astype(np.float32)
    patch = np.clip(patch + 0.6 * (roi.mean(axis=(0, 1)) - patch.mean(axis=(0, 1))), 0, 255)  # match local colour
    bg[y1:y1 + ch, x1:x1 + cw] = (alpha * patch + (1 - alpha) * roi).astype(np.uint8)
    return box


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/merged")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--max-cones", type=int, default=4)
    ap.add_argument("--preview", type=int, default=6, help="save N images with boxes drawn to results/")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    root = Path(a.data)
    imgs, lbls = root / "images" / "train", root / "labels" / "train"
    img_of = {p.stem: p for p in imgs.iterdir() if p.suffix.lower() in IMG_EXT}
    crops, scenes = [], []
    for lf in lbls.glob("*.txt"):
        if lf.stem.startswith("synth_") or lf.stem not in img_of:
            continue
        cls = {int(r[0]) for r in read_labels(lf)}
        if cls == {0}:
            crops.append(lf)                 # cone-only crop images
        elif cls == {1}:
            scenes.append(lf)                # barrier-only street scenes
    if not crops or not scenes:
        raise SystemExit(f"need cone crops and barrier scenes (found {len(crops)} / {len(scenes)})")
    print(f"{len(crops)} cone crops, {len(scenes)} barrier scenes")

    Path("results").mkdir(exist_ok=True)
    made = 0
    for i in range(a.n):
        slf = rng.choice(scenes)
        bg = cv2.imread(str(img_of[slf.stem]))
        if bg is None:
            continue
        H, W = bg.shape[:2]
        if (bg.min(axis=2) > 235).mean() > 0.15 or (bg.max(axis=2) < 25).mean() > 0.10:
            continue                                  # white catalogue shots / padded images
        rows = read_labels(slf)
        taken = [((float(r[1]) - float(r[3]) / 2) * W, (float(r[2]) - float(r[4]) / 2) * H,
                  (float(r[1]) + float(r[3]) / 2) * W, (float(r[2]) + float(r[4]) / 2) * H) for r in rows]
        new = []
        for _ in range(rng.randint(1, a.max_cones)):
            clf = rng.choice(crops)
            crop = load_crop(img_of[clf.stem], rng.choice(read_labels(clf)))
            if crop is None:
                continue
            box = paste(bg, crop, taken + new, rng)
            if box:
                new.append(box)
        if not new:
            continue
        lines = [" ".join(r[:5]) for r in rows]
        lines += [f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                  for x1, y1, x2, y2 in new]
        name = f"synth_{made:05d}"
        cv2.imwrite(str(imgs / f"{name}.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (lbls / f"{name}.txt").write_text("\n".join(lines) + "\n")
        if made < a.preview:
            vis = bg.copy()
            for x1, y1, x2, y2 in new:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 140, 255), 2)
            cv2.imwrite(f"results/synth_preview_{made}.jpg", vis)
        made += 1
    print(f"added {made} synthetic images to {imgs}")


if __name__ == "__main__":
    main()
