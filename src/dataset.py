"""Build one 3-class YOLO dataset (cone / barrier / stop sign).

BDD100K has no cone / barrier / stop-sign classes, so we merge public
YOLO-format datasets (e.g. from Roboflow Universe) and remap their class names.

Examples
--------
# download from Roboflow (workspace/project/version) and merge
python src/dataset.py --roboflow ws1/traffic-cones/3 --roboflow ws2/stop-signs/1 \
    --roboflow ws3/road-barriers/2 --api-key YOUR_KEY

# or merge folders you already downloaded (each must contain data.yaml)
python src/dataset.py --local data/raw/cones --local data/raw/signs

# when a dataset's class names are meaningless (e.g. '3', 'object'), force the mapping:
#   SOURCE=label           every class in that dataset becomes <label>
#   SOURCE=label:2         only class id 2 becomes <label>   (ids: 2,3)
# labels: cone, barrier, stop_sign
python src/dataset.py --local data/raw/cones --local data/raw/signs=stop_sign \
    --local data/raw/barricade=barrier:2
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml

CLASSES = ["cone", "barrier", "stop sign"]
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def map_name(name: str):
    """Map a source class name to our class id, or None to drop it."""
    n = " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())
    if "cone" in n or "pylon" in n:
        return 0
    if "barrier" in n or "barricade" in n:
        return 1
    if n in ("stop", "stopsign") or "stop sign" in n:
        return 2
    return None


def load_names(src: Path) -> dict:
    cfg = yaml.safe_load((src / "data.yaml").read_text())
    names = cfg["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {int(k): v for k, v in names.items()}


def convert_line(line: str, idmap: dict):
    """Remap class id; convert polygon labels to boxes. Returns None to drop."""
    p = line.split()
    if len(p) < 5:
        return None
    try:
        cid = int(float(p[0]))
        vals = [float(v) for v in p[1:]]
    except ValueError:
        return None
    new = idmap.get(cid)
    if new is None:
        return None
    if len(vals) == 4:
        x, y, w, h = vals
    else:  # segmentation polygon -> bounding box
        xs, ys = vals[0::2], vals[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        x, y, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    return f"{new} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


def parse_spec(spec: str):
    """'path_or_ws/proj/ver[=label[:id,id]]' -> (base, override). override = (class_idx, ids|None)."""
    base, _, ov = spec.partition("=")
    if not ov:
        return base, None
    label, _, ids = ov.partition(":")
    label = label.strip().lower().replace("_", " ")
    if label not in CLASSES:
        sys.exit(f"Unknown label '{label}' in '{spec}'. Use one of: cone, barrier, stop_sign")
    return base, (CLASSES.index(label), {int(i) for i in ids.split(",")} if ids else None)


def merge(sources, out: Path) -> Path:
    """sources: list of (folder, override) where override is None or (class_idx, ids|None)."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    counts = {s: [0] * len(CLASSES) for s in ("train", "val", "test")}
    images = {s: 0 for s in counts}
    areas = [[] for _ in CLASSES]   # normalised box areas (train) for the quality check

    for i, (src, override) in enumerate(sources):
        src = Path(src)
        names = load_names(src)
        if override:
            target, ids = override
            idmap = {cid: target for cid in names if ids is None or cid in ids}
        else:
            idmap = {cid: map_name(n) for cid, n in names.items() if map_name(n) is not None}
        kept = {f"{c}:{names[c]}": CLASSES[m] for c, m in idmap.items()}
        print(f"[{src.name}] using: {kept if kept else 'NOTHING (no matching classes!)'}")
        for folder, split in SPLIT_ALIASES.items():
            img_dir, lbl_dir = src / folder / "images", src / folder / "labels"
            if not img_dir.is_dir():
                continue
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            for img in img_dir.iterdir():
                lbl = lbl_dir / (img.stem + ".txt")
                if img.suffix.lower() not in IMG_EXT or not lbl.exists():
                    continue
                lines = [convert_line(l, idmap) for l in lbl.read_text().splitlines()]
                lines = [l for l in lines if l]
                if not lines:
                    continue
                stem = f"d{i}_{img.stem}"
                shutil.copy2(img, out / "images" / split / (stem + img.suffix))
                (out / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + "\n")
                images[split] += 1
                for l in lines:
                    c, _, _, bw, bh = l.split()
                    counts[split][int(c)] += 1
                    if split == "train":
                        areas[int(c)].append(float(bw) * float(bh))

    if images["train"] == 0 or images["val"] == 0:
        sys.exit("ERROR: merged dataset has no train or val images. Check class names / splits.")

    cfg = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
           "names": dict(enumerate(CLASSES))}
    if images["test"]:
        cfg["test"] = "images/test"
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    print("\nMerged dataset:", out)
    for s in counts:
        print(f"  {s:5s}: {images[s]:6d} images | " +
              ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts[s])))
    for ci, c in enumerate(CLASSES):
        if areas[ci]:
            m = sorted(areas[ci])[len(areas[ci]) // 2]
            note = "  <-- WARNING: boxes fill most of the image (crop-style data, bad for detection)" if m > 0.4 else ""
            print(f"  median box area (train) {c}: {m:.3f} of image{note}")
    for ci, c in enumerate(CLASSES):
        if counts["train"][ci] == 0:
            print(f"  WARNING: no '{c}' training boxes - add a dataset containing it.")
    return out / "data.yaml"


def download(spec: str, api_key: str, dest: Path) -> Path:
    from roboflow import Roboflow
    ws, proj, ver = spec.strip("/").split("/")
    loc = dest / f"{ws}_{proj}_v{ver}"
    Roboflow(api_key=api_key).workspace(ws).project(proj).version(int(ver)).download(
        "yolov8", location=str(loc))
    return loc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roboflow", action="append", default=[], help="workspace/project/version (repeatable)")
    ap.add_argument("--local", action="append", default=[], help="folder with a YOLO dataset (repeatable)")
    ap.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY"))
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/merged")
    a = ap.parse_args()

    sources = []
    for spec in a.local:
        base, ov = parse_spec(spec)
        sources.append((Path(base), ov))
    if a.roboflow:
        if not a.api_key:
            sys.exit("Set --api-key or ROBOFLOW_API_KEY to download from Roboflow.")
        for spec in a.roboflow:
            base, ov = parse_spec(spec)
            sources.append((download(base, a.api_key, Path(a.raw)), ov))
    if not sources:
        sys.exit("Give at least one --roboflow or --local source.")
    print("data.yaml written to:", merge(sources, Path(a.out)))


if __name__ == "__main__":
    main()
