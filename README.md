# Object Detection + Distance Estimation for Robotics Navigation

**Author:** Shivani Ram R. A. · [github.com/shayl0re](https://github.com/shayl0re)

Detects navigation-relevant objects (cones, barriers, stop signs), estimates each object's distance from the camera using pinhole-camera geometry, and benchmarks optimizations for edge devices.

## Approach

1. **Detection:** transfer learning, fine-tuning a COCO-pretrained YOLOv8 with the backbone frozen. BDD100K has no cone/barrier/stop-sign classes, so `src/dataset.py` merges public YOLO-format datasets (Roboflow Universe) and remaps their classes to `cone`, `barrier`, `stop sign`.
2. **Distance:** `Z = f_px · H_real / h_px`, where `h_px` is the bounding-box height and `f_px` is the focal length in pixels (from calibration, camera specs, or field of view). Assumed real heights: cone 0.70 m, barrier 1.00 m, stop sign 0.75 m (`src/distance.py`).
3. **Edge optimization:** FP16, lightweight backbone (YOLOv8n vs YOLOv8s), global L1 pruning, ONNX export and static INT8 quantization, with FPS on CPU and GPU (`src/benchmark.py`).

## Project Structure

```
├── README.md
├── requirements.txt
├── src/
│   ├── dataset.py     # download + merge datasets into 3 classes
│   ├── train.py       # fine-tuning
│   ├── distance.py    # pinhole distance estimation
│   ├── infer.py       # detection + "Cone, 1.5m" annotation (images / video / webcam)
│   ├── benchmark.py   # FPS / mAP / size for every optimization variant
│   ├── stereo_depth.py# extra credit: epipolar geometry -> metric depth from stereo
│   ├── bev.py         # extra credit: homography -> bird's-eye view
│   └── flow.py        # extra credit: optical-flow tracking of moving cones
├── notebooks/colab_run.ipynb   # run everything on a free Colab GPU
├── docs/epipolar_geometry.md   # disparity-depth derivation
├── tests/                      # test_distance.py, test_extras.py (synthetic, no data needed)
└── results/           # annotated images, benchmark.csv / benchmark.md
```

## How to Run

```bash
pip install -r requirements.txt

# 1. dataset (find datasets on universe.roboflow.com; pass workspace/project/version)
python src/dataset.py --roboflow WS/traffic-cones/1 --roboflow WS/stop-sign/1 --roboflow WS/road-barrier/1 --api-key YOUR_KEY

# 2. train baseline and lightweight models
python src/train.py --model yolov8s.pt --name yolov8s
python src/train.py --model yolov8n.pt --name yolov8n

# 3. detect + estimate distance
python src/infer.py --weights weights/yolov8s.pt --source samples/ --hfov 70

# 4. optimization benchmark (writes results/benchmark.md)
python src/benchmark.py --baseline weights/yolov8s.pt --light weights/yolov8n.pt

# unit tests
python tests/test_distance.py
python tests/test_extras.py
```

### Extra credit

```bash
# Homography: bird's-eye view (click 4 ground points on the first frame, then reuse the printed --src-points)
python src/bev.py --source samples/road.jpg --pick --width-m 6 --length-m 15 --near-m 3 --weights weights/yolov8s.pt

# Optical flow: track cones across frames, flag the ones that really move (camera motion removed)
python src/flow.py --weights weights/yolov8s.pt --source samples/video.mp4 --classes cone

# Epipolar geometry: depth from a rectified stereo pair (derivation in docs/epipolar_geometry.md)
python src/stereo_depth.py --left L.png --right R.png --focal-px 700 --baseline-m 0.12 --weights weights/yolov8s.pt
```

- **Epipolar geometry:** for a rectified pair, `d = x_L - x_R = f·B/Z`, so `Z = f·B/d`; the epipolar constraint reduces matching to a 1-D search along image rows. Full derivation and the error model `dZ = Z²·dd/(f·B)` are in `docs/epipolar_geometry.md`.
- **Homography:** a 4-point ground-plane homography warps the scene to a top-down view; each object's ground-contact point is projected to get its lateral offset and forward distance.
- **Optical flow:** the detector runs every N frames and Lucas-Kanade flow moves the boxes in between. Background flow is subtracted so only objects that move relative to the scene are flagged `MOVING`.

### Calibrating the focal length
Photograph a cone at a measured distance (e.g. 3 m), read its box height in pixels, and run
`focal_px_from_calibration(box_h_px, 3.0, 0.70)` from `src/distance.py`; pass the result as `--focal-px`.

## Results

Paste `results/benchmark.md` here after running the benchmark.

| Variant | Device | FPS | mAP@0.5 | Size (MB) |
|---|---|---|---|---|
| _fill in_ | | | | |

Sample annotated outputs are in `results/`.

## Limitations

- Distance assumes an upright object of known height viewed by a forward-facing camera; truncated or tilted boxes reduce accuracy.
- Unstructured pruning zeroes weights but does not speed up dense CPU/GPU inference; it mainly shows compressibility (see mAP vs sparsity).
- The BEV needs a real calibration of the 4 ground points and patch size; the default trapezoid is only a guess.
- Stereo depth needs a rectified pair with known baseline and focal length.
- INT8 only quantizes convolution layers; mAP drop is reported in the table.

## Contact

- **Name:** Shivani Ram R. A.
- **Phone:** +91 9620356485
- **Email:** rashivaniram@gmail.com
