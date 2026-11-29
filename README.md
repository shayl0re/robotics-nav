# Object Detection + Distance Estimation for Robotics Navigation

**Author:** Shivani Ram R. A. · [github.com/shayl0re](https://github.com/shayl0re)

Detects navigation-relevant objects (**cones, barriers, stop signs**), estimates each object's distance from the camera using **pinhole-camera geometry**, and compares **quantization, pruning and a lightweight backbone** for edge deployment, with FPS on CPU and GPU. The optional extra-credit topics (epipolar geometry, homography / bird's-eye view, optical flow) are also implemented.

## Assignment checklist

| Requirement | Status | Where |
|---|---|---|
| Detect cones, barriers, stop signs (transfer learning) | Done | `src/train.py`, `src/dataset.py` |
| Distance estimate based on geometry | Done | `src/distance.py`, `src/infer.py` |
| Quantization, pruning, lightweight backbone | Done (all three) | `src/benchmark.py` |
| FPS on CPU and GPU | Done | [Benchmark](#edge-optimization-before-vs-after) |
| "Before vs after" for quantization / pruning | Done | [Benchmark](#edge-optimization-before-vs-after) |
| Extra: epipolar geometry (disparity-depth) | Derivation + working code | `docs/epipolar_geometry.md`, `src/stereo_depth.py` |
| Extra: homography / bird's-eye view | Working code | `src/bev.py` |
| Extra: optical-flow tracking of moving cones | Working code | `src/flow.py` |

The extra-credit modules were validated on **synthetic data with known ground truth** (see [Extra credit](#extra-credit)); they have not yet been run on real stereo pairs or video.

## Datasets

Three public Roboflow Universe datasets (YOLOv8 format). They are **not stored in this repo**; see [`data/README.md`](data/README.md) for links and the exact class mapping.

| Class | Source | Notes |
|---|---|---|
| cone | autory/traffic-cone-osnih | close-up crops, boxes cover (almost) the whole image |
| stop sign | sign-detection-h24ey/stop-sign-h0vwm | small close-up crops |
| barrier | end-ke1uy/barricade-p6qtd | real street scenes; two barrier classes kept, gates/fences dropped |

Merged dataset: **train 7,264 images** (cone 927 / barrier 5,515 / stop sign 2,964 boxes), **val 1,253**, test 545. Two datasets had meaningless class names (`'3'`, `'object'`), so the class mapping was chosen by viewing sample images and is passed explicitly to `src/dataset.py`.

**Data problem and fix.** Because the cone boxes cover the whole image, the first model (v1) learned "cone = whole picture" and detected **no cones** in real street photos. Fix: copy-paste augmentation (`src/synth_cones.py`) pastes cone crops at random small sizes onto real barrier street scenes with exact boxes (**620 synthetic images**, black borders trimmed, oval feathered blending), plus strong scale augmentation (`scale=0.9`) while fine-tuning (v2).

## Approach

1. **Detection:** transfer learning from COCO-pretrained YOLOv8s (baseline) and YOLOv8n (lightweight). v1: 30 epochs, first 10 layers frozen. v2: 15 epochs fine-tuning from v1 on real + synthetic data with `scale=0.9`. Image size 640, seed 0, Tesla T4.
2. **Distance (`src/distance.py`):** for an upright object of known real height `H` that appears `h` pixels tall,

   `Z = f_px * H / h`

   with the focal length in pixels from the horizontal field of view, `f_px = (W/2) / tan(HFOV/2)` (default HFOV = 70 degrees), or from camera specs, `f_px = f_mm * W_px / sensor_width_mm`, or from a calibration photo. Assumed real heights: **cone 0.70 m, barrier 1.00 m, stop sign 0.75 m**.
   Worked example: image width 1280 px gives `f_px = 914`; a cone whose box is 140 px tall is at `914 * 0.70 / 140 = 4.6 m`.
3. **Edge optimization (`src/benchmark.py`):** FP16, lightweight backbone, global L1 unstructured pruning (30%), and ONNX export with static INT8 post-training quantization (Conv layers, 64 calibration images).

## Results

### Detection accuracy (validation split)

| Model | Training | mAP@0.5 | cone | barrier | stop sign | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| YOLOv8s v1 | 30 ep, COCO init | 0.962 | 0.987 | 0.903 | 0.995 | 0.847 |
| YOLOv8n v1 | 30 ep, COCO init | 0.960 | 0.988 | 0.905 | 0.986 | 0.842 |
| **YOLOv8s v2** | +15 ep, synthetic cones | 0.947 | 0.957 | 0.898 | 0.985 | 0.845 |
| **YOLOv8n v2** | +15 ep, synthetic cones | 0.957 | 0.981 | 0.894 | 0.995 | 0.846 |

Training curves and confusion matrix: `results/training_curves_yolov8s_v2.png`, `results/confusion_matrix_yolov8s_v2.png`.
**Caveat:** the validation cone and stop-sign images are close-up crops like the training ones, so these numbers are optimistic. The real-scene check below is the more honest picture. The v2 models were used for everything after v1.

### Edge optimization (before vs after)

Baseline = YOLOv8s v2 FP32. Lightweight = YOLOv8n v2. Colab Tesla T4 GPU and 2-core CPU, batch size 1, FPS measured end to end (pre-processing, inference, NMS), 100 runs after warm-up.

| Variant | Device | FPS | mAP@0.5 | Size (MB) |
|---|---|---|---|---|
| Baseline FP32 | CPU | 5.1 | 0.9461 | 22.5 |
| Baseline FP32 | GPU | 97.8 | 0.9461 | 22.5 |
| FP16 | GPU | 87.5 | 0.9461 | 22.5 |
| Lightweight backbone FP32 | CPU | 12.8 | 0.9560 | 6.5 |
| Lightweight backbone FP32 | GPU | 102.0 | 0.9560 | 6.5 |
| Pruned 30% (unstructured) | CPU | 5.1 | 0.9367 | 22.5 |
| Pruned 30% (unstructured) | GPU | 102.8 | 0.9367 | 22.5 |
| ONNX FP32 | CPU | 3.0 | 0.9445 | 44.7 |
| ONNX INT8 (static PTQ) | CPU | 3.4 | 0.9289 | 11.5 |

Full table: `results/benchmark.md` / `results/benchmark.csv`.

**What the numbers show**

- **Lightweight backbone is the best trade-off:** 2.5x faster on CPU (12.8 vs 5.1 FPS), 3.5x smaller (6.5 vs 22.5 MB), and no accuracy loss on this validation set (0.956 vs 0.946).
- **FP16 gave no gain** at batch size 1 (87.5 vs 97.8 FPS). The time is dominated by pre/post-processing, not the network, so every GPU row sits near 100 FPS.
- **Pruning did not help:** unstructured pruning only zeroes weights that are still stored and computed densely, so speed and size are unchanged, and mAP dropped by about 0.9 points.
- **INT8 quantization shrinks the model** 3.9x versus ONNX FP32 (11.5 vs 44.7 MB) for a 1.6-point mAP drop, but was only about 13% faster on this CPU. Larger INT8 speedups need hardware support, such as TensorRT on a Jetson.
- **ONNX Runtime was slower than PyTorch** on this CPU (3.0 vs 5.1 FPS); its threading was not tuned.

### Real-scene check (web photos, 15 images, 5 per class, v2 model, conf 0.25)

Annotated outputs are in `results/*_annotated.jpg` (labels like `Cone, 1.3m`). The photos come from web searches, so camera and field of view are unknown.

| Class | Result |
|---|---|
| Stop sign | Detected in 5 of 5 photos, one sign each, distances 3.5 - 5.9 m. One false positive (a small blue sign labelled `Cone, 10.5 m`). |
| Barrier | Detected in all 5 photos. In long rows only part of the row is boxed, and boxes sometimes group several barriers. A white fence was also labelled barrier. |
| Cone | v1 detected **no cones**. v2 detects some: about 5 of the 25-30 visible cones, in 3 of 5 photos. Cones in the other two photos were missed, and one photo got a whole-image `Barrier` false positive. |

**Reading of the results:** transfer learning works well for classes with real-scene data (barrier) and for classes COCO already knew (stop sign). Cones are the weak point because the only cone dataset available consists of crops; copy-paste augmentation moved cone detection from none to partial, but recall is still low. A cone dataset with real street scenes would be the main improvement.

**Distances** are geometry-based and plausible in magnitude, but unverified: they depend on the assumed object heights and an assumed 70 degree field of view. They were not checked against measured distances.

## Extra credit

**Epipolar geometry.** `docs/epipolar_geometry.md` derives the disparity-depth relation for a rectified stereo pair: `d = x_L - x_R = f*B/Z`, so `Z = f*B/d`, and shows why the epipolar constraint turns matching into a 1-D search along rows. It also gives the error model `dZ = Z^2 * dd / (f*B)`. `src/stereo_depth.py` computes a depth map with semi-global block matching and per-object depth.

**Homography / bird's-eye view.** `src/bev.py` warps the scene to a top-down view from 4 ground-plane points and projects each detection's ground-contact point to a lateral offset and forward distance.

**Optical flow.** `src/flow.py` runs the detector every N frames and tracks boxes in between with Lucas-Kanade flow. Camera motion is estimated from background flow and subtracted, so only objects that move relative to the scene are flagged `MOVING`.

**Validation on synthetic data with known answers** (`python tests/make_extra_demos.py`, images in `results/extra/`):

| Module | Check | Measured | True |
|---|---|---|---|
| Stereo | near object depth (f=700 px, B=0.12 m, d=30 px) | 2.80 m | 2.80 m |
| Stereo | background depth (d=12 px) | 7.00 m | 7.00 m |
| BEV | object ground position | +1.00 m lateral, 9.00 m forward | +1.00 m, 9.00 m |
| Optical flow | moving cone, static camera | flagged MOVING | MOVING |
| Optical flow | static cone, panning camera | not flagged (relative speed 0.0 px/frame) | not moving |

Run on real data:

```bash
python src/bev.py --source samples/road.jpg --pick --width-m 6 --length-m 15 --near-m 3 --weights weights/yolov8s_v2.pt
python src/flow.py --weights weights/yolov8s_v2.pt --source video.mp4 --classes cone
python src/stereo_depth.py --left L.png --right R.png --focal-px 700 --baseline-m 0.12 --weights weights/yolov8s_v2.pt
```

## Limitations

- Cone and stop-sign training images are close-up crops; cone detection relies on synthetic copy-paste scenes and has low recall on real photos.
- Distance assumes an upright object of known height, a forward-facing camera, and a 70 degree field of view (unknown cameras), so it is approximate. Calibrate `f_px` from a photo at a measured distance for better numbers (`focal_px_from_calibration`).
- mAP is measured on a validation split of the same crop-style images, so it overstates real-scene accuracy.
- Unstructured pruning gives no speedup on dense hardware; INT8 speedup depends on hardware support. ONNX Runtime threading was not tuned.
- Extra-credit modules are validated on synthetic data only, not on real stereo pairs or video.

## Project structure

```
├── README.md
├── requirements.txt
├── data/README.md              # dataset links and class mapping (images not stored)
├── src/
│   ├── dataset.py              # download + merge datasets into 3 classes
│   ├── synth_cones.py          # copy-paste augmentation for cones
│   ├── train.py                # transfer learning
│   ├── distance.py             # pinhole distance estimation
│   ├── infer.py                # detection + "Cone, 1.5m" annotation
│   ├── benchmark.py            # FPS / mAP / size for every optimization
│   ├── stereo_depth.py         # extra credit: epipolar geometry
│   ├── bev.py                  # extra credit: homography / bird's-eye view
│   └── flow.py                 # extra credit: optical-flow tracking
├── docs/epipolar_geometry.md
├── tests/                      # test_distance.py, test_extras.py, make_extra_demos.py
├── notebooks/colab_run.ipynb   # executed Colab log (outputs kept as evidence)
├── weights/                    # yolov8s_v2.pt, yolov8n_v2.pt
└── results/                    # annotated photos, benchmark, curves, extra/ demos
```

## How to reproduce

Run on Colab with a T4 GPU (see `notebooks/colab_run.ipynb`) or any machine with `pip install -r requirements.txt`.

```bash
# 1. datasets: download from Roboflow (needs a free API key), then merge with manual class mapping
python src/dataset.py --roboflow autory/traffic-cone-osnih/1 \
    --roboflow sign-detection-h24ey/stop-sign-h0vwm/1 --roboflow end-ke1uy/barricade-p6qtd/1 --api-key YOUR_KEY
python src/dataset.py \
    --local data/raw/autory_traffic-cone-osnih_v1 \
    --local data/raw/sign-detection-h24ey_stop-sign-h0vwm_v1=stop_sign \
    --local data/raw/end-ke1uy_barricade-p6qtd_v1=barrier:0,1

# 2. v1 models (transfer learning)
python src/train.py --model yolov8s.pt --name yolov8s --epochs 30
python src/train.py --model yolov8n.pt --name yolov8n --epochs 30

# 3. synthetic cone scenes, then v2 fine-tuning
python src/synth_cones.py --data data/merged --n 1500 --preview 6
python src/train.py --model weights/yolov8s.pt --name yolov8s_v2 --epochs 15 --scale 0.9 --freeze 0
python src/train.py --model weights/yolov8n.pt --name yolov8n_v2 --epochs 15 --scale 0.9 --freeze 0

# 4. detection + distance, benchmark, tests
python src/infer.py --weights weights/yolov8s_v2.pt --source samples/ --hfov 70
python src/benchmark.py --baseline weights/yolov8s_v2.pt --light weights/yolov8n_v2.pt
python tests/test_distance.py && python tests/test_extras.py && python tests/make_extra_demos.py
```

## Contact

- **Name:** Shivani Ram R. A.
- **Phone:** +91 9620356485
- **Email:** rashivaniram@gmail.com
