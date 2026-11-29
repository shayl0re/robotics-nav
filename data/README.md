# Datasets (not stored in this repo)

The images are large and belong to their Roboflow Universe authors, so they are **not** committed.
Download them with the commands in the main README, or from the links below (YOLOv8 format, version 1).

| Class | Dataset | Classes used |
|---|---|---|
| cone | https://universe.roboflow.com/autory/traffic-cone-osnih/dataset/1 | `1: trafficcone` -> cone (`0: person` dropped) |
| stop sign | https://universe.roboflow.com/sign-detection-h24ey/stop-sign-h0vwm/dataset/1 | `0: '3'` -> stop sign |
| barrier | https://universe.roboflow.com/end-ke1uy/barricade-p6qtd/dataset/1 | `0` and `1` -> barrier; `2: object` (gates / fences) dropped |

Two of the datasets have meaningless class names, so the mapping was chosen by inspecting sample images
and is passed explicitly: `--local <folder>=stop_sign`, `--local <folder>=barrier:0,1`.

Merged result (`python src/dataset.py ...`): train 7,264 images (cone 927 / barrier 5,515 / stop sign 2,964 boxes),
val 1,253, test 545 (no stop-sign boxes in test). `python src/synth_cones.py` then adds 620 synthetic training images.
