| Variant | Device | FPS | mAP@0.5 | Size (MB) |
|---|---|---|---|---|
| Baseline FP32 | CPU | 5.1 | 0.9461 | 22.5 |
| Baseline FP32 | GPU | 97.8 | 0.9461 | 22.5 |
| FP16 | GPU | 87.5 | 0.9461 | 22.5 |
| Lightweight backbone FP32 | CPU | 12.8 | 0.956 | 6.5 |
| Lightweight backbone FP32 | GPU | 102.0 | 0.956 | 6.5 |
| Pruned 30% (unstructured) | CPU | 5.1 | 0.9367 | 22.5 |
| Pruned 30% (unstructured) | GPU | 102.8 | 0.9367 | 22.5 |
| ONNX FP32 | CPU | 3.0 | 0.9445 | 44.7 |
| ONNX INT8 (static PTQ) | CPU | 3.4 | 0.9289 | 11.5 |
