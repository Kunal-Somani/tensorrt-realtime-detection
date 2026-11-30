# YOLOv8n: PyTorch vs TensorRT - evaluation report

| | |
|---|---|
| Date | 2026-11-30 14:06 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (7.6 GB, CC 8.9) |
| CPU | Intel(R) Core(TM) i7-14650HX |
| OS / Python | Linux 7.0.0-44-generic / 3.12.3 |
| PyTorch / CUDA | 2.14.1+cu126 / 12.6 |
| TensorRT | 10.16.1.11 |
| Ultralytics | 8.4.222 |
| Dataset | coco128.yaml (batch 1, 640x640, 3 run(s)) |

| Model | Infer ms | E2E ms | Infer FPS | E2E FPS | mAP@0.5 | Δ mAP | mAP@.5:.95 | Size MB | Speed-up |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 3.54 | 4.70 | 283 | 213 | 0.605 | +0.000 | 0.449 | 6.2 | 1.00x / 1.00x |
| TensorRT FP32 | 1.83 | 3.09 | 546 | 323 | 0.609 | +0.004 | 0.454 | 17.8 | 1.93x / 1.52x |
| TensorRT FP16 | 0.85 | 2.36 | 1173 | 424 | 0.611 | +0.006 | 0.453 | 7.5 | 4.15x / 1.99x |
| TensorRT INT8 | 0.62 | 1.72 | 1601 | 583 | 0.604 | -0.001 | 0.451 | 4.6 | 5.67x / 2.74x |

_Infer = GPU inference only; E2E = preprocess + inference + postprocess (NMS)._
