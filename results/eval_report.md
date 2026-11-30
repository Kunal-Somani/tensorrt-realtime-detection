# YOLOv8n: PyTorch vs TensorRT - evaluation report

| | |
|---|---|
| Date | 2026-11-30 14:03 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (7.6 GB, CC 8.9) |
| CPU | Intel(R) Core(TM) i7-14650HX |
| OS / Python | Linux 7.0.0-44-generic / 3.12.3 |
| PyTorch / CUDA | 2.14.1+cu126 / 12.6 |
| TensorRT | 10.16.1.11 |
| Ultralytics | 8.4.222 |
| Dataset | coco128.yaml (batch 1, 640x640, 3 run(s)) |

| Model | Infer ms | E2E ms | Infer FPS | E2E FPS | mAP@0.5 | Δ mAP | mAP@.5:.95 | Size MB | Speed-up |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 4.52 | 6.13 | 221 | 163 | 0.605 | +0.000 | 0.449 | 6.2 | 1.00x / 1.00x |
| TensorRT FP32 | 2.13 | 4.07 | 470 | 246 | 0.609 | +0.004 | 0.454 | 17.8 | 2.13x / 1.51x |
| TensorRT FP16 | 0.88 | 2.57 | 1136 | 389 | 0.611 | +0.006 | 0.453 | 7.5 | 5.14x / 2.38x |
| TensorRT INT8 | 0.63 | 1.76 | 1591 | 569 | 0.604 | -0.001 | 0.451 | 4.6 | 7.20x / 3.48x |

_Infer = GPU inference only; E2E = preprocess + inference + postprocess (NMS)._
