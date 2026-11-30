# Benchmark Report: YOLOv8n with TensorRT

**Date:** 30 November 2026
**GPU:** NVIDIA T4 (Google Colab)
**Model:** YOLOv8n (nano, ~3.2M parameters)
**Dataset:** COCO128 (128 validation images)
**Input size:** 640×640

---

## 1. Overview

We compared four variants of the same YOLOv8n model:

| Variant | Format | Precision | Description |
|---|---|---|---|
| PyTorch FP32 | `.pt` | 32-bit float | Default PyTorch inference — baseline |
| TensorRT FP32 | `.engine` | 32-bit float | TensorRT-optimized, same precision |
| TensorRT FP16 | `.engine` | 16-bit float | Half-precision using Tensor Cores |
| TensorRT INT8 | `.engine` | 8-bit integer | Quantized with calibration |

All variants were evaluated on the same 128 images. The metrics below are from the model's `val()` method which includes internal warm-up runs.

---

## 2. Results Table

| Model | Latency (ms) | FPS | mAP@0.5 | mAP@0.5:0.95 | Size (MB) | Speed-up |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 25.72 | 38.9 | 0.605 | 0.450 | 6.2 | 1.0x |
| TensorRT FP32 | 4.66 | 214.7 | 0.609 | 0.455 | 163.9 | **5.5x** |
| TensorRT FP16 | 2.57 | 388.5 | 0.611 | 0.452 | 62.2 | **10.0x** |
| TensorRT INT8 | 3.26 | 307.2 | 0.609 | 0.452 | 82.7 | **7.9x** |

---

## 3. Key Findings

### 3.1 Speed
- **TensorRT FP16 is the fastest variant** at 388.5 FPS — a **10× improvement** over PyTorch.
- Even TensorRT FP32 (same precision as PyTorch) delivers 214.7 FPS (5.5× faster) just through layer fusion and kernel auto-tuning.
- INT8 reaches 307.2 FPS (7.9×), slightly behind FP16 on the T4 — this is because the T4 has dedicated FP16 Tensor Cores but fewer INT8 pipelines.

### 3.2 Accuracy
- **Accuracy is essentially unchanged** across all variants. mAP@0.5 stays within 0.605–0.611.
- This confirms that TensorRT's optimizations preserve model output — the numerical differences from reduced precision are too small to affect the final predictions at this task's tolerance.

### 3.3 Model Size
- PyTorch weights are small (6.2 MB) because they store only float32 weights.
- TensorRT engines are larger because they include **compiled GPU kernels** (CUDA code for every fused operation) alongside the weights.
- FP16 engine (62.2 MB) is a good middle ground — 38% of the FP32 engine size.

---

## 4. Visual Comparison

![Benchmark chart](../results/benchmark.png)

*Left: FPS comparison (higher is better). Right: mAP@0.5 accuracy (higher is better).*

---

## 5. Why TensorRT Is Faster

| Optimization | Impact | Explanation |
|---|---|---|
| **Layer fusion** | ~2× fewer kernel launches | Conv + BatchNorm + ReLU merged into one GPU kernel |
| **FP16 Tensor Cores** | ~2× throughput on FP16 | T4 has dedicated hardware for 16-bit matrix multiply |
| **Kernel auto-tuning** | 10–30% per layer | TensorRT benchmarks several CUDA implementations per op |
| **Memory reuse** | Lower peak RAM | Buffers shared between layers instead of reallocated |
| **Dead code removal** | Smaller compute graph | Training-only ops (dropout, loss) stripped out |

---

## 6. Notes

- **INT8 on T4**: INT8 is usually the fastest precision, but the T4 is a Volta-derived architecture. Newer GPUs like the RTX 40-series (Ada Lovelace) have dedicated INT8 engines that make INT8 the clear winner.
- **Engine portability**: These engines are **T4-specific**. Running on another GPU (e.g. RTX 4050) requires rebuilding from the ONNX file.
- **Warm-up**: The benchmark includes automatic warm-up (first few inferences). Without warm-up, cold-start latency would be higher.
- **Calibration**: INT8 accuracy depends on the calibration dataset (COCO8 was used here). More calibration data can improve INT8 accuracy slightly.

---

## 7. Raw Data

```
Model,Latency (ms),FPS,mAP@0.5,mAP@0.5:0.95,Size (MB),Speed-up
PyTorch FP32,25.72,38.9,0.605,0.45,6.2,1.0x
TensorRT FP32,4.66,214.7,0.609,0.455,163.9,5.52x
TensorRT FP16,2.57,388.5,0.611,0.452,62.2,9.99x
TensorRT INT8,3.26,307.2,0.609,0.452,82.7,7.9x
```

---

*Full project: [github.com/ASUS/tensorrt-realtime-detection](https://github.com/ASUS/tensorrt-realtime-detection)*