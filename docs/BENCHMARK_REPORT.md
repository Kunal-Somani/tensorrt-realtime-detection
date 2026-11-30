# Benchmark Report: YOLOv8n with TensorRT

This report combines the T4 Google Colab and RTX 4060 Laptop GPU benchmark updates. Both used YOLOv8n on COCO128 at 640×640 with batch size 1. Results are reported per GPU because absolute latency also depends on the GPU, driver, runtime, and benchmark environment.

## Results

| GPU | Model | Latency (ms) | FPS | mAP@0.5 | mAP@0.5:0.95 | Size (MB) | Speed-up |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 Laptop GPU | PyTorch FP32 | 2.65 | 376.9 | 0.605 | 0.449 | 6.2 | 1.00x |
| RTX 4060 Laptop GPU | TensorRT FP32 | 1.57 | 638.8 | 0.609 | 0.454 | 17.8 | 1.69x |
| RTX 4060 Laptop GPU | TensorRT FP16 | 0.75 | 1328.3 | 0.611 | 0.453 | 7.5 | 3.52x |
| RTX 4060 Laptop GPU | TensorRT INT8 | 0.55 | 1813.6 | 0.604 | 0.451 | 4.6 | **4.81x** |
| NVIDIA T4 | PyTorch FP32 | 25.72 | 38.9 | 0.605 | 0.450 | 6.2 | 1.00x |
| NVIDIA T4 | TensorRT FP32 | 4.66 | 214.7 | 0.609 | 0.455 | 163.9 | 5.52x |
| NVIDIA T4 | TensorRT FP16 | 2.57 | 388.5 | 0.611 | 0.452 | 62.2 | **9.99x** |
| NVIDIA T4 | TensorRT INT8 | 3.26 | 307.2 | 0.609 | 0.452 | 82.7 | 7.90x |

Combined machine-readable results: [`../results/benchmarks_all.csv`](../results/benchmarks_all.csv).

![Cross-GPU benchmark chart](../results/benchmarks_all.png)

The chart's mAP axis is zoomed to 0.58–0.62 to make the small accuracy differences visible; use the table for exact values.

## Test systems

| GPU | Recorded environment |
|---|---|
| RTX 4060 Laptop GPU, 8 GB, compute capability 8.9 | Intel Core i7-14650HX, Ubuntu, Python 3.12.3, NVIDIA driver 580.173.02, PyTorch 2.14.1+cu126, TensorRT 10.16.1.11, Ultralytics 8.4.222 |
| NVIDIA T4 | Google Colab; exact runtime package versions were not recorded |

## Findings

- TensorRT FP16 delivered the highest T4 speed-up (9.99x); TensorRT INT8 was fastest on the RTX 4060 (4.81x).
- Across both systems, measured mAP@0.5 ranged from 0.604 to 0.611. These small differences are observations from COCO128, not a guarantee of equal accuracy on other datasets.
- TensorRT FP32 was 1.69x faster than PyTorch FP32 on the RTX 4060 and 5.52x faster on the T4.
- The engine sizes differ significantly between systems. TensorRT engines contain GPU-specific compiled data and are not portable; rebuild them for each target GPU.
- Latency is model inference time from Ultralytics validation; it does not include full webcam capture, preprocessing, or display time.

## Precision and calibration

FP16 and INT8 can reduce inference time and engine size, with accuracy effects depending on the model, GPU, and calibration data. The RTX 4060 INT8 run used only four COCO8 calibration images; the T4 report records COCO8 calibration. These calibration runs are small and should not be treated as representative of production calibration.

## Reproducing the benchmarks

Use `benchmark.py` on a supported NVIDIA GPU after building its TensorRT engines. The Colab notebook reproduces the T4 workflow. A local run writes its own output to `results/benchmark.csv` and `results/benchmark.png`; the combined published results in `results/benchmarks_all.csv` are maintained separately.