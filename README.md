# Real-Time Object Detection Accelerated with TensorRT

Optimizing a YOLOv8 object detection model with **NVIDIA TensorRT** and measuring how much faster it runs on a laptop GPU compared to plain PyTorch. Originally targeted at an RTX 3050; the results below were measured on an **RTX 4060 Laptop GPU** — **up to 4.8x faster with no accuracy loss**.

## Idea in one line
Take a trained YOLOv8n detector → convert it to a TensorRT engine (FP32, FP16, INT8) → compare speed and accuracy → show it live on a webcam.

## Pipeline

```
yolov8n.pt (PyTorch)  ──export──▶  yolov8n.onnx  ──TensorRT builder──▶  yolov8n_fp32.engine
                                                                      ▶  yolov8n_fp16.engine
                                                                      ▶  yolov8n_int8.engine (calibrated)
                                                                                │
                                         benchmark.py  ◀────────────────────────┤
                                         webcam_demo.py ◀───────────────────────┘
```

## Project files

| File | What it does |
|---|---|
| `check_gpu.py` | Checks GPU, driver, CUDA, PyTorch and TensorRT are installed |
| `export_engines.py` | PyTorch → ONNX → TensorRT engines (FP32 / FP16 / INT8) |
| `build_engine_manual.py` | Same conversion written with the raw TensorRT API (to explain internals) |
| `benchmark.py` | Measures latency, FPS, mAP and size; saves a table + chart |
| `webcam_demo.py` | Live detection with FPS counter; `--compare` shows PyTorch vs TensorRT side by side |
| `docs/VIVA_NOTES.md` | Concepts and likely viva questions with answers |

## Setup (Windows, NVIDIA GPU)

1. Update the NVIDIA driver (check with `nvidia-smi`).
2. Create an environment:
   ```bash
   conda create -n trt python=3.11 -y
   conda activate trt
   ```
3. Install PyTorch with CUDA (pick the CUDA version shown on https://pytorch.org):
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   ```
4. Install the rest:
   ```bash
   pip install -r requirements.txt
   ```
5. Verify:
   ```bash
   python check_gpu.py
   ```

## Setup (Ubuntu / Linux, NVIDIA GPU)

Tested on Ubuntu with Python 3.12 (system Python, no conda needed).

```bash
# 1. Driver check — "CUDA Version" must be ≥ 12.6
nvidia-smi

# 2. Virtual environment (Ubuntu blocks system-wide pip installs)
sudo apt install -y python3-venv python3-full
python3 -m venv .venv
source .venv/bin/activate

# 3. PyTorch with CUDA 12.6
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 4. TensorRT 10 built for CUDA 12 (~4 GB download)
pip install --extra-index-url https://pypi.nvidia.com "tensorrt-cu12>=10,<11"

# 5. The rest
pip install "ultralytics>=8.3.0" onnx onnxslim opencv-python pandas matplotlib

# 6. Verify — expect CUDA available: True and TensorRT 10.x
python check_gpu.py
```

> **Why `tensorrt-cu12` instead of `tensorrt`?** The plain `tensorrt` package now resolves to TensorRT 11 for **CUDA 13**, which doesn't match the CUDA 12.6 PyTorch build and silently downloads a second CUDA stack. Pinning `tensorrt-cu12>=10,<11` keeps everything on CUDA 12.

## How to run

```bash
python export_engines.py                 # builds the TensorRT engines (a few minutes)
python benchmark.py                      # results/benchmark.csv + results/benchmark.png
python webcam_demo.py --compare          # live demo: PyTorch (left) vs TensorRT (right)
```

Engine build times on the RTX 4060 Laptop GPU: FP32 ≈ 1 min, FP16 ≈ 2.5 min, INT8 ≈ 3.5 min.
Run `benchmark.py` with nothing else using the GPU and the laptop on charger — background GPU load or battery throttling skews latency by 15%+.

## Results (RTX 4060 Laptop GPU)

### Test system

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB, compute capability 8.9) |
| CPU | Intel Core i7-14650HX |
| OS | Ubuntu, Python 3.12.3 |
| NVIDIA driver | 580.173.02 |
| PyTorch | 2.14.1+cu126 |
| TensorRT | 10.16.1.11 (`tensorrt-cu12`) |
| Ultralytics | 8.4.222 |

### Benchmark (YOLOv8n, COCO128, batch 1, 640×640)

| Model | Latency (ms) | FPS | mAP@0.5 | mAP@0.5:0.95 | Size (MB) | Speed-up |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 2.65 | 376.9 | 0.605 | 0.449 | 6.2 | 1.0x |
| TensorRT FP32 | 1.57 | 638.8 | 0.609 | 0.454 | 17.8 | 1.69x |
| TensorRT FP16 | 0.75 | 1328.3 | 0.611 | 0.453 | 7.5 | 3.52x |
| TensorRT INT8 | 0.55 | 1813.6 | 0.604 | 0.451 | 4.6 | **4.81x** |

![Benchmark](results/benchmark.png)

**How to read this**
- **Latency is pure GPU inference time.** Pre-processing (~0.4 ms) and post-processing/NMS (~0.6 ms) add ~1 ms per image, so real end-to-end throughput is roughly 400–700 FPS for the TensorRT engines, not 1800. Live webcam FPS is further capped by the camera (typically 30–60 FPS).
- **Run-to-run variance is about ±15%** on the speed-up column; the PyTorch baseline measured 2.65–3.07 ms across runs.
- **INT8 was calibrated on only 4 images** (COCO8 val split; TensorRT recommends 300+). Ultralytics keeps the 20 detection-head layers in higher precision, which is why accuracy held up anyway.
- **The FP32 engine is larger than the `.pt` file** because the `.pt` stores weights in FP16, while the FP32 engine stores full-precision weights plus GPU-specific compiled kernels.
- mAP is measured on COCO128 (128 images, 929 objects) — good for comparing precisions against each other, not a substitute for full COCO val2017.

## Key takeaways
- TensorRT speeds up inference without retraining the model — **1.7x even at the same FP32 precision**, purely from layer fusion and kernel auto-tuning.
- FP16 gives a large speed-up with no accuracy loss — **3.5x faster, mAP@0.5 0.611 vs 0.605**.
- INT8 is the fastest — **4.8x faster at 0.55 ms** — and here lost only 0.001 mAP@0.5; it needs calibration data, and more calibration images reduce the risk of accuracy loss on other models.
- INT8 is also the smallest engine (4.6 MB vs 17.8 MB for FP32).
- An engine is built for one specific GPU, so it has to be rebuilt on a different machine — the engines used here were built on the RTX 4060, not reused from the RTX 3050.
