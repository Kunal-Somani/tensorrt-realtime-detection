# Real-Time Object Detection Accelerated with TensorRT

Optimizing a YOLOv8 object detection model with **NVIDIA TensorRT** and measuring its speed and accuracy against plain PyTorch. The project includes published benchmarks from an **NVIDIA T4** and an **RTX 4060 Laptop GPU**.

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
| `tensorrt_realtime_detection.ipynb` | Google Colab notebook — run everything in the cloud with a T4 GPU |
| `docs/VIVA_NOTES.md` | Concepts and likely viva questions with answers |
| `docs/BENCHMARK_REPORT.md` | Full benchmark report with analysis and raw data |
| `results/` | Local run outputs (`benchmark.csv`, `benchmark.png`) and published cross-GPU data (`benchmarks_all.csv`, `benchmarks_all.png`) |

## Setup (Windows, NVIDIA GPU)

1. Update the NVIDIA driver (check with `nvidia-smi`).
2. Make sure Python 3.11 is on your PATH:
   ```powershell
   # Settings → System → About → Advanced system settings → Environment Variables
   # Add to PATH:
   #   C:\Users\<YOU>\AppData\Local\Programs\Python\Python311
   #   C:\Users\<YOU>\AppData\Local\Programs\Python\Python311\Scripts
   ```
3. Install PyTorch with CUDA 12.6 first (separately, ~2.6 GB download):
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
   ```
4. Install TensorRT and the remaining packages:
   ```bash
   pip install --extra-index-url https://pypi.nvidia.com -r requirements.txt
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

## Results (YOLOv8n, COCO128, batch 1, 640×640)

The measurements below are GPU inference latency. The two test systems are independent; compare precisions within each GPU rather than comparing absolute latency across different hardware and runtimes.

| GPU | Model | Latency (ms) | FPS | mAP@0.5 | mAP@0.5:0.95 | Size (MB) | Speed-up |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 Laptop | PyTorch FP32 | 2.65 | 376.9 | 0.605 | 0.449 | 6.2 | 1.00x |
| RTX 4060 Laptop | TensorRT FP32 | 1.57 | 638.8 | 0.609 | 0.454 | 17.8 | 1.69x |
| RTX 4060 Laptop | TensorRT FP16 | 0.75 | 1328.3 | 0.611 | 0.453 | 7.5 | 3.52x |
| RTX 4060 Laptop | TensorRT INT8 | 0.55 | 1813.6 | 0.604 | 0.451 | 4.6 | **4.81x** |
| NVIDIA T4 | PyTorch FP32 | 25.72 | 38.9 | 0.605 | 0.450 | 6.2 | 1.00x |
| NVIDIA T4 | TensorRT FP32 | 4.66 | 214.7 | 0.609 | 0.455 | 163.9 | 5.52x |
| NVIDIA T4 | TensorRT FP16 | 2.57 | 388.5 | 0.611 | 0.452 | 62.2 | **9.99x** |
| NVIDIA T4 | TensorRT INT8 | 3.26 | 307.2 | 0.609 | 0.452 | 82.7 | 7.90x |

![Cross-GPU benchmark chart](results/benchmarks_all.png)

The chart's mAP axis is zoomed to 0.58–0.62 to make the small accuracy differences visible; use the table for exact values.

**Test systems**

| GPU | Environment |
|---|---|
| RTX 4060 Laptop (8 GB, compute capability 8.9) | Intel Core i7-14650HX, Ubuntu, Python 3.12.3, driver 580.173.02, PyTorch 2.14.1+cu126, TensorRT 10.16.1.11, Ultralytics 8.4.222 |
| NVIDIA T4 | Google Colab; runtime package versions were not recorded |

**Takeaways:** TensorRT FP16 was the fastest precision on the T4 (9.99x); INT8 was fastest on the RTX 4060 (4.81x). Accuracy remained close across all reported variants (mAP@0.5: 0.604–0.611). TensorRT engines are GPU-specific and must be rebuilt for each target GPU.

All measurements use COCO128 and are useful for comparing precision variants on each system, not as a substitute for full COCO validation. The RTX 4060 INT8 engine was calibrated on only four COCO8 images, so its accuracy should not be generalized to other models or calibration sets.

The full methodology and results are in [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md); the combined data is in [`results/benchmarks_all.csv`](results/benchmarks_all.csv). `benchmark.py` and the Colab notebook save results from an individual run to `results/benchmark.csv` and `results/benchmark.png`.

The **Colab notebook** (`tensorrt_realtime_detection.ipynb`) reproduces the T4 run. Live webcam FPS also depends on camera and preprocessing/postprocessing time.
