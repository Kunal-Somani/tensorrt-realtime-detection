# Real-Time Object Detection Accelerated with TensorRT

Optimizing a YOLOv8 object detection model with **NVIDIA TensorRT** and measuring how much faster it runs on a laptop GPU (RTX 3050), compared to plain PyTorch.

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
| `results/` | Benchmark outputs: `benchmark.csv` (data) + `benchmark.png` (chart) |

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
4. Install the rest:
   ```bash
   pip install -r requirements.txt
   ```
5. Verify:
   ```bash
   python check_gpu.py
   ```

## How to run

```bash
python export_engines.py                 # builds the TensorRT engines (a few minutes)
python benchmark.py                      # results/benchmark.csv + results/benchmark.png
python webcam_demo.py --compare          # live demo: PyTorch (left) vs TensorRT (right)
```

## Results (T4 GPU — Google Colab)

| Model | Latency (ms) | FPS | mAP@0.5 | Size (MB) | Speed-up |
|---|---|---|---|---|---|
| PyTorch FP32 | 25.72 | 38.9 | 0.605 | 6.2 | 1.0x |
| TensorRT FP32 | 4.66 | 214.7 | 0.609 | 163.9 | **5.5×** |
| **TensorRT FP16** 🏆 | **2.57** | **388.5** | **0.611** | **62.2** | **10.0×** |
| TensorRT INT8 | 3.26 | 307.2 | 0.609 | 82.7 | **7.9×** |

![Benchmark chart](results/benchmark.png)

### Key Takeaways

| Takeaway | Detail |
|---|---|
| 🏆 **FP16 is the winner** | 10× faster than PyTorch with the same accuracy (mAP stays ~0.61) |
| ⚡ **FP32 alone is 5.5× faster** | Layer fusion and kernel auto-tuning don't need lower precision |
| 🔍 **INT8 trails FP16 on T4** | T4 has dedicated FP16 Tensor Cores; INT8 is slower here |
| 📦 **FP16 engine is compact** | 62 MB vs 164 MB for FP32 — smaller, faster, same accuracy |
| ✅ **Accuracy unchanged** | mAP varies by <0.006 across all four variants — negligible |

📊 **Full analysis:** [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) — raw data, per-optimization breakdown, and notes.

## Key Takeaways (General)

- **TensorRT speeds up inference without retraining** — just convert and run.
- **FP16** gives a large speed-up with almost no accuracy loss.
- **INT8** is the fastest on newer GPUs (RTX 40-series) but loses a little accuracy and needs calibration data.
- An engine is **built for one specific GPU** — it must be rebuilt on a different machine (but the ONNX file is portable).
- The **Colab notebook** (`tensorrt_realtime_detection.ipynb`) lets anyone reproduce this on a free T4 GPU in ~10 minutes.
