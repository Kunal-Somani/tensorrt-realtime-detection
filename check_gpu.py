"""
Step 0: Check that the GPU, CUDA, PyTorch and TensorRT are all ready.

Run:  python check_gpu.py
"""
import shutil
import subprocess


def main():
    print("=" * 60)
    print("GPU / CUDA / TensorRT environment check")
    print("=" * 60)

    # 1. nvidia-smi (driver level)
    if shutil.which("nvidia-smi"):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        print(f"[nvidia-smi] GPU, VRAM, driver : {out.stdout.strip()}")
    else:
        print("[nvidia-smi] NOT FOUND - install/update the NVIDIA driver")

    # 2. PyTorch + CUDA
    try:
        import torch
        print(f"[PyTorch]    version          : {torch.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"[PyTorch]    CUDA available   : {cuda_avail}")
        if "+cpu" in torch.__version__:
            print("  [!!] CPU-ONLY build! Install the CUDA version:")
            print("     pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126")
        if cuda_avail:
            props = torch.cuda.get_device_properties(0)
            print(f"[PyTorch]    GPU              : {props.name}")
            print(f"[PyTorch]    VRAM             : {props.total_memory / 1024**3:.1f} GB")
            print(f"[PyTorch]    Compute capability: {props.major}.{props.minor}")
            print(f"[PyTorch]    CUDA version     : {torch.version.cuda}")
        else:
            print("  -> Install the CUDA build of PyTorch (see README).")
    except ImportError:
        print("[PyTorch]    NOT INSTALLED")

    # 3. TensorRT
    try:
        import tensorrt as trt
        print(f"[TensorRT]   version          : {trt.__version__}")
        # Detect which CUDA variant
        import importlib.util
        cu13 = importlib.util.find_spec("tensorrt_cu13")
        cu12 = importlib.util.find_spec("tensorrt_cu12")
        if cu13:
            print(f"[TensorRT]   CUDA variant     : cu13 (for CUDA 13+)")
            print("  [!] cu13 variant may not match PyTorch's CUDA 12.6 runtime.")
            print("     If engine build fails, try:  pip install tensorrt-cu12")
        elif cu12:
            print(f"[TensorRT]   CUDA variant     : cu12 (for CUDA 12.x)")
        else:
            print("  [!] Could not detect TensorRT CUDA variant.")
    except ImportError:
        print("[TensorRT]   NOT INSTALLED - run: pip install tensorrt")

    # 4. Ultralytics
    try:
        import ultralytics
        print(f"[Ultralytics] version         : {ultralytics.__version__}")
    except ImportError:
        print("[Ultralytics] NOT INSTALLED - run: pip install ultralytics")

    print("=" * 60)


if __name__ == "__main__":
    main()
