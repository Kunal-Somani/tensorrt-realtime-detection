"""
Run detection over a folder of images (e.g. COCO128) and show it like a live video.

Single model:
    python dataset_demo.py --model models/yolov8n_int8.engine
Side-by-side comparison (left = PyTorch, right = TensorRT):
    python dataset_demo.py --compare
Save the run as a video instead of (or as well as) showing it:
    python dataset_demo.py --compare --save results/dataset_demo.mp4

Keys: q = quit, space = pause/resume, n = next image while paused.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from webcam_demo import FPSCounter, run_model  # reuse the same overlay + FPS logic

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
WINDOW = "TensorRT detection on dataset (q quit, space pause)"


def load_images(folder: Path) -> list[Path]:
    images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not images:
        sys.exit(f"No images found in {folder} - download COCO128 first (see README)")
    return images


def fit(frame: np.ndarray, height: int) -> np.ndarray:
    """Resize to a fixed height so frames of different sizes make a steady video."""
    h, w = frame.shape[:2]
    return cv2.resize(frame, (int(w * height / h), height))


def label_for(path: str) -> str:
    if path.endswith(".pt"):
        return "PyTorch FP32"
    return "TensorRT " + ("FP16" if "fp16" in path else "INT8" if "int8" in path else "FP32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="datasets/coco128/images/train2017", help="image folder")
    ap.add_argument("--model", default="models/yolov8n_fp16.engine")
    ap.add_argument("--baseline", default="models/yolov8n.pt")
    ap.add_argument("--compare", action="store_true", help="PyTorch vs TensorRT side by side")
    ap.add_argument("--delay", type=int, default=300, help="ms to show each image (0 = wait for key)")
    ap.add_argument("--height", type=int, default=540, help="display height in pixels")
    ap.add_argument("--loop", action="store_true", help="restart from the first image at the end")
    ap.add_argument("--save", default="", help="optional .mp4 path to record the run")
    ap.add_argument("--no-show", action="store_true", help="don't open a window (use with --save)")
    args = ap.parse_args()

    images = load_images(Path(args.source))
    for p in [args.model] + ([args.baseline] if args.compare else []):
        if not Path(p).exists():
            sys.exit(f"Model not found: {p} - run export_engines.py first")

    trt_model, trt_counter = YOLO(args.model, task="detect"), FPSCounter()
    if args.compare:
        torch_model, torch_counter = YOLO(args.baseline, task="detect"), FPSCounter()

    writer, paused, i = None, False, 0
    print(f"{len(images)} images from {args.source}")

    try:
        while i < len(images):
            frame = cv2.imread(str(images[i]))
            if frame is None:  # skip unreadable files instead of crashing
                i += 1
                continue
            frame = fit(frame, args.height)

            right = run_model(trt_model, frame, trt_counter, label_for(args.model))
            view = np.hstack([run_model(torch_model, frame, torch_counter, "PyTorch FP32"), right]) \
                if args.compare else right
            cv2.putText(view, f"{i + 1}/{len(images)}  {images[i].name}", (10, view.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if args.save:
                if writer is None:
                    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                    fps_out = 1000 / args.delay if args.delay > 0 else 3
                    out_size = (view.shape[1], view.shape[0])  # fixed by the first frame
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, out_size)
                # image aspect ratios differ, but a video needs one constant frame size
                writer.write(cv2.resize(view, out_size))

            if not args.no_show:
                cv2.imshow(WINDOW, view)
                key = cv2.waitKey(0 if (paused or args.delay == 0) else args.delay) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    paused = not paused
                    continue  # re-show same image (paused) or resume
            i += 1
            if i == len(images) and args.loop:
                i = 0
    finally:
        if writer is not None:
            writer.release()
            print(f"[OK] Video saved -> {args.save}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
