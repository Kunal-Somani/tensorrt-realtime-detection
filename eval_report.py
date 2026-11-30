"""
Evaluation report: PyTorch vs TensorRT (FP32 / FP16 / INT8) on a small dataset.

Prints a side-by-side comparison in the terminal and saves it to
results/eval_report.txt (plain text) and results/eval_report.md (Markdown).

Run:
    python eval_report.py                    # COCO128 (128 images, ~30 s total)
    python eval_report.py --data coco8.yaml  # 4 images, quickest smoke test
    python eval_report.py --runs 3           # average speed over 3 runs (steadier numbers)
"""
import argparse
import os
import platform
import statistics
import sys
from datetime import datetime

import torch
from ultralytics import YOLO

MODELS = {
    "PyTorch FP32": "models/yolov8n.pt",
    "TensorRT FP32": "models/yolov8n_fp32.engine",
    "TensorRT FP16": "models/yolov8n_fp16.engine",
    "TensorRT INT8": "models/yolov8n_int8.engine",
}
BASELINE = "PyTorch FP32"


def cpu_name() -> str:
    """platform.processor() is empty on Linux, so read the real model name there."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def system_info() -> list[tuple[str, str]]:
    import tensorrt
    import ultralytics

    props = torch.cuda.get_device_properties(0)
    return [
        ("Date", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("GPU", f"{props.name} ({props.total_memory / 1024**3:.1f} GB, CC {props.major}.{props.minor})"),
        ("CPU", cpu_name()),
        ("OS / Python", f"{platform.system()} {platform.release()} / {platform.python_version()}"),
        ("PyTorch / CUDA", f"{torch.__version__} / {torch.version.cuda}"),
        ("TensorRT", tensorrt.__version__),
        ("Ultralytics", ultralytics.__version__),
    ]


def evaluate(path: str, data: str, runs: int) -> dict:
    """Validate once per run; accuracy is identical across runs, speed is averaged."""
    model = YOLO(path, task="detect")
    pre, inf, post = [], [], []
    for _ in range(runs):
        m = model.val(data=data, imgsz=640, batch=1, device=0, verbose=False, plots=False)
        pre.append(m.speed["preprocess"])
        inf.append(m.speed["inference"])
        post.append(m.speed["postprocess"])
    return {
        "pre": statistics.median(pre),
        "inf": statistics.median(inf),
        "post": statistics.median(post),
        "map50": m.box.map50,
        "map": m.box.map,
        "size": os.path.getsize(path) / 1024**2,
    }


def build_report(rows: dict, info: list, data: str, runs: int) -> tuple[str, str]:
    base = rows[BASELINE]
    headers = ["Model", "Infer ms", "E2E ms", "Infer FPS", "E2E FPS",
               "mAP@0.5", "Δ mAP", "mAP@.5:.95", "Size MB", "Speed-up"]
    table = []
    for name, r in rows.items():
        e2e = r["pre"] + r["inf"] + r["post"]
        base_e2e = base["pre"] + base["inf"] + base["post"]
        table.append([
            name,
            f"{r['inf']:.2f}",
            f"{e2e:.2f}",
            f"{1000 / r['inf']:.0f}",
            f"{1000 / e2e:.0f}",
            f"{r['map50']:.3f}",
            f"{r['map50'] - base['map50']:+.3f}",
            f"{r['map']:.3f}",
            f"{r['size']:.1f}",
            f"{base['inf'] / r['inf']:.2f}x / {base_e2e / e2e:.2f}x",
        ])

    # ---- plain-text version (terminal + .txt) ----
    widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(headers)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    fmt = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    best = min(rows, key=lambda n: rows[n]["inf"])
    txt = ["=" * len(line), "YOLOv8n: PyTorch vs TensorRT - evaluation report".center(len(line)), "=" * len(line)]
    txt += [f"{k:<15}: {v}" for k, v in info]
    txt += [f"{'Dataset':<15}: {data} (batch 1, 640x640, speed = median of {runs} run(s))", ""]
    txt += [line, fmt(headers), line] + [fmt(r) for r in table] + [line, ""]
    txt += [
        "Legend",
        "  Infer ms  = GPU inference only          E2E ms = preprocess + inference + postprocess (NMS)",
        "  Δ mAP     = change vs PyTorch FP32      Speed-up = inference / end-to-end, vs PyTorch FP32",
        "",
        "Summary",
        f"  Fastest: {best} - {base['inf'] / rows[best]['inf']:.2f}x faster inference than PyTorch,"
        f" mAP@0.5 change {rows[best]['map50'] - base['map50']:+.3f}",
        f"  Smallest: {min(rows, key=lambda n: rows[n]['size'])}"
        f" ({min(r['size'] for r in rows.values()):.1f} MB)",
        "=" * len(line),
    ]

    # ---- Markdown version (.md, renders on GitHub) ----
    md = ["# YOLOv8n: PyTorch vs TensorRT - evaluation report", ""]
    md += ["| | |", "|---|---|"] + [f"| {k} | {v} |" for k, v in info]
    md += [f"| Dataset | {data} (batch 1, 640x640, {runs} run(s)) |", ""]
    md += ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    md += ["| " + " | ".join(r) + " |" for r in table]
    md += ["", "_Infer = GPU inference only; E2E = preprocess + inference + postprocess (NMS)._"]

    return "\n".join(txt), "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="coco128.yaml", help="coco128.yaml (default) or coco8.yaml (tiny)")
    ap.add_argument("--runs", type=int, default=1, help="repeat each model N times and average speed")
    ap.add_argument("--out", default="results/eval_report", help="output path without extension")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU not available - activate the venv and run check_gpu.py")
    missing = [p for p in MODELS.values() if not os.path.exists(p)]
    if missing:
        sys.exit(f"Missing models: {missing} - run export_engines.py first")

    rows = {}
    for name, path in MODELS.items():
        print(f">> Evaluating {name} ...", flush=True)
        rows[name] = evaluate(path, args.data, args.runs)

    txt, md = build_report(rows, system_info(), args.data, args.runs)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".txt", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(md)

    print("\n" + txt)
    print(f"\n[OK] Saved -> {args.out}.txt and {args.out}.md")


if __name__ == "__main__":
    main()
