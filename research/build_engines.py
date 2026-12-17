"""Build every TensorRT engine (and FP32 ONNX baseline) the study needs, through the ultralytics exporter.

    python -m research.build_engines --dry-run
    python -m research.build_engines --quick
    python -m research.build_engines --only model=yolov8n --only batch=1

Each build runs in a fresh subprocess inside its own temporary directory (private copy of the .pt, nothing
left over from earlier builds, e.g. no INT8 calibration cache), with PYTHONPATH removed from its environment.
One row per engine goes to research/results/builds.csv, one per ONNX file to research/results/onnx_exports.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

from research.common import (CONFIGS_DIR, ENGINES_DIR, LOGS_DIR, RESULTS_DIR, ROOT, WEIGHTS_DIR, ResultsWriter,
                             log, summarize, wait_until_cool, warn_if_unfit_to_benchmark)

WORKER = Path(__file__).with_name("_build_worker.py")
RESULT_TAG = "@@RESULT@@"
QUANTIZE = {"fp32": 32, "fp16": 16, "int8": 8}
FILTER_KEYS = ("model", "precision", "batch", "nms", "calib", "kind")


# --------------------------------------------------------------------------- #
# Matrix
# --------------------------------------------------------------------------- #
def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _nms_kwargs(cfg: dict, mode: str) -> dict:
    if mode == "raw":
        return {}
    if mode == "embedded":
        m = cfg["nms_modes"]["embedded"]
        return {"nms": True, "conf": m["conf"], "iou": m["iou"], "max_det": m["max_det"]}
    if mode == "nmsfree":
        return {"nms": False}
    raise ValueError(f"unknown nms mode {mode!r}")


def _entry(cfg: dict, model: str, precision: str, batch: int, nms: str, calib: int | None, kind: str) -> dict:
    nk = _nms_kwargs(cfg, nms)
    if kind == "engine":
        name = f"{model}_{precision}_b{batch}_{nms}" + (f"_c{calib}" if precision == "int8" else "")
        ext = ".engine"
    else:
        name = f"{model}_b{batch}_{nms}"
        ext = ".onnx"
    return {
        "kind": kind, "name": name, "file": name + ext, "model": model, "precision": precision if kind == "engine" else "fp32",
        "batch": batch, "nms": nms, "calib": calib if (kind == "engine" and precision == "int8") else None,
        "imgsz": cfg["imgsz"], "workspace_gb": cfg["workspace_gb"], "device": cfg["device"],
        "nms_kwargs": nk,
        "calib_yaml": (str(ROOT / "research" / "data" / f"calib_{calib}.yaml")
                       if (kind == "engine" and precision == "int8") else None),
    }


def expand_matrix(cfg: dict, with_calib_study: bool = False) -> list[dict]:
    out: dict[str, dict] = {}

    def add(e):
        out.setdefault(e["file"], e)

    main_calib = int(Path(cfg["int8_calib"]).stem.split("_")[1])
    for mode, spec in cfg["nms_modes"].items():
        models = cfg["models"] if spec["models"] == "all" else [m for m in cfg["models"] if m in spec["models"]]
        for model in models:
            for b in cfg["batch"]:
                add(_entry(cfg, model, "fp32", b, mode, None, "onnx"))
                for prec in cfg["precisions"]:
                    add(_entry(cfg, model, prec, b, mode, main_calib if prec == "int8" else None, "engine"))
    if with_calib_study:
        st = cfg["calibration_study"]
        for model in st["models"]:
            for b in st["batch"]:
                for n in st["sizes"]:
                    if n < b:
                        raise ValueError(f"calibration size {n} < batch {b} would repeat images")
                    add(_entry(cfg, model, "int8", b, st["nms_mode"], n, "engine"))
    return list(out.values())


def apply_filters(entries: list[dict], only: list[str]) -> list[dict]:
    flt: dict[str, set[str]] = {}
    for item in only:
        if "=" not in item:
            raise SystemExit(f"--only expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        if k not in FILTER_KEYS:
            raise SystemExit(f"--only key must be one of {FILTER_KEYS}, got {k!r}")
        flt.setdefault(k, set()).add(v)
    return [e for e in entries if all(str(e[k]) in vs for k, vs in flt.items())]


# --------------------------------------------------------------------------- #
# builds.csv helpers
# --------------------------------------------------------------------------- #
def successful_names(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    return {r["name"] for r in ResultsWriter(csv_path).read() if r.get("success") == "True"}


def estimate_seconds(entries: list[dict], csv_path: Path) -> tuple[float, int]:
    """Estimated total build seconds from past successful rows; second value = entries with no estimate."""
    if not csv_path.exists():
        return 0.0, len(entries)
    rows = [r for r in ResultsWriter(csv_path).read() if r.get("success") == "True" and r.get("build_wall_s")]
    by_mp, by_p = {}, {}
    for r in rows:
        t = float(r["build_wall_s"])
        by_mp.setdefault((r["model"], r["precision"], r["batch"]), []).append(t)
        by_p.setdefault(r["precision"], []).append(t)
    total, unknown = 0.0, 0
    for e in entries:
        if e["kind"] != "engine":
            continue
        ts = by_mp.get((e["model"], e["precision"], str(e["batch"]))) or by_p.get(e["precision"])
        if ts:
            total += statistics.median(ts)
        else:
            unknown += 1
    return total, unknown


def read_engine_meta(path: Path) -> dict:
    """Ultralytics engines start with a 4-byte length + JSON metadata header."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(4), "little", signed=True)
            if 0 < n < 1 << 20:
                return json.loads(f.read(n).decode())
    except (OSError, ValueError):
        pass
    return {}


# --------------------------------------------------------------------------- #
# One build
# --------------------------------------------------------------------------- #
def _tail_error(log_text: str, result: dict) -> str:
    if result.get("error"):
        return result["error"]
    lines = [ln for ln in log_text.splitlines() if ln.strip()]
    return " | ".join(lines[-3:])[:500] if lines else "no output"


def build_one(e: dict, out_dir_engines: Path, out_dir_logs: Path, timeout_s: float, cool: bool) -> dict:
    """Run one export in a temp dir. Returns the CSV row (not yet written)."""
    weights = WEIGHTS_DIR / f"{e['model']}.pt"
    q = QUANTIZE[e["precision"]]
    spec = {"kind": e["kind"], "weights": str(weights), "quantize": q, "batch": e["batch"], "imgsz": e["imgsz"],
            "device": e["device"], "workspace_gb": e["workspace_gb"], "nms_kwargs": e["nms_kwargs"],
            "data": e["calib_yaml"]}
    log_path = out_dir_logs / f"build_{e['name']}.log"
    final = out_dir_engines / e["file"]
    nk = e["nms_kwargs"]
    row = {
        "name": e["name"], "kind": e["kind"], "model": e["model"], "precision": e["precision"], "batch": e["batch"],
        "imgsz": e["imgsz"], "calib_size": e["calib"], "nms_mode": e["nms"], "quantize_arg": q,
        "nms_arg": nk.get("nms"), "nms_conf": nk.get("conf"), "nms_iou": nk.get("iou"),
        "nms_max_det": nk.get("max_det"), "workspace_gb": e["workspace_gb"], "dynamic": False,
        "calib_yaml": e["calib_yaml"], "file": str(final.relative_to(ROOT)) if final.is_relative_to(ROOT) else str(final),
        "log_file": str(log_path.relative_to(ROOT)) if log_path.is_relative_to(ROOT) else str(log_path),
    }
    if cool and e["kind"] == "engine":
        row["cooldown_waited_s"] = wait_until_cool(max_temp_c=60, timeout_s=300)["waited_s"]

    tmp = Path(out_dir_engines) / f".tmp_{e['name']}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.setdefault("YOLO_AUTOINSTALL", "False")
    env["NO_COLOR"] = "1"
    result: dict = {"ok": False}
    log_text = ""
    t0 = time.perf_counter()
    try:
        with open(log_path, "w") as lf:
            lf.write(f"# {e['name']}  spec={json.dumps({k: v for k, v in spec.items()})}\n")
            lf.flush()
            try:
                cp = subprocess.run([sys.executable, "-P", str(WORKER), json.dumps(spec)], cwd=tmp, env=env,
                                    stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
                rc = cp.returncode
            except subprocess.TimeoutExpired:
                rc = -1
                result["error"] = f"timeout after {timeout_s:.0f} s"
        row["build_wall_s"] = time.perf_counter() - t0
        log_text = log_path.read_text(errors="replace")
        for line in reversed(log_text.splitlines()):
            if line.startswith(RESULT_TAG):
                result = json.loads(line[len(RESULT_TAG):])
                break
        produced = Path(result["output_file"]) if result.get("output_file") else None
        if result.get("ok") and rc == 0 and produced and produced.exists() and produced.stat().st_size > 0:
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(produced, final)
            row["success"] = True
            row["error"] = ""
            row["engine_size_mib"] = final.stat().st_size / 2**20
            row["export_s"] = result.get("export_s")
            row["calib_images_used"] = result.get("calib_images_used")
            row["calib_images_unique"] = result.get("calib_images_unique")
            row["calib_dataset_len"] = result.get("calib_dataset_len")
            row["calib_batch_size"] = result.get("calib_batch_size")
            if e["kind"] == "engine":
                meta = read_engine_meta(final)
                row["meta_end2end"] = meta.get("end2end")
        else:
            row["success"] = False
            row["error"] = _tail_error(log_text, result)
    except Exception as ex:  # noqa: BLE001 - one failure must not stop the sweep
        row["success"] = False
        row["error"] = f"{type(ex).__name__}: {ex}"[:500]
        row.setdefault("build_wall_s", time.perf_counter() - t0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    row["calib_lt300_warning"] = ">300 images recommended" in log_text if e["kind"] == "engine" else None
    return row


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _fmt_table(rows: list[dict]) -> str:
    cols = ["name", "kind", "status", "wall_s", "size_MiB", "calib_used"]
    data = [[r["name"], r["kind"], r["status"], r.get("wall", ""), r.get("size", ""), r.get("calib", "")] for r in rows]
    w = [max(len(str(x)) for x in [c] + [d[i] for d in data]) for i, c in enumerate(cols)]
    line = lambda xs: "  ".join(str(x).ljust(w[i]) for i, x in enumerate(xs))  # noqa: E731
    return "\n".join([line(cols), line(["-" * k for k in w])] + [line(d) for d in data])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m research.build_engines",
        description="Build the TensorRT engines (+ FP32 ONNX baselines) listed in research/configs/sweep.yaml "
                    "through the ultralytics exporter. One subprocess + temp dir per build.")
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "sweep.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print the matrix, engine count and time estimate; build nothing")
    ap.add_argument("--only", action="append", default=[], metavar="KEY=VALUE",
                    help=f"filter (repeatable; keys: {', '.join(FILTER_KEYS)}); values of one key are OR-ed, keys AND-ed")
    ap.add_argument("--quick", action="store_true", help="smoke test: yolov8n, batch 1, raw, fp32/fp16/int8 (+ its ONNX)")
    ap.add_argument("--force", action="store_true", help="rebuild even if the engine exists and has a successful row")
    ap.add_argument("--with-calib-study", action="store_true", help="also build the calibration_study engines")
    ap.add_argument("--timeout-min", type=float, default=90.0, help="per-build timeout in minutes (default 90)")
    ap.add_argument("--no-cooldown", action="store_true", help="skip wait_until_cool before each engine build")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="TESTING: put engines, csvs and logs under this directory instead of research/")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    entries = expand_matrix(cfg, args.with_calib_study)
    only = list(args.only)
    if args.quick:
        only += ["model=yolov8n", "batch=1", "nms=raw"]
        if args.with_calib_study:
            log.warning("--quick ignores --with-calib-study entries beyond the filters")
    entries = apply_filters(entries, only)

    engines_dir = args.out_dir / "engines" if args.out_dir else ENGINES_DIR
    results_dir = args.out_dir / "results" if args.out_dir else RESULTS_DIR
    logs_dir = args.out_dir / "logs" if args.out_dir else LOGS_DIR
    for d in (engines_dir, results_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    builds_csv, onnx_csv = results_dir / "builds.csv", results_dir / "onnx_exports.csv"

    n_eng = sum(e["kind"] == "engine" for e in entries)
    n_onnx = len(entries) - n_eng
    if args.dry_run:
        hdr = f"{'file':<46} {'kind':<7} {'quantize':<8} {'batch':>5} {'nms':<9} {'calib':>6}  export nms args"
        print(hdr + "\n" + "-" * len(hdr))
        for e in entries:
            print(f"{e['file']:<46} {e['kind']:<7} {QUANTIZE[e['precision']] if e['kind'] == 'engine' else 32!s:<8} "
                  f"{e['batch']:>5} {e['nms']:<9} {e['calib'] or '':>6}  {e['nms_kwargs'] or '-'}")
        est, unknown = estimate_seconds(entries, builds_csv)
        print(f"\n{n_eng} engines + {n_onnx} ONNX files ({len(entries)} builds)")
        if est:
            print(f"estimated engine build time from {builds_csv.name}: {est / 60:.1f} min"
                  f"{f' (+{unknown} engines without any past timing)' if unknown else ''}")
        else:
            print(f"no past successful rows in {builds_csv} -> no time estimate available")
        return 0

    missing = sorted({e["model"] for e in entries if not (WEIGHTS_DIR / f"{e['model']}.pt").exists()})
    if missing:
        log.error("missing weights in research/weights: %s", missing)
        return 2
    warn_if_unfit_to_benchmark()  # builds time kernels: tactic selection is sensitive to clocks/other GPU users
    done = successful_names(builds_csv)
    onnx_done = successful_names(onnx_csv)
    summary: list[dict] = []
    for i, e in enumerate(entries, 1):
        out_file = engines_dir / e["file"]
        was_done = (done if e["kind"] == "engine" else onnx_done)
        if not args.force and out_file.exists() and e["name"] in was_done:
            log.info("[%d/%d] skip %s (exists, successful row in csv)", i, len(entries), e["file"])
            summary.append({"name": e["name"], "kind": e["kind"], "status": "skipped"})
            continue
        log.info("[%d/%d] building %s", i, len(entries), e["file"])
        row = build_one(e, engines_dir, logs_dir, args.timeout_min * 60, cool=not args.no_cooldown)
        ResultsWriter(builds_csv if e["kind"] == "engine" else onnx_csv).write(row)
        ok = row["success"]
        log.info("    %s in %.1f s%s", "OK" if ok else "FAILED", row["build_wall_s"],
                 f" ({row['engine_size_mib']:.1f} MiB)" if ok else f": {row['error']}")
        summary.append({"name": e["name"], "kind": e["kind"], "status": "ok" if ok else "FAILED",
                        "wall": f"{row['build_wall_s']:.1f}", "size": f"{row['engine_size_mib']:.1f}" if ok else "",
                        "calib": row.get("calib_images_used") if ok and e["calib"] else ""})

    print("\n" + _fmt_table(summary))
    n_fail = sum(s["status"] == "FAILED" for s in summary)
    print(f"\n{sum(s['status'] == 'ok' for s in summary)} built, {sum(s['status'] == 'skipped' for s in summary)} skipped, "
          f"{n_fail} failed. CSV: {builds_csv}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
