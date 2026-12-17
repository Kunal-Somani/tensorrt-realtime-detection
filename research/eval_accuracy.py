"""COCO accuracy of every engine and PyTorch baseline (ultralytics val + our own pycocotools COCOeval).

    python -m research.eval_accuracy --quick                 # yolov8n, first 500 val images, rows marked quick=True
    python -m research.eval_accuracy --only model=yolov8n    # full 5,000 images
    python -m research.eval_accuracy --bootstrap 100         # + paired bootstrap CI of AP(int8) - AP(fp16)
    python -m research.eval_accuracy --report yolov8n        # print accuracy.csv rows + acceptance checks (CPU only)

What is evaluated
  * every successful *batch-1* engine in research/results/builds.csv (all nms modes / calibration sizes);
  * PyTorch baselines per model: fp32 (.pt) and fp16 (.pt, quantize=16) for nms mode ``raw``; for the YOLO26 models also
    ``nmsfree`` (nms=False selects the NMS-free head);
  * a spot check: one batch-8 engine per precision, to confirm accuracy does not depend on batch size.
  Engines whose output is final boxes [B,300,6] (embedded NMS, NMS-free) get NO second NMS: ultralytics only applies NMS
  to raw [B,4+nc,N] outputs and just confidence-filters / truncates [B,300,6] outputs.

Each val run is a subprocess (research/_val_worker.py, PYTHONPATH scrubbed) with a unique directory under
research/logs/val/ and its own log. predictions.json is then scored by pycocotools against the official annotations.
Rows go to research/results/accuracy.csv; failed runs are recorded with success=False.

Note: --quick writes a 500-image list under research/logs/val/. The path must contain "coco" and end in /val2017.txt
because ultralytics only maps classes to COCO category ids for such paths. ultralytics also rewrites its label cache
datasets/coco/labels/val2017.cache for that list; the next full run simply rebuilds it (a few tens of seconds).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from research.common import (CONFIGS_DIR, DATA_DIR, LOGS_DIR, RESULTS_DIR, ROOT, ResultsWriter, log)

WORKER = Path(__file__).with_name("_val_worker.py")
RESULT_TAG = "@@RESULT@@"
VAL_DIR = LOGS_DIR / "val"
ANN_JSON = ROOT / "datasets" / "coco" / "annotations" / "instances_val2017.json"
VAL_LIST = ROOT / "datasets" / "coco" / "val2017.txt"
DATA_YAML = DATA_DIR / "coco_val.yaml"
ACC_CSV = RESULTS_DIR / "accuracy.csv"
BOOT_CSV = RESULTS_DIR / "accuracy_bootstrap.csv"
BUILDS_CSV = RESULTS_DIR / "builds.csv"

CONF, IOU, IMGSZ, DEVICE = 0.001, 0.7, 640, 0
EXPECTED_FULL = 5000
QUICK_N = 500
STAT_NAMES = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
FILTER_KEYS = ("model", "precision", "batch", "nms", "calib", "backend")
BOOT_METRICS = ["AP", "AP50", "AP75", "APs", "APm", "APl"]  # indices 0..5 of the COCO stats vector


# --------------------------------------------------------------------------- #
# Work list
# --------------------------------------------------------------------------- #
def _model_order() -> list[str]:
    return yaml.safe_load(open(CONFIGS_DIR / "sweep.yaml"))["models"]


def _latest_success_rows(builds: list[dict]) -> list[dict]:
    """Latest successful engine row per engine name (an engine may have been rebuilt with --force)."""
    best: dict[str, dict] = {}
    for r in builds:
        if r.get("kind") == "engine" and r.get("success") == "True":
            if r["name"] not in best or r["timestamp"] > best[r["name"]]["timestamp"]:
                best[r["name"]] = r
    return list(best.values())


def _item(backend, model, precision, batch, nms, calib, path, build_run_id="", spot=False, meta_end2end=""):
    return {"backend": backend, "model": model, "precision": precision, "batch": int(batch), "nms_mode": nms,
            "calib_size": int(calib) if calib not in (None, "") else None, "path": str(path),
            "build_run_id": build_run_id, "spot_check": spot, "meta_end2end": meta_end2end}


def key_of(it: dict, quick: bool) -> str:
    return "|".join(str(x) for x in (it["backend"], it["model"], it["precision"], f"b{it['batch']}", it["nms_mode"],
                                      f"c{it['calib_size'] or ''}", it["build_run_id"], f"q{int(quick)}"))


def build_worklist(only: dict[str, set[str]], quick: bool) -> list[dict]:
    order = _model_order()
    models = ["yolov8n"] if quick else order
    items: list[dict] = []
    # 1) PyTorch baselines
    for m in models:
        for prec in ("fp32", "fp16"):
            items.append(_item("pytorch", m, prec, 1, "raw", None, ROOT / "research" / "weights" / f"{m}.pt"))
            if m.startswith("yolo26"):
                items.append(_item("pytorch", m, prec, 1, "nmsfree", None, ROOT / "research" / "weights" / f"{m}.pt"))
    # 2) batch-1 engines
    rows = _latest_success_rows(ResultsWriter(BUILDS_CSV).read()) if BUILDS_CSV.exists() else []
    rows.sort(key=lambda r: (order.index(r["model"]) if r["model"] in order else 99, r["nms_mode"],
                             ["fp32", "fp16", "int8"].index(r["precision"]), int(r["calib_size"] or 0)))
    for r in rows:
        if r["model"] in models and r["batch"] == "1":
            items.append(_item("tensorrt", r["model"], r["precision"], 1, r["nms_mode"], r["calib_size"],
                               ROOT / r["file"], r["run_id"], meta_end2end=r.get("meta_end2end", "")))
    # 3) spot check: first batch-8 engine (raw preferred) per precision. Static b8 engines need full batches, so the
    #    image count must be divisible by 8: 5000 is, the 500-image quick list is not -> no spot check in quick mode.
    if not quick:
        for prec in ("fp32", "fp16", "int8"):
            cand = [r for r in rows if r["batch"] == "8" and r["precision"] == prec and r["model"] in models]
            cand.sort(key=lambda r: (r["nms_mode"] != "raw", order.index(r["model"]) if r["model"] in order else 99))
            if cand:
                r = cand[0]
                items.append(_item("tensorrt", r["model"], prec, 8, r["nms_mode"], r["calib_size"], ROOT / r["file"],
                                   r["run_id"], spot=True, meta_end2end=r.get("meta_end2end", "")))
    shown = {"model": "model", "precision": "precision", "batch": "batch", "nms": "nms_mode", "calib": "calib_size",
             "backend": "backend"}
    return [it for it in items if all(str(it[shown[k]] if it[shown[k]] is not None else "") in vs
                                      for k, vs in only.items())]


def parse_only(items: list[str]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s in items:
        if "=" not in s:
            raise SystemExit(f"--only expects key=value, got {s!r}")
        k, v = s.split("=", 1)
        if k not in FILTER_KEYS:
            raise SystemExit(f"--only key must be one of {FILTER_KEYS}, got {k!r}")
        out.setdefault(k, set()).add(v)
    return out


# --------------------------------------------------------------------------- #
# Data lists
# --------------------------------------------------------------------------- #
def val_image_ids(list_file: Path) -> list[int]:
    return [int(Path(ln.strip()).stem) for ln in list_file.read_text().splitlines() if ln.strip()]


def make_data_yaml(quick: bool) -> tuple[Path, Path]:
    """(data yaml, image list). Full: the repo's research/data/coco_val.yaml. Quick: first 500 images."""
    if not quick:
        return DATA_YAML, VAL_LIST
    d = VAL_DIR / "_quick_coco500"  # must contain 'coco' and the file must be named val2017.txt (see module docstring)
    d.mkdir(parents=True, exist_ok=True)
    lines = [ln.strip() for ln in VAL_LIST.read_text().splitlines() if ln.strip()][:QUICK_N]
    # './images/...' entries are expanded relative to the list's directory by ultralytics -> write absolute paths
    absl = [str((ROOT / "datasets" / "coco" / ln[2:]) if ln.startswith("./") else ln) for ln in lines]
    lst = d / "val2017.txt"
    lst.write_text("\n".join(absl) + "\n")
    cfg = yaml.safe_load(DATA_YAML.read_text())
    cfg["val"] = str(lst)
    y = d / "coco_val_quick.yaml"
    y.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return y, lst


# --------------------------------------------------------------------------- #
# pycocotools
# --------------------------------------------------------------------------- #
_GT = None


def load_gt():
    global _GT
    if _GT is None:
        from pycocotools.coco import COCO
        with contextlib.redirect_stdout(io.StringIO()):
            _GT = COCO(str(ANN_JSON))
    return _GT


def coco_evaluate(pred_json: Path, img_ids: list[int]):
    """Run pycocotools evaluate() only (needed for bootstrap). Returns the COCOeval object (not accumulated)."""
    from pycocotools.cocoeval import COCOeval
    gt = load_gt()
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(str(pred_json))
        E = COCOeval(gt, dt, "bbox")
        E.params.imgIds = list(img_ids)
        E.evaluate()
    return E


def coco_stats(E) -> tuple[list[float], str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        E.accumulate()
        E.summarize()
    return [float(x) for x in E.stats], buf.getvalue()


# --------------------------------------------------------------------------- #
# One val run
# --------------------------------------------------------------------------- #
RE_ALL = re.compile(r"^\s*all\s+(\d+)\s+(\d+)\s", re.M)
RE_FCE_AP = re.compile(r"Average Precision\s+\(AP\)\s+@\[\s*IoU=0\.50:0\.95\s*\|\s*area=\s*all\s*\|\s*maxDets=\s*100\s*\]\s*=\s*([0-9.]+)")


def run_one(it: dict, quick: bool, data_yaml: Path, list_file: Path, timeout_s: float) -> dict:
    ids = val_image_ids(list_file)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = "_".join(str(x) for x in (it["backend"], it["model"], it["precision"], f"b{it['batch']}", it["nms_mode"],
                                      f"c{it['calib_size']}" if it["calib_size"] else None,
                                      "quick" if quick else None, stamp) if x)
    extra = {}
    if it["backend"] == "pytorch":
        if it["precision"] == "fp16":
            extra["quantize"] = 16
        if it["nms_mode"] == "nmsfree":
            extra["nms"] = False
    spec = {"model_path": it["path"], "data": str(data_yaml), "imgsz": IMGSZ, "conf": CONF, "iou": IOU,
            "device": DEVICE, "project": str(VAL_DIR), "name": name, "extra": extra}
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    log_path = VAL_DIR / f"{name}.log"
    row = {
        "model": it["model"], "precision": it["precision"], "backend": it["backend"], "batch": it["batch"],
        "imgsz": IMGSZ, "nms_mode": it["nms_mode"], "calib_size": it["calib_size"], "quick": quick,
        "spot_check": it["spot_check"], "build_run_id": it["build_run_id"], "meta_end2end": it["meta_end2end"],
        "model_file": os.path.relpath(it["path"], ROOT), "val_conf": CONF, "val_iou": IOU, "val_rect": False,
        "val_log": str(log_path.relative_to(ROOT)), "n_images_list": len(ids), "eval_key": key_of(it, quick),
    }
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.setdefault("YOLO_AUTOINSTALL", "False")
    env["NO_COLOR"] = "1"
    result: dict = {"ok": False}
    log_text = ""
    t0 = time.perf_counter()
    try:
        with open(log_path, "w") as lf:
            lf.write(f"# {name} spec={json.dumps(spec)}\n")
            lf.flush()
            try:
                cp = subprocess.run([sys.executable, "-P", str(WORKER), json.dumps(spec)], cwd=VAL_DIR, env=env,
                                    stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
                rc = cp.returncode
            except subprocess.TimeoutExpired:
                rc, result["error"] = -1, f"timeout after {timeout_s:.0f} s"
        row["val_wall_s"] = time.perf_counter() - t0
        log_text = log_path.read_text(errors="replace")
        for ln in reversed(log_text.splitlines()):
            if ln.startswith(RESULT_TAG):
                result = json.loads(ln[len(RESULT_TAG):])
                break
        if not (result.get("ok") and rc == 0):
            raise RuntimeError(result.get("error") or " | ".join(log_text.strip().splitlines()[-3:])[:400])

        save_dir = Path(result["save_dir"])
        pred = save_dir / "predictions.json"
        row["val_save_dir"] = str(save_dir.relative_to(ROOT)) if save_dir.is_relative_to(ROOT) else str(save_dir)
        row["ultra_map50_95"], row["ultra_map50"] = result["ultra_map50_95"], result["ultra_map50"]
        m = RE_FCE_AP.search(log_text)
        row["ultra_fce_ap_logged"] = float(m.group(1)) if m else None
        sp = result.get("speed", {})
        row["ultra_ms_preprocess"], row["ultra_ms_inference"], row["ultra_ms_postprocess"] = (
            sp.get("preprocess"), sp.get("inference"), sp.get("postprocess"))  # informational, NOT the benchmark
        row["n_images_evaluated"] = result["seen"]  # ultralytics' own count of images it ran
        row["val_end2end"], row["val_max_det"] = result["end2end"], result["max_det"]
        row["is_coco_mapping"] = result["is_coco"]

        if pred.exists():
            row["predictions_json"] = str(pred.relative_to(ROOT)) if pred.is_relative_to(ROOT) else str(pred)
            row["n_predictions"] = len(json.load(open(pred)))
            E = coco_evaluate(pred, ids)
            stats, text = coco_stats(E)
            row["n_images_cocoeval"] = len(E.params.imgIds)
            (VAL_DIR / f"{name}.cocoeval.txt").write_text(text)
        else:  # model produced no detections at all
            row["n_predictions"] = 0
            stats, row["n_images_cocoeval"] = [0.0] * 12, len(set(ids))
        row.update(dict(zip(STAT_NAMES, stats)))
        row["ap_minus_ultra"] = row["AP"] - row["ultra_map50_95"]
        expected = QUICK_N if quick else EXPECTED_FULL
        gt_ids = set(load_gt().getImgIds())
        row["images_ok"] = bool(row["n_images_evaluated"] == expected == len(ids) == row["n_images_cocoeval"]
                                and set(ids) <= gt_ids and (quick or set(ids) == gt_ids))
        row["success"] = True
        row["error"] = "" if row["images_ok"] else (
            f"image count mismatch: ultralytics {row['n_images_evaluated']}, list {len(ids)}, "
            f"cocoeval {row['n_images_cocoeval']}, expected {expected}")
    except Exception as e:  # noqa: BLE001 - one failure must not stop the sweep
        row["success"] = False
        row["images_ok"] = False
        row["error"] = f"{type(e).__name__}: {e}"[:500]
        row.setdefault("val_wall_s", time.perf_counter() - t0)
    return row


# --------------------------------------------------------------------------- #
# Paired bootstrap of AP(int8) - AP(fp16)
# --------------------------------------------------------------------------- #
_BOOT = {}


def _boot_one(b: int):
    """One bootstrap replicate: same resampled image indices for both detection sets (paired)."""
    Ea, Eb, K, A, I, seed = (_BOOT[k] for k in ("Ea", "Eb", "K", "A", "I", "seed"))
    idx = np.random.default_rng([seed, b]).integers(0, I, I)
    out = []
    for E, ev in ((Ea, _BOOT["eva"]), (Eb, _BOOT["evb"])):
        E.evalImgs = ev.reshape(K, A, I)[:, :, idx].reshape(-1).tolist()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            E.accumulate()
            E.summarize()
        out.append(np.array(E.stats, dtype=float))
    return out[0], out[1]


def _as_object_array(lst) -> np.ndarray:
    a = np.empty(len(lst), dtype=object)
    for i, x in enumerate(lst):
        a[i] = x
    return a


def bootstrap_pair(pred_a: Path, pred_b: Path, img_ids: list[int], n_boot: int, seed: int, workers: int) -> dict:
    """Paired image-level bootstrap. Stock COCOeval.accumulate ignores duplicated ids in params.imgIds, so we resample
    the per-image evaluation results (evalImgs) directly and re-run accumulate/summarize on them."""
    Ea, Eb = coco_evaluate(pred_a, img_ids), coco_evaluate(pred_b, img_ids)
    sa, _ = coco_stats(Ea)  # full-sample point estimates (also restores E.eval)
    sb, _ = coco_stats(Eb)
    I = len(Ea.params.imgIds)
    assert Ea.params.imgIds == Eb.params.imgIds
    K, A = len(Ea.params.catIds), len(Ea.params.areaRng)
    _BOOT.update(Ea=Ea, Eb=Eb, K=K, A=A, I=I, seed=seed, eva=_as_object_array(Ea.evalImgs),
                 evb=_as_object_array(Eb.evalImgs))
    ctx = mp.get_context("fork")  # children inherit the evaluated COCOeval objects copy-on-write
    with ctx.Pool(workers) as pool:
        res = pool.map(_boot_one, range(n_boot), chunksize=1)
    a = np.stack([r[0] for r in res])
    b = np.stack([r[1] for r in res])
    _BOOT.clear()
    return {"n_images": I, "stats_a": np.array(sa), "stats_b": np.array(sb), "boot_a": a, "boot_b": b}


def run_bootstrap(n_boot: int, seed: int, workers: int, quick: bool, force: bool) -> None:
    rows = [r for r in ResultsWriter(ACC_CSV).read()
            if r.get("success") == "True" and r.get("images_ok") == "True" and r["backend"] == "tensorrt"
            and r["batch"] == "1" and (r["quick"] == "True") == quick]
    latest: dict[tuple, dict] = {}
    for r in rows:  # latest row per config
        k = (r["model"], r["precision"], r["nms_mode"], r["calib_size"])
        if k not in latest or r["timestamp"] > latest[k]["timestamp"]:
            latest[k] = r
    done = set()
    if BOOT_CSV.exists() and not force:
        done = {(r["fp16_run_id"], r["int8_run_id"], r["n_boot"], r["seed"]) for r in ResultsWriter(BOOT_CSV).read()}
    pairs = []
    for (model, prec, nms, calib), r16 in latest.items():
        if prec != "fp16":
            continue
        for (m2, p2, n2, c2), r8 in latest.items():
            if m2 == model and n2 == nms and p2 == "int8":
                pairs.append((r16, r8))
    if not pairs:
        log.warning("bootstrap: no (fp16, int8) pairs with valid rows in accuracy.csv")
        return
    wr = ResultsWriter(BOOT_CSV)
    for r16, r8 in pairs:
        key = (r16["run_id"], r8["run_id"], str(n_boot), str(seed))
        if key in done:
            log.info("bootstrap: skip %s %s (already in %s)", r16["model"], r16["nms_mode"], BOOT_CSV.name)
            continue
        ids = val_image_ids(VAL_DIR / "_quick_coco500" / "val2017.txt" if quick else VAL_LIST)
        log.info("bootstrap: %s %s fp16 vs int8 (c%s), n_boot=%d, %d workers", r16["model"], r16["nms_mode"],
                 r8["calib_size"], n_boot, workers)
        t0 = time.perf_counter()
        out = bootstrap_pair(ROOT / r16["predictions_json"], ROOT / r8["predictions_json"], ids, n_boot, seed, workers)
        diff_boot = out["boot_b"] - out["boot_a"]  # int8 - fp16
        row = {"model": r16["model"], "nms_mode": r16["nms_mode"], "batch": 1, "imgsz": IMGSZ,
               "precision": "int8_minus_fp16", "backend": "tensorrt", "calib_size": int(r8["calib_size"]),
               "quick": quick, "fp16_run_id": r16["run_id"], "int8_run_id": r8["run_id"], "n_boot": n_boot,
               "seed": seed, "n_images": out["n_images"], "ci_level": 0.95, "boot_wall_s": time.perf_counter() - t0}
        for i, nm in enumerate(BOOT_METRICS):
            lo, hi = np.percentile(diff_boot[:, i], [2.5, 97.5])
            row.update({f"{nm}_fp16": out["stats_a"][i], f"{nm}_int8": out["stats_b"][i],
                        f"{nm}_diff": out["stats_b"][i] - out["stats_a"][i], f"{nm}_diff_ci_lo": float(lo),
                        f"{nm}_diff_ci_hi": float(hi), f"{nm}_diff_boot_mean": float(diff_boot[:, i].mean()),
                        f"{nm}_diff_boot_std": float(diff_boot[:, i].std(ddof=1))})
        wr.write(row)
        print(f"  {row['model']:<8} {row['nms_mode']:<9} AP diff (int8-fp16) = {row['AP_diff']:+.4f} "
              f"95% CI [{row['AP_diff_ci_lo']:+.4f}, {row['AP_diff_ci_hi']:+.4f}]")


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def latest_valid(rows: list[dict], quick: bool) -> list[dict]:
    best: dict[str, dict] = {}
    for r in rows:
        if r.get("success") == "True" and (r["quick"] == "True") == quick:
            k = r["eval_key"]
            if k not in best or r["timestamp"] > best[k]["timestamp"]:
                best[k] = r
    return list(best.values())


def print_table(rows: list[dict]) -> None:
    cols = [("backend", "backend"), ("precision", "prec"), ("batch", "b"), ("nms_mode", "nms"), ("calib_size", "calib"),
            ("AP", "AP"), ("AP50", "AP50"), ("ultra_map50_95", "ultra_AP"), ("ap_minus_ultra", "AP-ultra"),
            ("n_images_evaluated", "images"), ("images_ok", "ok"), ("spot_check", "spot"), ("quick", "quick")]
    def fmt(r, k):
        v = r.get(k, "")
        if k in ("AP", "AP50", "ultra_map50_95"):
            return f"{float(v):.4f}" if v != "" else ""
        if k == "ap_minus_ultra":
            return f"{float(v):+.5f}" if v != "" else ""
        return str(v)
    data = [[fmt(r, k) for k, _ in cols] for r in rows]
    w = [max(len(h), *(len(d[i]) for d in data)) if data else len(h) for i, (_, h) in enumerate(cols)]
    line = lambda xs: "  ".join(str(x).ljust(w[i]) for i, x in enumerate(xs))  # noqa: E731
    print(line([h for _, h in cols])); print(line(["-" * x for x in w]))
    for d in data:
        print(line(d))


def report(model: str, ref_ap: float | None, quick: bool) -> int:
    if not ACC_CSV.exists():
        print(f"{ACC_CSV} does not exist yet"); return 1
    allrows = ResultsWriter(ACC_CSV).read()
    rows = [r for r in latest_valid(allrows, quick) if r["model"] == model]
    order = {"pytorch": 0, "tensorrt": 1}
    rows.sort(key=lambda r: (order[r["backend"]], r["batch"], r["nms_mode"], ["fp32", "fp16", "int8"].index(r["precision"])))
    print(f"\naccuracy.csv rows for {model} (latest valid per config, quick={quick}):\n")
    print_table(rows)
    print()
    fails = []
    def check(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
        if not ok:
            fails.append(name)
    def find(backend, prec, batch=1, nms="raw"):
        c = [r for r in rows if r["backend"] == backend and r["precision"] == prec and r["batch"] == str(batch)
             and r["nms_mode"] == nms]
        return c[0] if c else None
    pt = find("pytorch", "fp32")
    check(f"{model} fp32 PyTorch row exists", pt is not None)
    if pt:
        ap = float(pt["AP"])
        print(f"        pytorch fp32 AP = {ap:.4f}  (ultralytics {float(pt['ultra_map50_95']):.4f})")
        check("PyTorch fp32 AP about 0.37 (0.36-0.38)", 0.36 <= ap <= 0.38, f"{ap:.4f}")
        if ref_ap is not None:
            check("matches --ref-ap to 3 decimals", round(ap, 3) == round(ref_ap, 3), f"{ap:.4f} vs {ref_ap}")
        for prec in ("fp32", "fp16"):
            t = find("tensorrt", prec)
            check(f"TensorRT {prec} row exists", t is not None)
            if t:
                d = abs(float(t["AP"]) - ap)
                check(f"TensorRT {prec} within 0.005 AP of PyTorch fp32", d <= 0.005, f"|{float(t['AP']):.4f} - {ap:.4f}| = {d:.4f}")
    check("TensorRT int8 row exists", find("tensorrt", "int8") is not None)
    full = [r for r in latest_valid(allrows, False)]
    bad = [r["eval_key"] for r in full if r["images_ok"] != "True" or r["n_images_evaluated"] != str(EXPECTED_FULL)]
    check(f"every non-quick row evaluated {EXPECTED_FULL} images", not bad, f"{len(full)} rows" if not bad else str(bad))
    spots = [r for r in latest_valid(allrows, False) if r["spot_check"] == "True"]
    for s in spots:
        ref = [r for r in latest_valid(allrows, False) if r["backend"] == "tensorrt" and r["batch"] == "1"
               and r["model"] == s["model"] and r["precision"] == s["precision"] and r["nms_mode"] == s["nms_mode"]
               and r["calib_size"] == s["calib_size"]]
        if ref:
            d = abs(float(s["AP"]) - float(ref[0]["AP"]))
            print(f"  [info] batch-8 spot check {s['model']} {s['precision']} {s['nms_mode']}: AP {float(s['AP']):.4f} vs "
                  f"batch-1 {float(ref[0]['AP']):.4f} (|diff| {d:.5f})")
    print("\nACCEPTANCE:", "OK" if not fails else "FAILED: " + ", ".join(fails))
    return 1 if fails else 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m research.eval_accuracy",
        description="COCO accuracy (ultralytics val + pycocotools) for every batch-1 engine in builds.csv and the "
                    "PyTorch fp32/fp16 baselines. Appends to research/results/accuracy.csv.")
    ap.add_argument("--only", action="append", default=[], metavar="KEY=VALUE",
                    help=f"filter (repeatable; keys: {', '.join(FILTER_KEYS)}); values of one key OR-ed, keys AND-ed")
    ap.add_argument("--quick", action="store_true", help="yolov8n only, first 500 val images; rows marked quick=True")
    ap.add_argument("--force", action="store_true", help="re-evaluate configs that already have a valid row")
    ap.add_argument("--dry-run", action="store_true", help="print the work list and exit")
    ap.add_argument("--bootstrap", nargs="?", type=int, const=100, default=None, metavar="N",
                    help="after evaluating, paired bootstrap (default N=100) of AP(int8)-AP(fp16) per model/nms mode "
                         "-> accuracy_bootstrap.csv")
    ap.add_argument("--bootstrap-only", type=int, nargs="?", const=100, default=None, metavar="N",
                    help="skip evaluation, only run the bootstrap on rows already in accuracy.csv")
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--boot-workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)),
                    help="CPU processes for the bootstrap (each holds COCOeval state: ~GBs of RAM)")
    ap.add_argument("--timeout-min", type=float, default=120.0, help="per val run timeout (minutes)")
    ap.add_argument("--report", metavar="MODEL", help="print accuracy.csv rows of MODEL and the acceptance checks; no GPU")
    ap.add_argument("--ref-ap", type=float, default=None, help="with --report: the Step-3 sanity-check AP to match to 3 decimals")
    args = ap.parse_args(argv)

    if args.report:
        return report(args.report, args.ref_ap, args.quick)
    if args.bootstrap_only is not None:
        run_bootstrap(args.bootstrap_only, args.boot_seed, args.boot_workers, args.quick, args.force)
        return 0

    if os.environ.get("PYTHONPATH"):
        log.warning("PYTHONPATH is set in this shell; val workers scrub it, but run with `env -u PYTHONPATH` anyway")
    items = build_worklist(parse_only(args.only), args.quick)
    prior = ResultsWriter(ACC_CSV).read() if ACC_CSV.exists() else []
    done = {r["eval_key"] for r in prior if r.get("success") == "True" and r.get("images_ok") == "True"}
    todo = [it for it in items if args.force or key_of(it, args.quick) not in done]
    print(f"{len(items)} configs selected, {len(items) - len(todo)} already done, {len(todo)} to run")
    for it in items:
        mark = "skip" if it not in todo else "run "
        print(f"  [{mark}] {it['backend']:<8} {it['model']:<8} {it['precision']:<5} b{it['batch']} {it['nms_mode']:<8} "
              f"c{it['calib_size'] or '-':<5}{' spot-check' if it['spot_check'] else ''}")
    if args.dry_run:
        return 0
    missing = [it["path"] for it in todo if not Path(it["path"]).exists()]
    if missing:
        log.error("missing model files: %s", missing[:5]); return 2

    data_yaml, list_file = make_data_yaml(args.quick)
    wr = ResultsWriter(ACC_CSV)
    summary = []
    for i, it in enumerate(todo, 1):
        log.info("[%d/%d] %s %s %s b%d %s%s", i, len(todo), it["backend"], it["model"], it["precision"], it["batch"],
                 it["nms_mode"], f" c{it['calib_size']}" if it["calib_size"] else "")
        row = run_one(it, args.quick, data_yaml, list_file, args.timeout_min * 60)
        # spot check: record the batch-1 AP of the same engine next to the batch-8 AP
        if it["spot_check"] and row.get("success"):
            ref = [r for r in latest_valid(wr.read() if ACC_CSV.exists() else [], args.quick)
                   if r["backend"] == "tensorrt" and r["batch"] == "1" and r["model"] == it["model"]
                   and r["precision"] == it["precision"] and r["nms_mode"] == it["nms_mode"]
                   and r["calib_size"] == (str(it["calib_size"]) if it["calib_size"] else "")]
            if ref:
                row["ap_b1_reference"] = float(ref[0]["AP"])
                row["ap_diff_vs_b1"] = row["AP"] - row["ap_b1_reference"]
        wr.write(row)
        if row["success"]:
            log.info("    AP %.4f (ultralytics %.4f) AP50 %.4f, %s images, %.0f s%s", row["AP"], row["ultra_map50_95"],
                     row["AP50"], row["n_images_evaluated"], row["val_wall_s"], "" if row["images_ok"] else
                     f"  !! {row['error']}")
        else:
            log.error("    FAILED: %s", row["error"])
        summary.append(row)

    print()
    print_table([{k: str(v) for k, v in r.items()} for r in summary if r.get("success")])
    nfail = sum(not r["success"] or not r["images_ok"] for r in summary)
    print(f"\n{len(summary) - nfail} ok, {nfail} failed/flagged. CSV: {ACC_CSV}")
    if args.bootstrap is not None:
        run_bootstrap(args.bootstrap, args.boot_seed, args.boot_workers, args.quick, False)
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
