"""Worker for research/eval_accuracy.py: ONE ultralytics ``val`` run in its own process.

Run as ``python -P _val_worker.py '<json spec>'``. Prints a single line ``@@RESULT@@ <json>``.
Deliberately imports nothing from the research package.
"""
import json
import sys
import time

RESULT_TAG = "@@RESULT@@"


def main() -> int:
    spec = json.loads(sys.argv[1])
    result = {"ok": False}
    try:
        from ultralytics import YOLO

        captured = {}

        def on_val_end(v):  # validator object: authoritative image count, save_dir, speed
            captured["seen"] = int(v.seen)
            captured["save_dir"] = str(v.save_dir)
            captured["speed"] = {k: float(x) for k, x in dict(v.speed).items()}
            captured["is_coco"] = bool(v.is_coco)
            captured["end2end"] = bool(getattr(v, "end2end", False))
            captured["max_det"] = int(v.args.max_det)

        model = YOLO(spec["model_path"], task="detect")
        model.add_callback("on_val_end", on_val_end)
        kw = dict(data=spec["data"], batch=1, imgsz=spec["imgsz"], rect=False, conf=spec["conf"], iou=spec["iou"],
                  device=spec["device"], save_json=True, plots=False, project=spec["project"], name=spec["name"],
                  exist_ok=False, verbose=False)
        kw.update(spec.get("extra", {}))  # quantize=16 for .pt fp16, nms=False for the YOLO26 NMS-free head
        result["val_kwargs"] = kw
        t0 = time.perf_counter()
        res = model.val(**kw)
        result["val_s"] = time.perf_counter() - t0
        rd = dict(res.results_dict)
        result["ultra_map50_95"] = float(rd["metrics/mAP50-95(B)"])
        result["ultra_map50"] = float(rd["metrics/mAP50(B)"])
        result.update(captured)
        result["ok"] = "save_dir" in captured
        if not result["ok"]:
            result["error"] = "on_val_end callback did not fire"
    except BaseException as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        result["error"] = f"{type(e).__name__}: {e}"[:500]
    print(f"{RESULT_TAG} {json.dumps(result)}", flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
