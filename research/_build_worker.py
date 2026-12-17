"""Worker for research/build_engines.py. Runs ONE ultralytics export in the current working directory.

Run as a script (``python -P _build_worker.py '<json spec>'``) from a fresh temporary directory so no
calibration cache or intermediate file can leak between builds. Prints one line ``@@RESULT@@ <json>``.
Deliberately imports nothing from the research package.
"""
import json
import shutil
import sys
import time
from pathlib import Path

RESULT_TAG = "@@RESULT@@"


def main() -> int:
    spec = json.loads(sys.argv[1])
    result = {"ok": False}
    try:
        import torch  # noqa: F401
        from ultralytics import YOLO
        from ultralytics.engine import exporter as ex

        counter = {"images": 0, "files": set(), "dataset_len": None, "batch_size": None}
        if spec["quantize"] == 8 and spec["kind"] == "engine":
            orig = ex.Exporter.get_int8_calibration_dataloader

            class Counting:
                """Proxy that counts the images TensorRT's calibrator actually pulls."""

                def __init__(self, loader):
                    self.loader = loader
                    self.batch_size = loader.batch_size
                    counter["dataset_len"] = len(loader.dataset)
                    counter["batch_size"] = loader.batch_size

                def __iter__(self):
                    for b in self.loader:
                        counter["images"] += int(b["img"].shape[0])
                        counter["files"].update(b.get("im_file", []))
                        yield b

            ex.Exporter.get_int8_calibration_dataloader = lambda self, prefix="": Counting(orig(self, prefix))

        src = Path(spec["weights"])
        local = Path.cwd() / src.name
        shutil.copy2(src, local)  # export next to a private copy of the weights
        model = YOLO(str(local))

        kw = dict(format=spec["kind"], imgsz=spec["imgsz"], batch=spec["batch"], device=spec["device"],
                  dynamic=False, quantize=spec["quantize"], verbose=False)
        if spec["kind"] == "engine":
            kw["workspace"] = spec["workspace_gb"]
        if spec["quantize"] == 8 and spec["kind"] == "engine":
            kw["data"] = spec["data"]
        kw.update(spec["nms_kwargs"])
        result["export_kwargs"] = {k: v for k, v in kw.items()}
        t0 = time.perf_counter()
        out = model.export(**kw)
        result["export_s"] = time.perf_counter() - t0
        result["output_file"] = str(Path(out).resolve())
        result["calib_images_used"] = counter["images"] if counter["dataset_len"] is not None else None
        result["calib_images_unique"] = len(counter["files"]) if counter["dataset_len"] is not None else None
        result["calib_dataset_len"] = counter["dataset_len"]
        result["calib_batch_size"] = counter["batch_size"]
        result["ok"] = True
    except BaseException as e:  # noqa: BLE001 - report everything to the parent
        import traceback

        traceback.print_exc()
        result["error"] = f"{type(e).__name__}: {e}"[:500]
    print(f"{RESULT_TAG} {json.dumps(result)}", flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
