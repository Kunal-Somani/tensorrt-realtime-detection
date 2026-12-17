"""Shared helpers for the INT8-vs-FP16 research pipeline.

Provides: repo paths, environment capture, an append-only CSV results writer,
an NVML power/clock sampler, summary statistics with bootstrap CIs, thermal
settling, and a benchmark-fitness check.

Run ``python -m research.common --selftest`` from the repo root to exercise
everything (``--quick`` shortens the GPU load).
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import functools
import importlib.metadata as ilm
import logging
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

try:
    import pynvml
except ImportError:  # reported by env_info / PowerSampler instead of crashing at import
    pynvml = None

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
RESEARCH = ROOT / "research"
ENGINES_DIR = RESEARCH / "engines"
RESULTS_DIR = RESEARCH / "results"
LOGS_DIR = RESEARCH / "logs"
FIGURES_DIR = RESEARCH / "figures"
CONFIGS_DIR = RESEARCH / "configs"
WEIGHTS_DIR = RESEARCH / "weights"
DATA_DIR = RESEARCH / "data"
ALL_DIRS = (ENGINES_DIR, RESULTS_DIR, LOGS_DIR, FIGURES_DIR, CONFIGS_DIR, WEIGHTS_DIR, DATA_DIR)


def ensure_dirs() -> None:
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


ensure_dirs()

log = logging.getLogger("research")
if not log.handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)

# --------------------------------------------------------------------------- #
# NVML helpers
# --------------------------------------------------------------------------- #
_nvml_lock = threading.Lock()
_nvml_ready = False


def _nvml_init() -> None:
    """Initialise NVML once per process (safe to call repeatedly / from threads)."""
    global _nvml_ready
    if pynvml is None:
        raise RuntimeError("pynvml (nvidia-ml-py) is not installed in this environment")
    with _nvml_lock:
        if not _nvml_ready:
            pynvml.nvmlInit()
            _nvml_ready = True


def nvml_handle(index: int = 0):
    _nvml_init()
    return pynvml.nvmlDeviceGetHandleByIndex(index)


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def gpu_temperature_c(index: int = 0) -> int:
    return pynvml.nvmlDeviceGetTemperature(nvml_handle(index), pynvml.NVML_TEMPERATURE_GPU)


# NVML clock-event (throttle) bit -> name. Built defensively: older/newer
# nvidia-ml-py builds differ in which constants they export.
_REASON_CONSTS = {
    "nvmlClocksEventReasonGpuIdle": "gpu_idle",
    "nvmlClocksEventReasonApplicationsClocksSetting": "applications_clocks_setting",
    "nvmlClocksEventReasonSwPowerCap": "sw_power_cap",
    "nvmlClocksEventReasonHwSlowdown": "hw_slowdown",
    "nvmlClocksEventReasonSyncBoost": "sync_boost",
    "nvmlClocksEventReasonSwThermalSlowdown": "sw_thermal_slowdown",
    "nvmlClocksEventReasonHwThermalSlowdown": "hw_thermal_slowdown",
    "nvmlClocksEventReasonHwPowerBrakeSlowdown": "hw_power_brake_slowdown",
    "nvmlClocksEventReasonDisplayClockSetting": "display_clock_setting",
}


@functools.lru_cache(maxsize=1)
def _reason_bits() -> dict[int, str]:
    out = {}
    for const, name in _REASON_CONSTS.items():
        v = getattr(pynvml, const, None) if pynvml else None
        if v:
            out[int(v)] = name
    return out


def decode_throttle_reasons(mask: int) -> set[str]:
    """Bitmask -> set of names. 'gpu_idle' is reported like any other reason."""
    return {name for bit, name in _reason_bits().items() if mask & bit}


def _get_reasons_fn():
    for n in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
        fn = getattr(pynvml, n, None)
        if fn:
            return fn
    return None


# --------------------------------------------------------------------------- #
# Environment capture
# --------------------------------------------------------------------------- #
def _pkg_version(*dist_names: str) -> str:
    for n in dist_names:
        try:
            return ilm.version(n)
        except ilm.PackageNotFoundError:
            continue
    return "n/a"


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_info() -> dict:
    """Commit hash + dirty flag.

    ``git_dirty`` is True when tracked files are modified OR there are untracked
    source/config files (.py/.yaml/.yml/.json): new research code that is not
    committed yet is a provenance problem too. Stray images etc. do not count.
    """
    commit = _run(["git", "rev-parse", "HEAD"])
    if commit is None:
        return {"git_commit": "n/a", "git_dirty": None}
    tracked = _run(["git", "status", "--porcelain", "--untracked-files=no"])
    untracked = _run(["git", "ls-files", "--others", "--exclude-standard"]) or ""
    src_untracked = [f for f in untracked.splitlines() if f.endswith((".py", ".yaml", ".yml", ".json"))]
    return {"git_commit": commit, "git_dirty": bool(tracked) or bool(src_untracked)}


def on_ac_power() -> bool | None:
    """True/False from /sys/class/power_supply, None if no mains-type supply exists (desktop/VM)."""
    seen = False
    for d in Path("/sys/class/power_supply").glob("*"):
        try:
            typ = (d / "type").read_text().strip()
            if typ == "Battery":
                continue
            if typ in ("Mains", "USB", "USB_C", "USB_PD", "USB_DCP", "USB_CDP", "USB_ACA"):
                seen = True
                if (d / "online").read_text().strip() == "1":
                    return True
        except OSError:
            continue
    return False if seen else None


def power_profile() -> str:
    out = _run(["powerprofilesctl", "get"], timeout=3.0)
    return out if out else "n/a"


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "n/a"


def _os_pretty() -> str:
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.system()


@functools.lru_cache(maxsize=1)
def _static_env() -> dict:
    """Things that cannot change during a process: computed once."""
    import torch  # lazy: heavy import

    info = {
        "cuda_version": torch.version.cuda or "n/a",
        "torch_version": torch.__version__,
        "tensorrt_version": _pkg_version("tensorrt", "tensorrt-cu12", "tensorrt_cu12", "tensorrt-cu13"),
        "ultralytics_version": _pkg_version("ultralytics"),
        "onnxruntime_version": _pkg_version("onnxruntime-gpu", "onnxruntime"),
        "numpy_version": np.__version__,
        "opencv_version": _pkg_version("opencv-python", "opencv-python-headless", "opencv-contrib-python"),
        "python_version": platform.python_version(),
        "cpu_model": _cpu_model(),
        "os": _os_pretty(),
        "kernel": platform.release(),
        "gpu_name": "n/a", "driver": "n/a", "vbios": "n/a", "power_limit_w": None,
    }
    try:
        h = nvml_handle(0)
        info["gpu_name"] = _s(pynvml.nvmlDeviceGetName(h))
        info["driver"] = _s(pynvml.nvmlSystemGetDriverVersion())
        info["vbios"] = _s(pynvml.nvmlDeviceGetVbiosVersion(h))
        info["power_limit_w"] = pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0
    except Exception as e:  # noqa: BLE001 - any NVML failure must not kill env capture
        log.warning("NVML static info unavailable: %s", e)
    return info


def env_info() -> dict:
    """Flat dict describing hardware, software and machine state *right now*."""
    info = dict(_static_env())
    info.update({"sm_clock_mhz": None, "mem_clock_mhz": None, "temp_c": None})
    try:
        h = nvml_handle(0)
        info["sm_clock_mhz"] = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
        info["mem_clock_mhz"] = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
        info["temp_c"] = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
    except Exception as e:  # noqa: BLE001
        log.warning("NVML dynamic info unavailable: %s", e)
    info.update(git_info())
    info["pythonpath"] = os.environ.get("PYTHONPATH", "")  # must be empty for clean experiments
    info["on_ac_power"] = on_ac_power()
    info["power_profile"] = power_profile()
    return info


# --------------------------------------------------------------------------- #
# ResultsWriter
# --------------------------------------------------------------------------- #
_META_COLS = ("run_id", "timestamp")


class ResultsWriter:
    """Append-only CSV with a stable column order.

    Each row gets ``run_id`` (uuid4) and ``timestamp`` (ISO, local time) plus all
    ``env_info()`` fields in front of the caller's columns. Rows are appended; an
    existing file is never truncated. If a row brings a column the file does not
    have yet, the file is rewritten *atomically* with the widened header (old rows
    get blanks) so every row always has the same columns.

    Pass ``run_id=`` to tag several rows of one experiment with the same id.
    """

    def __init__(self, csv_path: str | os.PathLike):
        self.path = Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _read_header(self) -> list[str] | None:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return None
        with open(self.path, newline="") as f:
            return next(csv.reader(f), None)

    @staticmethod
    def _fmt(v):
        if v is None:
            return ""
        if isinstance(v, (set, frozenset)):
            return "|".join(sorted(map(str, v)))
        if isinstance(v, (list, tuple)):
            return "|".join(map(str, v))
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float):
            return repr(v)  # full precision, never rounded
        return v

    def write(self, row: dict, run_id: str | None = None, with_env: bool = True) -> dict:
        meta = {"run_id": run_id or str(uuid.uuid4()),
                "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds")}
        if with_env:
            meta.update(env_info())
        clash = set(row) & set(meta)
        if clash:
            raise ValueError(f"row uses reserved column names: {sorted(clash)}")
        full = {**meta, **row}

        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with open(lock_path, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            header = self._read_header()
            if header is None:
                header = list(full)
                with open(self.path, "w", newline="") as f:
                    csv.writer(f).writerow(header)
            else:
                new = [c for c in full if c not in header]
                if new:
                    header = header + new
                    self._rewrite_with_header(header)
                    log.info("%s: added columns %s", self.path.name, new)
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow([self._fmt(full.get(c)) for c in header])
                f.flush()
                os.fsync(f.fileno())
        return full

    def _rewrite_with_header(self, header: list[str]) -> None:
        with open(self.path, newline="") as f:
            old_rows = list(csv.DictReader(f))
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header, restval="")
            w.writeheader()
            w.writerows(old_rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def read(self) -> list[dict]:
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# PowerSampler
# --------------------------------------------------------------------------- #
class PowerSampler:
    """Background NVML poller (default 20 ms).

    Usage::

        with PowerSampler() as ps:
            run_workload()
        print(ps.result["energy_j"])

    or ``ps.start()`` ... ``result = ps.stop()``.

    Result keys:
      energy_j            PRIMARY energy: NVML hardware energy counter delta
                          (falls back to the trapezoid if unsupported; see
                          energy_source = "nvml_counter" | "trapezoid").
      energy_trapezoid_j  trapezoid integral of the sampled power, for cross-checks.
      energy_diff_j / energy_diff_pct   (counter - trapezoid) and that relative to
                          the counter. NVML power readings lag the true draw, so
                          the trapezoid reads low, mostly on short windows
                          (~20% at 3 s, ~6% at 10 s on the RTX 4060 laptop):
                          time repeats with iters_for_min_duration().
      power_mean_w        energy_j / duration_s (counter based); power_max_w: max
                          *sampled* power. NVML's sampled power is smoothed and lags,
                          so power_mean_w can slightly exceed power_max_w; that is
                          expected, not a bug.
      duration_s, sm_clock_min_mhz, sm_clock_median_mhz, mem_clock_median_mhz,
      temp_max_c, util_mean_pct, n_samples, sample_interval_median_ms,
      throttle_reasons    sorted list of reasons seen. 'gpu_idle' is dropped when
                          any sample had utilization > 10% (it only reflects the
                          idle moments around the start/stop of the window).
    """

    def __init__(self, interval_s: float = 0.02, device: int = 0):
        self.interval_s = interval_s
        self.handle = nvml_handle(device)
        self._reasons_fn = _get_reasons_fn()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rows: list[tuple] = []
        self._e0 = None
        self.result: dict | None = None

    # -- single reading ---------------------------------------------------- #
    def _read(self) -> tuple:
        h, nv = self.handle, pynvml
        t = time.perf_counter()

        def g(fn, *a):
            try:
                return fn(h, *a)
            except nv.NVMLError:
                return None

        p = g(nv.nvmlDeviceGetPowerUsage)
        sm = g(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM)
        mem = g(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_MEM)
        temp = g(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU)
        u = g(nv.nvmlDeviceGetUtilizationRates)
        r = g(self._reasons_fn) if self._reasons_fn else None
        return (t, None if p is None else p / 1000.0, sm, mem, temp,
                None if u is None else u.gpu, r)

    def _energy_counter_mj(self):
        try:
            return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        except pynvml.NVMLError:
            return None

    def _loop(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            self._rows.append(self._read())
            nxt += self.interval_s
            delay = nxt - time.perf_counter()
            if delay > 0:
                self._stop.wait(delay)
            else:  # fell behind (slow NVML call): resync instead of bursting
                nxt = time.perf_counter()

    # -- public API -------------------------------------------------------- #
    def start(self) -> "PowerSampler":
        if self._thread is not None:
            raise RuntimeError("PowerSampler already started")
        self._rows = []
        self.result = None
        self._stop.clear()
        self._e0 = self._energy_counter_mj()
        self._rows.append(self._read())  # sample exactly at start
        self._thread = threading.Thread(target=self._loop, name="power-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        if self._thread is None:
            raise RuntimeError("PowerSampler not started")
        self._stop.set()
        self._thread.join()
        self._thread = None
        self._rows.append(self._read())  # sample exactly at stop
        e1 = self._energy_counter_mj()
        self.result = self._summarize(e1)
        return self.result

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        if self._thread is not None:
            self.stop()
        return False

    @property
    def samples(self) -> np.ndarray:
        """Raw samples, columns: t_s, power_w, sm_mhz, mem_mhz, temp_c, util_pct, reason_mask (nan = missing)."""
        a = np.array([[np.nan if v is None else v for v in r] for r in self._rows], dtype=float)
        if len(a):
            a[:, 0] -= a[0, 0]
        return a

    def _summarize(self, e1_mj) -> dict:
        a = self.samples
        t, p, sm, mem, temp, util, mask = (a[:, i] for i in range(7))
        n = len(a)
        ok = ~np.isnan(p)
        trap = duration = pmax = None
        if ok.sum() >= 2:
            tt, pp = t[ok], p[ok]
            duration = float(tt[-1] - tt[0])
            trap = float(np.trapezoid(pp, tt)) if hasattr(np, "trapezoid") else float(np.trapz(pp, tt))
            pmax = float(pp.max())

        def nanf(fn, x):
            x = x[~np.isnan(x)]
            return float(fn(x)) if x.size else None

        reasons: set[str] = set()
        for m in mask[~np.isnan(mask)]:
            reasons |= decode_throttle_reasons(int(m))
        if (util[~np.isnan(util)] > 10).any():
            reasons.discard("gpu_idle")
        counter = None
        if self._e0 is not None and e1_mj is not None:
            counter = (e1_mj - self._e0) / 1000.0
        energy, source = (counter, "nvml_counter") if counter is not None else (trap, "trapezoid")
        diff_j = diff_pct = None
        if counter is not None and trap is not None:
            diff_j = counter - trap
            diff_pct = 100.0 * diff_j / counter if counter > 0 else None
        pmean = energy / duration if energy is not None and duration else None
        return {
            "power_mean_w": pmean,
            "power_max_w": pmax,
            "energy_j": energy,
            "energy_source": source,
            "energy_trapezoid_j": trap,
            "energy_diff_j": diff_j,
            "energy_diff_pct": diff_pct,
            "duration_s": duration if duration is not None else float(t[-1] - t[0]) if n > 1 else 0.0,
            "sm_clock_min_mhz": nanf(np.min, sm),
            "sm_clock_median_mhz": nanf(np.median, sm),
            "mem_clock_median_mhz": nanf(np.median, mem),
            "temp_max_c": nanf(np.max, temp),
            "util_mean_pct": nanf(np.mean, util),
            "throttle_reasons": sorted(reasons),
            "n_samples": n,
            "sample_interval_median_ms": float(np.median(np.diff(t)) * 1000) if n > 1 else None,
        }


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #
def summarize(samples_ms: Iterable[float]) -> dict:
    """Summary of a 1-D sample (any unit; the name says ms because latencies are the main use)."""
    x = np.asarray(list(samples_ms) if not isinstance(samples_ms, np.ndarray) else samples_ms, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        raise ValueError("summarize() got no samples")
    p10, q1, med, q3, p90, p99 = np.percentile(x, [10, 25, 50, 75, 90, 99])
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
        "median": float(med),
        "p10": float(p10),
        "p90": float(p90),
        "p99": float(p99),
        "iqr": float(q3 - q1),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def _boot_stat(stat: Callable, resamples: np.ndarray) -> np.ndarray:
    try:
        return np.asarray(stat(resamples, axis=1))
    except TypeError:  # stat without an axis argument
        return np.array([stat(r) for r in resamples])


def bootstrap_ci(samples: Sequence[float], stat: Callable = np.median, n_boot: int = 2000,
                 seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI (default 95%) for ``stat`` of ``samples``."""
    x = np.asarray(samples, dtype=float)
    x = x[~np.isnan(x)]
    if x.size < 2:
        raise ValueError("bootstrap_ci needs at least 2 samples")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = _boot_stat(stat, x[idx])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ratio_ci(a_samples: Sequence[float], b_samples: Sequence[float], n_boot: int = 2000,
             seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap 95% CI for median(a)/median(b); a and b are resampled independently."""
    a = np.asarray(a_samples, dtype=float)
    b = np.asarray(b_samples, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if a.size < 2 or b.size < 2:
        raise ValueError("ratio_ci needs at least 2 samples in each group")
    rng = np.random.default_rng(seed)
    ma = np.median(a[rng.integers(0, a.size, size=(n_boot, a.size))], axis=1)
    mb = np.median(b[rng.integers(0, b.size, size=(n_boot, b.size))], axis=1)
    lo, hi = np.percentile(ma / mb, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def iters_for_min_duration(latency_ms_estimate: float, min_seconds: float = 10.0,
                           safety: float = 1.1) -> int:
    """Iterations per timed repeat so that the repeat lasts >= min_seconds.

    Use for every timed/energy repeat: NVML energy readings are only reliable on
    windows of ~10 s or more. ``latency_ms_estimate`` is the time of ONE iteration
    (one batch) from a short warm-up probe; the result is rounded up, minimum 1.
    ``safety`` (default 1.1 = 10% extra) covers probes taken while clocks are still
    ramping, which overestimate latency (a 40.1 ms probe gave a 9.83 s repeat with
    safety=1). Still verify the measured duration of each repeat; ``safety=1.0``
    gives the bare ceil(min_seconds / latency).
    """
    if not (latency_ms_estimate > 0) or not np.isfinite(latency_ms_estimate):
        raise ValueError(f"latency_ms_estimate must be a positive finite number, got {latency_ms_estimate!r}")
    return max(1, int(np.ceil(min_seconds * safety * 1000.0 / latency_ms_estimate)))


# --------------------------------------------------------------------------- #
# Thermal settling / fitness checks
# --------------------------------------------------------------------------- #
def wait_until_cool(max_temp_c: float = 60, timeout_s: float = 300, poll_s: float = 2.0) -> dict:
    """Block until GPU temperature < max_temp_c (or timeout). Returns what happened."""
    t0 = time.perf_counter()
    temp = gpu_temperature_c()
    while temp >= max_temp_c and time.perf_counter() - t0 < timeout_s:
        time.sleep(poll_s)
        temp = gpu_temperature_c()
    waited = time.perf_counter() - t0
    timed_out = temp >= max_temp_c
    if timed_out:
        log.warning("GPU still at %d C (>= %s C) after %.0f s: timed out, benchmarking anyway",
                    temp, max_temp_c, waited)
    elif waited >= poll_s:
        log.info("waited %.1f s for GPU to cool to %d C (< %s C)", waited, temp, max_temp_c)
    else:
        log.info("GPU already cool (%d C < %s C)", temp, max_temp_c)
    return {"waited_s": waited, "temp_c": temp, "timed_out": timed_out}


def _gpu_processes(min_mb: float = 200.0) -> list[tuple[int, str, float]]:
    h = nvml_handle(0)
    procs = {}
    for fn in (pynvml.nvmlDeviceGetComputeRunningProcesses, pynvml.nvmlDeviceGetGraphicsRunningProcesses):
        try:
            for p in fn(h):
                mem = p.usedGpuMemory
                mb = (mem or 0) / 2**20 if mem is not None else 0.0
                procs[p.pid] = max(mb, procs.get(p.pid, 0.0))
        except pynvml.NVMLError:
            pass
    out = []
    for pid, mb in procs.items():
        if pid == os.getpid() or mb <= min_mb:
            continue
        try:
            name = Path(f"/proc/{pid}/comm").read_text().strip()
        except OSError:
            name = "?"
        out.append((pid, name, mb))
    return out


def warn_if_unfit_to_benchmark(min_other_mb: float = 200.0) -> list[str]:
    """Print a loud warning (never raises) if the machine state will distort timings.

    Returns the list of problems found (empty = fit)."""
    problems = []
    ac = on_ac_power()
    if ac is False:
        problems.append("laptop is on BATTERY: GPU power limits will be reduced")
    elif ac is None:
        problems.append("could not determine AC/battery state")
    pp = os.environ.get("PYTHONPATH", "")
    if pp:
        problems.append(f"PYTHONPATH is set ({pp[:80]}{'...' if len(pp) > 80 else ''}): foreign packages can leak "
                        "into the experiment; run with `env -u PYTHONPATH`")
    prof = power_profile()
    if prof != "performance":
        problems.append(f"power profile is '{prof}', not 'performance' (fix: powerprofilesctl set performance)")
    try:
        for pid, name, mb in _gpu_processes(min_other_mb):
            problems.append(f"other process using GPU memory: pid {pid} ({name}) {mb:.0f} MB")
    except Exception as e:  # noqa: BLE001
        problems.append(f"could not list GPU processes: {e}")
    if problems:
        bar = "!" * 78
        print(f"\n{bar}\n!!! WARNING: machine is NOT fit for clean benchmarking:", file=sys.stderr)
        for p in problems:
            print(f"!!!   - {p}", file=sys.stderr)
        print(f"{bar}\n", file=sys.stderr)
    return problems


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
def _selftest(quick: bool = False) -> int:
    import torch

    fails: list[str] = []

    def check(name: str, cond: bool, detail: str = ""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{': ' + detail if detail else ''}")
        if not cond:
            fails.append(name)

    print("== 1. paths ==")
    for d in ALL_DIRS:
        print(f"  {d.relative_to(ROOT)!s:22} exists={d.is_dir()}")
    check("all dirs exist", all(d.is_dir() for d in ALL_DIRS))

    print("\n== 2. env_info ==")
    env = env_info()
    w = max(map(len, env))
    for k, v in env.items():
        print(f"  {k:<{w}}  {v}")
    check("gpu_name found", env["gpu_name"] != "n/a")

    print("\n== 3. warn_if_unfit_to_benchmark ==")
    problems = warn_if_unfit_to_benchmark()
    print(f"  ({len(problems)} problem(s) flagged; warnings are informational)")

    print("\n== 4. PowerSampler: idle vs. matmul load ==")
    idle_s = 1.0 if quick else 2.0
    load_s = 2.0 if quick else 10.0
    with PowerSampler() as ps_idle:
        time.sleep(idle_s)
    idle = ps_idle.result
    n = 8192 if not quick else 4096
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    for _ in range(3):  # warm-up
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):  # latency probe for iters_for_min_duration
        a @ b
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) / 5 * 1000
    iters = iters_for_min_duration(lat_ms, load_s)
    print(f"  probe: {lat_ms:.2f} ms/iter -> {iters} iters for >= {load_s:g} s")
    check("iters_for_min_duration edge cases",
          iters_for_min_duration(1000, 10, safety=1.0) == 10 and iters_for_min_duration(3, 10, safety=1.0) == 3334
          and iters_for_min_duration(1000, 10) == 11 and iters_for_min_duration(1e9, 10) == 1)
    try:
        iters_for_min_duration(0)
        check("iters_for_min_duration rejects 0", False)
    except ValueError:
        check("iters_for_min_duration rejects 0", True)
    with PowerSampler() as ps:
        for _ in range(iters):
            a @ b
        torch.cuda.synchronize()
    load = ps.result
    tflops = 2 * n**3 * iters / load["duration_s"] / 1e12
    print(f"  idle : mean {idle['power_mean_w']:.1f} W, {idle['n_samples']} samples, "
          f"SM median {idle['sm_clock_median_mhz']:.0f} MHz, reasons {idle['throttle_reasons']}")
    print(f"  load : mean {load['power_mean_w']:.1f} W, max {load['power_max_w']:.1f} W, "
          f"duration {load['duration_s']:.2f} s ({tflops:.1f} TFLOPS fp16)")
    print(f"         energy_j {load['energy_j']:.1f} J [{load['energy_source']}], trapezoid "
          f"{load['energy_trapezoid_j']:.1f} J, diff {load['energy_diff_j']:.1f} J ({load['energy_diff_pct']:.1f}%)")
    print(f"         SM clock min/median {load['sm_clock_min_mhz']:.0f}/{load['sm_clock_median_mhz']:.0f} MHz, "
          f"max temp {load['temp_max_c']:.0f} C, util {load['util_mean_pct']:.0f}%")
    print(f"         throttle reasons seen: {load['throttle_reasons']}")
    print(f"         samples {load['n_samples']} (median interval {load['sample_interval_median_ms']:.1f} ms)")
    check("energy > 0", (load["energy_j"] or 0) > 0)
    check("energy_j comes from NVML counter", load["energy_source"] == "nvml_counter")
    check("load lasted >= requested duration", load["duration_s"] >= load_s * 0.98,
          f"{load['duration_s']:.2f} s vs {load_s:g} s")
    check("load power >= idle + 10 W", load["power_mean_w"] >= idle["power_mean_w"] + 10,
          f"{load['power_mean_w']:.1f} vs {idle['power_mean_w']:.1f} W")
    check("sampling rate ~20 ms", load["sample_interval_median_ms"] < 40,
          f"{load['sample_interval_median_ms']:.1f} ms")
    check("gpu_idle dropped under load", "gpu_idle" not in load["throttle_reasons"],
          str(load["throttle_reasons"]))
    # deterministic test of the gpu_idle filter on injected samples (t, W, sm, mem, temp, util, reason_mask)
    idle_bit = next(b for b, nme in _reason_bits().items() if nme == "gpu_idle")
    fake = PowerSampler()
    fake._e0 = 0
    fake._rows = [(0.0, 10, 210, 405, 40, 0, idle_bit), (1.0, 10, 210, 405, 40, 0, idle_bit)]
    check("gpu_idle kept when never loaded", "gpu_idle" in fake._summarize(1000)["throttle_reasons"])
    fake._rows.append((2.0, 60, 2300, 8000, 45, 90, 0))
    check("gpu_idle dropped once util > 10%", "gpu_idle" not in fake._summarize(1000)["throttle_reasons"])

    print("\n== 5. ResultsWriter ==")
    p = Path("/tmp/selftest.csv")
    p.unlink(missing_ok=True)
    w1 = ResultsWriter(p)
    w1.write({"model": "yolov8n", "precision": "fp16", "latency_ms_median": 1.234, "note": "row1"})
    # second row from a *new* writer: different columns (one missing, one new) must not corrupt the file
    ResultsWriter(p).write({"model": "yolov8n", "precision": "int8", "latency_ms_median": 0.9,
                            "throttle_reasons": ["sw_power_cap", "gpu_idle"]})
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    check("2 data rows", len(body) == 2, f"{len(body)}")
    check("identical column count in every row", all(len(r) == len(header) for r in body))
    d = list(csv.DictReader(open(p, newline="")))
    check("row1 kept its value after header widening", d[0]["latency_ms_median"] == "1.234" and d[0]["note"] == "row1")
    check("missing columns filled blank", d[1]["note"] == "")
    check("run_ids unique", d[0]["run_id"] != d[1]["run_id"])
    check("env fields present", d[0]["gpu_name"] == env["gpu_name"] and d[0]["git_commit"] == env["git_commit"])
    print(f"  header ({len(header)} cols): {header[:4]} ... {header[-4:]}")

    print("\n== 6. stats ==")
    rng = np.random.default_rng(1)
    x = rng.normal(100, 5, 500)
    y = rng.normal(50, 2.5, 500)
    s = summarize(x)
    print("  summarize:", {k: round(v, 3) for k, v in s.items()})
    lo, hi = bootstrap_ci(x)
    print(f"  bootstrap_ci(median) of N(100,5), n=500: ({lo:.3f}, {hi:.3f})")
    check("bootstrap CI brackets true median 100", lo < 100 < hi and (hi - lo) < 2.0)
    check("deterministic with seed", bootstrap_ci(x) == (lo, hi))
    rlo, rhi = ratio_ci(x, y)
    print(f"  ratio_ci(N(100)/N(50)): ({rlo:.3f}, {rhi:.3f})")
    check("ratio CI brackets true ratio 2", rlo < 2 < rhi and (rhi - rlo) < 0.1)
    check("bootstrap mean works (stat=np.mean)", bootstrap_ci(x, stat=np.mean)[0] < 100.5)

    print("\n== 7. wait_until_cool (threshold 200 C -> immediate) ==")
    t0 = time.perf_counter()
    r = wait_until_cool(max_temp_c=200, timeout_s=5)
    check("returns at once", time.perf_counter() - t0 < 1.0 and not r["timed_out"], str(r))

    print(f"\n{'SELFTEST FAILED: ' + ', '.join(fails) if fails else 'SELFTEST OK'}")
    return 1 if fails else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m research.common",
                                 description="Shared helpers for the research pipeline. Use --selftest to verify them.")
    ap.add_argument("--selftest", action="store_true", help="run all self-checks (needs the GPU)")
    ap.add_argument("--quick", action="store_true", help="shorter idle/load windows in the self-test")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest(args.quick)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
