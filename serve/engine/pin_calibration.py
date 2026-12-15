"""Windows expert pin calibration. Only the disposable engine is allowed to probe to OOM."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from serve import flag_table
from serve.util.console import tagged
from serve.engine import lifeline
from serve.engine.errors import EngineStartError
from serve.engine.flags import flag_value

REUSE = "--reuse-pin-calibration"
INTERNAL = "--internal-pin-calibration"
GIB = 1 << 30


def supported(plan, known):
    """--list-flags covers the whole binary. Check the selected adapter's flag scope too."""
    if not lifeline.WINDOWS or REUSE not in (known or ()) or plan.get("mode") == "split":
        return False
    entry = flag_table.load()["engine"].get(REUSE.removeprefix("--"))
    if entry is None or not plan.get("arch"):
        return False
    models = flag_table.facts(entry).get("models")
    return models is None or plan["arch"] in models


def identity(binary, args, env):
    """Fail closed if a component cannot be identified. No paths or raw arguments in the cache."""
    try:
        import psutil
        ram = psutil.virtual_memory().total
        smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
        cards = subprocess.check_output(
            [str(smi), "--query-gpu=uuid,pci.bus_id,driver_version,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=10, stderr=subprocess.DEVNULL).strip()
        if not cards or "N/A" in cards or not ram:
            return None
        files = []
        for name in (binary, flag_value(args, "--model")):
            path = Path(name).resolve()
            stat = path.stat()
            files.append((str(path), stat.st_size, stat.st_mtime_ns))
        words = [arg for i, arg in enumerate(args) if arg != REUSE and (not i or args[i - 1] != REUSE)]
        devices = [(env or os.environ).get(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")]
        signature = json.dumps([2, files, words, devices, cards, ram, os.cpu_count()])
        return hashlib.sha256(signature.encode()).hexdigest(), ram
    except (ImportError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        return None


def read_peak(path, key):
    if path and key:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            peak = record["peak_bytes"]
            if record["signature"] == key[0] and type(peak) is int and 0 <= peak <= key[1]:
                return peak
        except (OSError, KeyError, ValueError, TypeError):
            pass
    return None


def save_peak(path, key, peak):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        temp = Path(f.name)
        json.dump({"signature": key[0], "peak_bytes": peak}, f)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def probe_output(stream):
    """Show healthy spans as they arrive. Only the final PIN_PEAK_BYTES is a calibration result."""
    tty = sys.stdout.isatty()
    previous_width = 0
    last = None
    results = []
    next_pass = None
    ready = False
    try:
        for line in stream:
            progress = re.fullmatch(r"PIN_PROGRESS (\d+(?:\.\d+)?) (\d+) (\d+)", line.strip())
            if progress:
                layer = float(progress[1])
                total, size = int(progress[2]), int(progress[3])
                now = time.monotonic()
                if tty or last is None or now - last >= 2 or layer == total:
                    text = f"[server] ram      Pinnable RAM discovered so far: {size / GIB:.2f} GiB ({layer:g}/{total} expert layers)"
                    if tty:
                        print("\r" + text.ljust(previous_width), end="", flush=True)
                        previous_width = len(text)
                    else:
                        print(text, flush=True)
                    last = now
            elif line.strip() == "PIN_RETRY_SMALL":
                next_pass = "probe-small"
            elif match := re.fullmatch(r"PIN_REFINE (\d{1,20})", line.strip()):
                next_pass = "refine-" + match[1]
            elif match := re.fullmatch(r"PIN_PEAK_BYTES (\d{1,20})", line.strip()):
                results.append(int(match[1]))
            elif re.match(r"^READY\b", line):
                ready = True
    finally:
        if tty and last is not None:
            print(flush=True)
    return results, ready, next_pass


def measure(binary, args, cwd, env, timeout, log):
    mode = "probe"
    while True:
        peak, followup = _measure_pass(binary, args, cwd, env, timeout, log, mode)
        if followup is None:
            return peak
        if mode == "probe" and followup == "probe-small":
            print("[server] ram      Quarter-RAM probe failed. Retrying one layer at a time.", flush=True)
        elif mode in ("probe", "probe-small") and followup.startswith("refine-"):
            followup = f"{followup}:{peak}"
            print(f"[server] ram      Refining from {peak / GIB:.2f} GiB in 0.2-layer steps.", flush=True)
        elif mode.startswith("refine-") and ":" in mode and followup == "probe-small":
            # The measured prefix no longer fits. Try once more without a bulk allocation.
            followup = "refine-0"
            print("[server] ram      Previous peak did not fit. Retrying in 0.2-layer steps from zero.", flush=True)
        else:
            raise EngineStartError("Unexpected expert pin probe retry", log)
        mode = followup


def _measure_pass(binary, args, cwd, env, timeout, log, mode):
    command = [binary, INTERNAL, mode, "--serve", *args]
    try:
        with lifeline.popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace") as child:
            # Drain both pipes concurrently so diagnostics cannot block the progress stream.
            with ThreadPoolExecutor(max_workers=2) as readers:
                progress = readers.submit(probe_output, child.stdout)
                errors = readers.submit(child.stderr.read)
                try:
                    child.wait(timeout=timeout)
                except BaseException:
                    child.kill()
                    child.wait()
                    raise
                peaks, ready, followup = progress.result()
                diagnostics = errors.result()
            if child.returncode == 0 and len(peaks) == 1:
                return peaks[0], followup
            if child.returncode == 0 and ready and not peaks:
                return 0, None  # No RAM expert tier was opened.
            detail = diagnostics.strip().splitlines()[-1:] or [f"exit {child.returncode}, no result"]
            raise EngineStartError("Expert pin probe failed: " + detail[0], log)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise EngineStartError(f"Expert pin probe failed: {e}", log) from e


def calibrated_start(binary, args, cwd, env, log, timeout, launch):
    """Retry a failed allocation once, in a new engine, using a fresh measurement."""
    path = Path(log).with_suffix(".pin.json") if log else None

    def note(message, *, warning=False):
        print(f"[server] warning: {message}" if warning else tagged("ram", message), flush=True)
        if log:
            with open(log, "a", encoding="utf-8") as out:
                marker = "warning: " if warning else ""
                out.write(time.strftime("%m-%d %H:%M:%S ") + "basalt memory: " + marker + message + "\n")

    key = identity(binary, args, env)
    peak = read_peak(path, key) if flag_value(args, REUSE) == "true" else None
    def invalidate():
        if path:
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                raise EngineStartError(f"Cannot invalidate pinned RAM calibration: {e}", log) from e

    for attempt in range(2):
        cached = peak is not None
        if not cached:
            invalidate()
            note("Measuring pinned expert RAM ... Use config: \"reuse-pin-calibration\": true to only recalculate when needed or on failure")
            peak = measure(binary, args, cwd, env, timeout, log)
            if key and peak > key[1]:
                raise EngineStartError("Expert pin probe exceeded physical RAM", log)
        source = "Cached" if cached else "Measured"
        note(f"{source} peak for pinned expert RAM: {peak / GIB:.2f} GiB")
        try:
            launch([INTERNAL, str(peak)])
        except EngineStartError as exc:
            if not re.search(r"out of memory|cudaErrorMemoryAllocation|cannot (allocate|map)|allocation failed|cudaMalloc|"
                             r"expert pinning failed|CUDA_ERROR_OUT_OF_MEMORY", str(exc), re.I):
                raise
            invalidate()
            if attempt:
                raise
            note("Allocation failed. Recalibrating pinned expert RAM before one retry.", warning=True)
            peak = None
            continue
        if not cached and path and key:
            try:
                save_peak(path, key, peak)
            except OSError as e:
                note(f"Cannot cache pinned expert RAM measurement: {e}", warning=True)
        return
