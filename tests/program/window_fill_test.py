#!/usr/bin/env python3
"""A sampled window does not launch the head's sampling before the host serves the window's rings (#1806).

    window_fill_test.py ENGINE MODEL.basalt [-- ENGINE ARGS...]

A decode window's graph waits on the host at its first layer, and the host used to queue a sampled request's head
sampling right after the launch, before it served that layer. A kernel launch blocks in the driver once the stream's
hardware queue is full (about 1020 pending operations on Windows), until the GPU moves - and the GPU waited for the
host: the engine hung at "batch window", "host flag 0", until the stall watchdog ended it. Greedy decoding queues no
sampling there, so it never hung.

`--exp window_fill=N` queues N no-op operations behind each window, so the queue is nearly full when the sampling is
launched. The test runs one greedy and one sampled request with that fill: both must finish. Before the fix the greedy
one finished and the sampled one hung on its first window (the watchdog, set to 20 s here, ended the engine).

The engine is driven over its stdin protocol on one card. Exits 77 when the pack is missing.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# the window graph and the fill fit in the queue (1021 entries measured on Windows, driver 13.x), the sampling's
# launches do not; another driver's queue depth: BASALT_WINDOW_FILL
FILL = int(os.environ.get("BASALT_WINDOW_FILL", "1019"))
TOKENS = 96
BASE = ["--max-context", "8192", "--spec", "0", "--max-running", "1", "--adapt-swaps", "0", "--prompt-cache", "0",
        "--conversation-cache-mib", "0", "--stall-seconds", "20", "--exp", f"window_fill={FILL}"]


def prompt_ids(model: str) -> str:
    """The bench fixtures' conversation prompt (comma-separated token ids), the model's own when there is one."""
    bench = ROOT / "data" / "bench"
    for p in (bench / "qwen4exp" / "conv.ids", bench / "conv.ids"):
        if p.is_file():
            return p.read_text().strip().splitlines()[0].strip()
    raise FileNotFoundError("no data/bench/conv.ids")


def generate(proc: subprocess.Popen, ids: str, params: str, timeout_s: float) -> tuple[int, str]:
    """One GEN: the number of tokens it returned and how it ended (DONE, ERR ..., or the engine's exit)."""
    got, end = 0, "the engine exited"
    done = threading.Event()

    def read() -> None:
        nonlocal got, end
        for line in proc.stdout:
            if line.startswith("T "):
                got += 1
            elif line.startswith("DONE"):
                end = "DONE"
                break
            elif line.startswith("ERR"):
                end = line.strip()
                break
        done.set()

    proc.stdin.write(f"GEN {TOKENS} {params} {ids}\n")
    proc.stdin.flush()
    threading.Thread(target=read, daemon=True).start()
    if not done.wait(timeout_s):
        end = f"no answer within {timeout_s:.0f} s"
    return got, end


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model", nargs="?")
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if not a.model or not Path(a.model).is_file():
        print("window_fill_test: skip: no model pack")
        return 77
    extra = a.extra[1:] if a.extra[:1] == ["--"] else a.extra
    ids = prompt_ids(a.model)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "engine.log"
        with open(log_path, "w") as log:
            proc = subprocess.Popen([a.engine, "--serve", "--model", a.model, *BASE, *extra], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
            try:
                for line in proc.stdout:
                    if line.startswith("READY"):
                        break
                else:
                    print(f"window_fill_test: the engine exited before READY:\n{log_path.read_text()[-2000:]}")
                    return 2
                for label, params in (("greedy", "temperature=0"), ("sampled", "temperature=1.0 top_k=20 top_p=0.95 seed=7")):
                    got, end = generate(proc, ids, params, 90.0)
                    ok = end == "DONE" and got > 0
                    failures += 0 if ok else 1
                    print(f"{'ok  ' if ok else 'FAIL'} {label}: {got} tokens, {end}")
                    if not ok:
                        break
                if proc.poll() is None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(timeout=60)
            except (BrokenPipeError, OSError):
                failures += 1
                print("FAIL the engine's pipe closed")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=60)
        if failures:
            stall = [l for l in log_path.read_text(errors="replace").splitlines() if "stall report" in l or "host flag" in l]
            for l in stall[:4]:
                print("  " + l.strip())
    print("FAILED" if failures else "all ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
