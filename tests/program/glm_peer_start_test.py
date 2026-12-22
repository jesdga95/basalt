"""A fresh two-card session must join peer rows under lazy CUDA module loading."""
import argparse
import ctypes
import ctypes.util
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def devices(capability):
    library = ctypes.util.find_library("cuda")
    driver = ctypes.CDLL(library or ("nvcuda.dll" if os.name == "nt" else "libcuda.so.1"))
    if driver.cuInit(0) != 0:
        return []
    count = ctypes.c_int()
    if driver.cuDeviceGetCount(ctypes.byref(count)) != 0:
        return []
    found = []
    for ordinal in range(count.value):
        device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        if driver.cuDeviceGet(ctypes.byref(device), ordinal) != 0:
            continue
        if driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device) == 0:
            if major.value * 10 + minor.value == capability:
                found.append(ordinal)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--capability", type=int, default=120)
    args = parser.parse_args()
    try:
        cards = devices(args.capability)
    except OSError:
        cards = []
    if len(cards) < 2:
        print("SKIP: two cards of the build's compute capability are required")
        return 77

    source = Path(__file__).resolve().parents[2]
    engine = str(Path(args.engine).resolve())
    environment = dict(os.environ, CUDA_MODULE_LOADING="LAZY")
    with tempfile.TemporaryDirectory(prefix="basalt-glm-peer-") as tmp:
        root = Path(tmp)
        pack, trace = root / "tiny.basalt", root / "reference.trace"
        subprocess.run([sys.executable, str(source / "tools/convert/glm5next_tiny_pack.py"), str(pack)],
                       check=True, timeout=60)
        command = [engine, "--model", str(pack), "--gpu", f"{cards[0]},{cards[1]}", "--gpu-mode", "peer",
                   "--diag-tier-vram", "8", "--diag-tier-frozen", "--max-context", "64", "--max-new", "32",
                   "--spec", "0", "--tokens", "0,1,2", "--diag-gpu-check"]
        for extra in (["--diag-gpu-trace", str(trace)], ["--diag-gpu-ref", str(trace)]):
            result = subprocess.run(command + extra, env=environment, capture_output=True, text=True, timeout=30)
            print(result.stdout, end="")
            print(result.stderr, end="", file=sys.stderr)
            if result.returncode:
                raise RuntimeError(f"peer session exited with {result.returncode}")
            share = re.search(r"TIER final:.*?([0-9.]+)% second card", result.stderr)
            if share is None or float(share.group(1)) <= 0:
                raise RuntimeError("the second card computed no expert rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
