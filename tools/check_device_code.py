#!/usr/bin/env python3
"""Fails when the kernels of a build have grown into something that holds up every clean build.

    python3 tools/check_device_code.py BUILD_DIR [--list N]

A clean build waits for its CUDA files, and a CUDA file compiles for as long as it has machine code: about 15 CPU-seconds a
megabyte, more for a kernel that is one large function. So the machine code is what this counts, from the finished objects:
the same on every machine and with a compiler cache, which seconds are not. KERNEL_KB bounds one kernel, OBJECT_KB one
object, TOTAL_MB all of them (per architecture an object is built for).

What to do when it fails: instantiate only what a launch can reach (a test's or a benchmark's kernel belongs to its
program), take a shape or a format as an argument where that costs no speed, or split the file; a .cu is one CUDA module
and loads as a whole at its first use, so a kernel that moves needs its load moved too. Raise a limit only with the time
of a clean build before and after.
"""
import collections
import concurrent.futures
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile

KERNEL_KB = 700
OBJECT_KB = 5500
TOTAL_MB = 130
# Kernels that hold every expert format on purpose: they stay on the card for a whole decode window (KB).
WINDOW_KERNELS = {"dm_peer_kernel": 3300}


def text_sections(path):
    """(kernel, bytes) of every .text.<kernel> section of a 64-bit ELF file."""
    d = path.read_bytes()
    if d[:4] != b"\x7fELF":
        return
    off, = struct.unpack_from("<Q", d, 40)
    size, count, names = struct.unpack_from("<HHH", d, 58)
    if count == 0:   # more than 65279 sections: the first header holds the numbers
        count, = struct.unpack_from("<Q", d, off + 32)
    head = [struct.unpack_from("<IIQQQQII", d, off + i * size) for i in range(count)]
    if names == 0xffff:
        names = head[0][6]
    base = head[names][4]
    for h in head:
        start = base + h[0]
        name = d[start:d.index(b"\0", start)].decode("latin1")
        if name.startswith(".text."):
            yield name[6:], h[5]


def device_code(cuobjdump, obj):
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run([cuobjdump, "-xelf", "all", str(obj)], cwd=t, capture_output=True, text=True)
        cubins = sorted(pathlib.Path(t).iterdir())
        if r.returncode != 0 and "does not contain device code" not in r.stderr + r.stdout:
            sys.exit(f"cuobjdump failed for {obj}: {r.stderr.strip()}")
        by_kernel = collections.Counter()
        for c in cubins:
            by_kernel.update(dict(text_sections(c)))   # an object built for more than one architecture holds a copy each
        return by_kernel


def source(obj):
    """The source file of an object, as the tree names it."""
    return re.sub(r"^.*\.dir/|\.(o|obj)$", "", obj)


def over_limits(code):
    """What is over a limit in {object: {kernel: bytes}}, one line each."""
    bad = []
    for o, kernels in code.items():
        total = sum(kernels.values()) / 1024
        if total > OBJECT_KB:
            bad.append(f"  {source(o)}: the file has grown to {total:.0f} KB of device code; the limit for a file is {OBJECT_KB} KB")
        for k, n in kernels.items():
            limit = next((kb for name, kb in WINDOW_KERNELS.items() if name in k), KERNEL_KB)
            if n / 1024 > limit:
                bad.append(f"  {source(o)}: a kernel has grown to {n / 1024:.0f} KB of device code; its limit is {limit} KB: {k}")
    total = sum(sum(k.values()) for k in code.values()) / 1024 / 1024
    if total > TOTAL_MB:
        bad.append(f"  all files: {total:.1f} MB of device code; the limit for the build is {TOTAL_MB} MB")
    return bad


def main():
    args = sys.argv[1:]
    show = int(args[args.index("--list") + 1]) if "--list" in args else 0
    build = pathlib.Path(args[0]).resolve()
    ninja = (build / "build.ninja").read_text(errors="replace")
    # the default build's objects: the tests' own kernels are not in it
    objs = sorted({m for m in re.findall(r"^build (\S+\.cu\.(?:o|obj)):", ninja, re.M)
                   if "/tests/" not in m and (build / m).exists()})
    cuobjdump = shutil.which("cuobjdump")
    if not cuobjdump or not objs:
        sys.exit("no cuobjdump on PATH" if not cuobjdump else f"no CUDA objects in {build}")
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        code = dict(zip(objs, pool.map(lambda o: device_code(cuobjdump, build / o), objs)))
    if show:
        for o, k in sorted(code.items(), key=lambda i: -sum(i[1].values()))[:show]:
            print(f"{sum(k.values()) / 1024:8.0f} KB {len(k):4d} kernels, largest {max(k.values(), default=0) / 1024:5.0f} KB  {o}")
    print(f"{len(objs)} CUDA objects, {sum(sum(k.values()) for k in code.values()) / 1024 / 1024:.1f} MB of device code")
    bad = over_limits(code)
    if bad:
        sys.exit("\n".join(["Device code over its limit. A clean build of the engine takes longer with every kilobyte of it:", *bad,
                          "What to do: the first lines of tools/check_device_code.py."]))


if __name__ == "__main__":
    main()
