#!/usr/bin/env python3
"""Fails when the kernels of a build have grown into something that holds up every clean build.

    python3 tools/check_device_code.py BUILD_DIR [--list N]

Each CUDA object must contain all native images requested by its own Ninja compile flags.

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
    """(kernel, bytes) for each .text.<kernel> in a little-endian CUDA ELF64 file."""
    d = path.read_bytes()
    # EI_CLASS, EI_DATA, EI_VERSION and e_machine (EM_CUDA).
    if len(d) < 64 or d[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<H", d, 18)[0] != 190:
        raise ValueError("invalid CUDA ELF64 header")
    off, = struct.unpack_from("<Q", d, 40)
    size, count, names = struct.unpack_from("<HHH", d, 58)
    if off < 64 or size != 64 or off + size > len(d):
        raise ValueError("invalid section header offset or size")
    if count == 0:   # extended section numbering lives in the first header
        count, = struct.unpack_from("<Q", d, off + 32)
    if names == 0xffff:
        names, = struct.unpack_from("<I", d, off + 40)
    if not 0 < names < count or off + count * size > len(d):
        raise ValueError("invalid section table")
    kind, = struct.unpack_from("<I", d, off + names * size + 4)
    base, length = struct.unpack_from("<QQ", d, off + names * size + 24)
    if kind != 3 or not length or base + length > len(d) or d[base + length - 1] != 0:
        raise ValueError("invalid section string table")
    for i in range(1, count):
        pos = off + i * size
        index, kind = struct.unpack_from("<II", d, pos)
        if index >= length:
            raise ValueError("invalid section name offset")
        start = base + index
        name = d[start:d.index(b"\0", start, base + length)].decode("latin1")
        if name.startswith(".text."):
            offset, n = struct.unpack_from("<QQ", d, pos + 24)
            if kind != 1 or (n and offset < 64) or offset + n > len(d):
                raise ValueError(f"invalid code section {name}")
            yield name[6:], n


def device_code(cuobjdump, obj):
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run([cuobjdump, "-xelf", "all", str(obj)], cwd=t, capture_output=True, text=True)
        cubins = sorted(pathlib.Path(t).iterdir())
        diagnostic = (r.stderr + r.stdout).strip()
        if not cubins and "does not contain device code" in diagnostic:
            return collections.Counter(), set()
        if r.returncode:
            sys.exit(f"cuobjdump failed for {obj}: {diagnostic or r.returncode}")
        if not cubins:
            sys.exit(f"{obj}: no native cubin extracted (possible PTX-only object): {diagnostic}")
        by_kernel = collections.Counter()
        archs = set()
        for c in cubins:
            # cuobjdump names each extracted copy <object>.<index>.<architecture>.cubin.
            match = re.search(r"\.(sm_\w+)\.cubin$", c.name)
            archs.add(match[1] if match else "unknown")
            try:
                for kernel, n in text_sections(c):
                    by_kernel[kernel] += n
            except ValueError as exc:
                sys.exit(f"{obj}: malformed cubin {c.name}: {exc}")
        return by_kernel, archs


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


def cuda_targets(ninja):
    """Native images requested by each CUDA compilation edge, including source-specific peer flags."""
    targets = {}
    for obj, block in re.findall(r"^build (\S+\.cu\.(?:o|obj)):[^\n]*((?:\n  [^\n]*)*)", ninja, re.M):
        if "/tests/" in obj:
            continue
        flags = re.search(r"^  FLAGS = (.*)$", block, re.M)
        # CMake emits code=[compute_N,sm_N] or code=[sm_Na]. Peer images use code=sm_N.
        codes = re.findall(r"\bcode=(\[[^]]+\]|sm_\w+)", flags[1] if flags else "")
        targets[obj] = {arch for code in codes for arch in re.findall(r"\bsm_\w+", code)}
    return targets


def coverage_error(obj, expected, actual):
    if not actual:   # cuobjdump explicitly identified a host-only input
        return None
    if not expected:
        return f"{obj}: no native CUDA target found in Ninja FLAGS"
    missing = expected - actual
    if missing:
        return f"{obj}: missing native images {', '.join(sorted(missing))} (found {', '.join(sorted(actual))})"
    return None


def main():
    args = sys.argv[1:]
    show = int(args[args.index("--list") + 1]) if "--list" in args else 0
    build = pathlib.Path(args[0]).resolve()
    ninja = (build / "build.ninja").read_text(errors="replace")
    expected = cuda_targets(ninja)
    objs = sorted(obj for obj in expected if (build / obj).exists())
    errors = []
    cuobjdump = shutil.which("cuobjdump")
    if not cuobjdump or not objs:
        sys.exit("no cuobjdump on PATH" if not cuobjdump else f"no CUDA objects in {build}")
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        results = pool.map(lambda o: device_code(cuobjdump, build / o), objs)
        code, archs = {}, set()
        for obj, (kernels, targets) in zip(objs, results):
            error = coverage_error(obj, expected[obj], targets)
            if error:
                errors.append(error)
            code[obj] = kernels
            archs.update(targets)
    total = sum(sum(k.values()) for k in code.values())
    if errors:
        sys.exit("\n".join(["CUDA architecture coverage failed:", *errors]))
    if not total:
        sys.exit(f"no machine code in {len(objs)} CUDA objects under {build}")
    if show:
        for o, k in sorted(code.items(), key=lambda i: -sum(i[1].values()))[:show]:
            print(f"{sum(k.values()) / 1024:8.0f} KB {len(k):4d} kernels, largest {max(k.values(), default=0) / 1024:5.0f} KB  {o}")
    print(f"{len(objs)} CUDA objects, {sum(any(k.values()) for k in code.values())} with code, "
          f"{', '.join(sorted(archs))}, {total / 1024 / 1024:.1f} MB of device code")
    bad = over_limits(code)
    if bad:
        sys.exit("\n".join(["Device code over its limit. A clean build of the engine takes longer with every kilobyte of it:", *bad,
                          "What to do: the first lines of tools/check_device_code.py."]))


if __name__ == "__main__":
    main()
