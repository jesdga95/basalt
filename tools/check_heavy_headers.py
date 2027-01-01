#!/usr/bin/env python3
"""Fails when a file includes a header that costs every includer far more than its own code.

A few headers of the standard library and of the CUDA toolkit take longer to compile than most of the engine's files. In
a shared header they are paid once per file that reaches them, and nvcc parses a .cu file's headers three times. Each has
a cheaper way to the same thing, named below. See "Build structure" in CONTRIBUTING.md.
"""
import re
import subprocess
import sys

DEVICE = r"\.(cu|cuh)$"
HEADER = r"\.(hpp|h|cuh)$"
TEST = r"(^tests/|_test\.|_bench\.|_parity|parity_|parity\.|/test_|kernel_test\.)"

# header, the files the rule covers, the files it leaves out, what to do instead
RULES = [
    ("chrono", r".", r"^include/basalt/platform/clock\.hpp$",
     "include basalt/platform/clock.hpp: the clocks and durations without the calendar, <format> and <locale>"),
    (r"nvtx3/.*", r".", r"^src/core/trace\.cpp$",
     "call basalt/core/trace.hpp: the NVTX headers compile the whole library into their includer"),
    (r"immintrin\.h|x86intrin\.h|arm_neon\.h", HEADER, r"^(include/basalt/platform/compiler\.hpp|src/kernels/cpu/|src/vision/)",
     "include it in the .cpp that uses the intrinsics; basalt/platform/compiler.hpp has pause, fences and prefetch"),
    (r"regex|random|filesystem|iostream", HEADER, TEST + r"|^src/program/(bench_common|grammar/grammar_pattern_set|serve/media_cache)\.hpp$",
     "include it in the .cpp that uses it"),
    (r"stdexcept", DEVICE, TEST,
     "throw through basalt/throw.hpp"),
]


def main():
    rows = subprocess.run(
        ["git", "grep", "-nE", r"^[[:space:]]*#[[:space:]]*include[[:space:]]*<", "--", "include", "src", "tests"],
        check=True, capture_output=True, text=True).stdout.splitlines()
    bad = 0
    for row in rows:
        path, line, text = row.split(":", 2)
        name = re.search(r"<([^>]+)>", text).group(1)
        for header, covers, leaves, instead in RULES:
            if re.fullmatch(header, name) and re.search(covers, path) and not re.search(leaves, path):
                print(f"{path}:{line}: <{name}>: {instead}", file=sys.stderr)
                bad += 1
    if bad:
        print(f"heavy headers: {bad} include(s) to replace (tools/check_heavy_headers.py)", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
