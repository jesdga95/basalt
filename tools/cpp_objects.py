#!/usr/bin/env python3
"""Prints the C and C++ objects of a build folder, for ninja: everything a compile without nvcc can check.

    cmake --preset release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    ninja -C build $(python3 tools/cpp_objects.py build)

CI compiles through ccache, one file at a time and from its own includes; a build without a compiler launcher loads the
precompiled header (cmake/precompiled_header.cmake). The `cpp` job of ci.yml runs the two lines above, so that both ways
stay whole.
"""
import json
import re
import sys
from pathlib import Path

# Its generated header holds the stack size measured in the finished kernels, so it cannot be compiled before them.
NEEDS_KERNELS = ("src/models/qwen4exp/kernel_stack.cpp",)


def objects(build):
    database = Path(build) / "compile_commands.json"
    if not database.exists():
        sys.exit(f"{database} is missing: configure with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
    found = []
    for entry in json.loads(database.read_text(encoding="utf-8")):
        source = Path(entry["file"]).as_posix()
        if not re.search(r"\.(c|cc|cpp|cxx)$", source) or source.endswith(NEEDS_KERNELS):
            continue
        # the name as ninja knows it: the entry's own "output" is absolute with some versions of CMake
        found.append(re.search(r" -o (\S+)", entry["command"]).group(1))
    return found


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(" ".join(objects(sys.argv[1])))
