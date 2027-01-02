"""Check the single-token MXFP4 weight prefetches in the MSVC Release objects."""
import re
import subprocess
import sys
from pathlib import Path


def main() -> int:
    dumpbin = Path(sys.argv[1]).with_name("dumpbin.exe")
    objects = [Path(arg) for arg in sys.argv[2:]]
    if not dumpbin.is_file():
        sys.exit(f"Missing MSVC disassembler: {dumpbin}")
    if len(objects) != 2:
        sys.exit(f"Expected the MXFP4 AVX2 and AVX-VNNI objects, got {objects}")

    errors = []
    for obj in objects:
        result = subprocess.run([dumpbin, "/nologo", "/disasm:nobytes", obj],
                                stdout=subprocess.PIPE, text=True, errors="replace")
        if result.returncode:
            sys.exit(f"{obj.name}: dumpbin failed: {result.stdout}")
        for rows in (1, 2):
            symbol = f"rows_dot_1tok<{rows}>"
            body = re.search(rf"^\S.*::{symbol}\(.*:\n((?: .*\n)+)", result.stdout, re.MULTILINE)
            if not body:
                errors.append(f"{obj.name}: missing {symbol} in disassembly")
                continue
            operands = re.findall(r"\bprefetcht0\s+\[([^\]]+)\]", body[1])
            # Unrolling can prefetch several displacements from the same row.
            bases = {re.sub(r"[+-][0-9A-F]+h?$", "", op) for op in operands}
            if len(bases) != rows:
                errors.append(f"{obj.name}: {symbol} expected {rows} distinct prefetch bases, got {operands}")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
