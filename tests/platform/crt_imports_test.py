"""Verify shipped Windows PE binaries do not import MSVC redistributable runtime DLLs."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

FORBIDDEN_PREFIXES = ("vcruntime", "msvcp", "concrt", "vccorlib", "vcomp")


def rva_to_offset(rva: int, sections: list[tuple[int, int, int, int]]) -> int:
    for vaddr, vsize, raw_size, raw_ptr in sections:
        span = max(vsize, raw_size)
        if vaddr <= rva < vaddr + span:
            return raw_ptr + (rva - vaddr)
    raise ValueError(f"RVA 0x{rva:x} not in any PE section")


def read_cstr(data: bytes, offset: int) -> str:
    end = data.find(b"\0", offset)
    if end < 0:
        raise ValueError(f"unterminated string at offset 0x{offset:x}")
    return data[offset:end].decode("ascii", errors="replace")


def pe_imports(path: Path) -> list[str]:
    data = path.read_bytes()
    if data[:2] != b"MZ":
        raise ValueError(f"{path}: not a PE file (missing MZ header)")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off:pe_off + 4] != b"PE\0\0":
        raise ValueError(f"{path}: invalid PE signature")
    coff_off = pe_off + 4
    num_sections = struct.unpack_from("<H", data, coff_off + 2)[0]
    opt_size = struct.unpack_from("<H", data, coff_off + 16)[0]
    opt_off = coff_off + 20
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == 0x10B:
        dir_off = opt_off + 96
        num_dirs = struct.unpack_from("<I", data, opt_off + 92)[0]
    elif magic == 0x20B:
        dir_off = opt_off + 112
        num_dirs = struct.unpack_from("<I", data, opt_off + 108)[0]
    else:
        raise ValueError(f"{path}: unknown PE optional header magic 0x{magic:x}")

    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        entry = sec_off + i * 40
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, entry + 8)
        sections.append((vaddr, vsize, raw_size, raw_ptr))

    names: list[str] = []
    if num_dirs > 1:
        imp_rva, imp_size = struct.unpack_from("<II", data, dir_off + 1 * 8)
        if imp_rva and imp_size:
            pos = rva_to_offset(imp_rva, sections)
            while True:
                orig_thunk, timedate, fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, pos)
                if not (orig_thunk or timedate or fwd or name_rva or first_thunk):
                    break
                names.append(read_cstr(data, rva_to_offset(name_rva, sections)))
                pos += 20

    if num_dirs > 13:
        delay_rva, delay_size = struct.unpack_from("<II", data, dir_off + 13 * 8)
        if delay_rva and delay_size:
            pos = rva_to_offset(delay_rva, sections)
            while True:
                entry_words = struct.unpack_from("<IIIIIIII", data, pos)
                if not any(entry_words):
                    break
                names.append(read_cstr(data, rva_to_offset(entry_words[1], sections)))
                pos += 32

    return names


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: crt_imports_test.py EXE [EXE ...]", file=sys.stderr)
        return 2
    bad: list[tuple[str, str]] = []
    for arg in argv:
        path = Path(arg)
        imports = pe_imports(path)
        lower = [n.lower() for n in imports]
        if "kernel32.dll" not in lower:
            print(f"{path}: unexpected import list (missing kernel32.dll): {imports}", file=sys.stderr)
            return 1
        for orig, low in zip(imports, lower):
            if low.startswith(FORBIDDEN_PREFIXES):
                bad.append((str(path), orig))
    if bad:
        for exe, dll in bad:
            print(f"forbidden MSVC runtime import: {exe} -> {dll}", file=sys.stderr)
        return 1
    print(f"crt_imports_test: ok ({len(argv)} binaries)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
