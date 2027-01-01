#!/usr/bin/env python3
"""Build and verify BASALTPL (PLE/Engram) and BASALTXS (expert-spill) sidecars for a .basalt pack without modifying
the source pack.

  sidecar.py inspect PACK
  sidecar.py ple PACK --out FILE [--no-verify]
  sidecar.py spill PACK --out FILE [--ratio F] [--extent-mib N] [--phase I/N] [--no-verify]
  sidecar.py verify PACK [--ple FILE] [--spill FILE ...]

PACK is a one-file .basalt pack or part 1 (NAME-01.basalt) of a multi-part pack; it is opened strictly read-only.
Wire formats match include/basalt/core/sidecar.hpp (4096-byte aligned headers and payloads). When creating partial
BASALTXS sidecars across multiple secondary drives, pass distinct --phase I/N values (e.g. 0/2 and 1/2, or 0/3, 1/3,
2/3) to stagger extents and maximize union coverage across drives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_file as M  # noqa: E402

ALIGN = 4096
VERSION = 1
MAX_EXTENTS = 65536
COPY_CHUNK = 4 << 20

PLE_MAGIC = b"BASALTPL"
XS_MAGIC = b"BASALTXS"
PLE_HEADER = struct.Struct("<8sIIQQQQ32s")   # 80 bytes
XS_HEADER = struct.Struct("<8sIIQQ32s")      # 64 bytes
XS_EXTENT = struct.Struct("<QQQ")            # 24 bytes


def _align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def _align_down(n: int, a: int = ALIGN) -> int:
    return (n // a) * a


def _sync(f) -> None:
    f.flush()
    os.fsync(f.fileno())


def _output_path(m: M.ModelFile, out_path: str) -> Path:
    """The sidecar's path, never one of the pack's own files: the finished sidecar replaces whatever is there."""
    out = Path(out_path)
    tmp = out.with_suffix(out.suffix + ".part")
    for cand in (out, tmp):
        if cand.exists() and any(os.path.samefile(cand, part) for part in m.parts):
            raise ValueError(f"{out_path}: --out is part of the source pack")
    return out


@dataclass(frozen=True)
class PleSpec:
    source: str
    path: str
    offset: int
    size: int
    n_rows: int
    row_bytes: int
    sha256: bytes | None


def find_ple(m: M.ModelFile) -> PleSpec | None:
    """Locate a pack's PLE or Engram table from its section table and meta JSON."""
    meta = json.loads(m.read("meta").decode("utf-8")) if "meta" in m.sections else {}
    if "engram" in m.sections:
        path, off, size = m.at("engram")
        digest = m.sections["engram"][2]
        em = meta.get("engram", {}) if isinstance(meta, dict) else {}
        row_bytes = int(em.get("row_bytes", 0))
        n_rows = int(em.get("n_rows", 0))
        if n_rows == 0 and row_bytes > 0:
            n_rows = size // row_bytes
        if row_bytes == 0 and n_rows > 0:
            row_bytes = size // n_rows
        return PleSpec("engram", path, off, size, n_rows, row_bytes, digest)
    if "gguf" in m.sections and isinstance(meta, dict) and isinstance(meta.get("tensors"), dict):
        tensors = meta["tensors"]
        gpath, goff, _ = m.at("gguf")
        for name in ("per_layer_token_embd.weight", "ple.weight"):
            if name in tensors:
                t = tensors[name]
                t_off = int(t["offset"])
                t_size = int(t.get("bytes", t.get("size", 0)))
                shape = t.get("shape", [])
                n_rows = int(shape[1]) if isinstance(shape, list) and len(shape) >= 2 else 0
                row_bytes = (t_size // n_rows) if n_rows > 0 else 0
                return PleSpec(f"gguf:{name}", gpath, goff + t_off, t_size, n_rows, row_bytes, None)
    return None


def plan_extents(
    section_bytes: int,
    ratio: float,
    extent_bytes: int = 64 << 20,
    phase_index: int = 0,
    num_phases: int = 1,
) -> list[tuple[int, int]]:
    """Return sorted, disjoint, 4096-aligned (section_offset, length) extents covering ~`ratio` of `section_bytes`.

    Passing distinct `phase_index` in `[0, num_phases)` staggers block selection across multiple secondary drives.
    """
    if num_phases < 1 or not (0 <= phase_index < num_phases):
        raise ValueError(f"invalid phase {phase_index}/{num_phases}")
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    aligned_total = _align_down(section_bytes)
    if aligned_total == 0:
        return []
    if ratio >= 0.999:
        return [(0, aligned_total)]

    ext_sz = max(ALIGN, _align_down(extent_bytes))
    total_blocks = aligned_total // ext_sz
    if total_blocks <= 1:
        target = _align_down(int(aligned_total * ratio))
        if target < ALIGN:
            return []
        start = _align_down(phase_index * aligned_total // num_phases)
        end = start + target
        if end <= aligned_total:
            return [(start, target)]
        return [(0, end - aligned_total), (start, aligned_total - start)]

    want = max(1, min(total_blocks, int(round(total_blocks * ratio))))
    while want > MAX_EXTENTS:
        ext_sz *= 2
        total_blocks = max(1, aligned_total // ext_sz)
        want = max(1, min(total_blocks, int(round(total_blocks * ratio))))

    # Interleave the phases before rounding. Rounding a phase shift separately can put two
    # drives on exactly the same blocks when the section does not divide evenly.
    chosen = ((k * num_phases + phase_index) * total_blocks // (want * num_phases) for k in range(want))

    extents: list[tuple[int, int]] = []
    for idx in chosen:
        off = idx * ext_sz
        length = _align_down(min(ext_sz, aligned_total - off))
        if length == 0:
            continue
        if extents and extents[-1][0] + extents[-1][1] == off:
            extents[-1] = (extents[-1][0], extents[-1][1] + length)
        else:
            extents.append((off, length))
    return extents


def write_ple(pack: str, out_path: str) -> tuple[int, bytes]:
    """Stream the pack's PLE/Engram table into an atomic BASALTPL v1 sidecar. Returns (bytes_written, sha256)."""
    m = M.ModelFile(pack)
    ple = find_ple(m)
    if ple is None or ple.size == 0 or ple.n_rows == 0 or ple.row_bytes == 0:
        raise ValueError(f"{pack}: no PLE or Engram table found")
    out = _output_path(m, out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    padded = _align_up(ple.size)
    h = hashlib.sha256()
    try:
        with open(ple.path, "rb") as src, open(tmp, "wb") as dst:
            dst.write(b"\0" * ALIGN)
            src.seek(ple.offset)
            left = ple.size
            while left > 0:
                chunk = src.read(min(COPY_CHUNK, left))
                if not chunk:
                    raise EOFError(f"{ple.path}: unexpected EOF reading PLE table")
                h.update(chunk)
                dst.write(chunk)
                left -= len(chunk)
            if padded > ple.size:
                dst.write(b"\0" * (padded - ple.size))
            digest = h.digest()
            if ple.sha256 is not None and digest != ple.sha256:
                raise ValueError(f"{pack}: PLE digest does not match section table")
            dst.seek(0)
            dst.write(PLE_HEADER.pack(PLE_MAGIC, VERSION, 0, ple.row_bytes, ple.n_rows, ALIGN, ple.size, digest))
            _sync(dst)
        os.replace(tmp, out)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return ALIGN + padded, digest


def write_spill(
    pack: str,
    out_path: str,
    ratio: float = 0.5,
    extent_bytes: int = 64 << 20,
    phase_index: int = 0,
    num_phases: int = 1,
) -> tuple[int, list[tuple[int, int]]]:
    """Stream selected extents of the `experts` section into an atomic BASALTXS v1 sidecar."""
    m = M.ModelFile(pack)
    if "experts" not in m.sections:
        raise ValueError(f"{pack}: no experts section")
    src_path, sec_off, sec_size = m.at("experts")
    sec_sha = m.sections["experts"][2]
    extents = plan_extents(sec_size, ratio, extent_bytes=extent_bytes, phase_index=phase_index, num_phases=num_phases)
    if not extents:
        raise ValueError(f"{pack}: empty extent plan for ratio={ratio}")

    data_off = _align_up(XS_HEADER.size + len(extents) * XS_EXTENT.size)
    head = bytearray(XS_HEADER.pack(XS_MAGIC, VERSION, len(extents), sec_size, data_off, sec_sha))
    cur = data_off
    for off, length in extents:
        head += XS_EXTENT.pack(off, length, cur)
        cur += length
    head += b"\0" * (data_off - len(head))

    out = _output_path(m, out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    try:
        with open(src_path, "rb") as src, open(tmp, "wb") as dst:
            dst.write(head)
            for off, length in extents:
                src.seek(sec_off + off)
                left = length
                while left > 0:
                    chunk = src.read(min(COPY_CHUNK, left))
                    if not chunk:
                        raise EOFError(f"{src_path}: unexpected EOF reading experts section")
                    dst.write(chunk)
                    left -= len(chunk)
            _sync(dst)
        os.replace(tmp, out)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return cur, extents


def verify_ple(pack: str, sidecar_path: str) -> None:
    """Validate BASALTPL header, alignment, SHA-256, and byte parity against `pack`."""
    m = M.ModelFile(pack)
    ple = find_ple(m)
    if ple is None:
        raise ValueError(f"{pack}: no PLE or Engram table")
    fsz = os.path.getsize(sidecar_path)
    if fsz < PLE_HEADER.size:
        raise ValueError(f"{sidecar_path}: truncated header")
    with open(sidecar_path, "rb") as f, open(ple.path, "rb") as src:
        magic, ver, res, row_b, n_rows, data_off, data_b, digest = PLE_HEADER.unpack(f.read(PLE_HEADER.size))
        if magic != PLE_MAGIC or ver != VERSION or res != 0:
            raise ValueError(f"{sidecar_path}: invalid BASALTPL header")
        if row_b != ple.row_bytes or n_rows != ple.n_rows or data_b != ple.size:
            raise ValueError(f"{sidecar_path}: geometry mismatch ({n_rows}x{row_b} vs {ple.n_rows}x{ple.row_bytes})")
        if data_off < ALIGN or (data_off % ALIGN) != 0 or data_off + data_b > fsz:
            raise ValueError(f"{sidecar_path}: unaligned or truncated payload")
        if ple.sha256 is not None and digest != ple.sha256:
            raise ValueError(f"{sidecar_path}: header SHA-256 mismatch")
        f.seek(data_off)
        src.seek(ple.offset)
        h = hashlib.sha256()
        left = data_b
        while left > 0:
            n = min(COPY_CHUNK, left)
            a, b = f.read(n), src.read(n)
            if len(a) != n or a != b:
                raise ValueError(f"{sidecar_path}: payload differs from source pack")
            h.update(a)
            left -= n
        if h.digest() != digest:
            raise ValueError(f"{sidecar_path}: payload SHA-256 mismatch")


def verify_spill(pack: str, sidecar_path: str) -> tuple[int, int]:
    """Validate BASALTXS header, extents, and byte-exact parity against `pack`. Returns (n_extents, covered_bytes)."""
    m = M.ModelFile(pack)
    if "experts" not in m.sections:
        raise ValueError(f"{pack}: no experts section")
    src_path, sec_off, sec_size = m.at("experts")
    sec_sha = m.sections["experts"][2]
    fsz = os.path.getsize(sidecar_path)
    if fsz < XS_HEADER.size:
        raise ValueError(f"{sidecar_path}: truncated header")
    with open(sidecar_path, "rb") as f, open(src_path, "rb") as src:
        magic, ver, n_ext, src_b, data_off, digest = XS_HEADER.unpack(f.read(XS_HEADER.size))
        if magic != XS_MAGIC or ver != VERSION or n_ext == 0 or n_ext > MAX_EXTENTS:
            raise ValueError(f"{sidecar_path}: invalid BASALTXS header")
        if src_b != sec_size or digest != sec_sha:
            raise ValueError(f"{sidecar_path}: experts section size or SHA-256 mismatch")
        if data_off < _align_up(XS_HEADER.size + n_ext * XS_EXTENT.size) or (data_off % ALIGN) != 0:
            raise ValueError(f"{sidecar_path}: invalid data_offset {data_off}")
        raw_table = f.read(n_ext * XS_EXTENT.size)
        if len(raw_table) != n_ext * XS_EXTENT.size:
            raise ValueError(f"{sidecar_path}: truncated extent table")
        prev_end = 0
        covered = 0
        for i in range(n_ext):
            off, length, local = XS_EXTENT.unpack_from(raw_table, i * XS_EXTENT.size)
            if length == 0 or (off % ALIGN) or (length % ALIGN) or (local % ALIGN):
                raise ValueError(f"{sidecar_path}: unaligned extent {i}")
            if off < prev_end or off + length > sec_size or local < data_off or local + length > fsz:
                raise ValueError(f"{sidecar_path}: out-of-order or out-of-bounds extent {i}")
            prev_end = off + length
            covered += length
            f.seek(local)
            src.seek(sec_off + off)
            left = length
            while left > 0:
                n = min(COPY_CHUNK, left)
                a, b = f.read(n), src.read(n)
                if len(a) != n or a != b:
                    raise ValueError(f"{sidecar_path}: extent {i} differs from source pack")
                left -= n
    return n_ext, covered


def _parse_phase(raw: str) -> tuple[int, int]:
    parts = raw.split("/")
    if len(parts) != 2:
        raise ValueError(f"phase must be INDEX/TOTAL (e.g. 0/2), got {raw!r}")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= idx < total):
        raise ValueError(f"phase index {idx} out of range for total {total}")
    return idx, total


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="show experts and PLE/Engram geometry of a pack")
    p_ins.add_argument("pack")

    p_ple = sub.add_parser("ple", help="extract a BASALTPL sidecar")
    p_ple.add_argument("pack")
    p_ple.add_argument("--out", required=True)
    p_ple.add_argument("--no-verify", action="store_true")

    p_sp = sub.add_parser("spill", help="extract a BASALTXS expert-spill sidecar")
    p_sp.add_argument("pack")
    p_sp.add_argument("--out", required=True)
    p_sp.add_argument("--ratio", type=float, default=0.5, help="fraction of experts to mirror, in (0, 1] (default 0.5)")
    p_sp.add_argument("--extent-mib", type=int, default=64, help="extent stride size in MiB (default 64)")
    p_sp.add_argument("--phase", default="0/1", help="staggered phase INDEX/TOTAL across secondary drives (default 0/1)")
    p_sp.add_argument("--no-verify", action="store_true")

    p_ver = sub.add_parser("verify", help="verify BASALTPL / BASALTXS sidecars against a pack")
    p_ver.add_argument("pack")
    p_ver.add_argument("--ple")
    p_ver.add_argument("--spill", action="append", default=[])

    a = ap.parse_args(argv)
    try:
        if a.cmd == "inspect":
            m = M.ModelFile(a.pack)
            print(f"pack: v{m.version}  parts={len(m.parts)}  total={m.total_bytes} bytes")
            if "experts" in m.sections:
                ep, eo, es = m.at("experts")
                print(f"experts: {es} bytes at {eo} in {os.path.basename(ep)}")
            ple = find_ple(m)
            if ple is not None:
                print(f"ple ({ple.source}): {ple.n_rows}x{ple.row_bytes} ({ple.size} bytes) at {ple.offset}")
        elif a.cmd == "ple":
            nbytes, digest = write_ple(a.pack, a.out)
            if not a.no_verify:
                verify_ple(a.pack, a.out)
            print(f"{a.out}  {nbytes} bytes  sha256={digest.hex()[:16]}...")
        elif a.cmd == "spill":
            idx, total = _parse_phase(a.phase)
            nbytes, exts = write_spill(a.pack, a.out, ratio=a.ratio, extent_bytes=a.extent_mib << 20,
                                       phase_index=idx, num_phases=total)
            if not a.no_verify:
                verify_spill(a.pack, a.out)
            print(f"{a.out}  {nbytes} bytes  extents={len(exts)}  phase={idx}/{total}")
        elif a.cmd == "verify":
            if not a.ple and not a.spill:
                ap.error("give --ple and/or --spill")
            if a.ple:
                verify_ple(a.pack, a.ple)
                print(f"ple ok: {a.ple}")
            for sp in a.spill:
                n_ext, cov = verify_spill(a.pack, sp)
                print(f"spill ok: {sp}  extents={n_ext}  covered={cov} bytes")
    except (ValueError, OSError) as e:
        print(f"sidecar: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
