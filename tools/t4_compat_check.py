#!/usr/bin/env python3
"""Static Turing (sm_75) compatibility scanner for Basalt-T4.

Scans CUDA/C++ headers and sources for instructions or assumptions that are
unsupported on NVIDIA Tesla T4 (sm_75):
  - cp.async (sm_80+)
  - mbarrier / cp.async.bulk / TMA / CUtensorMap (sm_90+)
  - fence.mbarrier_init.release.cluster / thread-block clusters (sm_90+)
  - griddepcontrol / PDL (sm_90+)
  - cvt.rn.f16x2.e2m1x2 / e4m3x2 (sm_100a / sm_120a)
  - mma.sync.aligned.m16n8k16 f16 / m16n8k32 s8 (sm_80+)
  - wgmma / tcgen05 (sm_90+ / sm_100+)
  - Shared-memory assumptions > 64 KiB
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PATTERNS = {
    "cp_async": re.compile(r"cp\.async\.(?!bulk)"),
    "tma_or_mbarrier": re.compile(r"\b(mbarrier\.|cp\.async\.bulk|CUtensorMap)\b"),
    "cluster_fence": re.compile(r"fence\.mbarrier_init\.release\.cluster"),
    "pdl_griddepcontrol": re.compile(r"griddepcontrol\."),
    "blackwell_fp_cvt": re.compile(r"cvt\.rn\.(?:f16x2|satfinite)\.(?:e2m1|e4m3)"),
    "ampere_mma_f16_k16": re.compile(r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.f16"),
    "ampere_mma_s8_k32": re.compile(r"mma\.sync\.aligned\.m16n8k(?:16|32)\.row\.col\.s32\.s8"),
    "hopper_or_bw_mma": re.compile(r"\b(wgmma\.|tcgen05\.)"),
    "smem_99k_or_100k": re.compile(r"\b(99|100)\s*\*\s*1024u?\b|\b99\s*Ki?B\b"),
}

EXTS = {".cu", ".cuh", ".cpp", ".hpp", ".h", ".inc"}


def scan_repo(root: Path) -> dict:
    counts = Counter()
    files_by_cat: dict[str, set[str]] = defaultdict(set)
    for base in ("src", "include"):
        target = root / base
        if not target.exists():
            continue
        for path in sorted(target.rglob("*")):
            if not path.is_file() or path.suffix not in EXTS:
                continue
            rel = str(path.relative_to(root))
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for name, rx in PATTERNS.items():
                matches = rx.findall(text)
                if matches:
                    counts[name] += len(matches)
                    files_by_cat[name].add(rel)

    return {
        "total_hits": dict(counts),
        "files_per_category": {k: sorted(v) for k, v in sorted(files_by_cat.items())},
        "file_counts": {k: len(v) for k, v in sorted(files_by_cat.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Static sm_75 compatibility scanner for Basalt-T4")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--summary", action="store_true", help="Print summary counts only")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args()

    report = scan_repo(args.root)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("Basalt-T4 Static sm_75 Compatibility Report")
    print("=" * 46)
    print(f"Note: Raw regex scan (includes guarded #if __CUDA_ARCH__ branches).\n")
    for name in PATTERNS:
        hits = report["total_hits"].get(name, 0)
        nfiles = report["file_counts"].get(name, 0)
        print(f"  {name:22s}: {hits:4d} hits across {nfiles:3d} files")
        if not args.summary and nfiles:
            for f in report["files_per_category"][name][:10]:
                print(f"    - {f}")
            if nfiles > 10:
                print(f"    ... and {nfiles - 10} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
