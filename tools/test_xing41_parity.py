#!/usr/bin/env python3
"""End-to-end GPU logit parity test for Xing4.1-Flash against tools/xing41_reference.py."""
from __future__ import annotations

import argparse
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

import checkpoint_xing41 as conv  # noqa: E402
import xing41_fixture as fix  # noqa: E402
import xing41_reference as ref_mod  # noqa: E402


def _read_dump(path: pathlib.Path) -> tuple[list[int], np.ndarray]:
    with open(path, "rb") as f:
        n_steps, n_vocab = struct.unpack("<2i", f.read(8))
        picks = list(struct.unpack(f"<{n_steps}i", f.read(4 * n_steps)))
        logits = np.frombuffer(f.read(4 * n_steps * n_vocab), dtype="<f4").reshape(n_steps, n_vocab)
    return picks, logits


def _compare(label: str, picks: list[int], logits: np.ndarray, ref_picks: list[int], ref_logits: np.ndarray,
             min_cos: float, max_rel: float | None = None, require_exact_tokens: bool = True) -> None:
    rels, coss = [], []
    for s in range(len(picks)):
        a = logits[s].astype(np.float64)
        b = ref_logits[s].astype(np.float64)
        if not np.isfinite(a).all():
            raise AssertionError(f"{label} step {s}: non-finite logits")
        rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        rels.append(rel)
        coss.append(cos)
    match = sum(p == r for p, r in zip(picks, ref_picks))
    print(f"  {label}: match={match}/{len(picks)} min_cos={min(coss):.6f} max_rel={max(rels):.4e}")
    if min(coss) < min_cos:
        raise AssertionError(f"{label}: min_cos {min(coss):.6f} < {min_cos}")
    if max_rel is not None and max(rels) > max_rel:
        raise AssertionError(f"{label}: max_rel {max(rels):.4e} > {max_rel}")
    if require_exact_tokens and picks != ref_picks:
        raise AssertionError(f"{label}: picks {picks} != ref {ref_picks}")


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end Basalt xing41 GPU logit parity test.")
    ap.add_argument("--bin", type=pathlib.Path, default=ROOT / "build" / "xing41_forward_test")
    ap.add_argument("--docker-image", default="", help="Optional CUDA 13 container image to execute --bin inside")
    args = ap.parse_args()
    if not args.bin.is_file():
        print(f"SKIP: {args.bin} not found", file=sys.stderr)
        return 77

    def run_bin(cmd: list[str], tmp_dir: pathlib.Path) -> None:
        if args.docker_image:
            full = [
                "docker", "run", "--rm", "--gpus", "all",
                "-u", f"{os.getuid()}:{os.getgid()}",
                "-v", f"{ROOT}:{ROOT}",
                "-v", f"{tmp_dir}:{tmp_dir}",
                "-w", str(ROOT),
                args.docker_image,
                *cmd,
            ]
        else:
            full = cmd
        subprocess.run(full, check=True)

    with tempfile.TemporaryDirectory(prefix="xing41_parity_") as td:
        tmp = pathlib.Path(td)
        ck = tmp / "ck"
        fix.build_tiny_checkpoint(ck)

        p_q8 = tmp / "q8.basalt"
        p_nvfp4 = tmp / "nvfp4.basalt"
        conv.convert_xing41(p_q8, checkpoint_dir=ck, expert_format="q8_0", dense_format="f32", force=True)
        conv.convert_xing41(p_nvfp4, checkpoint_dir=ck, expert_format="nvfp4", dense_format="q8_0", force=True)

        # 1. Short prompt (8 + 4 decode = 12 <= top_k 16): isolates pure MLA/IndexShare/MoE math
        short_prompt = [11, 28, 45, 62, 79, 96, 113, 130]
        short_ref = ref_mod.run_reference(ck, short_prompt, n_decode=4)
        short_csv = ",".join(str(x) for x in short_prompt)

        dump_short_q8 = tmp / "short_q8.bin"
        run_bin([str(args.bin), str(p_q8), "--kv", "fp16", "--prompt", short_csv,
                 "--decode", "4", "--dump-logits", str(dump_short_q8)], tmp)
        _compare("short Q8+F32 fp16", *_read_dump(dump_short_q8),
                 short_ref["decode_tokens"], short_ref["decode_logits"],
                 min_cos=0.9999, max_rel=5e-3, require_exact_tokens=True)

        # 2. Long prompt (24 + 4 decode = 28 > top_k 16): exercises sparse Top-K + IndexShare
        long_prompt = [11 + 17 * i for i in range(24)]
        long_ref = ref_mod.run_reference(ck, long_prompt, n_decode=4)
        long_csv = ",".join(str(x) for x in long_prompt)

        dump_long_q8 = tmp / "long_q8.bin"
        run_bin([str(args.bin), str(p_q8), "--kv", "fp16", "--prompt", long_csv,
                 "--decode", "4", "--dump-logits", str(dump_long_q8)], tmp)
        _compare("long  Q8+F32 fp16", *_read_dump(dump_long_q8),
                 long_ref["decode_tokens"], long_ref["decode_logits"],
                 min_cos=0.999, require_exact_tokens=True)

        dump_long_nv = tmp / "long_nvfp4_fp8.bin"
        run_bin([str(args.bin), str(p_nvfp4), "--kv", "fp8", "--prompt", long_csv,
                 "--decode", "4", "--dump-logits", str(dump_long_nv)], tmp)
        _compare("long  NVFP4+Q8 fp8", *_read_dump(dump_long_nv),
                 long_ref["decode_tokens"], long_ref["decode_logits"],
                 min_cos=0.97, require_exact_tokens=True)

    print("test_xing41_parity: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
