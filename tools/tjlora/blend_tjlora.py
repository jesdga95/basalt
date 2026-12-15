#!/usr/bin/env python3
"""Exact SVD weight-space Model Soup blender for TJLORA01 files.

Computes exact dW = sum_i w_i * scale_i * (B_i @ A_i) in float64, then factorizes
back into rank-r (A, B) via truncated SVD.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path
import numpy as np

from convert_peft_to_tjlora import write_tjlora


def read_tjlora(path: str) -> list[dict]:
    entries = []
    with open(path, "rb") as f:
        if f.read(8) != b"TJLORA01":
            raise ValueError(f"{path}: bad TJLORA01 magic")
        ver, n = struct.unpack("<II", f.read(8))
        if ver != 1:
            raise ValueError(f"{path}: unsupported version {ver}")
        for _ in range(n):
            layer, proj, in_dim, out_dim, rank, scale = struct.unpack("<iIIIIf", f.read(24))
            A = np.frombuffer(f.read(rank * in_dim * 4), dtype=np.float32).copy().reshape(rank, in_dim)
            B = np.frombuffer(f.read(out_dim * rank * 4), dtype=np.float32).copy().reshape(out_dim, rank)
            entries.append(
                {
                    "layer": layer,
                    "proj": proj,
                    "in_dim": in_dim,
                    "out_dim": out_dim,
                    "rank": rank,
                    "scale": scale,
                    "A": A,
                    "B": B,
                }
            )
    return entries


def svd_soup_tjlora(paths: list[str], weights: list[float], out_path: str, target_rank: int = 8) -> None:
    all_e = [read_tjlora(p) for p in paths]
    n_ent = len(all_e[0])
    out_entries = []
    for idx in range(n_ent):
        e0 = all_e[0][idx]
        dW = np.zeros((e0["out_dim"], e0["in_dim"]), dtype=np.float64)
        for es, w in zip(all_e, weights):
            e = es[idx]
            if (e["layer"], e["proj"], e["in_dim"], e["out_dim"]) != (
                e0["layer"],
                e0["proj"],
                e0["in_dim"],
                e0["out_dim"],
            ):
                raise ValueError(f"Mismatched entry geometry at index {idx}")
            dW += float(w) * float(e["scale"]) * (e["B"].astype(np.float64) @ e["A"].astype(np.float64))
        U, S, Vt = np.linalg.svd(dW, full_matrices=False)
        r = min(target_rank, len(S))
        sq = np.sqrt(S[:r])
        scale = float(e0["scale"])
        B_new = (U[:, :r] * (sq / np.sqrt(scale))).astype(np.float32)
        A_new = ((sq[:, None] / np.sqrt(scale)) * Vt[:r, :]).astype(np.float32)
        recon = (B_new.astype(np.float64) @ A_new.astype(np.float64)) * scale
        err = np.linalg.norm(dW - recon) / max(np.linalg.norm(dW), 1e-12)
        print(f"  L{e0['layer']} proj={e0['proj']}: ||dW||={np.linalg.norm(dW):.6f}, r={r}, svd_rel_err={err:.6f}")
        out_entries.append(
            {
                "layer": e0["layer"],
                "proj": e0["proj"],
                "in_dim": e0["in_dim"],
                "out_dim": e0["out_dim"],
                "rank": r,
                "scale": scale,
                "A": A_new,
                "B": B_new,
            }
        )
    write_tjlora(out_path, out_entries)
    print(f"Wrote SVD-soup {out_path} ({Path(out_path).stat().st_size:,} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description="SVD-blend multiple TJLORA01 adapters.")
    ap.add_argument("out_path", help="Output .tjlora path")
    ap.add_argument("--rank", type=int, default=8, help="Target rank after SVD factorization")
    ap.add_argument(
        "--item",
        action="append",
        required=True,
        metavar="WEIGHT:PATH",
        help="Weighted adapter entry, e.g. --item 0.5:a.tjlora --item 0.5:b.tjlora",
    )
    args = ap.parse_args()
    ws, ps = [], []
    for spec in args.item:
        w_str, p_str = spec.split(":", 1)
        ws.append(float(w_str))
        ps.append(p_str)
    svd_soup_tjlora(ps, ws, args.out_path, target_rank=args.rank)


if __name__ == "__main__":
    main()
