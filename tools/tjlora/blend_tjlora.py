#!/usr/bin/env python3
"""Truncated SVD weight-space blender for TJLORA01 files.

Factorize the low-rank sum through a pair of reduced QR decompositions. Only
the product of the small triangular factors goes through SVD.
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
        if ver != 1 or n == 0:
            raise ValueError(f"{path}: invalid adapter header")
        seen = set()
        for _ in range(n):
            layer, proj, in_dim, out_dim, rank, scale = struct.unpack("<iIIIIf", f.read(24))
            if (layer, proj) in seen or not 1 <= rank <= 64 or not np.isfinite(scale):
                raise ValueError(f"{path}: invalid or duplicate projection")
            seen.add((layer, proj))
            if (in_dim + out_dim) * rank * 4 > Path(path).stat().st_size - f.tell():
                raise ValueError(f"{path}: truncated adapter")
            A = np.frombuffer(f.read(rank * in_dim * 4), dtype="<f4").reshape(rank, in_dim)
            B = np.frombuffer(f.read(out_dim * rank * 4), dtype="<f4").reshape(out_dim, rank)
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
        if f.read(1):
            raise ValueError(f"{path}: trailing adapter bytes")
    return sorted(entries, key=lambda e: (e["layer"], e["proj"]))


def svd_soup_tjlora(paths: list[str], weights: list[float], out_path: str, target_rank: int = 8) -> None:
    if not paths or len(paths) != len(weights) or not np.isfinite(weights).all():
        raise ValueError("Provide one finite weight per adapter")
    if not 1 <= target_rank <= 64:
        raise ValueError("Expected target rank 1..64")
    all_e = [read_tjlora(p) for p in paths]
    n_ent = len(all_e[0])
    if any(len(entries) != n_ent for entries in all_e):
        raise ValueError("Mismatched adapter entry counts")
    out_entries = []
    for idx in range(n_ent):
        e0 = all_e[0][idx]
        left, right = [], []
        for es, w in zip(all_e, weights):
            e = es[idx]
            if (e["layer"], e["proj"], e["in_dim"], e["out_dim"]) != (
                e0["layer"],
                e0["proj"],
                e0["in_dim"],
                e0["out_dim"],
            ):
                raise ValueError(f"Mismatched entry geometry at index {idx}")
            left.append(e["B"].astype(np.float64) * (w * e["scale"]))
            right.append(e["A"].T.astype(np.float64))
        qb, rb = np.linalg.qr(np.concatenate(left, axis=1))
        qa, ra = np.linalg.qr(np.concatenate(right, axis=1))
        u, singular, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
        r = min(target_rank, e0["in_dim"], e0["out_dim"])
        used = min(r, len(singular))
        sq = np.sqrt(singular[:used])
        B_new = np.zeros((e0["out_dim"], r), dtype=np.float32)
        A_new = np.zeros((r, e0["in_dim"]), dtype=np.float32)
        B_new[:, :used] = (qb @ u[:, :used]) * sq
        A_new[:used, :] = sq[:, None] * (vt[:used] @ qa.T)
        err = np.linalg.norm(singular[used:]) / max(np.linalg.norm(singular), 1e-12)
        print(f"  L{e0['layer']} proj={e0['proj']}: r={r}, svd_rel_err={err:.6f}")
        out_entries.append(
            {
                "layer": e0["layer"],
                "proj": e0["proj"],
                "in_dim": e0["in_dim"],
                "out_dim": e0["out_dim"],
                "rank": r,
                "scale": 1.0,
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
