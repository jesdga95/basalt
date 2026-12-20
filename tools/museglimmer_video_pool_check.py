#!/usr/bin/env python3
"""Holds the Muse Glimmer encoder's pooled video rows against vLLM's pooling (muse_glimmer.py _pool_video_features, then
the pixel shuffle) re-done in numpy on the encoder's own rows before the pool:

    museglimmer_video_pool_check.py ENGINE_DIR NAME...

ENGINE_DIR holds museglimmer_vision_parity's NAME.prepool.npy (each frame group run with no pooling: the shuffled ln_post
rows of every patch, bf16 values), NAME.shuffled.npy (the same groups pooled: the adapter's input rows) and NAME.grid.npy
(groups, gh, gw, pool). vLLM averages the bf16 ln_post rows in float32 and rounds the mean to bf16; the engine averages
the float32 rows and rounds once. vLLM's inputs are rounded to bf16 first, so a mean that nearly cancels moves by the
inputs' rounding: a value passes within two bf16 steps of the largest of its pool x pool inputs; the rows' cosine must be
at least 0.9999."""
import sys

import numpy as np


def bf16(x):
    """float32 -> nearest-even bf16, as float32."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def unshuffle(rows, gh, gw, W):
    """[gh/2 * gw/2][4W] (out[c * 4 + dy * 2 + dx]) -> [gh][gw][W]."""
    x = rows.reshape(gh // 2, gw // 2, W, 2, 2)              # bi, bj, c, dy, dx
    return x.transpose(0, 3, 1, 4, 2).reshape(gh, gw, W)


def shuffle(grid):
    gh, gw, W = grid.shape
    x = grid.reshape(gh // 2, 2, gw // 2, 2, W)              # bi, dy, bj, dx, c
    return x.transpose(0, 2, 4, 1, 3).reshape(gh // 2 * gw // 2, 4 * W)


def main():
    eng, names = sys.argv[1], sys.argv[2:]
    bad = 0
    for n in names:
        groups, gh, gw, p = (int(v) for v in np.load(f"{eng}/{n}.grid.npy"))
        pre, got = np.load(f"{eng}/{n}.prepool.npy"), np.load(f"{eng}/{n}.shuffled.npy")
        W = pre.shape[1] // 4
        per_pre, per = gh * gw // 4, gh * gw // (4 * p * p)
        want, big = [], []
        for g in range(groups):
            grid = unshuffle(pre[g * per_pre:(g + 1) * per_pre], gh, gw, W).reshape(gh // p, p, gw // p, p, W)
            want.append(shuffle(bf16(grid.astype(np.float32).mean(axis=(1, 3), dtype=np.float32))))
            big.append(shuffle(np.abs(grid).max(axis=(1, 3))))
        want, big = np.concatenate(want), np.concatenate(big)
        if want.shape != got.shape:
            print(f"FAIL {n}: {got.shape} rows, vLLM's pooling gives {want.shape}")
            bad += 1
            continue
        step = 2.0 ** (np.floor(np.log2(np.maximum(big, 1e-30))) - 7)   # a bf16 step at the largest input
        steps = np.abs(got - want) / step
        c = (got * want).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(want, axis=1) + 1e-30)
        ok = steps.max() <= 2 and c.min() >= 0.9999
        print(f"{'ok' if ok else 'FAIL'} {n}: {groups} groups of {gh}x{gw} patches pooled {p}x{p} -> {per} rows each; "
              f"{(got == want).mean() * 100:.2f}% values equal, max {steps.max():.2f} bf16 steps, cos min {c.min():.6f}")
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
