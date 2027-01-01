#!/usr/bin/env python3
"""Holds the Muse Glimmer image encoder's rows (museglimmer_vision_parity's NAME.rows.npy) against the float32 reference
(tools/museglimmer_vision_reference.py's NAME.rows.npy, and NAME.rows_mx8.npy with the MXFP8 rows the release is served with):

    museglimmer_vision_parity.py ENGINE_DIR REF_DIR NAME...

The patch rows must match exactly. The tower is sensitive to rounding (BF16 inference alone moves the final rows by ~0.12
relative on a picture), so the rows pass at a mean cosine of at least 0.95 against the MXFP8 reference and 0.93 against the
float32 one. (A single row can sit far off: the reference's own float32 and MXFP8 rows already differ down to a cosine of
0.29 on some rows, so no per-row floor is held.)"""
import sys

import numpy as np


def cos_rows(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)


def main():
    eng, ref, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    bad = 0
    for n in names:
        px, rpx = np.load(f"{eng}/{n}.pixels.npy"), np.load(f"{ref}/{n}.pixels.npy")
        if px.size != rpx.size or not np.array_equal(px, rpx.reshape(px.shape)):
            print(f"FAIL {n}: the patch rows differ")
            bad += 1
            continue
        rows = np.load(f"{eng}/{n}.rows.npy")
        for tag, want_mean in (("rows_mx8", 0.95), ("rows", 0.93)):
            r = np.load(f"{ref}/{n}.{tag}.npy").reshape(rows.shape)
            c = cos_rows(rows.astype(np.float64), r.astype(np.float64))
            rel = np.linalg.norm(rows - r) / np.linalg.norm(r)
            ok = c.mean() >= want_mean and np.isfinite(rows).all()
            print(f"{'ok' if ok else 'FAIL'} {n} vs {tag}: {rows.shape[0]} rows, cos mean {c.mean():.4f} min {c.min():.4f}, rel {rel:.4f}")
            bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
