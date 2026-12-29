"""The engine's image-encoder rows against the torch reference's (tools/mistral5_reference.py, float32 on the CPU).

    build/mistral5_vision_parity PACK OUT IMAGE...        # writes OUT/imgN.planar.npy (the encoder's input) and imgN.rows.npy
    python tools/mistral5_vision_parity.py --pack PACK --dir OUT
    python tools/mistral5_vision_parity.py --pair DIR_BF16 DIR_Q8_0

The reference's rows are saved beside them as imgN.ref.npy. For each picture: the rows' cosine to the reference's, the
smallest and the mean over rows, and the relative L2 error. `--ref-pack PACK` builds the reference's weights from that pack
instead of `--pack`: a Q8_0 tower scored against a reference made of the BF16 pack's weights is compared with the BF16
tower, not with itself. `--pair A B` reads two runs' imgN.rows.npy (the engine's rows of the two packs on the same
pictures) and prints their difference: the largest absolute difference, the relative L2 error and the mean cosine between
them; it needs numpy only.
Exits 1 when a picture's mean cosine is below --min-cos or its relative L2 error above --max-rel. The engine keeps the tower's
activations in BF16 with FP32 accumulation, so single rows whose reference norm is small can sit well below the mean; the
same tower run in BF16 in torch is about twice as far from the FP32 reference as the engine is."""
from __future__ import annotations

import argparse
import glob
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
try:                          # --pair only compares two runs' rows; torch and the reference are for scoring one
    import torch
    import mistral5_reference as R
except ImportError:
    torch = R = None


def tower_weights(pack):
    return R.PackWeights(pack)


def rows_files(d: str) -> list[str]:
    return sorted(glob.glob(d + "/img*.rows.npy"), key=lambda p: int(pathlib.Path(p).name[3:].split(".")[0]))


def pair(dir_a: str, dir_b: str) -> int:
    """Two runs of the encoder on the same pictures: how far the two packs' rows are from each other. Each picture's
    planar input (the same picture through each pack's geometry) must match too, else the two runs' imgN indices do not
    name the same picture."""
    a_files, b_files = rows_files(dir_a), rows_files(dir_b)
    names_a = [pathlib.Path(f).name for f in a_files]
    names_b = [pathlib.Path(f).name for f in b_files]
    if names_a != names_b or not a_files:
        print(f"FAIL: {dir_a} and {dir_b} hold different picture indices")
        return 1
    bad = 0
    for fa, fb in zip(a_files, b_files):
        pa, pb = fa.replace(".rows.", ".planar."), fb.replace(".rows.", ".planar.")
        a, b = np.load(pa), np.load(pb)
        if a.shape != b.shape or not np.array_equal(a, b):
            print(f"FAIL {pathlib.Path(fa).name}: the planar inputs differ ({a.shape} against {b.shape}): the two runs' "
                  f"imgN indices name different pictures, or the packs' vision geometry differs")
            bad += 1
            continue
        x, y = np.load(fa), np.load(fb)
        if x.shape != y.shape:
            print(f"FAIL {pathlib.Path(fa).name}: shape {x.shape} against {y.shape}")
            bad += 1
            continue
        diff = x - y
        rel = np.linalg.norm(diff) / np.linalg.norm(y)
        cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        print(f"{pathlib.Path(fa).name}: {x.shape[0]} rows, max abs {np.abs(diff).max():.6g}, rel L2 {rel:.6f}, "
              f"cos min {cos.min():.6f} mean {cos.mean():.6f}", flush=True)
    return 1 if bad else 0


def selftest() -> int:
    """pair() must refuse two runs whose same-named pictures are swapped."""
    import tempfile

    def write(d, planar, rows):
        d.mkdir(parents=True, exist_ok=True)
        for i, (pl, rw) in enumerate(zip(planar, rows)):
            np.save(d / f"img{i}.planar.npy", pl)
            np.save(d / f"img{i}.rows.npy", rw)

    pic = [np.full((3, 4, 4), 1.0, np.float32), np.full((3, 4, 4), 2.0, np.float32)]
    row = [np.ones((2, 4), np.float32), np.ones((2, 4), np.float32) * 2]
    with tempfile.TemporaryDirectory() as t:
        a, b, swapped = pathlib.Path(t) / "a", pathlib.Path(t) / "b", pathlib.Path(t) / "swapped"
        write(a, pic, row)
        write(b, pic, row)
        write(swapped, list(reversed(pic)), list(reversed(row)))
        same, sw = pair(str(a), str(b)), pair(str(a), str(swapped))
    print(f"selftest: same order rc={same}, swapped rc={sw}")
    return 0 if same == 0 and sw != 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", help="the pack whose engine rows are scored")
    ap.add_argument("--dir", help="the directory of that pack's imgN.planar.npy and imgN.rows.npy")
    ap.add_argument("--ref-pack", help="build the reference's weights from this pack instead of --pack")
    ap.add_argument("--pair", nargs=2, metavar="DIR", help="two runs' row directories: print how far the two packs are")
    ap.add_argument("--selftest", action="store_true", help="check that --pair refuses swapped pictures and exit")
    ap.add_argument("--min-cos", type=float, default=0.995)
    ap.add_argument("--max-rel", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if a.pair:
        sys.exit(pair(*a.pair))
    if not a.pack or not a.dir:
        ap.error("--pack and --dir are required (or --pair DIR DIR)")
    if torch is None or R is None:
        ap.error("torch is needed to build the reference; --pair only compares two runs' rows")
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    ref = R.Reference(tower_weights(a.ref_pack or a.pack), fp8_kv=True)
    bad = 0
    for f in sorted(glob.glob(a.dir + "/img*.planar.npy"), key=lambda p: int(pathlib.Path(p).name[3:].split(".")[0])):
        mine = np.load(f.replace(".planar.", ".rows."))
        want = ref.vision(torch.from_numpy(np.load(f)).float()).numpy()
        np.save(f.replace(".planar.", ".ref."), want)
        if mine.shape != want.shape:
            print(f"FAIL {f}: shape {mine.shape} against {want.shape}")
            bad += 1
            continue
        cos = (mine * want).sum(1) / (np.linalg.norm(mine, axis=1) * np.linalg.norm(want, axis=1))
        rel = np.linalg.norm(mine - want) / np.linalg.norm(want)
        ok = cos.mean() >= a.min_cos and rel <= a.max_rel
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {pathlib.Path(f).name}: {mine.shape[0]} rows, cos min {cos.min():.6f} mean {cos.mean():.6f}, rel L2 {rel:.5f}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
