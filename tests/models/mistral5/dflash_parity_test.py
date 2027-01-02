"""Parity of Mistral 5's DFlash 2 block drafter (src/models/mistral5/dflash.cpp) against tools/dflash2_reference.py.

The reference is the oracle: float32 numpy formulas over the drafter's tensors as its section stores them.  The engine's
side is `mistral5_dflash_parity`, which loads a pack's `dflash2` section, takes the case's random target (embedding rows
and an MXFP8 head), commits the case's tap rows piece by piece and drafts its blocks.  Both read one case file (tools/
dflash2_reference.py --make-case): a full block; fewer drafts than the block; rows kept after rejected drafts and then a
step back; more rows than a ring's cells; one more row.

    python tests/models/mistral5/dflash_parity_test.py                              # synthetic weights in a mini pack
    python tests/models/mistral5/dflash_parity_test.py --drafter DIR --tol 1 --target-rows 4096   # a checkpoint's tensors
    python tests/models/mistral5/dflash_parity_test.py --pack PACK.basalt --tol 1 --target-rows 4096   # a pack's section

How a block's drafts are held, with `--tol` the room left for the engine's rounding of a logit or a score (it packs a
product's activations to BF16 and keeps keys and values in fp16; the reference prints how far that rounding moves its own
logits and scores on the case, which is what --tol has to cover: little on the synthetic weights, far more on a trained
drafter's over random taps and a random target, which its first layer amplifies):
  - the engine gives as many drafts as the reference;
  - a draft that differs fails unless a rounding inside tol can turn the reference's pick into it (`turned`); when it
    can, the block's later drafts follow another token, and each is held only to be a token that can stand among its
    row's candidates (a row's logits do not depend on the picks before it);
  - an equal draft's chance is within tol / 2 (a softmax share moves by at most half of what its scores move), unless the
    row's last candidate is within 2 tol of the first token left out (then the two may score different candidates).
What a pass does not show: a window off by one row where the window is wide (one row of 2048 moves less than the rounding;
the synthetic window is 32 rows for that), and a norm's eps (no row here is small enough for it to count).
Exits non-zero when a draft fails or the engine does not run.  Needs a card (the test binary runs CUDA) and numpy.
"""
from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / "tools" / "dflash2_reference.py"
MAGIC = 0x43324644
TOL = 0.1


def die(msg: str):
    raise SystemExit(f"dflash_parity_test: {msg}")


def run(cmd: list[str], what: str) -> str:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        sys.stdout.write(p.stdout)
        sys.stderr.write(p.stderr)
        die(f"{what} failed (exit {p.returncode})")
    return p.stdout.strip()


def read_out(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """The engine's drafts: each block's ids and chances."""
    raw = path.read_bytes()
    if len(raw) < 4 or struct.unpack_from("<i", raw)[0] != MAGIC:
        die(f"{path} is not the test binary's output")
    at, out = 4, []
    while at < len(raw):
        n = struct.unpack_from("<i", raw, at)[0]
        if n < 0 or at + 4 + 8 * n > len(raw):
            die(f"{path}: a block of {n} drafts does not fit")
        out.append((np.frombuffer(raw, dtype=np.int32, count=n, offset=at + 4),
                    np.frombuffer(raw, dtype=np.float32, count=n, offset=at + 4 + 4 * n)))
        at += 4 + 8 * n
    return out


def edges(logit: np.ndarray, k: int) -> tuple[float, float]:
    """A row's k-th best logit, its last candidate's, and the next one, the first token's left out."""
    top = np.sort(logit)[::-1][: k + 1]
    return float(top[k - 1]), float(top[k])


def turned(logit: np.ndarray, score: np.ndarray, k: int, want: int, got: int, tol: float) -> bool:
    """Whether a row's logits and scores, each moved by at most tol, can make `got` its pick instead of `want`: got can
    stand among the k candidates, and it comes level with want or want can leave them."""
    last, out = edges(logit, k)
    return bool(last - logit[got] <= 2 * tol and (score[want] - score[got] <= 2 * tol or logit[want] - out <= 2 * tol))


def hold(ref: dict, ids: np.ndarray, conf: np.ndarray, tol: float) -> tuple[int, str | None]:
    """One block against the reference's rows (ids, chance, logits, scores; top_k): the drafts held equal and what
    fails, if anything."""
    k = ref["top_k"]
    if len(ids) != len(ref["ids"]):
        return 0, f"{len(ids)} drafts, the reference has {len(ref['ids'])}"
    held = len(ids)
    for j, (got, want) in enumerate(zip(ids.tolist(), ref["ids"].tolist())):
        logit = ref["logits"][j]
        last, out = edges(logit, k)
        if not 0 <= got < len(logit) or last - logit[got] > 2 * tol:
            return min(held, j), f"draft {j} is {got}, no candidate of its row within {tol}"
        if j > held:
            continue
        if got != want:
            if not turned(logit, ref["scores"][j], k, want, got, tol):
                return j, f"draft {j} is {got}, the reference's is {want} and no rounding inside {tol} turns it"
            held = j
        elif not np.isfinite(conf[j]) or (abs(float(conf[j]) - float(ref["chance"][j])) > tol / 2 and last - out > 2 * tol):
            return j, f"draft {j}'s chance is {conf[j]:.4f}, the reference's {ref['chance'][j]:.4f}"
    return held, None


def compare(ref_path: Path, blocks: list, tol: float) -> bool:
    with np.load(ref_path) as z:
        rows = ("ids", "chance", "logits", "scores")
        refs = [{"top_k": int(z["top_k"]), **{k: z[k][i][: z["n"][i]] for k in rows}} for i in range(len(z["n"]))]
    if len(blocks) != len(refs):
        print(f"the engine drafted {len(blocks)} blocks, the case has {len(refs)}")
        return False
    ok = True
    for i, (ref, (ids, conf)) in enumerate(zip(refs, blocks)):
        held, failure = hold(ref, ids, conf, tol)
        off = float(np.abs(conf[:held] - ref["chance"][:held]).max(initial=0))
        print(f"  block {i}: {held} of {len(ref['ids'])} drafts equal, chance max abs {off:.2e}"
              + (f"  FAIL: {failure}" if failure else "" if held == len(ref["ids"]) else "  (a pick inside the tolerance turned)"))
        ok = ok and failure is None
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, help="a pack with a dflash2 section (default: a mini pack is written)")
    ap.add_argument("--drafter", type=Path, help="the mini pack holds this checkpoint's tensors as stored, not synthetic ones")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tol", type=float, default=TOL, help="the room for the engine's rounding of a logit or a score")
    ap.add_argument("--target-rows", type=int, default=1024, help="the random target's tokens")
    default_exe = ROOT / "build" / ("mistral5_dflash_parity.exe" if os.name == "nt" else "mistral5_dflash_parity")
    ap.add_argument("--test-exe", type=Path, default=default_exe)
    ap.add_argument("--work", type=Path, help="where the pack, the case and the outputs go (a temp dir)")
    a = ap.parse_args()
    if not a.test_exe.is_file():
        die(f"{a.test_exe} is not built (BUILD_TESTING=ON builds mistral5_dflash_parity)")
    work = a.work or Path(tempfile.mkdtemp(prefix="dflash_parity_"))
    work.mkdir(parents=True, exist_ok=True)
    ref = [sys.executable, str(REFERENCE)]
    pack = a.pack
    if pack is None:
        pack = work / "mini.basalt"
        source = ["--drafter", str(a.drafter)] if a.drafter else []
        print(run([*ref, "--make-pack", str(pack), "--seed", str(a.seed), *source], "the mini pack"))
    case, ref_out, out = work / "case.bin", work / "ref.npz", work / "out.bin"
    print(run([*ref, "--pack", str(pack), "--make-case", str(case), "--seed", str(a.seed), "--target-rows", str(a.target_rows)],
              "the case"))
    print(run([*ref, "--pack", str(pack), "--case", str(case), "--out", str(ref_out)], "the reference"))
    print(run([str(a.test_exe), str(pack), str(case), str(out)], "the engine's drafter"))
    ok = compare(ref_out, read_out(out), a.tol)
    print(f"pack {pack}; seed {a.seed}; tol {a.tol}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
