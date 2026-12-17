#!/usr/bin/env python3
"""A control vector at strength 0 is the stock model bit for bit (the GLP reader rule: alpha 0 is a no-op).

    cvec_zero_identity_test.py ENGINE MODEL.basalt FILE.gguf [--mode project|add] [--tokens N] [-- ENGINE ARGS...]

ENGINE runs as `--serve` over the bench fixtures conv, struct, prose and the long prefill (longer than a prompt chunk,
so the chunked prompt path runs too), greedy at temperature 0: each prompt as a solo request (its tokens), then in pairs
in batch slots 0 and 1, whose shared windows write a hash of every accepted row's logits to stderr (`--exp
concur9_logit_hash=1`; a solo window writes none), keyed by slot and position so the windows' order does not matter:
  1. stock, no vector, twice (the second run shows the hashes repeat at all; exit 2 when they do not);
  2. `--control-vector-scaled FILE:0`, the strength given on the command line;
  3. when FILE is a GLP file with an F32 `glp.alpha_default`: a copy with alpha_default 0 under `--control-vector FILE`,
     the strength the file gives (`glp.content_sha256` covers the tensors only, so the copy still verifies);
  4. `--control-vector-scaled FILE:1`, which must change the logits: a vector that is never applied would pass 2 and 3.
Every token and logit row of 2 and 3 must equal 1's. Prints "CVEC ZERO IDENTICAL" (exit 0), else what differs (exit 1);
exit 2 when an engine fails.
"""
from __future__ import annotations

import argparse
import shutil
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from greedy_identity import Engine  # noqa: E402

PROMPTS = ("conv", "struct", "prose", "prefill")
PAIRS = ((0, 1), (2, 3))   # slots 0 and 1: conv with struct, prose with the long prefill
ZERO_LINE = "every layer's strength is 0"
_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def alpha_offset(path: Path) -> int | None:
    """The file offset of an F32 glp.alpha_default's value, or None (no such key, or not F32)."""
    b = path.read_bytes()
    if b[:4] != b"GGUF":
        return None
    pos = 24
    n_kv = struct.unpack_from("<Q", b, 16)[0]

    def skip(t: int, pos: int) -> int:
        if t == 8:
            return pos + 8 + struct.unpack_from("<Q", b, pos)[0]
        if t == 9:
            et, n = struct.unpack_from("<IQ", b, pos)
            pos += 12
            for _ in range(n):
                pos = skip(et, pos)
            return pos
        return pos + _SIZES[t]

    for _ in range(n_kv):
        klen = struct.unpack_from("<Q", b, pos)[0]
        key = b[pos + 8:pos + 8 + klen].decode("utf-8", "replace")
        pos += 8 + klen
        t = struct.unpack_from("<I", b, pos)[0]
        pos += 4
        if key == "glp.alpha_default":
            return pos if t == 6 else None
        pos = skip(t, pos)
    return None


def logit_rows(err: Path) -> dict[tuple[str, str, int], str]:
    """Every hashed row (`LH slot position hash`), keyed by slot, position and which of the slot's requests it was."""
    seen: dict[tuple[str, str], int] = {}
    rows: dict[tuple[str, str, int], str] = {}
    for line in err.read_text(errors="replace").splitlines():
        f = line.split()
        if len(f) == 4 and f[0] == "LH":
            n = seen.get((f[1], f[2]), 0)
            seen[(f[1], f[2])] = n + 1
            rows[(f[1], f[2], n)] = f[3]
    return rows


def session(label: str, engine_bin: str, args: list[str], prompts: list[str], tokens: int,
            logs: Path) -> list[list[int]] | None:
    """Each prompt's greedy tokens solo, then the PAIRS in slots 0 and 1 (their rows' logits hashed); None on failure."""
    e = Engine(label, engine_bin, args, logs)
    try:
        e.ready()
        out = [e.gen(p, tokens) for p in prompts]
        for i, j in PAIRS:
            got = e.batch({0: prompts[i], 1: prompts[j]}, tokens)
            out += [got[0], got[1]]
        return out
    except (EOFError, BrokenPipeError, OSError):
        return None
    finally:
        e.close()


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("file")
    ap.add_argument("--mode", default="project", choices=("project", "add"))
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--fixtures", default=str(ROOT / "data" / "bench"))
    a = ap.parse_args(argv)

    prompts = []
    for name in PROMPTS:
        path = Path(a.fixtures) / f"{name}.ids"
        if not path.is_file():
            print(f"cvec_zero_identity_test: {path} is missing", file=sys.stderr)
            return 2
        prompts.append(",".join(path.read_text().split()))   # prefill.ids: its lines are one prompt
    logs = Path(tempfile.mkdtemp(prefix="cvec-zero-identity-"))
    common = ["--model", a.model, "--max-context", "32768", "--max-running", "2", "--short-read", "0",
              "--exp", "concur9_logit_hash=1", *extra]
    mode = ["--cvec-mode", a.mode]
    runs = [("stock", []), ("stock2", []), ("scale0", ["--control-vector-scaled", f"{a.file}:0", *mode])]
    at = alpha_offset(Path(a.file))
    if at is not None:
        copy = logs / "alpha0.gguf"
        shutil.copyfile(a.file, copy)
        with open(copy, "r+b") as f:
            f.seek(at)
            f.write(struct.pack("<f", 0.0))
        runs.append(("alpha0", ["--control-vector", str(copy), *mode]))
    runs.append(("scale1", ["--control-vector-scaled", f"{a.file}:1", *mode]))

    tokens: dict[str, list[list[int]]] = {}
    rows: dict[str, dict[tuple[str, str, int], str]] = {}
    for label, flags in runs:
        r = session(label, a.engine, common + flags, prompts, a.tokens, logs)
        err = (logs / f"{label}.err").read_text(errors="replace")
        if r is None:
            print(f"cvec_zero_identity_test: the {label} engine failed (logs: {logs})",
                  *err.strip().splitlines()[-5:], sep="\n  ", file=sys.stderr)
            return 2
        tokens[label], rows[label] = r, logit_rows(logs / f"{label}.err")
        zero = ZERO_LINE in err
        print(f"{label}: {sum(map(len, r))} tokens, {len(rows[label])} logit rows"
              + (", no layer steered" if zero else ""))
        if label in ("scale0", "alpha0") and not zero:
            print(f"{label}: the engine did not report a zero-strength vector (logs: {logs})")
            return 1
    if not rows["stock"]:
        print(f"no logit rows: does this engine write concur9_logit_hash? (logs: {logs})")
        return 2
    if rows["stock2"] != rows["stock"] or tokens["stock2"] != tokens["stock"]:
        print(f"two stock runs differ, so nothing can be compared bit for bit here (logs: {logs})")
        return 2
    print(f"stock2: {len(rows['stock'])} logit rows bitwise the first stock run's (the hashes repeat)")
    bad = False
    for label in [lb for lb, _ in runs if lb in ("scale0", "alpha0")]:
        names = [f"{n} solo" for n in PROMPTS] + [f"{PROMPTS[k]} in slot {b}" for pair in PAIRS for b, k in enumerate(pair)]
        for name, ref, got in zip(names, tokens["stock"], tokens[label]):
            if ref != got:
                i = next((k for k, (x, y) in enumerate(zip(ref, got)) if x != y), min(len(ref), len(got)))
                print(f"{label} {name}: DIFFERS at token {i}: stock {ref[i:i + 5]} {label} {got[i:i + 5]}")
                bad = True
        if rows[label] != rows["stock"]:
            k = next((k for k in sorted(rows["stock"]) if rows[label].get(k) != rows["stock"][k]), None)
            print(f"{label}: logits DIFFER ({len(rows[label])} rows against {len(rows['stock'])}; first at slot, position, "
                  f"request {k})")
            bad = True
        else:
            print(f"{label}: {len(rows[label])} logit rows bitwise the stock ones")
    if rows["scale1"] == rows["stock"]:
        print("scale1: the logits equal the stock ones, so the vector was never applied: the identity proves nothing")
        bad = True
    else:
        print("scale1: the logits change (the vector applies at strength 1)")
    print("CVEC ZERO DIFFERS" if bad else f"CVEC ZERO IDENTICAL (logs: {logs})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
