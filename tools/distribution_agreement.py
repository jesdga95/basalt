#!/usr/bin/env python3
"""Do two engine builds agree on the next-token DISTRIBUTION, not just the argmax?

tools/greedy_identity.py compares the greedy TOKENS.  Two placements can pick different tokens and still be
the same model: the card's dp4a dot and the CPU's Q8_0 dot differ in the last bits, so a greedy pick near a
tie flips.  What settles it is the DISTRIBUTION.  If the two builds' next-token distributions agree closely
(a small KLD, the same top-1, a small gap between the top two), the answers are equally good and the token
difference is a tie-break, not a defect.

The engine's own stdin protocol takes the prompt as token ids and can report each generated token's logprob
and the row's likeliest tokens (logprobs=K), so both builds are asked the same question the same way and the
distributions are compared token by token.

Usage:
  python3 tools/distribution_agreement.py REF_BIN NEW_BIN --model FILE.basalt --tokens-file F [--tokens N]
      [-- --engine args]
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path


def read_ids(path: Path) -> list[int]:
    text = path.read_text().strip()
    if "," in text:
        return [int(t) for t in text.replace("\n", ",").split(",") if t.strip()]
    return [int(t) for t in text.split()]


def run_one(binary: str, args: list[str], ids: list[int], tokens: int, top: int, log_path: Path) -> list[dict]:
    """One engine session: the prompt's token ids in, each generated token's logprob and top-N out."""
    err = open(log_path, "w")
    proc = subprocess.Popen([binary, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=err, text=True, bufsize=1)
    rows: list[dict] = []
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            return []
        proc.stdin.write(f"GEN {tokens} temperature=0 logprobs={top} {','.join(str(i) for i in ids)}\n")
        proc.stdin.flush()
        # the engine prints the logprobs on a P line and the token on a T line, one pair per generated token
        pending: dict | None = None
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("P "):
                # the fields are "<tok> <lp>" then the row's top-K as "<id>:<lp>"
                fields = line.split()[1:]
                alts = {}
                if fields:
                    alts[int(fields[0])] = float(fields[1])
                for f in fields[2:]:
                    if ":" in f:
                        tid, _, val = f.partition(":")
                        alts[int(tid)] = float(val)
                pending = {"alts": alts}
            elif line.startswith("T "):
                parts = line.split()
                tok = int(parts[1])
                alts = dict(pending["alts"]) if pending else {}
                lp = alts.get(tok, float("nan"))
                rows.append({"token": tok, "logprob": lp, "alts": alts})
                pending = None
            elif line.startswith("DONE"):
                break
            elif line.startswith("ERR"):
                print(f"the engine said: {line}", file=sys.stderr)
                return []
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=120)
    except (BrokenPipeError, subprocess.TimeoutExpired):
        return rows
    finally:
        if proc.poll() is None:
            proc.kill()
        err.close()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens-file", required=True)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--top", type=int, default=20)
    a, extra = ap.parse_known_args()
    engine_args = [x for x in extra if x != "--"]
    args = ["--model", a.model, *engine_args]

    ids = read_ids(Path(a.tokens_file))
    import tempfile
    with tempfile.TemporaryDirectory(prefix="basalt-distagr") as tmp:
        scratch = Path(tmp)
        ref = run_one(a.ref, args, ids, a.tokens, a.top, scratch / "distagr-ref.err")
        if not ref:
            print("the reference engine gave nothing")
            return 2
        new = run_one(a.new, args, ids, a.tokens, a.top, scratch / "distagr-new.err")
        if not new:
            print("the new engine gave nothing")
            return 2
    if len(ref) != len(new):
        print(f"the two runs gave different lengths: {len(ref)} and {len(new)}")
        return 2

    kl, same_tok, gaps, max_dp = [], 0, [], 0.0
    shared_counts = []
    first_diff = None   # the first step whose argmax differs, and how close the tie was there
    for r, n in zip(ref, new):
        pd = dict(r["alts"])
        pd.setdefault(r["token"], r["logprob"])
        qd = dict(n["alts"])
        qd.setdefault(n["token"], n["logprob"])
        if r["token"] == n["token"]:
            same_tok += 1
        elif first_diff is None:
            # the tie's margin at the first divergence: the gap between the winner and the runner-up
            rs = sorted(pd.items(), key=lambda kv: -kv[1])
            ns = sorted(qd.items(), key=lambda kv: -kv[1])
            rgap = rs[0][1] - rs[1][1] if len(rs) > 1 else float("nan")
            ngap = ns[0][1] - ns[1][1] if len(ns) > 1 else float("nan")
            first_diff = (len(kl), r["token"], n["token"], rgap, ngap,
                          abs(pd.get(r["token"], 0.0) - pd.get(n["token"], 0.0)))
        rp = sorted(pd.values(), reverse=True)
        if len(rp) > 1:
            gaps.append(rp[0] - rp[1])
        shared = set(pd) & set(qd)
        shared_counts.append(len(shared))
        k = 0.0
        mx = 0.0
        for tok in shared:
            lp, lq = pd[tok], qd[tok]   # natural-log probabilities, as the engine's P lines give them
            k += math.exp(lp) * (lp - lq)
            mx = max(mx, abs(lp - lq))
        kl.append(k)
        max_dp = max(max_dp, mx)

    n = len(kl)
    print(f"the steps compared: {n}")
    print(f"the tokens each step's two distributions share: mean {sum(shared_counts)/len(shared_counts):.1f}, min {min(shared_counts)}")
    if first_diff is not None:
        step, rt, nt, rgap, ngap, dlp = first_diff
        print(f"the first step whose argmax differs: step {step} (ref token {rt}, new token {nt})")
        print(f"  the tie's margin there: ref {rgap:.4g}, new {ngap:.4g}")
        print(f"  the winner's logprob in the two builds: {dlp:.4g} apart")
    print(f"  the KLD: mean {sum(kl)/n:.4g}, max {max(kl):.4g}")
    print(f"  the largest |dlogprob| over a shared token: {max_dp:.4g}")
    print(f"  the same argmax: {same_tok}/{n} ({100.0*same_tok/n:.1f}%)")
    print(f"  the top-2 gap (how close the tie was): mean {sum(gaps)/len(gaps):.4g}, max {max(gaps):.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
