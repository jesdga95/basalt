#!/usr/bin/env python3
"""Chunk path against decode window path, on ONE build.

The bug: `chunk_ffn`'s routed-expert branch multiplied the shared expert's gate, up
and down outputs by their per-tensor scales AFTER the products.  An F8 or NVFP4-planes
product already applies its own tensor scale, so for those types each scale was applied
twice: the shared expert all but vanished from every prompt row, while the decode
window kept it.  The prompt path was therefore a different model from the decode path.

The measurement, on a single build, needs no second binary:

  * `score=1`      every row's context is built by the decode verify windows
  * `score=L-65`   all but the last 65 tokens are read as a PROMPT through the chunk path

Both score the identical teacher-forced stream, so any difference is the placement's.
The engine's `score=N` mode writes "pos<TAB>target<TAB>nll<TAB>lse<TAB>id:logprob...".

Usage:
  python3 tools/chunk_window_agreement.py BIN --model FILE.basalt [--texts FILE ...]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def session(binary: str, args: list[str], out_path: Path, script: list[str]) -> None:
    """One engine session: the script lines in, the engine's stdout back.

    The session stays open until the engine has answered (DONE or ERR), then QUIT: closing
    stdin first would end the session before the request ran.
    """
    err = open(str(out_path) + ".err", "w")
    proc = subprocess.Popen([binary, "--serve", *args], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write("\n".join(script) + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if line.startswith("DONE") or line.startswith("ERR"):
                break
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    except (BrokenPipeError, subprocess.TimeoutExpired):
        pass
    finally:
        try:
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
        err.close()


def score_stream(binary: str, model: str, ids: list[int], score_from: int,
                 scratch: Path, tag: str, engine_args: list[str]) -> dict[int, dict]:
    """Score the stream from `score_from`; return pos -> {target, nll, alts}."""
    keep = os.environ.get("CW_KEEP_DIR")
    out_file = (Path(keep) / f"chunk-window-{tag}.tsv") if keep else (scratch / f"chunk-window-{tag}.tsv")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()
    args = ["--model", model, *engine_args, "--ppl-out", str(out_file)]
    session(binary, args, scratch / f"chunk-window-{tag}.out",
            [f"GEN 1 temperature=0 score={score_from} score_top=256 "
             + ",".join(str(i) for i in ids)])
    got: dict[int, dict] = {}
    if not out_file.exists():
        return got
    for line in out_file.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        pos = int(parts[0])
        alts: dict[int, float] = {}
        for f in parts[4:]:
            if ":" in f:
                tid, _, val = f.partition(":")
                alts[int(tid)] = float(val)
        got[pos] = {"target": int(parts[1]), "nll": float(parts[2]), "alts": alts}
    return got


def kl(ref_alts: dict[int, float], new_alts: dict[int, float], top: int = 256) -> float:
    """KL(new || ref) over the reference's top-`top` ids, in nats."""
    ids = sorted(ref_alts)[:top]
    if not ids:
        return float("nan")
    # log-softmax over the reference's listed ids, and over the new's, restricted to them
    import math
    r = [ref_alts[i] for i in ids]
    n = [new_alts.get(i, ref_alts[i]) for i in ids]
    mr = max(r) if r else 0.0
    mn = max(n) if n else 0.0
    zr = sum(math.exp(x - mr) for x in r) or 1.0
    zn = sum(math.exp(x - mn) for x in n) or 1.0
    total = 0.0
    for i, rv, nv in zip(ids, r, n):
        pr = math.exp(rv - mr) / zr
        pn = math.exp(nv - mn) / zn
        if pr > 0:
            total += pr * math.log(pr / pn) if pn > 0 else 0.0
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--model", required=True)
    ap.add_argument("--texts", action="append", default=[],
                    help="a file of token ids (comma or space separated)")
    ap.add_argument("--engine-args", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    engine_args = args.engine_args.split() if args.engine_args else []
    results = []
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        for textfile in args.texts:
            ids = [int(x) for x in Path(textfile).read_text().strip().replace("\n", ",").split(",")
                   if x.strip()]
            L = len(ids)
            print(f"\n=== {textfile}: {L} tokens ===")
            # the window path: every row's context built by the decode verify windows
            win = score_stream(args.binary, args.model, ids, 1, scratch, "win", engine_args)
            # the chunk path: all but the last 65 tokens read as a prompt
            chunk = score_stream(args.binary, args.model, ids, max(1, L - 65), scratch, "chunk",
                                 engine_args)
            common = sorted(set(win) & set(chunk))
            common = [p for p in common if p >= max(1, L - 65) - 1]
            if not common:
                print("  no common positions")
                continue
            kls, agree, dnll = [], 0, []
            worst = (0.0, None)
            for p in common:
                k = kl(win[p]["alts"], chunk[p]["alts"])
                if k == k:  # not NaN
                    kls.append(k)
                    if k > worst[0]:
                        worst = (k, p)
                if win[p]["alts"] and chunk[p]["alts"]:
                    # the two rows' most likely token: the same one means the paths agree
                    top_ref = max(win[p]["alts"], key=lambda i: win[p]["alts"][i])
                    top_new = max(chunk[p]["alts"], key=lambda i: chunk[p]["alts"][i])
                    if top_ref == top_new:
                        agree += 1
                dnll.append(chunk[p]["nll"] - win[p]["nll"])
            mean_kl = sum(kls) / len(kls) if kls else float("nan")
            top1 = 100.0 * agree / len(common) if common else 0.0
            print(f"  positions compared : {len(common)}")
            print(f"  mean KL (chunk||window) : {mean_kl:.4f}")
            print(f"  worst-row KL             : {worst[0]:.4f} (at pos {worst[1]})")
            print(f"  top-1 agreement          : {top1:.1f}%")
            print(f"  mean NLL difference      : {sum(dnll)/len(dnll):+.4f} nats "
                  f"(worst {max(dnll):+.4f})")
            results.append({"text": textfile, "tokens": L, "positions": len(common),
                            "mean_kl": mean_kl, "worst_kl": worst[0], "worst_pos": worst[1],
                            "top1_agreement_pct": top1,
                            "mean_nll_diff": sum(dnll) / len(dnll),
                            "worst_nll_diff": max(dnll)})
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
