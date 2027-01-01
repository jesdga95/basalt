#!/usr/bin/env python3
"""Chunk path against decode window path, on ONE build.

The bug: `chunk_ffn`'s routed-expert branch multiplied the shared expert's gate, up
and down outputs by their per-tensor scales AFTER the products.  An F8 or NVFP4-planes
product already applies its own tensor scale, so for those types each scale was applied
twice: the shared expert all but vanished from every prompt row, while the decode
window kept it.  The prompt path was therefore a different model from the decode path.

The measurement, on a single build, needs no second binary:

  * `score=1`      every row's context is built by the decode verify windows
  * `score=L-65`   the prompt includes position L-65, leaving 64 scored rows

Use score_top=0 for full-vocabulary KL. Allow (12 + 4 * vocabulary size) bytes
of temporary storage per scored row, including the first pass over the whole text.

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

import numpy as np


def session(binary: str, args: list[str], out_path: Path, script: list[str]) -> None:
    """One engine session: the script lines in, the engine's stdout back.

    The session stays open until the engine has answered (DONE or ERR), then QUIT: closing
    stdin first would end the session before the request ran.
    """
    with open(str(out_path) + ".err", "w") as err, subprocess.Popen(
            [binary, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=err, text=True, bufsize=1) as proc:
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write("\n".join(script) + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                if line.startswith("ERR"):
                    raise RuntimeError(line.strip())
                if line.startswith("DONE"):
                    break
            else:
                raise RuntimeError("engine ended before DONE")
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=600):
                raise RuntimeError(f"engine exited with status {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()


def score_stream(binary: str, model: str, ids: list[int], score_from: int,
                 scratch: Path, tag: str, engine_args: list[str]) -> np.ndarray:
    """Read the last 64 complete rows from PplGate::stream_row."""
    out_file = Path(os.environ.get("CW_KEEP_DIR") or scratch) / f"chunk-window-{tag}.bin"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.unlink(missing_ok=True)
    args = ["--model", model, *engine_args, "--ppl-out", str(out_file)]
    session(binary, args, scratch / f"chunk-window-{tag}.out",
            [f"GEN 1 temperature=0 score={score_from} score_top=0 "
             + ",".join(str(i) for i in ids)])
    count = len(ids) - 1 - score_from
    stride, extra = divmod(out_file.stat().st_size, count)
    if extra or stride <= 12 or stride % 4:
        raise ValueError(f"{tag}: incomplete score data")
    dtype = np.dtype([("pos", "=i8"), ("target", "=i4"), ("lp", "=f4", (stride - 12) // 4)])
    rows = np.fromfile(out_file, dtype=dtype, offset=(count - 64) * stride)
    if (not np.array_equal(rows["pos"], np.arange(len(ids) - 65, len(ids) - 1))
            or not np.array_equal(rows["target"], ids[-64:])
            or not np.isfinite(rows["lp"]).all()):
        raise ValueError(f"{tag}: invalid positions, targets or log probabilities")
    return rows["lp"]


def kl(win: np.ndarray, chunk: np.ndarray) -> np.ndarray:
    """Full KL(chunk || window) in nats per row."""
    if win.shape != chunk.shape:
        raise ValueError("different score shapes")
    return np.sum(np.exp(chunk, dtype=np.float64) * np.subtract(chunk, win, dtype=np.float64), axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--model", required=True)
    ap.add_argument("--texts", action="append", required=True,
                    help="a file of token ids (comma or space separated)")
    ap.add_argument("--engine-args", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    engine_args = args.engine_args.split() if args.engine_args else []
    results = []
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        for textfile in args.texts:
            ids = [int(x) for x in Path(textfile).read_text().replace(",", " ").split()]
            L = len(ids)
            if L <= 66:
                ap.error("need more than 66 tokens for distinct scoring starts")
            print(f"\n=== {textfile}: {L} tokens ===")
            # the window path: every row's context built by the decode verify windows
            win = score_stream(args.binary, args.model, ids, 1, scratch, "win", engine_args)
            # The chunk prompt includes position L-65.
            chunk = score_stream(args.binary, args.model, ids, L - 65, scratch, "chunk",
                                 engine_args)
            common = range(L - 65, L - 1)
            kls = kl(win, chunk)
            worst_index = int(kls.argmax())
            worst = (float(kls[worst_index]), common[worst_index])
            targets = (np.arange(len(common)), ids[-64:])
            dnll = (win[targets] - chunk[targets]).tolist()
            mean_kl = float(kls.mean())
            top1 = 100.0 * float(np.mean(win.argmax(axis=1) == chunk.argmax(axis=1)))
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
