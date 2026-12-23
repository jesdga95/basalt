#!/usr/bin/env python3
"""Verify the ppl timing modes: the same fixed text, no rows written, and the windows they claim.

    ppl_force_grammar_test.py ENGINE MODEL.basalt BASE.kld [ENGINE ARGS...]

Requires a GPU, a model with an MTP drafter, and a matching KL base. The grammar-only
control must change the first reference token; otherwise this fixture proves nothing.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
from ppl_gate import read_base


def request(proc, prompt, count, keys):
    """The request's picks, and the decode windows it took (DONE's last field but one)."""
    proc.stdin.write(f"GEN {count} {keys} {','.join(map(str, prompt))}\n")
    proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            return tokens, int(line.split()[-2])
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
    raise RuntimeError("engine exited during request")


def rows(path):
    """The bytes --ppl-out holds so far: a scored row is one line, and the gate flushes at each request's end."""
    return os.path.getsize(path) if path.exists() else 0


def main():
    engine, model, base, *extra = sys.argv[1:]
    n_ctx, _, _, chunks = read_base(base)
    first = n_ctx // 2
    prompt = chunks[0][:first + 1]
    expected = list(chunks[0][first + 1:])
    schema = {"type": "string", "enum": ["fixed grammar control"]}
    grammar = "grammar=" + json.dumps({"kind": "json_schema", "schema": schema}, separators=(",", ":")).replace(" ", "\\u0020")
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile(mode="w+") as log:
        out = pathlib.Path(tmp) / "rows"
        proc = subprocess.Popen([engine, "--serve", "--model", model, "--grammar", "on", "--spec", "8",
                                 "--ppl-base", base, "--ppl-out", str(out), *extra],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        try:
            for line in proc.stdout:
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError("engine exited before READY")
            control = request(proc, prompt, 1, f"temperature=0 {grammar}")[0]
            if not control or control[0] == expected[0]:
                raise RuntimeError("grammar control did not conflict with the first reference token; use another base")

            # Plain ppl: the reference text, the rows it scores, and the window width the timing modes are measured
            # against (ppl_t=3, every row scored and committed).
            before = rows(out)
            got, plain_windows = request(proc, prompt, len(expected), "ppl=0")
            if got != expected:
                raise RuntimeError(f"plain ppl differs: {got!r} != {expected!r}")
            if rows(out) <= before:
                raise RuntimeError("plain ppl wrote no rows, so an unscored run cannot be told from a scored one")

            # ppl_score=0 forces the same tokens through the same windows and scores nothing.
            before = rows(out)
            got, score_windows = request(proc, prompt, len(expected), "ppl=0 ppl_score=0")
            if got != expected:
                raise RuntimeError(f"ppl_score=0 replay differs: {got!r} != {expected!r}")
            if rows(out) != before:
                raise RuntimeError("ppl_score=0 wrote rows")
            if score_windows != plain_windows:
                raise RuntimeError(f"ppl_score=0 changed the windows: {score_windows} != plain ppl's {plain_windows}")

            # ppl_force=1 drafts as decoding does and judges the drafts against the reference tokens: the rows stay
            # unwritten, and the windows are the drafter's, not ppl_t's. On reference text an MTP drafter mostly
            # misses, so a forced run needs MORE windows than plain ppl's fixed 3; a base whose text the drafter
            # predicts well can reverse that, and needs another base rather than another expectation here.
            before = rows(out)
            got, forced_windows = request(proc, prompt, len(expected), "ppl=0 ppl_force=1")
            if got != expected:
                raise RuntimeError(f"forced replay differs: {got!r} != {expected!r}")
            if rows(out) != before:
                raise RuntimeError("ppl_force=1 wrote rows")
            if forced_windows <= plain_windows:
                raise RuntimeError(f"ppl_force=1 did not draft: {forced_windows} windows, "
                                   f"plain ppl's {plain_windows}; use a base its drafter does not predict")

            # The replay is a timing mode: relaxed drafting and the grammar change nothing it writes.
            for keys in ("relax=0.01", grammar, f"relax=0.01 {grammar}"):
                before = rows(out)
                got = request(proc, prompt, len(expected), f"ppl=0 ppl_force=1 {keys}")[0]
                if got != expected:
                    raise RuntimeError(f"forced replay differs with {keys!r}: {got!r} != {expected!r}")
                if rows(out) != before:
                    raise RuntimeError(f"ppl_force=1 wrote rows with {keys!r}")

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=120)
            if proc.returncode:
                raise RuntimeError(f"engine exited with {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=120)
    print(f"ppl_force_grammar_test: fixed reference preserved; {plain_windows} windows plain, "
          f"{score_windows} ppl_score=0, {forced_windows} ppl_force=1; no rows from either timing mode")
    return 0


if __name__ == "__main__":
    sys.exit(main())
