#!/usr/bin/env python3
"""A forced replay of a text that repeats itself keeps its copies in the verify window.

    ppl_force_copy_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

ppl_force=1 drafts and sizes its windows as decoding does. There a copy that was taken to its end goes on wider than the
verify window, which is all a replay's buffers hold. Every token has to come back, in no fewer windows than plain scoring
takes at the verify window's width. Requires a GPU and a model with a drafter.
"""
import pathlib
import subprocess
import sys
import tempfile

PERIOD, LENGTH, FIRST = 128, 800, 256
STREAM = [1200 + i % PERIOD for i in range(LENGTH)]


def request(proc, keys):
    """The request's tokens, and the decode windows it took (DONE's last field but one)."""
    proc.stdin.write(f"GEN {LENGTH} {keys} {','.join(map(str, STREAM))}\n")
    proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        if line.startswith("T "):
            tokens += map(int, line.split()[1:])
        elif line.startswith("DONE"):
            return tokens, int(line.split()[-2])
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
    raise RuntimeError(f"the engine ended in the request {keys!r} (exit code {proc.wait()})")


def main():
    engine, model, *extra = sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen([engine, "--serve", "--model", model, "--spec", "16", "--max-context", "4096",
                                 "--ppl-out", str(pathlib.Path(tmp) / "rows"), *extra],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        try:
            for line in proc.stdout:
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError("the engine ended before READY")
            plain, widest = request(proc, f"score={FIRST} ppl_t={LENGTH}")   # cut to the verify window
            forced, windows = request(proc, f"score={FIRST} ppl_force=1")
            expected = STREAM[FIRST + 1:]
            if plain != expected:
                raise RuntimeError("plain scoring did not give the stream's tokens back")
            if forced != expected:
                raise RuntimeError("the forced replay did not give the stream's tokens back")
            if windows < widest:
                raise RuntimeError(f"the replay took {windows} windows, fewer than the {widest} of the verify window's width: a copy left its buffers")
            if windows > 2 * widest:
                raise RuntimeError(f"the replay took {windows} windows against {widest}: it did not copy, so it shows nothing")
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=120):
                raise RuntimeError(f"the engine ended with {proc.returncode}")
        except Exception:
            log.seek(0)
            sys.stderr.write(log.read()[-2000:])
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=120)
    print(f"ppl_force_copy_test: {len(expected)} tokens, {windows} windows, {widest} at the verify window's width")
    return 0


if __name__ == "__main__":
    sys.exit(main())
