#!/usr/bin/env python3
"""--trace-ring: the bare flag means 10 seconds, a bad value is refused during argument parsing.

usage: trace_ring_flag_test.py <basalt engine binary>

--trace-ring consumes the next word when it parses wholly as a number (whatever its value); a bare
--trace-ring means 10 s.  The value check then wants a finite number in (0, 60], so `--trace-ring=`,
`--trace-ring=abc`, `--trace-ring=0`, `--trace-ring=inf`, `--trace-ring=61` and `--trace-ring -1`
name --trace-ring on stderr and exit 2.  The good cases are `--trace-ring --help` (the flag does not consume --help, it
is not a number), `--trace-ring 5 --help` and `--trace-ring=2.5 --help`: the flags parse and --help
ends the run with 0 before any model or GPU is touched.

--trace-gap-ms requires a value (after `=` or in the next word), a finite number > 0, so `--trace-gap-ms`,
`--trace-gap-ms=`, `--trace-gap-ms 0`, `--trace-gap-ms -1`, `--trace-gap-ms inf` and `--trace-gap-ms abc`
name --trace-gap-ms on stderr and exit 2, while `--trace-gap-ms 200 --help` parses and ends the run with 0.
"""
import os
import subprocess
import sys

BAD = [
    (["--trace-ring=abc"], "--trace-ring"),
    (["--trace-ring=0"], "--trace-ring"),
    (["--trace-ring", "-1"], "--trace-ring"),
    (["--trace-ring="], "--trace-ring"),
    (["--trace-ring=inf"], "--trace-ring"),
    (["--trace-ring=61"], "--trace-ring"),
    (["--trace-gap-ms"], "--trace-gap-ms"),
    (["--trace-gap-ms="], "--trace-gap-ms"),
    (["--trace-gap-ms", "0"], "--trace-gap-ms"),
    (["--trace-gap-ms", "-1"], "--trace-gap-ms"),
    (["--trace-gap-ms", "inf"], "--trace-gap-ms"),
    (["--trace-gap-ms", "abc"], "--trace-gap-ms"),
]
GOOD = [
    ["--trace-ring", "--help"],
    ["--trace-ring", "5", "--help"],
    ["--trace-ring=2.5", "--help"],
    ["--trace-gap-ms", "200", "--help"],
]


def run(engine, words):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}   # behave as a box with no GPU: parsing must decide
    return subprocess.run([engine, *words], capture_output=True, text=True, timeout=30, env=env)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    engine = sys.argv[1]
    fails = []
    for words, flag in BAD:
        r = run(engine, words)
        if r.returncode != 2 or flag not in r.stderr:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for words in GOOD:
        r = run(engine, words)
        if r.returncode != 0:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for f in fails:
        print("FAIL:", f)
    print("trace_ring_flag_test: " + ("FAILED: %d" % len(fails) if fails else "all passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
