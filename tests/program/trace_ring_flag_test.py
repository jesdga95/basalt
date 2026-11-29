#!/usr/bin/env python3
"""--trace-ring: the bare flag means 10 seconds, a bad value is refused during argument parsing.

usage: trace_ring_flag_test.py <basalt engine binary>

--trace-ring consumes the next word when it parses wholly as a number (whatever its value); a bare
--trace-ring means 10 s.  The value check then wants a finite number in (0, 60], so `--trace-ring=`,
`--trace-ring=abc`, `--trace-ring=0`, `--trace-ring=inf`, `--trace-ring=61` and `--trace-ring -1`
name --trace-ring on stderr and exit 2.  The good cases are `--trace-ring --help` (the flag does not consume --help, it
is not a number), `--trace-ring 5 --help` and `--trace-ring=2.5 --help`: the flags parse and --help
ends the run with 0 before any model or GPU is touched.
"""
import os
import subprocess
import sys

BAD = [
    ["--trace-ring=abc"],
    ["--trace-ring=0"],
    ["--trace-ring", "-1"],
    ["--trace-ring="],
    ["--trace-ring=inf"],
    ["--trace-ring=61"],
]
GOOD = [
    ["--trace-ring", "--help"],
    ["--trace-ring", "5", "--help"],
    ["--trace-ring=2.5", "--help"],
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
    for words in BAD:
        r = run(engine, words)
        if r.returncode != 2 or "--trace-ring" not in r.stderr:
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
