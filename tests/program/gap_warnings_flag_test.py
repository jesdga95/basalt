#!/usr/bin/env python3
"""--gap-warnings: a bad value is refused during argument parsing, with no GPU and no model.

usage: gap_warnings_flag_test.py <basalt engine binary>

--gap-warnings consumes the next word when it parses wholly as a number (whatever its value) or is
`all`; the value check then wants `all` or a finite number > 0, else it names --gap-warnings on
stderr and exits 2 (a stray positional is the old bug: `--gap-warnings 0` left `0` behind).
The good cases are `--gap-warnings 10 --help`, `--gap-warnings all --help` and bare
`--gap-warnings --help`: the flags parse and --help ends the run with 0 before any model or GPU is
touched (a bare --gap-warnings does not consume --help, it is not a number).
"""
import os
import subprocess
import sys

# (words, whether the error must name --gap-warnings): with `50abc` the non-number next word is not
# consumed, so `50abc` stays an unknown argument and the error is the generic unknown-argument one.
BAD = [
    (["--gap-warnings", "0"], True),
    (["--gap-warnings", "-5"], True),
    (["--gap-warnings=inf"], True),
    (["--gap-warnings=nan"], True),
    (["--gap-warnings=0"], True),
    (["--gap-warnings="], True),
    (["--gap-warnings=50abc"], True),
    (["--gap-warnings", "50abc"], False),
]
GOOD = [
    ["--gap-warnings", "10", "--help"],
    ["--gap-warnings", "all", "--help"],
    ["--gap-warnings", "--help"],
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
    for words, named in BAD:
        r = run(engine, words)
        if r.returncode != 2 or (named and "--gap-warnings" not in r.stderr):
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for words in GOOD:
        r = run(engine, words)
        if r.returncode != 0:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for f in fails:
        print("FAIL:", f)
    print("gap_warnings_flag_test: " + ("FAILED: %d" % len(fails) if fails else "all passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
