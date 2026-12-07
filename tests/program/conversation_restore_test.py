#!/usr/bin/env python3
"""A conversation restored into a slot that served another one continues as it did in place (`--serve`, one slot used).

    conversation_restore_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

The test runs conversation A, then its next turn in the same slot (it continues the slot's live conversation): the
reference. Conversation B takes the slot next, and A goes to the conversation cache. A's next turn again comes back
from the cache through its turn checkpoint, into the slot that holds B, and must give the reference's tokens at
temperature 0. Every part of A's state the restore misses (a layer split's later card: #1520) still holds B's.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOKENS = 48


def default_fixtures(model: str) -> Path:
    base = ROOT / "data" / "bench"
    low = Path(model).name.lower()
    if "inkling" in low and (base / "inkling2" / "conv.ids").is_file():
        return base / "inkling2"
    return base


def fixture(fixtures: Path, name: str) -> list[int]:
    return [int(t) for t in (fixtures / f"{name}.ids").read_text().splitlines()[0].split(",") if t.strip()]


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log_path})")
            if line.startswith("READY"):
                break

    def send(self, line: str) -> None:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited unexpectedly")
        line = line.rstrip("\n")
        if line.startswith("ERR"):
            raise RuntimeError(line)
        return line

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def turn(eng: Engine, ids: list[int]) -> tuple[list[int], int]:
    """BGEN into slot 0 until its BDONE: the tokens it wrote and the prompt tokens it reused."""
    eng.send(f"BGEN 0 {TOKENS} {','.join(map(str, ids))}")
    toks: list[int] = []
    reused = -1
    while True:
        f = eng.read().split()
        if f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "BT":
            toks.extend(int(x) for x in f[2:])
        elif f[0] == "REUSED":
            reused = int(f[1])
        elif f[0] == "BADM" and f[2] == "0":
            return toks, reused
        elif f[0] == "BDONE":
            return toks, reused


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    a = fixture(fixtures, "conv")[:300]
    b = fixture(fixtures, "prose")[:300]
    question = fixture(fixtures, "struct")[:40]

    with tempfile.TemporaryDirectory(prefix="basalt_conversation_restore_") as tmp:
        eng = Engine([args.engine, "--model", args.model, "--serve", "--max-running", "2", "--prompt-cache", "4",
                      "--conversation-cache-mib", "1024", "--max-context", "4096", *extra], Path(tmp) / "engine.log")
        try:
            reply, _ = turn(eng, a)
            follow = a + reply + question
            ref, _ = turn(eng, follow)
            turn(eng, b)
            got, reused = turn(eng, follow)
        finally:
            eng.stop()
    restored = reused >= len(a) + len(reply)
    same = got == ref
    print(f"next turn after another conversation: reused {reused} of {len(follow)} tokens "
          f"({'restored' if restored else 'NOT restored'}), tokens {'match' if same else 'DIFFER'}")
    if not same:
        n = next((i for i, (x, y) in enumerate(zip(got, ref)) if x != y), min(len(got), len(ref)))
        print(f"  first difference at token {n}: {got[n:n + 8]} against {ref[n:n + 8]}")
    if restored and same:
        print("conversation_restore_test: PASS")
        return 0
    print("conversation_restore_test: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
