#!/usr/bin/env python3
"""A conversation's next turn after a sleep gives the tokens it gave before it (`--serve`, the driver's checkpoint).

    sleep_wake_test.py ENGINE MODEL.basalt [--cycles N] [--fixtures DIR] [ENGINE ARGS...]

Each cycle runs a new conversation and its next turn (the reference), then puts the engine to sleep the way the server
does: SLEEP at once, while the disk tier still wants the conversation written, then the driver moves the process's GPU
state to host memory. The state stays there longer than the engine's idle second, so an engine that still worked on
the GPU by itself would call it then. The driver puts the state back, WAKE follows, and the same next turn must give
the reference's tokens at temperature 0. The conversation must be on disk by the time SLEEP answers, and the engine's
log must name no failed GPU call. Needs a GPU, a model pack and a driver with the process checkpoint (else skipped).

A card that does not hold every expert computes some on the CPU, which rounds differently, so the tokens follow the
expert cache's contents: give such a model a cache that keeps them (`--expert-cache N --adapt-swaps 0`).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.engine import suspend  # noqa: E402  (the server's own lock, checkpoint, restore and unlock)

TOKENS = 48
ASLEEP_S = 3.0          # the engine's idle work starts a second after its last command
SKIPPED = 77
BAD_LOG = re.compile(r"launch failure|not written to disk|could not be registered again|could not be captured")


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
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                  bufsize=1)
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

    def vram(self, command: str) -> str:
        """SLEEP or WAKE: its VRAM line."""
        self.send(command)
        while True:
            line = self.read()
            if line.startswith("VRAM "):
                return line

    def stop(self) -> int | None:
        try:
            self.send("QUIT")
            return self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
            return None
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


def stored_bytes(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--fixtures", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not suspend.available():
        print("sleep_wake_test: SKIP (the driver cannot suspend a process here)")
        return SKIPPED
    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    names = ["conv", "prose", "struct"]
    question = fixture(fixtures, "struct")[:40]
    ok = True

    with tempfile.TemporaryDirectory(prefix="basalt_sleep_wake_") as tmp:
        store, log_path = Path(tmp) / "conversations", Path(tmp) / "engine.log"
        store.mkdir()
        # the context is above the cells a slot backs at start: an expert cache is then in segments, as its SLEEP needs
        eng = Engine([args.engine, "--model", args.model, "--serve", "--max-running", "2", "--prompt-cache", "4",
                      "--max-context", "16384", "--conversation-cache-dir", str(store),
                      "--conversation-cache-disk-mib", "4096", "--conversation-cache-disk-min-tokens", "0", *extra],
                     log_path)
        status = None
        try:
            for cycle in range(args.cycles):
                # a prompt of its own per cycle: a new conversation, so the disk tier wants it written at each sleep
                name = names[cycle % len(names)]
                a = fixture(fixtures, name)[:300]
                a = a[:len(a) - cycle // len(names)]
                reply, _ = turn(eng, a)
                follow = a + reply + question
                ref, _ = turn(eng, follow)
                before = stored_bytes(store)
                eng.vram("SLEEP")
                written = stored_bytes(store) - before
                why = suspend.suspend(eng.p.pid)
                if why is not None:
                    raise RuntimeError(why)
                time.sleep(ASLEEP_S)
                why = suspend.resume(eng.p.pid)
                if why is not None:
                    eng.p.kill()   # without its GPU state it cannot run a QUIT
                    raise RuntimeError(why)
                eng.vram("WAKE")
                got, reused = turn(eng, follow)
                same = got == ref
                print(f"cycle {cycle + 1} ({name}): {written} bytes written to disk before the sleep, next turn reused "
                      f"{reused} of {len(follow)} tokens, tokens {'match' if same else 'DIFFER'}")
                if not same:
                    n = next((i for i, (x, y) in enumerate(zip(got, ref)) if x != y), min(len(got), len(ref)))
                    print(f"  first difference at token {n}: {got[n:n + 8]} against {ref[n:n + 8]}")
                ok = ok and same and written > 0
        except RuntimeError as e:
            print(f"sleep_wake_test: {e}")
            ok = False
        finally:
            status = eng.stop()
        bad = [line.rstrip() for line in log_path.read_text(errors="replace").splitlines() if BAD_LOG.search(line)]
        for line in bad:
            print(f"  engine log: {line}")
        if status != 0:
            print(f"sleep_wake_test: the engine did not exit cleanly (status {status})")
    if ok and not bad and status == 0:
        print("sleep_wake_test: PASS")
        return 0
    print("sleep_wake_test: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
