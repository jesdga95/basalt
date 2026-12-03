#!/usr/bin/env python3
"""Where batch invariance ends for a model with experts in RAM: a conversation's cache grow evicting card copies.

    copy_eviction_test.py ENGINE MODEL.basalt [--long N] [--tokens T] [-- ENGINE ARGS...]

A model with an elastic spill (Inkling 2) computes a routed expert on the card when the card holds a copy of it and on the
CPU otherwise; the two round differently. A request's tokens are the same alone and batched while its decode finds every
expert it routes to on the card in both runs (docs/architecture/continuous.md, "Experts in RAM"). This test runs a short
request alone (`--serve` with two slots, `--prompt-cache 0`), then in a second engine again while another slot holds a conversation
of N tokens whose cache grow sends copies back to RAM, and reads each engine's decode lookups from its log at its end:

  1. alone, the request's decode must stay on the card (no CPU lookup), or the engine's placement cannot show the case;
  2. beside the long conversation, while every decode lookup still hits the card the request's tokens must be its tokens
     alone (a difference there is a bug);
  3. once lookups go to the CPU (copies the request routes to were evicted) the tokens are not guaranteed: the test says
     whether they changed and where, and passes.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from batch_stop_test import slot_flag

ROOT = Path(__file__).resolve().parents[2]
# each session's line at the engine's end: its decode windows' lookups (a batch window's on its leader) and the CPU's share
LOOKUPS = re.compile(r"experts: (\d+) decode lookups, [0-9.]+% on the card, (\d+) on the CPU")


def fixture_ids(name: str) -> list[int]:
    path = ROOT / "data" / "bench" / "inkling2" / f"{name}.ids"
    line = path.read_text().splitlines()[0]
    return [int(t) for t in line.split(",") if t.strip()]


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log_path = log_path
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {log_path})")
            if line.startswith("READY"):
                break

    def send(self, line: str) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self) -> str:
        assert self.p.stdout is not None
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited unexpectedly (see {self.log_path})")
        return line.rstrip("\n")

    def misses(self) -> tuple[int, int]:
        """Decode lookups and those the CPU served, over every session (read once the engine has ended)."""
        lookups = cpu = 0
        for m in LOOKUPS.finditer(self.log_path.read_text(errors="replace")):
            lookups += int(m.group(1))
            cpu += int(m.group(2))
        return lookups, cpu

    def stop(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def run_slots(eng: Engine, jobs: list[tuple[int, int, list[int]]]) -> dict[int, list[int]]:
    """Each (slot, max_new, ids) admitted in turn, then all run to their end; each slot's tokens."""
    toks: dict[int, list[int]] = {b: [] for b, _, _ in jobs}
    live: set[int] = set()

    def handle(line: str, admitting: int) -> int | None:
        f = line.split()
        if not f:
            return None
        if f[0] == "T" and admitting >= 0:
            toks[admitting].append(int(f[1]))
        elif f[0] == "BT":
            toks[int(f[1])].extend(int(x) for x in f[2:])
        elif f[0] == "BDONE":
            live.discard(int(f[1]))
        elif f[0] == "BADM":
            b = int(f[1])
            if f[2] != "0":
                live.add(b)
            return b
        elif f[0] == "ERR":
            raise RuntimeError(line)
        return None

    for b, max_new, ids in jobs:
        eng.send(f"BGEN {b} {max_new} {','.join(str(t) for t in ids)}")
        while handle(eng.read(), b) != b:
            pass
    while live:
        handle(eng.read(), -1)
    return toks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--long", type=int, default=900000, help="tokens of the conversation whose cache grow evicts copies")
    ap.add_argument("--tokens", type=int, default=256, help="tokens the short request generates")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    short = fixture_ids("conv")
    prose = fixture_ids("prose")
    long_ids: list[int] = []
    while len(long_ids) < args.long:
        long_ids.extend(prose)
    long_ids = long_ids[: args.long]

    def run(tag: str, jobs: list[tuple[int, int, list[int]]], tmp: Path) -> tuple[list[int], int, int]:
        eng = Engine([args.engine, "--model", args.model, "--serve", slot_flag(args.engine, args.model), "2",
                      "--prompt-cache", "0", *extra],
                     tmp / f"{tag}.log")
        try:
            toks = run_slots(eng, jobs)[0]
        except Exception:
            print((tmp / f"{tag}.log").read_text(errors="replace")[-4000:])
            raise
        finally:
            eng.stop()
        return (toks, *eng.misses())

    with tempfile.TemporaryDirectory(prefix="basalt_copy_eviction_") as tmp:
        alone, lookups0, cpu0 = run("alone", [(0, args.tokens, short)], Path(tmp))
        beside, lookups1, cpu1 = run("beside", [(1, 8, long_ids), (0, args.tokens, short)], Path(tmp))

    if lookups0 == 0:
        print("copy_eviction_test: the engine reported no decode lookups (no experts in RAM?): nothing to show")
        return 77
    if cpu0 > 0:
        print(f"copy_eviction_test: alone, {cpu0} of {lookups0} decode lookups already went to the CPU: lower the reserve")
        return 77
    same = alone == beside
    first = next((i for i, (a, b) in enumerate(zip(alone, beside)) if a != b), min(len(alone), len(beside)))
    cpu = cpu1
    if cpu == 0:
        if not same:
            print(f"FAIL: every decode lookup hit the card, yet the tokens beside the long conversation differ at {first}")
            return 1
        print(f"copy_eviction_test: no copy the request routes to was evicted ({args.long} tokens); tokens identical: PASS")
        return 0
    print(f"copy_eviction_test: beside the {args.long}-token conversation {cpu} of {lookups1} decode lookups went to "
          f"the CPU (copies evicted by its cache grow); tokens {'identical' if same else f'differ from token {first}'}: "
          "invariance is not guaranteed past this point. PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
