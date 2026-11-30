#!/usr/bin/env python3
"""A solo Inkling text prefill yields its own slot, preserves committed rows, and lets a short request finish.

    prompt_yield_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Requires a GPU. Exercises both slot zero and a secondary slot through the native protocol, without HTTP.
The short admission may defer its first token or send it at admission: its BDONE must precede the long read's REUSED.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine


def send(eng: Engine, kind: str, slot: int, ids: list[int], more: bool = False) -> None:
    eng.send(f"{kind} {slot} 8 temperature=0" + (" more=1" if more else "") + " " + ",".join(map(str, ids)))


def solo(eng: Engine, slot: int, ids: list[int]) -> tuple[int, list[int]]:
    send(eng, "SGEN", slot, ids)
    reused, tokens = -1, []
    while True:
        f = eng.read().split()
        if f[0] == "REUSED":
            reused = int(f[1])
        elif f[0] == "T":
            tokens.append(int(f[1]))
        elif f[0] == "DONE":
            if f[5] == "cancel":
                raise RuntimeError(f"the solo request was cancelled: {f}")
            return reused, tokens


def park(eng: Engine, slot: int, ids: list[int]) -> int:
    send(eng, "SGEN", slot, ids)
    asked, yielded, resume = False, -1, -1
    while True:
        f = eng.read().split()
        if f[0] == "RESUME":
            resume = int(f[1])
        elif f[0] == "PP" and int(f[1]) >= 12288 and not asked:
            eng.send(f"BYIELD {slot}")
            asked = True
        elif f[0] == "YIELDED":
            if int(f[1]) != slot:
                raise RuntimeError(f"the prompt was parked in the wrong slot: {f}")
            yielded = int(f[2])
            print(" ".join(f), flush=True)
        elif f[0] == "T":
            raise RuntimeError("the long prompt produced a token before giving way")
        elif f[0] == "DONE":
            if resume != 0 or not asked or not 12288 <= yielded < len(ids) - 1 or f[5] != "cancel":
                raise RuntimeError(f"the cold prompt did not give way: resume={resume}, yielded={yielded}, {f}")
            if int(f[14]) != yielded:
                raise RuntimeError(f"the committed position differs from its reported read count: {yielded}, {f}")
            return yielded


def resume_beside_short(eng: Engine, slot: int, ids: list[int], short: list[int], at: int) -> list[int]:
    other = 1 - slot
    send(eng, "BGEN", other, short, more=True)
    while True:
        f = eng.read().split()
        if f[0] == "REUSED" and int(f[1]) < len(short) - 1:
            raise RuntimeError(f"the warmed short request lost its prefix: {f}")
        if f[0] == "BADM":
            if f[1] != str(other) or f[2] not in ("1", "2"):
                raise RuntimeError(f"the short admission did not continue in its slot: {f}")
            print(" ".join(f), flush=True)
            break
    send(eng, "BGEN", slot, ids)
    short_done, long_done, resumed = False, False, False
    tokens = []
    while not (short_done and long_done):
        f = eng.read().split()
        if f[0] == "RESUME":
            if int(f[1]) != at:
                raise RuntimeError(f"the long read did not continue at its committed boundary: {f}, expected {at}")
            resumed = True
        elif f[0] == "PP" and int(f[1]) <= at:
            raise RuntimeError(f"the long prompt re-read committed positions: {f}, boundary {at}")
        elif f[0] == "REUSED":
            if int(f[1]) != at or not short_done:
                raise RuntimeError(f"the long prefill finished before the short reply: {f}, short_done={short_done}")
        elif f[0] == "BT" and int(f[1]) == slot:
            if not short_done:
                raise RuntimeError("the long reply started before the short reply finished")
            tokens.extend(map(int, f[2:]))
        elif f[0] == "T":
            if not short_done:
                raise RuntimeError("the long reply started before the short reply finished")
            tokens.append(int(f[1]))
        elif f[0] == "BDONE":
            if int(f[1]) == other:
                short_done = True
            else:
                long_done = True
            print(" ".join(f), flush=True)
        elif f[0] == "BADM" and f[1:] == [str(slot), "0"]:
            long_done = True
    if not resumed or not tokens:
        raise RuntimeError("the long request never resumed and answered")
    return tokens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine")
    parser.add_argument("model")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    with tempfile.TemporaryDirectory(prefix="basalt_prompt_yield_") as tmp:
        eng = Engine([args.engine, "--model", args.model, "--serve", "--batch", "2", "--prompt-cache", "2",
                      "--turn-token", "9", "--prompt-cache-root", "2048", "--max-context", "80000", *extra],
                     Path(tmp) / "engine.log")
        try:
            for slot in (0, 1):
                prompt = [5 + 2 * slot] * 4096 + [9, 12] + [6 + 2 * slot] * 65536 + [9, 13, 5]
                short = [10 + slot] * 200 + [9, 13, 5]
                solo(eng, 1 - slot, short)
                at = park(eng, slot, prompt)
                tokens = resume_beside_short(eng, slot, prompt, short, at)
                reused, replay = solo(eng, slot, prompt)
                if reused < len(prompt) - 1 or replay != tokens:
                    raise RuntimeError(f"slot {slot}: completed replay lost its prefix or greedy answer: {reused}, {tokens}, {replay}")
                reused, _ = solo(eng, 1 - slot, short)
                if reused < len(short) - 1:
                    raise RuntimeError(f"slot {slot}: the other slot lost its short conversation: {reused}")
                print(f"slot {slot}: paused and resumed at {at}; short finished before long prefill; replay reused {len(prompt) - 1}",
                      flush=True)
        finally:
            eng.stop()
    print("prompt_yield_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
