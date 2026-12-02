#!/usr/bin/env python3
"""A solo Inkling prefill yields its own slot, preserves committed rows, and lets a short request finish.

    prompt_yield_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

--image also tests a yield at the end of a projected image block, then a second yield during admission.
Requires a GPU. Exercises both slot zero and a secondary slot through the native protocol, without HTTP.
The short admission may defer its first token or send it at admission: its BDONE must precede the long read's REUSED.
"""
from __future__ import annotations

import argparse
import struct
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine, slot_flag


def send(eng: Engine, kind: str, slot: int, ids: list[int], more: bool = False, image: Path | None = None,
         yield_now: bool = False) -> None:
    verb = kind + ("I" if image else "")
    keys = " more=1" if more else ""
    payload = f" {image}" if image else ""
    line = f"{verb} {slot} 8 temperature=0{keys}{payload} " + ",".join(map(str, ids))
    eng.send(line + (f"\nBYIELD {slot}" if yield_now else ""))


def solo(eng: Engine, slot: int, ids: list[int], image: Path | None = None) -> tuple[int, list[int]]:
    send(eng, "SGEN", slot, ids, image=image)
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


def park(eng: Engine, slot: int, ids: list[int], image: Path | None = None, image_end: int = 0,
         resumed_at: int = 0) -> int:
    send(eng, "BGEN" if resumed_at else "SGEN", slot, ids, image=image, yield_now=image is not None)
    asked, yielded, resume = image is not None, -1, -1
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
            minimum = resumed_at + 1 if resumed_at else 12288
            boundary = yielded == image_end if image_end else minimum <= yielded < len(ids) - 1
            if resume != resumed_at or not asked or not boundary or f[5] != "cancel":
                raise RuntimeError(f"the cold prompt did not give way: resume={resume}, yielded={yielded}, {f}")
            if int(f[14]) != yielded - resumed_at:
                raise RuntimeError(f"the committed position differs from its reported read count: {yielded}, {f}")
            if not resumed_at:
                return yielded
        elif f[0] == "BADM" and resumed_at:
            if f[1:] != [str(slot), "0"] or yielded <= resumed_at:
                raise RuntimeError(f"the yielding admission did not release its turn: {f}")
            return yielded


def resume_beside_short(eng: Engine, slot: int, ids: list[int], short: list[int], at: int,
                        image: Path | None = None) -> list[int]:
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
    send(eng, "BGEN", slot, ids, image=image)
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
    parser.add_argument("--image", action="store_true")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    with tempfile.TemporaryDirectory(prefix="basalt_prompt_yield_") as tmp:
        image_token, image_start, image_end = 200054, 32, 288
        image = changed_image = None
        if args.image:
            # Projected rows are the native protocol input. Inkling 2 Mini's embedding width is 2304.
            image = Path(tmp) / "image.sve"
            changed_image = Path(tmp) / "changed.sve"
            header = struct.pack("<5i", 0x31455653, image_end - image_start, 16, 16, 2304)
            for path, scale in ((image, 0.001), (changed_image, -0.001)):
                row = struct.pack("<2304f", *(scale * (i % 23 - 11) for i in range(2304)))
                path.write_bytes(header + row * (image_end - image_start))
            extra = ["--vision-external", "--image-pad-id", str(image_token), "--prompt-cache-root", "0", *extra]
        eng = Engine([args.engine, "--model", args.model, "--serve", slot_flag(args.engine, args.model), "2", "--prompt-cache", "2",
                      "--turn-token", "9", "--prompt-cache-root", "2048", "--max-context", "80000", *extra],
                     Path(tmp) / "engine.log")
        try:
            for slot in (0, 1):
                prompt = [5 + 2 * slot] * 4096 + [9, 12] + [6 + 2 * slot] * 65536 + [9, 13, 5]
                if image:
                    prompt[image_start:image_end] = [image_token] * (image_end - image_start)
                short = [10 + slot] * 200 + [9, 13, 5]
                solo(eng, 1 - slot, short)
                at = park(eng, slot, prompt, image, image_end if image else 0)
                if image:
                    at = park(eng, slot, prompt, image, resumed_at=at)
                tokens = resume_beside_short(eng, slot, prompt, short, at, image)
                reused, replay = solo(eng, slot, prompt, image)
                if reused < len(prompt) - 1 or replay != tokens:
                    raise RuntimeError(f"slot {slot}: completed replay lost its prefix or greedy answer: {reused}, {tokens}, {replay}")
                if image:
                    amended = list(prompt)
                    amended[image_end] = 25
                    reused, _ = solo(eng, slot, amended, image)
                    if reused != image_end:
                        raise RuntimeError(f"slot {slot}: the image checkpoint was lost on a suffix edit: {reused}")
                    reused, _ = solo(eng, slot, amended, changed_image)
                    if reused > image_start:
                        raise RuntimeError(f"slot {slot}: different image rows matched the old checkpoint: {reused}")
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
