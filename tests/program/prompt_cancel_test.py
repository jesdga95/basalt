#!/usr/bin/env python3
"""A cancelled slot retains completed prompt parts, without retaining an unread tail.

    prompt_cancel_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Uses synthetic in-vocabulary token ids and an explicit turn marker to put a root checkpoint before a long
private turn. STOP follows progress inside that turn. The retry must reuse the root, finish the unread tail,
and leave the other slot's unrelated conversation reusable. A batch admission's read (BGEN) stopped the same way keeps
its root in its slot as well, as a conversation the slot holds (#1572). Requires a GPU; no HTTP server is involved.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine


def generate(eng: Engine, slot: int, ids: list[int], cancel_after: int = -1, verb: str = "SGEN") -> tuple[int, list[str]]:
    eng.send(f"{verb} {slot} 1 temperature=0 {','.join(map(str, ids))}")
    reused = -1
    stopped = False
    while True:
        fields = eng.read().split()
        if fields[0] == "PP" and cancel_after >= 0 and not stopped:
            reached = int(fields[1])
            if cancel_after < reached < len(ids) - 1:
                eng.send("STOP")
                stopped = True
        elif fields[0] == "REUSED":
            reused = int(fields[1])
        elif fields[0] == "DONE":
            if cancel_after >= 0:
                if not stopped or fields[5] != "cancel" or not cancel_after < int(fields[14]) < len(ids):
                    raise RuntimeError(f"the request did not stop after its root and before the end: {fields}")
            if verb == "BGEN":   # a stopped admission ends here: BADM <slot> 0
                badm = eng.read().split()
                if badm[:3] != ["BADM", str(slot), "0"]:
                    raise RuntimeError(f"the stopped admission did not end in its slot: {badm}")
            return reused, fields


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine")
    parser.add_argument("model")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    root = 4096
    # 9 opens a turn; the first marker after the system part establishes the root.
    prompt = [5] * root + [9, 12] + [6] * 65536 + [9, 13, 5]
    sibling = [7] * 200 + [9, 13, 5]
    with tempfile.TemporaryDirectory(prefix="basalt_prompt_cancel_") as tmp:
        eng = Engine([args.engine, "--model", args.model, "--serve", "--max-running", "2", "--prompt-cache", "2",
                      "--turn-token", "9", "--prompt-cache-root", "2048",
                      "--max-context", str(len(prompt) + 4096), *extra], Path(tmp) / "engine.log")
        try:
            generate(eng, 0, sibling)
            generate(eng, 1, prompt, cancel_after=root)
            # An immediate retry resumes a completed part, never the partially read private turn.
            reused, _ = generate(eng, 1, prompt)
            if reused != root:
                raise RuntimeError(f"cancelled slot reused {reused} tokens; expected its {root}-token root")
            reused, _ = generate(eng, 1, prompt)
            if reused < len(prompt) - 1:
                raise RuntimeError(f"completed retry reused only {reused} of {len(prompt) - 1} tokens")
            reused, _ = generate(eng, 0, sibling)
            if reused < len(sibling) - 1:
                raise RuntimeError(f"the other slot lost its conversation: reused {reused} tokens")
            # a stopped batch admission's slot keeps its root too, not cells without a conversation
            other = [5] * root + [9, 12] + [8] * 65536 + [9, 13, 5]
            generate(eng, 1, other, cancel_after=root, verb="BGEN")
            reused, _ = generate(eng, 1, other)
            if reused != root:
                raise RuntimeError(f"the stopped admission's slot reused {reused} tokens; expected its {root}-token root")
        finally:
            eng.stop()
    print("prompt_cancel_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
