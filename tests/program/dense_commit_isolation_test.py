#!/usr/bin/env python3
"""Check that a dense GDN conversation can resume after another slot wrote windows.

    dense_commit_isolation_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Run a two-turn conversation twice alone and once with a different slot's decode
between its turns. The first and resumed tokens must match the alone controls.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from batch_spec_identity_test import Engine, default_fixtures, fixture_ids, run_slots


class ReuseEngine(Engine):
    reused = 0

    def read(self) -> str:
        line = super().read()
        if line.startswith("REUSED "):
            self.reused = int(line.split()[1])
        return line


def two_turns(args, extra, root: Path, name: str, beside: bool) -> tuple[list[int], list[int]]:
    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    prompt = fixture_ids(fixtures, "conv")
    neighbour = fixture_ids(fixtures, "prose")
    eng = ReuseEngine(
        [args.engine, "--model", args.model, "--serve", "--max-running", "2", "--prompt-cache", "1",
         "--temperature", "0", "--spec", "8", *extra], root / f"{name}.log",
    )
    try:
        first = run_slots(eng, [(0, prompt)], 41)[0]
        if beside:
            # Slot 0 is idle. Slot 1 now overwrites the model's shared window scratch.
            run_slots(eng, [(1, neighbour)], 128)
        continued = ",".join([prompt, *map(str, first), fixture_ids(fixtures, "struct")])
        eng.reused = 0
        second = run_slots(eng, [(0, continued)], 128)[0]
        if eng.reused <= len(prompt.split(",")):
            raise RuntimeError(f"{name}: the continuation did not reuse its first-turn tokens ({eng.reused} reused)")
        return first, second
    finally:
        eng.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("--fixtures", default="")
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    with tempfile.TemporaryDirectory(prefix="basalt_dense_commit_") as directory:
        root = Path(directory)
        alone = two_turns(args, extra, root, "alone", False)
        repeated = two_turns(args, extra, root, "repeat", False)
        beside = two_turns(args, extra, root, "beside", True)
        if repeated != alone:
            print("dense_commit_isolation_test: FAIL (alone control differs)")
            return 1
        if beside != alone:
            print("dense_commit_isolation_test: FAIL (other slot changed the conversation)")
            return 1
        print("dense_commit_isolation_test: PASS (first and resumed tokens identical)")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
