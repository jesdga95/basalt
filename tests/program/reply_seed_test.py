#!/usr/bin/env python3
"""A seeded reply that continues in a new run draws what one run draws (`--serve` with two slots, `--prompt-cache 1`).

    reply_seed_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

The server writes one reply in several engine runs: a lone request moves into a batch slot when another arrives and
back to the solo path when it is alone again, each run naming the held prompt and the reply so far after it
(`#<handle>+<ids>`). After a thinking budget the next pass holds the reply so far in its prompt and says where the reply
began (`reply=N`). A seeded draw is Philox on (seed, draw index), so each run must count on from the reply's first token.

The test samples a reply in one run, then continues it from its middle in a solo run, in a batch slot, and as a pass
whose held prompt already holds part of the reply, and checks each continuation against the rest of the one-run reply.
A greedy reply is the control: it makes no draws, so it must match in every case.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine, default_fixtures, slot_flag

N, CUT = 48, 24


def hold(eng: Engine, ids: list[int]) -> int:
    eng.send("PROMPTI " + ",".join(map(str, ids)))
    while True:
        f = eng.read().split()
        if f[0] == "PROMPT":
            return int(f[1])


def solo(eng: Engine, keys: str, ref: str, max_new: int) -> list[int]:
    eng.send(f"GEN {max_new}{keys} {ref}")
    toks: list[int] = []
    while True:
        f = eng.read().split()
        if f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "DONE":
            return toks


def slot(eng: Engine, keys: str, ref: str, max_new: int) -> list[int]:
    eng.send(f"BGEN 0 {max_new}{keys} {ref}")
    toks: list[int] = []
    while True:
        f = eng.read().split()
        if f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "BT":
            toks.extend(int(x) for x in f[2:])
        elif f[0] == "BADM" and f[2] == "0":
            return toks
        elif f[0] == "BDONE":
            return toks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    prompt = [int(t) for t in (fixtures / "conv.ids").read_text().splitlines()[0].split(",") if t.strip()][:200]
    n = len(prompt)

    failures = 0
    with tempfile.TemporaryDirectory(prefix="basalt_reply_seed_") as tmp:
        eng = Engine([args.engine, "--model", args.model, "--serve", slot_flag(args.engine, args.model), "2",
                      "--prompt-cache", "1", "--max-context", "4096", *extra], Path(tmp) / "engine.log")
        try:
            h = hold(eng, prompt)
            for name, keys in (("greedy", ""), ("seeded", " temperature=1.0 seed=7")):
                whole = solo(eng, keys, f"#{h}", N)
                if len(whole) != N:
                    raise RuntimeError(f"{name}: the one-run reply stopped after {len(whole)} of {N} tokens")
                cont = ",".join(map(str, whole[:CUT]))
                h2 = hold(eng, prompt + whole[:CUT // 2])
                cases = (("solo run", solo(eng, keys, f"#{h}+{cont}", N - CUT)),
                         ("batch slot", slot(eng, keys, f"#{h}+{cont}", N - CUT)),
                         ("pass after a held reply", solo(eng, f"{keys} reply={n}",
                                                          f"#{h2}+" + ",".join(map(str, whole[CUT // 2:CUT])), N - CUT)))
                eng.send(f"PFREE {h2}")
                for case, got in cases:
                    ok = got == whole[CUT:]
                    k = next((i for i, (a, b) in enumerate(zip(got, whole[CUT:])) if a != b), min(len(got), N - CUT))
                    print(f"{name}, {case}: continuation matches the one-run reply "
                          f"{'in all' if ok else f'up to token {CUT + k} of'} {N} tokens: {'ok' if ok else 'FAIL'}")
                    failures += not ok
        finally:
            eng.stop()
    if failures:
        print(f"reply_seed_test: {failures} continuations drew other tokens")
        return 1
    print("reply_seed_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
