#!/usr/bin/env python3
"""Do a model's adapters work: the same reply alone and in mixed company, and the same model in prompts and in decode?

    python3 tools/adapter_check.py ENGINE --model FILE.basalt --adapter NAME=FILE[,scale=S...] [--adapter ...]
                                   [--slots 4] [--tokens N] [--fixtures DIR] [-- ENGINE ARGS...]

One start of the engine with every adapter beside the plain model. At temperature 0, over the bench fixtures:
  alone   each prompt for the plain model and each adapter: how many of its replies are not the plain model's
  replay  with --slots 1, repeat requests in sequence, switching between the plain model and adapters
  mixed   with more slots, the same prompts --slots at a time, the plain model and the adapters side by side, then without the plain
          model: every reply must be the one alone
  prompt  each reply is read back as a prompt, cut near its end, and the 20 likeliest next tokens are compared with those the decode
          windows had there (total variation). The plain model's own figure is the scale: the two paths round differently
Exit 1 when a mixed reply differs, or an adapter's mean "prompt" figure is above 3 times the plain one plus 0.02 (not counted for
decode-only=1); 2 when the engine fails. With experts in RAM, hold their places still, or the plain model's replies differ too:
--diag-tier-frozen, or on Qwen4 --adapt-swaps 0 and an --expert-cache N that leaves the prompts their room.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch_identity import PROMPTS, Engine, fixture_ids, run_slots  # noqa: E402

CUTS = (7, 8, 9)   # tenths of a reply: a prompt long enough to read in chunks, where the model has windows for short ones


def request(name: str, ids: str) -> str:
    return f"adapter={name} {ids}" if name else ids


def likeliest(eng: Engine, name: str, ids: str, tokens: int) -> list[tuple[int, dict[int, float]]]:
    """Each token of a reply and the probabilities of the 20 likeliest at its row."""
    eng.send(f"GEN {tokens} logprobs=20 {request(name, ids)}")
    rows = []
    while True:
        f = eng.read().split()
        if f and f[0] == "P":
            top = (x.split(":") for x in f[3:])
            rows.append((int(f[1]), {int(t): math.exp(float(p)) for t, p in top}))
        elif f and f[0] == "ERR":
            raise RuntimeError(" ".join(f))
        elif f and f[0] == "DONE":
            return rows


def apart(a: dict[int, float], b: dict[int, float]) -> float:
    return sum(abs(a.get(t, 0.0) - b.get(t, 0.0)) for t in {*a, *b}) / 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", required=True, metavar="NAME=FILE[,...]")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--log", type=Path, default=Path("adapter_check.log"))
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    adapters = [x.split("=", 1) for x in a.adapter]
    # Single-slot models such as GLM reject --max-running even when set to one.
    slots = [] if a.slots == 1 else ["--max-running", str(a.slots)]
    cmd = [a.engine, "--model", a.model, "--serve", *slots, "--prompt-cache", "0", *extra]
    for name, spec in adapters:
        cmd += ["--adapter", f"{spec},name={name}"]
    names = ["", *(name for name, _ in adapters)]
    # decode-only: its prompts are read without it, so its "prompt" figure is apart by design
    decode_only = {n for n, spec in adapters if {"decode-only=1", "decode-only=true"} & set(spec.split(","))}
    prompts = {p: fixture_ids(a.fixtures, p) for p in PROMPTS}
    eng = Engine(cmd, a.log)

    def replies(group: list[tuple[str, str]]) -> dict[int, list[int]]:
        if a.slots == 1:
            n, p = group[0]
            return {0: [token for token, _ in likeliest(eng, n, prompts[p], a.tokens)]}
        return run_slots(eng, [(b, request(n, prompts[p])) for b, (n, p) in enumerate(group)], a.tokens)[0]

    differ = far = 0
    try:
        alone = {(n, p): replies([(n, p)])[0] for n in names for p in prompts}
        for n in names[1:]:
            print(f"alone   {n}: {sum(alone[n, p] != alone['', p] for p in PROMPTS)} of {len(PROMPTS)} replies are not the plain model's")
        # The server reads plain and adapted requests in separate windows: the adapters go round once more without the
        # plain model, so that adapted requests meet in one window at any --slots above 1
        for jobs in ([(n, p) for p in PROMPTS for n in names], [(n, p) for p in PROMPTS for n in names[1:]]):
            for i in range(0, len(jobs), a.slots):
                group = jobs[i:i + a.slots]
                got = replies(group)
                for b, (n, p) in enumerate(group):
                    same = got[b] == alone[n, p]
                    differ += not same
                    label = "replay" if a.slots == 1 else "mixed"
                    print(f"{label:<8}{n or '(plain)'} {p}: {'IDENTICAL' if same else 'DIFFERS'}")
        for n in names:
            tv = []
            for ids in prompts.values():
                rows = likeliest(eng, n, ids, a.tokens)
                for cut in (len(rows) * k // 10 for k in CUTS):
                    text = ",".join([ids, *(str(t) for t, _ in rows[:cut])])
                    tv.append(apart(rows[cut][1], likeliest(eng, n, text, 1)[0][1]))
            mean = sum(tv) / len(tv)
            if not n:
                limit = 3 * mean + 0.02
            bad = mean > limit and n not in decode_only
            far += bad
            print(f"prompt  {n or '(plain)'}: mean {mean:.4f}, largest {max(tv):.4f} over {len(tv)} cuts"
                  f"{'  FAR FROM THE PLAIN MODEL' if bad else ''}")
    except RuntimeError as e:
        print(f"{e} (see {a.log})", file=sys.stderr)
        return 2
    finally:
        eng.stop()
    return 1 if differ or far else 0


if __name__ == "__main__":
    sys.exit(main())
