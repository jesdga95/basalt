#!/usr/bin/env python3
"""A folded prompt tail's first token under penalties matches a control that does not fold.

    tail_fold_penalty_test.py ENGINE MODEL.basalt [ENGINE ARGS...]

Each prompt is a user turn, then the reply header of the model's `conv` fixture (or a short piece of it), then
repeated words. Its tail, counted from the last turn marker, is 2 to 16 tokens. Each prompt runs alone (GEN 1),
greedy, one token, with and without strong repetition and frequency penalties, on the default engine and on a
`--prompt-cache 0` control. A run's last PP line must stop at the last turn marker on the default engine (the turn
checkpoint) and at the end of the prompt on the control. Only prompts whose control penalised token differs from its
unpenalised token are judged (at least 10). On the default engine none may give the control's unpenalised token, and
at least 75% must equal the control's penalised token.
"""
from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from pathlib import Path

from batch_spec_identity_test import Engine, default_fixtures, fixture_ids

PEN_KEYS = " penalty_repeat=1.6 penalty_freq=1.0 penalty_last_n=64"
PROMPTS = 60
SPECIAL_FROM = 248000   # ids from here on are markup, not text


def build_prompts(conv: list[int]) -> list[list[int]]:
    last = max(i for i, t in enumerate(conv) if t == conv[0])
    header = conv[last:]                                    # the reply header, from the last marker to the end
    user_open = conv[: conv.index(198) + 1]                 # marker, role, newline
    body = conv[len(user_open):last]
    cut = next(i for i, t in enumerate(body) if t >= SPECIAL_FROM)
    text, user_close = body[:cut], body[cut:]               # user text, then the end of the turn
    common = [t for t, _ in Counter(t for t in conv if t < SPECIAL_FROM).most_common(12)]
    out = []
    for i in range(PROMPTS):
        start, size = (i * 37) % len(text), 3 + (i * 7) % 18
        user = (text + text)[start:start + size]
        if i % 3:
            tail = list(header)                             # the fixture's own header
            words = (i * 5) % 10                            # 7 to 16 tokens
        else:
            tail = header[: 2 + (i // 3) % 4]               # a shorter piece: 2 to 5 tokens
            words = (i * 5) % (17 - len(tail))              # at most 16 in all
        tail += [common[(i * 3 + j) % len(common)] for j in range(words)]
        out.append([*user_open, *user, *user_close, *tail])
    return out


def generate(eng: Engine, ids: list[int], keys: str) -> tuple[int, int]:
    """One solo request. Returns the token and the read count of the last PP line."""
    eng.send(f"GEN 1{keys} {','.join(map(str, ids))}")
    toks, read = [], None
    while True:
        line = eng.read()
        f = line.split()
        if not f:
            continue
        if f[0] == "ERR":
            raise RuntimeError(line)
        if f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "PP":
            read = int(f[1])
        elif f[0] == "DONE":
            break
    if len(toks) != 1:
        raise RuntimeError(f"expected one token, got {len(toks)}")
    if read is None:
        raise RuntimeError("no PP line")
    return toks[0], read


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--fixtures", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    fixtures = Path(args.fixtures) if args.fixtures else default_fixtures(args.model)
    conv = [int(x) for x in fixture_ids(fixtures, "conv").split(",")]
    prompts = build_prompts(conv)
    marker = [max(i for i, t in enumerate(p) if t == conv[0]) for p in prompts]
    base = [args.engine, "--model", args.model, "--serve", "--temperature", "0", *extra]

    def check(name: str, eng: Engine, i: int, ids: list[int], keys: str, want: int) -> int:
        tok, read = generate(eng, ids, keys)
        if read != want:
            print(f"prompt {i}: {name} last PP reads {read}, expected {want}")
            raise SystemExit("tail_fold_penalty_test: FAIL (the fold assertion: the tail is not read to its checkpoint)")
        return tok

    with tempfile.TemporaryDirectory(prefix="basalt_tail_fold_") as directory:
        root = Path(directory)
        # The default engine's cache would serve an identical prompt again, so only its penalised run is taken.
        dflt = Engine(base, root / "default.log")
        try:
            new_pen = [check("default", dflt, i, p, PEN_KEYS, marker[i]) for i, p in enumerate(prompts)]
        finally:
            dflt.stop()
        ctl = Engine([*base, "--prompt-cache", "0"], root / "control.log")
        try:
            ctl_pen, ctl_nopen = [], []
            for i, p in enumerate(prompts):
                ctl_pen.append(check("control", ctl, i, p, PEN_KEYS, len(p) - 1))
                ctl_nopen.append(check("control", ctl, i, p, "", len(p) - 1))
        finally:
            ctl.stop()

    judged = [i for i in range(PROMPTS) if ctl_pen[i] != ctl_nopen[i]]
    equal = sum(new_pen[i] == ctl_pen[i] for i in judged)
    unpenalised = sum(new_pen[i] == ctl_nopen[i] for i in judged)
    print(f"prompts {PROMPTS}, judged {len(judged)} (control penalised first token differs from its unpenalised one)")
    print(f"default penalised equals control penalised: {equal} of {len(judged)}")
    print(f"default penalised equals control unpenalised: {unpenalised} of {len(judged)}")

    if len(judged) < 10:
        print("tail_fold_penalty_test: FAIL (inconclusive: fewer than 10 judged prompts)")
        return 1
    if unpenalised:
        print("tail_fold_penalty_test: FAIL (a folded tail gives the unpenalised token)")
        return 1
    if 4 * equal < 3 * len(judged):
        print("tail_fold_penalty_test: FAIL (fewer than 75% equal the control)")
        return 1
    print("tail_fold_penalty_test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
