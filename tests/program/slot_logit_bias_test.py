#!/usr/bin/env python3
"""Each Qwen4 or Flash-Next slot draws with its request's logit bias, even across shared windows.

    slot_logit_bias_test.py ENGINE MODEL.basalt [ENGINE ARGS...]
"""
from pathlib import Path
import sys
import tempfile

from batch_spec_identity_test import Engine, run_slots


def check(eng: Engine, slots: int) -> None:
    assert {"slot_bias=1", f"batch_slots={slots}"} <= eng.info, eng.info
    prompt = "123,456,789"
    plain = f"temperature=0 {prompt}"
    first, = run_slots(eng, [(0, plain)], 1)[0]
    banned = f"temperature=0 logit_bias={first}:-100 {prompt}"
    other, = run_slots(eng, [(0, banned)], 1)[0]
    assert other != first, (first, other)
    assert run_slots(eng, [(0, plain)], 1)[0] == [first]
    if slots == 1:
        return

    # Keep both slots live through several windows. Reverse the biases on reuse, then clear just one.
    a, b = 123, 456
    greedy = f"temperature=0 logit_bias={a}:100,{b}:-100 {prompt}"
    sampled = f"temperature=0.7 top_k=20 seed=7 logit_bias={b}:100,{a}:-100 {prompt}"
    wide = f"temperature=0.7 top_k=0 seed=9 logit_bias={a}:100,{b}:-100 {prompt}"
    for left, right, x, y in ((greedy, sampled, a, b), (sampled, greedy, b, a), (wide, sampled, a, b)):
        picks = run_slots(eng, [(0, "more=1 " + left), (1, right)], 8)
        assert picks == {0: [x] * 8, 1: [y] * 8}, picks
    picks = run_slots(eng, [(0, "more=1 " + plain), (1, banned)], 4)
    assert picks[0][0] == first and picks[1][0] == other and first not in picks[1], picks


def main() -> None:
    engine, model, *extra = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="basalt_slot_bias_") as tmp:
        for slots in (1, 2):
            eng = Engine([engine, "--model", model, "--serve", "--max-running", str(slots),
                          "--kv", "int8", "--max-context", "8192", "--prompt-cache", "0", *extra],
                         Path(tmp) / "engine.log")
            try:
                check(eng, slots)
                print(f"slot_logit_bias_test: {slots} slot(s) PASS", flush=True)
            finally:
                eng.stop()


if __name__ == "__main__":
    main()
