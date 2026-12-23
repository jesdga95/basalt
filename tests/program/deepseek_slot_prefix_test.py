#!/usr/bin/env python3
"""GPU regression for DeepSeek slot-to-slot prefix copies. Pass ENGINE MODEL.basalt [ENGINE ARGS...]."""
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine
from prompt_yield_test import solo


def fixture(name):
    path = Path(__file__).resolve().parents[2] / "data" / "bench" / "deepseek41" / (name + ".ids")
    return [int(t) for t in path.read_text().replace(",", " ").split()]


def admit(eng, slot, ids, active, btoks, max_new=16):
    eng.send(f"BGEN {slot} {max_new} temperature=0 " + ",".join(str(t) for t in ids))
    reused = None
    toks = []
    while True:
        f = eng.read().split()
        if f[0] == "REUSED":
            reused = int(f[1])
        elif f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "BT":
            btoks[int(f[1])].extend(int(x) for x in f[2:])
        elif f[0] == "BDONE":
            active.discard(int(f[1]))
        elif f[0] == "BADM":
            assert int(f[1]) == slot, f
            cont = int(f[2])
            btoks[slot] = toks
            if cont in (1, 2):
                active.add(slot)
            return reused, cont


def drain_batch(eng, active, toks):
    while active:
        f = eng.read().split()
        if f[0] == "BT":
            toks[int(f[1])].extend(int(x) for x in f[2:])
        elif f[0] == "BDONE":
            active.discard(int(f[1]))


def main():
    engine, model, *extra = sys.argv[1:]
    # Odd boundary: the partial compressor group must come from the checkpoint,
    # even when the source has already completed it with a different suffix.
    root = [t for t in fixture("prefill") if t != 9][:2049]
    first = root + [9, 12] + fixture("conv") + [9, 13, 5]
    second = root + [9, 12] + fixture("struct") + [9, 13, 5]
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "engine.log"
        eng = Engine([engine, "--model", model, "--serve", "--max-running", "2", "--prompt-cache", "4",
                      "--prompt-cache-root", "2048", "--conversation-cache-mib", "0",
                      "--turn-token", "9", "--max-context", "8192",
                      "--spec", "0", "--no-prompt-skip", "--diag-tier-frozen", "--reproducible", *extra], log)
        try:
            # Fresh greedy reference for `second` before any cross-slot copy.
            n, second_fresh = solo(eng, 0, second)
            assert n == 0 and second_fresh, (n, second_fresh)
            # Wipe slot 0, then fresh prefill `first` on slot 0.
            n, _ = solo(eng, 0, [8] + second[1:])
            assert n == 0, n
            n, reference = solo(eng, 0, first)
            assert n == 0 and reference, (n, reference)
            # Cross-slot copy slot 0 -> slot 1: next greedy tokens must match fresh prefill of `second`.
            n, other = solo(eng, 1, second)
            assert n == len(root) and other == second_fresh, (n, other, second_fresh)
            # Mutate the source slot (slot 0) completely, then verify destination (slot 1) owns its prefix independently.
            changed = [8] + first[1:]
            n, _ = solo(eng, 0, changed)
            assert n == 0, n
            n, after_src_mut = solo(eng, 1, second)
            assert n >= len(root) and after_src_mut == second_fresh, (n, after_src_mut, second_fresh)
            # Reverse cross-slot copy slot 1 -> slot 0: must match fresh prefill of `first`.
            n, copied = solo(eng, 0, first)
            assert n == len(root) and copied == reference, (n, copied, reference)
            # Concurrent active-slot BGEN: slot 0 stays active while slot 1 copies slot 0's checkpoint.
            n, _ = solo(eng, 1, changed)
            assert n == 0, n
            active, btoks = set(), {}
            n0, c0 = admit(eng, 0, first, active, btoks, max_new=16)
            assert n0 >= len(root) and c0 in (1, 2), (n0, c0)
            n1, c1 = admit(eng, 1, second, active, btoks, max_new=16)
            assert n1 == len(root) and c1 in (1, 2), (n1, c1)
            drain_batch(eng, active, btoks)
            assert len(btoks[0]) >= len(reference) > 0 and btoks[0][:len(reference)] == reference, (btoks[0], reference)
            assert len(btoks[1]) >= len(second_fresh) > 0 and btoks[1][:len(second_fresh)] == second_fresh, (btoks[1], second_fresh)
            text = log.read_text(errors="replace")
            assert "slot 0 gave back" in text and "slot 1 gave back" in text, text
        finally:
            eng.stop()
    print("DeepSeek prefix reuse (fresh-prefill parity, source mutation, reverse copy, concurrent BGEN) passed")


if __name__ == "__main__":
    main()
