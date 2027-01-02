#!/usr/bin/env python3
"""GPU regression: DeepSeek secondary-slot prefill yields, resumes beside a reply, and rewinds safely.

    deepseek_prefill_admission_test.py ENGINE MODEL.basalt [ENGINE ARGS...]
"""
import argparse
from pathlib import Path
import tempfile

from batch_stop_test import Engine
from prompt_yield_test import solo


def resume_beside_short(eng, prompt, short, at):
    eng.send("BGEN 0 8 temperature=0 more=1 " + ",".join(map(str, short)))
    while True:
        f = eng.read().split()
        if f[0] == "REUSED":
            # Repeating a prompt without its previous reply restores the explicit turn-root checkpoint.
            assert int(f[1]) >= 200, f
        elif f[0] == "BADM":
            assert f[1] == "0" and f[2] in ("1", "2"), f
            break
    eng.send("BGEN 1 8 temperature=0 " + ",".join(map(str, prompt)))
    short_done = long_done = resumed = False
    tokens = []
    while not (short_done and long_done):
        f = eng.read().split()
        if f[0] == "RESUME":
            assert int(f[1]) == at, f
            resumed = True
        elif f[0] == "PP":
            assert int(f[1]) > at, f
        elif f[0] == "REUSED":
            assert int(f[1]) == at and short_done, (f, short_done)
        elif f[0] == "BT" and f[1] == "1":
            assert short_done
            tokens.extend(map(int, f[2:]))
        elif f[0] == "T":
            assert short_done
            tokens.append(int(f[1]))
        elif f[0] == "BDONE":
            if f[1] == "0":
                short_done = True
            else:
                long_done = True
        elif f[0] == "BADM" and f[1:] == ["1", "0"]:
            long_done = True
    assert resumed and tokens
    return tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--grid", type=int, choices=(4096, 8192), default=8192, help="expected solo admission grid size")
    ap.add_argument("--tokens", type=int, default=32773, help="tokens of the long prompt")
    ap.add_argument("--ask-at", type=int, default=8192,
                    help="the reported position that sends BYIELD: before the grid's first boundary, the read must stop there")
    args, extra = ap.parse_known_args()
    if args.tokens <= args.grid + 4096:
        ap.error("--tokens must leave the read a rest worth giving way for")
    if extra and extra[0] == "--":
        extra = extra[1:]
    prompt = [5] * 4096 + [9, 12] + [6] * (args.tokens - 4101) + [9, 13, 5]
    short = [10] * 200 + [9, 13, 5]
    with tempfile.TemporaryDirectory(prefix="deepseek_admission_") as tmp:
        log = Path(tmp) / "engine.log"
        eng = Engine([args.engine, "--model", args.model, "--serve", "--max-running", "2",
                      "--prompt-cache", "4", "--prompt-cache-root", "2048", "--turn-token", "9",
                      "--max-context", "40000", "--spec", "0", "--no-prompt-skip", *extra], log)
        try:
            solo(eng, 0, short)
            eng.send("BGEN 1 8 temperature=0 " + ",".join(map(str, prompt)))
            asked, at = False, -1
            while True:
                f = eng.read().split()
                if f[0] in ("PP", "PL") and int(f[1]) >= args.ask_at and not asked:
                    eng.send("BYIELD 1")
                    asked = True
                elif f[0] == "YIELDED":
                    assert f[1] == "1", f
                    at = int(f[2])
                elif f[0] in ("T", "BT"):
                    raise AssertionError("long admission answered before yielding")
                elif f[0] == "BADM":
                    assert f[1:] == ["1", "0"] and asked and 8192 <= at < len(prompt) - 1, (f, at)
                    assert at % args.grid == 0, at
                    assert args.ask_at >= args.grid or at == args.grid, at
                    break
            print(f"secondary admission yielded at {at}", flush=True)
            tokens = resume_beside_short(eng, prompt, short, at)
            reused, replay = solo(eng, 1, prompt)
            assert reused >= 4096 and replay == tokens, (reused, tokens, replay)
            reused, _ = solo(eng, 0, short)
            assert reused >= 200, reused
            print("concurrent short reply completed; long resume/replay preserved tokens and both slots", flush=True)

            # Same length and positions, different suffix: old lookahead must never supply the changed tokens' rows.
            changed = list(prompt)
            changed[-65:-33] = [7] * 32
            _, warm = solo(eng, 1, changed)
            _, cold = solo(eng, 0, changed)
            assert warm == cold, (warm, cold)
            print("same-length suffix rewind matches cold recompute", flush=True)
        except Exception:
            print(log.read_text(errors="replace")[-8000:], flush=True)
            raise
        finally:
            eng.stop()
    print("deepseek_prefill_admission_test: PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
