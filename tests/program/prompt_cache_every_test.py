#!/usr/bin/env python3
"""Checkpoints inside a long message (`--prompt-cache-every`) against fresh reads (`--serve`).

    prompt_cache_every_test.py ENGINE MODEL.basalt [--every N] [--blocks N] [ENGINE ARGS...]

One document is sent with a question, again unchanged, with another question, with a line added at 70 %, then as it
was first, and last an unrelated prompt; then a document as the system prompt, with a line added, and that again with
another user turn, which must resume at the new system prompt's end. Three engines answer the same list under greedy decoding: every prompt read
from its start with the same stops (`fresh`: unrelated prompts in between leave nothing to resume), reuse without these
checkpoints (`--prompt-cache-every 0`), and with them. Checks what each request resumed from, that it never lies past
the first changed token, and that every reply and its log probabilities are the fresh read's. Both read in the same
chunks: a read cut elsewhere rounds differently, with or without a cache.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from os.path import commonprefix
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from greedy_identity import model_arch  # noqa: E402


def document(blocks: int) -> list[str]:
    return [f"Entry {i + 1}: crate {i * 17 + 3} went to shelf {i % 29} in hall {i % 7}, was weighed at "
            f"{(i * 37) % 911} kilograms and signed off on day {i % 365 + 1} of the year.\n" for i in range(blocks)]


def chat(arch: str | None, system: str, user: str) -> str:
    if arch == "museglimmer":
        return (f"<|begin_of_text|><|start|>system<|message|>{system}<|eot|>"
                f"<|start|>user<|message|>{user}<|eot|><|start|>assistant to=user<|message|>")
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        while True:
            raw = self.p.stdout.readline()
            if not raw:
                raise RuntimeError(f"engine exited before READY:\n{log_path.read_text()[-2000:]}")
            if raw.startswith(b"READY"):
                break

    def run(self, text: str, max_new: int) -> dict:
        body = text.encode("utf-8")
        start = time.monotonic()
        self.p.stdin.write(f"GENT {max_new} temperature=0 logprobs=5 {len(body)}\n".encode() + body)
        self.p.stdin.flush()
        out = {"n": 0, "reused": 0, "toks": [], "lps": [], "first_s": 0.0}
        while True:
            raw = self.p.stdout.readline()
            if not raw:
                raise RuntimeError("engine exited unexpectedly")
            f = raw.decode("utf-8", errors="replace").split()
            if not f:
                continue
            if f[0] == "ERR":
                raise RuntimeError(" ".join(f))
            if f[0] == "PT":
                out["n"] = int(f[1])
            elif f[0] == "REUSED":
                out["reused"] = int(f[1])
            elif f[0] == "P":
                out["lps"].append(f[1:])
            elif f[0] == "T" and len(f) >= 2:
                if not out["toks"]:
                    out["first_s"] = time.monotonic() - start
                out["toks"].append(int(f[1]))
            elif f[0] == "DONE":
                return out

    def stop(self) -> None:
        try:
            self.p.stdin.write(b"QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--every", type=int, default=2048, help="tokens between the checkpoints (a multiple of the prefill "
                    "chunk where experts are streamed)")
    ap.add_argument("--blocks", type=int, default=400, help="entries in the document (about 40 tokens each)")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--max-context", type=int, default=32768)
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    arch = model_arch(args.model)
    doc = document(args.blocks)
    cut = int(len(doc) * 0.7)
    added = doc[:cut] + ["Entry 0: the blue crate was returned unopened.\n"] + doc[cut:]
    first = "\nIn one sentence, which hall did crate 3 go to?\nAnswer:"
    other = "\nIn one sentence, how heavy was crate 20?\nAnswer:"
    prompts = [("cold", "".join(doc) + first), ("same", "".join(doc) + first), ("other ending", "".join(doc) + other),
               ("line at 70 %", "".join(added) + first), ("first version", "".join(doc) + first),
               ("one-off", "".join(document(2 * args.blocks)[args.blocks:]) + first),
               ("system", chat(arch, "".join(doc), "Hello.")), ("system edited", chat(arch, "".join(added), "Hello.")),
               ("system again", chat(arch, "".join(added), "Which hall did crate 3 go to?"))]
    modes = [("fresh", ["--prompt-cache-every", str(args.every)]), ("off", ["--prompt-cache-every", "0"]),
             ("on", ["--prompt-cache-every", str(args.every)])]

    res: dict[str, list[dict]] = {}
    shared: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="basalt_cache_every_") as tmp:
        for mode, flags in modes:
            eng = Engine([args.engine, "--model", args.model, "--serve", "--max-context", str(args.max_context),
                          *flags, *extra], Path(tmp) / f"{mode}.log")
            try:
                eng.run("Warm up.", 2)
                res[mode] = []
                for i, (_, text) in enumerate(prompts):
                    if mode == "fresh":
                        eng.run(f"Unrelated {i}.", 1)
                        eng.run(f"{i} shares nothing with it.", 1)
                    res[mode].append(eng.run(text, args.max_new))
                if mode == "fresh":   # the tokens a changed prompt shares with the one read before it
                    texts = dict(prompts)
                    for name, before in (("other ending", "same"), ("line at 70 %", "cold"), ("system edited", "system")):
                        shared[name] = eng.run(commonprefix([texts[name], texts[before]]), 1)["n"] - 1
            finally:
                eng.stop()

    bad: list[str] = []
    n = res["on"][0]["n"]
    if n < 6 * args.every:
        bad.append(f"the document has {n} tokens, the test needs {6 * args.every}: raise --blocks")
    # where each prompt leaves what was read before it: the question's start, the added line's, neither
    tail = 64                                                # more than either question has
    for i, (name, _) in enumerate(prompts):
        fresh, off, on = (res[m][i] for m in ("fresh", "off", "on"))
        print(f"[{name:13s}] {on['n']:6d} tokens, reused off {off['reused']:6d} on {on['reused']:6d}, first token "
              f"{fresh['first_s']:.3f} / {off['first_s']:.3f} / {on['first_s']:.3f} s (fresh / off / on)")
        if not on["toks"] or len(on["lps"]) != len(on["toks"]):
            bad.append(f"{name}: {len(on['toks'])} tokens with {len(on['lps'])} log probabilities")
        if fresh["reused"] > tail:
            bad.append(f"{name}: the fresh read reused {fresh['reused']}")
        if on["toks"] != fresh["toks"]:
            m = next((k for k, (a, b) in enumerate(zip(on["toks"], fresh["toks"])) if a != b), "end")
            bad.append(f"{name}: the reply leaves the fresh read's at token {m}")
        elif on["lps"] != fresh["lps"]:
            bad.append(f"{name}: the same reply as the fresh read's, with other log probabilities")
        if name in ("cold", "one-off") and on["reused"] > tail:
            bad.append(f"{name}: reused {on['reused']} of a prompt that was never read")
        if name == "same" and on["reused"] < n - tail:
            bad.append(f"{name}: reused only {on['reused']} of {n}")
        if name in shared:   # the deepest stop the two share
            want = shared[name] // args.every * args.every
            if on["reused"] != want:
                bad.append(f"{name}: reused {on['reused']}, the shared {shared[name]} tokens hold a stop at {want}")
            if off["reused"] > tail:
                bad.append(f"{name}: reused {off['reused']} with the checkpoints off")
        if name == "first version" and on["reused"] < shared["line at 70 %"] // args.every * args.every:
            bad.append(f"{name}: reused only {on['reused']}")
        if name == "system again" and min(on["reused"], off["reused"]) < on["n"] - tail:
            bad.append(f"{name}: reused {on['reused']} of {on['n']} ({off['reused']} off): the edited system prompt left no root")
    for why in bad:
        print(f"FAIL: {why}", file=sys.stderr)
    if not bad:
        print("prompt_cache_every_test: PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
