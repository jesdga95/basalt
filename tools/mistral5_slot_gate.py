"""One long start shared by several slots of a running Mistral 5 server, greedy: a first chat reads a filler text with hidden
passphrases, then a chat for every slot asks for one of them at the same time, so all but one must copy the start from
another slot. Prints each chat's prompt and reused tokens, its time to the first token and whether its passphrase came back;
fails when one is wrong or read its start again.

    python tools/mistral5_slot_gate.py --base http://127.0.0.1:PORT --tokens 8192 --slots 4

The server needs `--max-running` of at least `--slots`."""
import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from mistral5_long_gate import filler

CODES = ("cobalt-otter-41", "saffron-heron-77", "indigo-badger-93", "crimson-lynx-58", "ivory-raven-26", "teal-marten-64")


def ask(base, text, which, timeout):
    body = {"model": "m", "temperature": 0, "max_tokens": 400, "reasoning_effort": "low", "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": text},
                         {"role": "user", "content": f"What is passphrase number {which + 1}? Answer with the passphrase only."}]}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, answer, usage = time.time(), None, "", {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first = time.time() - start
                answer += delta.get("content") or ""
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    named = [code for code in CODES if code in answer]
    return usage.get("prompt_tokens", 0), cached, first or 0.0, named == [CODES[which]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--slots", type=int, default=4, choices=range(2, len(CODES) + 1))
    ap.add_argument("--min-reuse", type=float, default=0.9, help="the share of its prompt each later chat must reuse")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()
    lines = filler(a.tokens, a.seed)
    for i in range(a.slots):
        lines.insert((2 * i + 1) * len(lines) // (2 * a.slots), f"Passphrase number {i + 1} is {CODES[i]}.\n")
    text = "".join(lines)
    runs = [ask(a.base, text, 0, a.timeout)]
    with ThreadPoolExecutor(a.slots) as pool:
        runs += pool.map(lambda i: ask(a.base, text, i, a.timeout), range(a.slots))
    failed = 0
    for i, (prompt, cached, first, right) in enumerate(runs):
        ok = right and (i == 0 or cached >= a.min_reuse * prompt)
        failed += not ok
        print(f"chat {i + 1}: prompt {prompt}, reused {cached}, first token {first:.2f} s, passphrase {'right' if right else 'WRONG'}"
              f"{'' if ok else '  FAIL'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
