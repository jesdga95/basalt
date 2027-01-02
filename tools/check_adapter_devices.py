#!/usr/bin/env python3
"""Fails when a museglimmer adapter call resolves its card from the model's main device.

    python3 tools/check_adapter_devices.py [ROOT]

`adapter::window` and `adapter::chunk` take the card as a required, non-defaulted parameter, so the compiler
forces every caller to name one. That alone does not stop a caller from naming the wrong one: `m_.device()` is
the main card, and inside `Session::layers()` (called per card by `split_card_body`) or `PromptPath` it silently
resolves every card's bank slots on card 0. This check bans `.device()` as the device argument of
`adapter::window` / `adapter::chunk` and of the `bank.slots(...)` inside `embed_window` / `embed_chunk`, in
`src/models/museglimmer/*.cpp`. The one exception is `Session::body`, which the decode dispatch only calls when
the cut is not split, so its `m_.device()` is the only card there is.

What to do when it fails: pass the card the caller already has - `layers()`'s `device` parameter,
`split_card_body`'s `m_.device_of(card)`, or `PromptPath`'s `device_` captured at init.
"""
import pathlib
import re
import sys

DEVICE_CALL = re.compile(r"\.device\(\)")
CALL = re.compile(r"(?:adapter::(window|chunk)|bk::adapter::(embed_window|embed_chunk))\s*\(")
SLOTS = re.compile(r"\.slots\s*\(")
FUNC = re.compile(r"^\S.*::(\w+)\s*\(")


def split_args(text, open_paren):
    """Top-level comma-separated arguments of the call whose '(' is at `open_paren`."""
    args, depth, start = [], 0, open_paren + 1
    for i in range(open_paren, len(text)):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append(text[start:i])
                return args
        elif c == "," and depth == 1:
            args.append(text[start:i])
            start = i + 1
    return args


def check_file(path):
    text = path.read_text()
    problems = []
    func = ""
    for lineno, line in enumerate(text.splitlines(), 1):
        m = FUNC.match(line)
        if m:
            func = m.group(1)
        for call in CALL.finditer(line):
            kind = call.group(1) or call.group(2)
            args = split_args(line, line.index("(", call.start()))
            if kind in ("window", "chunk"):
                if len(args) < 2 or DEVICE_CALL.search(args[1]):
                    problems.append(f"{path}:{lineno}: adapter::{kind} takes its card from .device() "
                                    f"(in {func}); pass the card the caller runs on")
            else:  # embed_window / embed_chunk: the card is the slots() argument
                if func == "body":
                    continue  # single-card only: the dispatch never calls body() on a split cut
                slots = SLOTS.search(line)
                if slots and DEVICE_CALL.search(line[slots.start():]):
                    problems.append(f"{path}:{lineno}: {kind} resolves its bank slots from .device() "
                                    f"(in {func}); pass the card the caller runs on")
    return problems


def main(argv):
    root = pathlib.Path(argv[1]) if len(argv) > 1 else pathlib.Path(__file__).resolve().parent.parent
    problems = []
    for path in sorted((root / "src/models/museglimmer").glob("*.cpp")):
        problems += check_file(path)
    for problem in problems:
        print(problem)
    if problems:
        print(f"{len(problems)} adapter device violation(s)")
        return 1
    print("adapter devices: every window/chunk/embed call names its card explicitly")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
