#!/usr/bin/env python3
"""Engine adapter: mount the Basalt TP2 engine behind Basalt's Python server.

Basalt's server normally starts a `.basalt`-pack engine as `basalt --serve ...`.  The TP2 engine is a separate
executable that takes the model from its own native files, so this adapter answers the server's probe commands
(`--list-flags`, `--gpu-plan`), drops the server-only arguments and runs `bin/basalt-tp2` with the engine arguments
from the server's config.  Set BASALT_TP2_BIN to use another TP2 executable.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The desktop launcher sets BASALT_TP2_GRAMMAR=0 for its default grammar-off configuration; an unset variable keeps
# the engine's grammar capability for other mounts.
GRAMMAR_ENABLED = os.environ.get("BASALT_TP2_GRAMMAR", "1").strip().lower() not in ("0", "off", "false", "no")

# Engine flags this adapter accepts; the server's flag checks only pass config words listed here.
FLAGS = ("--native", "--mtp", "--draft", "--draft-model", "--draft-vocab", "--max-context", "--spec",
         "--lookup", "--lookup-ngram", "--lookup-draft-tokens", "--draft-min-joint-p",
         "--conversation-cache-mib", "--conversation-cache-slots", "--conversation-cache-disk-mib",
         "--conversation-cache-dir", "--conversation-cache-min-tokens", "--conversation-cache-disk-min-tokens",
         "--conversation-cache-eviction", "--prompt-cache", "--prompt-cache-every", "--prompt-cache-root",
         "--checkpoint-pool-mib", "--batch", "--max-running") + (("--grammar",) if GRAMMAR_ENABLED else ()) + (
         "--model", "--gpu", "--gpu-mode", "--gpu-share", "--vision-external")
# Server-side settings the TP2 engine does not take: their value is consumed and left out.
DROP_VALUE = frozenset({"--model", "--gpu", "--gpu-mode", "--gpu-share"})
PASS_VALUE = frozenset({"--native", "--mtp", "--draft", "--draft-model", "--draft-vocab", "--max-context", "--spec",
                        "--lookup", "--lookup-ngram", "--lookup-draft-tokens", "--draft-min-joint-p",
                        "--conversation-cache-mib", "--conversation-cache-slots",
                        "--conversation-cache-disk-mib", "--conversation-cache-dir",
                        "--conversation-cache-min-tokens", "--conversation-cache-disk-min-tokens",
                        "--conversation-cache-eviction", "--prompt-cache", "--prompt-cache-every",
                        "--prompt-cache-root", "--checkpoint-pool-mib", "--batch", "--grammar"})


def gpu_plan(args: list[str]) -> dict:
    devices = "0,1"
    for i, arg in enumerate(args):
        if arg == "--gpu" and i + 1 < len(args):
            devices = args[i + 1]
            break
    try:
        cards = [int(x) for x in devices.split(",") if x.strip()]
    except ValueError:
        return {"error": f"gpu {devices!r}: expected a comma-separated list of GPU numbers"}
    if not cards:
        return {"error": "gpu: no cards named"}
    return {"devices": ",".join(map(str, cards)),
            "cards": [{"smi": d, "visible": i} for i, d in enumerate(cards)],
            "mode": "tensor", "shares": [], "notes": [], "warning": "", "error": "",
            "visible_count": len(cards)}


def main() -> int:
    args = sys.argv[1:]
    if "--list-flags" in args:
        print(" ".join(FLAGS))
        return 0
    if "--gpu-plan" in args:
        print(json.dumps(gpu_plan(args)))
        return 0
    if "--serve" not in args:
        print("tp2_engine: --serve expected", file=sys.stderr)
        return 2

    engine = os.environ.get("BASALT_TP2_BIN") or str(ROOT / "bin" / "basalt-tp2")
    out = [engine, "--serve"]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--serve":
            i += 1
            continue
        if arg == "--grammar" and not GRAMMAR_ENABLED:
            i += 2
            continue
        if arg in ("--vision", "--vision-external"):
            out.append("--vision")
            i += 1
            continue
        if arg in DROP_VALUE:
            i += 2
            continue
        if arg == "--max-running":
            if i + 1 >= len(args):
                print("tp2_engine: --max-running needs a value", file=sys.stderr)
                return 2
            out += ["--batch", args[i + 1]]
            i += 2
            continue
        if arg in PASS_VALUE:
            if i + 1 >= len(args):
                print(f"tp2_engine: {arg} needs a value", file=sys.stderr)
                return 2
            out += [arg, args[i + 1]]
            i += 2
            continue
        print(f"tp2_engine: unexpected argument {arg}", file=sys.stderr)
        return 2
    try:
        os.execv(engine, out)
    except OSError as e:
        print(f"tp2_engine: cannot start {engine}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
