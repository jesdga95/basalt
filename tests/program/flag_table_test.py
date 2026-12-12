#!/usr/bin/env python3
"""The engine's flags are read through the flag table (data/flags.toml): each kind of value, and the models a flag is for.

usage: flag_table_test.py <flag_dump binary>

flag_dump ARCH|- ARGS... parses ARGS as the engine does for that model (-: no model open) and prints the exit code a
refused parse ends with (code=none: accepted) and then every option.
"""
import os
import subprocess
import sys

# (model, words, exit code or None, a line of stdout or part of stderr that must be there)
CASES = [
    ("-", ["--max-new", "12x"], None, "max_new=12"),                                  # a number as C reads it
    ("-", ["--prompt-cache", "-4"], None, "prompt_cache=0"),                          # raised to the flag's minimum
    ("qwen4exp", ["--suffix-draft", "-3"], None, "suffix_draft=0"),                   # a minimum some models have
    ("gemma4", ["--suffix-draft", "-3"], None, "suffix_draft=-3"),
    ("-", ["--conversation-cache-slots", "7"], None, "conversation_cache_slots=7"),   # a count: digits only
    ("-", ["--conversation-cache-slots", "7x"], 2, "--conversation-cache-slots needs a nonnegative integer within range"),
    ("-", ["--ram-reserve-mib", "9999999999999"], 2, "--ram-reserve-mib needs a nonnegative integer within range"),
    ("-", ["--grammar", "on"], None, "grammar=true"),                                 # one of the flag's words
    ("-", ["--grammar", "maybe"], 2, "--grammar: on or off"),
    ("-", ["--pool-affinity", "cores"], 2, "basalt generate: error: unknown --pool-affinity value 'cores' (expected auto, p-cores, or all)"),
    ("-", ["--gap-warnings=5"], None, "diag.gap_warnings_bar_ms=5"),                  # --flag=VALUE where the flag reads it
    ("-", ["--max-new=5"], 2, "unknown argument: --max-new=5"),
    ("-", ["-h"], 0, "basalt generate --model FILE.basalt"),
    ("qwen4exp", ["--ple-io", "ram"], None, 'ple_io="ram"'),                          # a flag of some models
    ("gemma4", ["--ple-io", "ram"], 2, "unknown argument: --ple-io"),
    ("-", ["--ple-io", "ram"], 2, "unknown argument: --ple-io"),
    ("-", ["--max-running", "2"], None, "max_running=2"),                             # a flag of every model but two
    ("ernie55", ["--max-running", "2"], 2, "unknown argument: --max-running"),
    ("-", ["--list-flags"], 2, "unknown argument: --list-flags"),                     # read before the flags, alone
    ("-", ["--max-new"], 2, "--max-new needs a value"),
]


def main() -> int:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    failed = 0
    for arch, words, code, text in CASES:
        r = subprocess.run([sys.argv[1], arch, *words], capture_output=True, text=True, env=env, timeout=60)
        lines = r.stdout.splitlines()
        if "this build has no model" in r.stderr:
            continue
        got = "none" if lines[:1] == ["code=none"] else str(r.returncode)   # a flag without its value ends the program: no line
        ok = got == ("none" if code is None else str(code)) and (text in lines or text in r.stderr)
        if not ok:
            failed += 1
            print(f"FAIL {arch} {' '.join(words)}: code={got}, want {code} and {text!r}\n{r.stderr[-300:]}")
    print(f"{len(CASES) - failed}/{len(CASES)} cases")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
