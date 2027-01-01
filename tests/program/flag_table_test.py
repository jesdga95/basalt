#!/usr/bin/env python3
"""The engine's flags are read through the flag table (data/flags.toml): each kind of value, and the models a flag is for.

usage: flag_table_test.py <flag_dump binary>

flag_dump ARCH|- ARGS... parses ARGS as the engine does for that model (-: no model open) and prints the exit code a
refused parse ends with (code=none: accepted) and then every option.
"""
import os
import subprocess
import sys
import tomllib
from pathlib import Path

# (model, words, exit code or None, a line of stdout or part of stderr that must be there)
CASES = [
    ("-", [], None, "peer_reserve_given=false"),
    ("-", ["--peer-reserve-mib", "600"], None, "peer_reserve_given=true"),
    ("-", ["--peer-reserve-mib", "450,600"], None, "peer_reserve_given=true"),
    ("-", ["--max-new", "12"], None, "max_new=12"),                                   # an integer: the whole word
    ("-", ["--max-new", "12x"], 2, "--max-new needs an integer within range"),
    ("-", ["--max-new", "abc"], 2, "--max-new needs an integer within range"),
    ("-", ["--max-new", ""], 2, "--max-new needs an integer within range"),
    ("-", ["--max-context", "1.5"], 2, "--max-context needs an integer within range"),
    ("-", ["--max-running", "99999999999"], 2, "--max-running needs an integer within range"),  # an int's range
    ("-", ["--turn-token", "-1"], None, "turn_token=-1"),                             # negative is a number
    ("qwen4exp", ["--rope-scale", "2.5"], None, "rope.scale=2.5"),                    # a finite number
    ("qwen4exp", ["--rope-scale", "2.5x"], 2, "--rope-scale needs a finite number"),
    ("qwen4exp", ["--rope-scale", "nan"], 2, "--rope-scale needs a finite number"),
    ("-", ["--expert-cache", "auto"], None, "expert_cache=-1"),                       # a custom flag's number
    ("-", ["--expert-cache", "12x"], 2, "--expert-cache needs an integer within range"),
    ("qwen4exp", ["--prefill", "auto:16384x"], 2, "--prefill needs an integer within range"),
    ("qwen4exp", ["--prefill", "4096"], None, "qwen4exp.prefill_chunk=4096"),
    ("-", ["--prompt-cache", "-4"], None, "prompt_cache=0"),                          # raised to the flag's minimum
    ("museglimmer", [], None, "prompt_cache_every=0"),
    ("museglimmer", ["--prompt-cache-every", "4096"], None, "prompt_cache_every=4096"),
    ("museglimmer", ["--prompt-cache-every", "2049"], 2, "--prompt-cache-every must be a multiple of 2048"),
    ("qwen4exp", ["--prompt-cache-every", "2049"], None, "prompt_cache_every=2049"),
    ("-", ["--prompt-cache-every", "4096"], 2, "unknown argument: --prompt-cache-every"),
    ("mistral5", ["--serve"], None, "late_edit_checkpoint=false"),
    ("mistral5", ["--serve", "--late-edit-checkpoint"], None, "late_edit_checkpoint=true"),
    ("museglimmer", ["--serve"], None, "late_edit_checkpoint=false"),
    ("museglimmer", ["--serve", "--late-edit-checkpoint"], None, "late_edit_checkpoint=true"),
    ("qwen4exp", ["--late-edit-checkpoint"], 2, "unknown argument: --late-edit-checkpoint"),
    ("qwen4exp", ["--suffix-draft", "-3"], None, "suffix_draft=0"),                   # a minimum some models have
    ("gemma4", ["--suffix-draft", "-3"], None, "suffix_draft=-3"),
    ("-", ["--conversation-cache-slots", "7"], None, "conversation_cache_slots=7"),   # a count: digits only
    ("-", ["--conversation-cache-slots", "7x"], 2, "--conversation-cache-slots needs a nonnegative integer within range"),
    ("-", ["--ram-reserve-mib", "9999999999999"], 2, "--ram-reserve-mib needs a nonnegative integer within range"),
    ("-", ["--grammar", "on"], None, "grammar=true"),                                 # one of the flag's words
    ("-", ["--grammar", "maybe"], 2, "--grammar: on or off"),
    ("-", [], None, "conversation_cache_page_lock=true"),
    ("-", ["--conversation-cache-page-lock", "off"], None, "conversation_cache_page_lock=false"),
    ("-", ["--conversation-cache-page-lock", "maybe"], 2, "--conversation-cache-page-lock: on or off"),
    ("-", ["--pool-affinity", "cores"], 2, "basalt generate: error: unknown --pool-affinity value 'cores' (expected auto, p-cores, or all)"),
    ("-", ["--pool-affinity", "pcores"], 2, "unknown --pool-affinity value 'pcores' (expected auto, p-cores, or all)"),
    ("-", ["--pool-affinity", "p-cores"], None, "pool_affinity=1"),
    ("-", ["--kv-pool", "full"], None, "kv_floor=-1"),
    ("-", ["--kv-pool", "off"], 2, "--kv-pool: on, full or a count of tokens (300000, 300k, 1M: k is x1000, M is x1000000)"),
    ("-", ["--gap-warnings=5"], None, "diag.gap_warnings_bar_ms=5"),                  # --flag=VALUE where the flag reads it
    ("-", ["--max-new=5"], 2, "unknown argument: --max-new=5"),
    ("-", ["-h"], 0, "basalt --model FILE.basalt"),
    ("qwen4exp", ["--ple-io", "ram"], None, 'ple_io="ram"'),                          # a flag of some models
    ("qwen4exp", [], None, "ple_io_given=false"),
    ("qwen4exp", ["--ple-io", "direct"], None, "ple_io_given=true"),
    ("qwen4exp", ["--ple-io", "ram"], None, "ple_io_given=true"),
    ("gemma4", ["--ple-io", "ram"], 2, "unknown argument: --ple-io"),
    ("-", ["--ple-io", "ram"], 2, "unknown argument: --ple-io"),
    ("deepseek41", [], None, "engram_cache_rows=1048576"),
    ("deepseek41", ["--ple-row-cache", "0"], None, "engram_cache_rows=0"),
    ("deepseek41", ["--ple-row-cache", "4194304"], None, "engram_cache_rows=4194304"),
    ("deepseek41", ["--ple-row-cache", "-1"], 2, "--ple-row-cache must fit"),
    ("deepseek41", ["--ple-row-cache", "4294967296"], 2, "--ple-row-cache must fit"),
    ("-", ["--ple-row-cache", "0"], 2, "unknown argument: --ple-row-cache"),
    ("-", ["--max-running", "2"], None, "max_running=2"),                             # a flag of every model but two
    ("ernie55", ["--max-running", "2"], 2, "unknown argument: --max-running"),
    ("-", ["--list-flags"], 2, "unknown argument: --list-flags"),                     # read before the flags, alone
    ("-", ["--max-new"], 2, "--max-new needs a value"),
    # the lossy routing flags of mistral5: a number in (0, 1), each warned of
    ("mistral5", ["--route-tail-skip-share", "0.05"], None, "route.tail_skip_share=0.0500000007"),
    ("mistral5", ["--route-tail-skip-share", "0.05"], None, "route.substitution_gap=0"),   # one flag leaves the other off
    ("mistral5", ["--route-substitution-gap", "0.1"], None, "route.substitution_gap=0.100000001"),
    ("mistral5", ["--route-substitution-gap", "0.1"], None, "route.tail_skip_share=0"),
    ("mistral5", ["--route-tail-skip-share", "0.05", "--route-substitution-gap", "0.1"], None,
     'lossy.1="--route-substitution-gap" "--route-substitution-gap 0.1 swaps missed experts for held ones"'),
    ("mistral5", ["--route-tail-skip-share", "0.05"], None,
     'lossy.0="--route-tail-skip-share" "--route-tail-skip-share 0.05 drops light missed experts"'),
    ("mistral5", ["--route-tail-skip-share"], 2, "--route-tail-skip-share: SHARE must be a number in (0, 1)"),
    ("mistral5", ["--route-tail-skip-share", "x"], 2, "--route-tail-skip-share: SHARE must be a number in (0, 1)"),
    ("mistral5", ["--route-tail-skip-share", "0"], 2, "--route-tail-skip-share: SHARE must be a number in (0, 1)"),
    ("mistral5", ["--route-tail-skip-share", "1"], 2, "--route-tail-skip-share: SHARE must be a number in (0, 1)"),
    ("mistral5", ["--route-substitution-gap", "nan"], 2, "--route-substitution-gap: GAP must be a number in (0, 1)"),
    ("mistral5", ["--route-substitution-gap", "-0.1"], 2, "--route-substitution-gap: GAP must be a number in (0, 1)"),
    ("deepseek41", ["--route-tail-skip-share", "0.05"], 2, "unknown argument: --route-tail-skip-share"),
    ("hy4flash", ["--route-substitution-gap", "0.1"], 2, "unknown argument: --route-substitution-gap"),
    ("qwen4exp", ["--route-tail-skip-share", "0.05"], 2, "unknown argument: --route-tail-skip-share"),
    ("ernie55", ["--route-substitution-gap", "0.1"], 2, "unknown argument: --route-substitution-gap"),
    ("-", ["--route-tail-skip-share", "0.05"], 2, "unknown argument: --route-tail-skip-share"),
]


# a default in words that the parse does not hold: --prefill's is set once the flags are read, --drafter's is the pack's
AFTER_THE_PARSE = {"prefill", "drafter"}


def engine_table() -> dict:
    return tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "flags.toml").read_text(encoding="utf-8"))["engine"]


def unstored(dump: str, env: dict) -> list[str]:
    """The flags of the table that no code stores, per model that takes them: such a flag is listed, shown in the help
    and then refused as an unknown argument. A common flag is the parser's whatever the model, so it runs once."""
    wrong = []
    for key, entry in engine_table().items():
        flag = entry.get("flag", {})
        if flag.get("command") or key == "help":
            continue
        words = ["--" + key] + ([flag.get("choices", ["1"])[0]] if "value" in flag and flag.get("form") != "optional" else [])
        for arch in flag.get("models", ["-"]):
            r = subprocess.run([dump, arch, *words], capture_output=True, text=True, env=env, timeout=60)
            if "unknown argument" in r.stderr and "this build has no model" not in r.stderr:
                wrong.append(f"{arch} {' '.join(words)}")
    return wrong


def word_defaults(dump: str, env: dict) -> list[str]:
    """The flags whose default in words (a choice's) is not what the options start as: giving the default must change
    nothing but the mark that the flag was given. A number's default is the table's by include (flag_defaults.hpp)."""
    table = engine_table()
    wrong = []
    for key, entry in table.items():
        flag = entry.get("flag", {})
        if not isinstance(flag.get("default"), str) or flag.get("type") == "string" or key in AFTER_THE_PARSE:
            continue
        arch = flag.get("models", ["-"])[0]
        runs = [subprocess.run([dump, arch, *words], capture_output=True, text=True, env=env, timeout=60)
                for words in ([], ["--" + key, flag["default"]])]
        if "this build has no model" in runs[0].stderr:
            continue
        start, given = ([line for line in r.stdout.splitlines() if "_given=" not in line] for r in runs)
        if start != given or start[:1] != ["code=none"]:
            wrong.append(f"--{key} {flag['default']}: " + "; ".join(sorted(set(start) ^ set(given)))[:300])
    return wrong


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
    wrong = [f"the table's default is not the options': {line}" for line in word_defaults(sys.argv[1], env)]
    wrong += [f"a flag of the table that nothing stores: {line}" for line in unstored(sys.argv[1], env)]
    print("\n".join("FAIL " + line for line in wrong), end="\n" if wrong else "")
    return 1 if failed or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
