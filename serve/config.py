"""Server settings: the command-line parser, the --config file and engine flag checks."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __name__ == "__main__":  # basalt-bench runs this file from the caller's working directory
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import ROOT
from serve.engine.image_source import parse_url_host
from serve.engine.vision import VIDEO_MAX_TOKENS, VISION_MODES, VISION_USAGE, vision_mode
from serve.util.config_json import load_config_json
from serve.util.console import tagged
from serve.util.parallel import parallel_map


CONFIG_VERSION = 2                          # the config file's "version"; a file without one is this format's first
RUNNING_MAX = 64                            # the most slots; each engine refuses a start above its own
CONFIG_PATHS = ("model", "tokenizer", "image-dir")       # relative to the config file
# a model entry's own, and what it may also inherit from the top-level "engine"; other server options are the server's
ENTRY_OPTIONS = frozenset({"model", "alias"})
MODEL_OPTIONS = frozenset({
    "gpu", "gpu-mode", "gpu-share", "vision", "vision-exe", "media-cache", "max-running", "kv-pool", "idle-sleep", "idle-unload", "min-free-vram-mib", "fit-max-tokens",
    "grammar", "reasoning-effort", "reasoning-budget-tokens", "thinking-loop-tokens", "thinking-max-codeblocks", "answer-room", "temperature", "top-p", "top-k", "min-p",
    "presence-penalty", "frequency-penalty", "repetition-penalty", "penalty-last-n", "seed", "video-max-tokens"})
GRAMMAR_DEFAULT = True                      # the `grammar` option when neither the file nor the command line sets it


def engine_flags_of(engine_bin: str) -> set[str] | None:
    """The long flags the engine binary accepts, as it lists them itself (`--list-flags`, which touches no GPU); None when
    it cannot be run. ValueError for a binary that runs but does not list its flags: it predates the option."""
    try:
        run = subprocess.run([engine_bin, "--list-flags"], capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    flags = {w for w in run.stdout.split() if w.startswith("--")}
    if run.returncode != 0 or not flags:
        raise ValueError(f"{engine_bin} does not list its flags (--list-flags): rebuild the engine")
    return flags


def server_options(ap: argparse.ArgumentParser) -> dict:
    """{name: action} of the server's own options (names without the dashes), apart from --config and --help."""
    return {o[2:]: act for act in ap._actions for o in act.option_strings
            if o.startswith("--") and o[2:] not in ("help", "config")}


def grammar_words(known: set[str] | None) -> list[str]:
    """The engine words that make grammar enforcement available: `--grammar on` whenever the engine binary has the
    flag (a request's grammar key enforces; the server option only decides which requests carry one), so an engine
    without it still starts."""
    return ["--grammar", "on"] if known is not None and "--grammar" in known else []


def split_engine_extras(extras: list[str]) -> list[str]:
    """The unknown command-line words, which go to the engine as typed: it parses its own flags and their values.
    A `--flag=VALUE` word is split in two, as the engine has no `=` form. ValueError for a leading word that is not
    a flag."""
    if extras and not (extras[0].startswith("--") and len(extras[0]) > 2):
        raise ValueError(f"unexpected {extras[0]!r}")
    out: list[str] = []
    for word in extras:
        flag, eq, value = word.partition("=")
        if eq and word.startswith("--") and len(flag) > 2:
            out += [flag, value]
        else:
            out.append(word)
    return out


# engine flags that take several values, with their form; every other engine flag takes one
ENGINE_VALUE_FORMS = {"control-vector-layer-range": ["start", "end"]}


def engine_words(key: str, value) -> list[str]:
    """The engine words for one config entry: a switch is true (the flag) or false (nothing), a string or number is
    one value, and a flag that takes several values (`ENGINE_VALUE_FORMS`) is a list of exactly that many. ValueError
    otherwise."""
    name = str(key).strip().lower().replace("_", "-").removeprefix("--")
    flag = "--" + name
    if isinstance(value, bool):
        return [flag] if value else []
    form = ENGINE_VALUE_FORMS.get(name)
    if form:
        if not isinstance(value, list) or len(value) != len(form):
            raise ValueError(f"{name} must be a list [{', '.join(form)}], got {json.dumps(value)}")
    elif isinstance(value, list):
        raise ValueError(f"{name} takes one value, got {json.dumps(value)}")
    items = value if isinstance(value, list) else [value]
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (str, int, float)) or str(item).strip() == "":
            raise ValueError(f"engine.{key}: expected a string or number, or true/false for a switch, not {value!r}")
    return [flag, *(str(item) for item in items)]


@dataclass
class ModelEntry:
    """One entry of "models": its server options as command-line words, the engine words of the top-level "engine" (taken
    where the model has the flag) and its own (a flag it lacks stops the start)."""
    path: str
    argv: list[str] = field(default_factory=list)
    shared_words: list[str] = field(default_factory=list)
    own_words: list[str] = field(default_factory=list)
    vision_exe: str | None = None


@dataclass
class ConfigFile:
    server_argv: list[str]
    models: list[ModelEntry]


def option_words(where: str, key, value, act, here: Path) -> list[str]:
    """The command-line words of one server option from a config file, so every command-line check applies."""
    name = config_name(key)
    flag = "--" + name
    if name == "vision":                               # a mode; booleans are refused
        try:
            return ["--vision", vision_mode(value)]
        except ValueError as e:
            raise ValueError(f"{where}.{key}: {e}") from None
    if name == "vision-exe":                           # custom vision executable path: a string, so the error names the key
        if not isinstance(value, str):
            raise ValueError(f"{where}.{key}: expected a string path")
        return [flag, value]
    if name == "answer-room":                          # auto, or a whole number of tokens as a number or a string
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(f'{where}.{key}: "auto" or a whole number of tokens (0 = none), not {value!r}')
        try:
            return [flag, str(answer_room(str(value)))]
        except argparse.ArgumentTypeError as e:
            raise ValueError(f"{where}.{key}: {e}") from None
    if name in ("gpu", "gpu-share") and isinstance(value, list):     # the cards, or their shares, as a list of numbers
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
            raise ValueError(f"{where}.{key}: a number, a list of numbers or a string")
        return [flag, ",".join(str(x) for x in value)]
    if name == "kv-pool":                              # true/false as always, or "full", or a count of tokens (300000, "300k", "1M")
        if isinstance(value, bool):
            return [flag, "on" if value else "off"]
        if isinstance(value, float) or not isinstance(value, (str, int)):
            raise ValueError(f'{where}.{key}: true, false, "full" or a count of tokens (300000, "300k", "1M"), not {value!r}')
        try:
            return [flag, kv_pool_setting(str(value))]
        except argparse.ArgumentTypeError as e:
            raise ValueError(f"{where}.{key}: {e}") from None
    if act.nargs == 0:                                 # a switch
        if not isinstance(value, bool):
            raise ValueError(f"{where}.{key}: true or false")
        return [flag] if value else ([f"--no-{name}"] if isinstance(act, argparse.BooleanOptionalAction) else [])
    items = value if isinstance(value, list) else [value]
    if isinstance(value, list) and not isinstance(act, argparse._AppendAction):
        raise ValueError(f"{where}.{key}: one value, not a list")
    words: list[str] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (str, int, float)):
            raise ValueError(f"{where}.{key}: expected a string or number, not {item!r}")
        item = str(item)
        if name in CONFIG_PATHS and item:
            item = str((here / os.path.expanduser(item)))
        words += [flag, item]
    return words


def config_name(key) -> str:
    return str(key).strip().lower().replace("_", "-").removeprefix("--")


def config_dir(path: str) -> Path:
    """The directory a config file's relative paths resolve against: where the file is named, not where a symlink's
    target lives. A config that is itself a symlink (a Hugging Face cache snapshot, say) finds the files beside it."""
    return Path(os.path.abspath(path)).parent


def read_config(path: str) -> dict:
    """The file's object, of this format and version; ValueError for anything else."""
    try:
        raw = load_config_json(path)
    except OSError as e:
        raise ValueError(f"cannot read: {e.strerror or e}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"not valid JSON: {e}") from None
    if not isinstance(raw, dict):
        raise ValueError('expected {"version": ' + str(CONFIG_VERSION) + ', "server": {...}, "engine": {...}, "models": [...]}')
    version = raw.get("version", CONFIG_VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError('"version" must be a whole number')
    if version > CONFIG_VERSION:
        raise ValueError(f"this is a v{version} config; this Basalt reads v{CONFIG_VERSION}")
    if version < CONFIG_VERSION or "models" not in raw or "v" in raw:
        old = Path(os.path.abspath(path))
        new = old.with_name(f"{old.stem}.v{CONFIG_VERSION}{old.suffix}")
        raise ValueError(f"Basalt requires v{CONFIG_VERSION} config, please upgrade: "
                         f"python3 {ROOT / 'tools/migrations/config_v1_to_v2.py'} {old} -o {new}")
    extra = set(raw) - {"version", "server", "engine", "models"}
    if extra:
        raise ValueError(f"unexpected key {sorted(extra)[0]!r}")
    return raw


def load_config_file(path: str, ap: argparse.ArgumentParser) -> ConfigFile:
    """A --config JSON file {"version": 2, "server": {...}, "engine": {...}, "models": [{...}]}. `server` holds what the
    whole server shares; `engine` what applies to every model that takes it; each entry of `models` names one model, and
    its settings win over `engine`'s. Engine flags map to values (true: switch, false: off, a list: several values). Paths
    are relative to the file; ValueError for anything else."""
    raw = read_config(path)
    server, shared, entries = raw.get("server", {}), raw.get("engine", {}), raw["models"]
    for k, v in (("server", server), ("engine", shared)):
        if not isinstance(v, dict):
            raise ValueError(f'"{k}" must be an object')
    if not isinstance(entries, list) or not entries or not all(isinstance(e, dict) for e in entries):
        raise ValueError('"models" must be a list of at least one {"model": FILE, ...}')
    for section in (server, shared, *entries):
        for key in section:
            if re.sub(r"[^a-z]", "", str(key).lower()).startswith("apikey"):
                raise ValueError("api-key can't be set in a config file; pass --api-key on the command line")
    here = config_dir(path)
    known = server_options(ap)
    server_argv: list[str] = []
    for key, value in server.items():
        name = config_name(key)
        if name == "engine-bin":
            raise ValueError("server.engine-bin: engine-bin is set by basalt serve")
        if name in ENTRY_OPTIONS or name in MODEL_OPTIONS:
            raise ValueError(f'server.{key}: a model setting, set it under "engine" or in a model entry')
        if name not in known:
            raise ValueError(f'server.{key}: not a server option (engine flags go under "engine")')
        server_argv += option_words("server", key, value, known[name], here)
    shared_model: dict[str, list[str]] = {}
    shared_engine: dict[str, list[str]] = {}
    for key, value in shared.items():
        name = config_name(key)
        if name in ENTRY_OPTIONS:
            raise ValueError(f"engine.{key}: set it in a model entry")
        if name in MODEL_OPTIONS:
            shared_model[name] = option_words("engine", key, value, known[name], here)
        elif name in known:
            raise ValueError(f'engine.{key}: a server option, set it under "server"')
        else:
            shared_engine[name] = engine_words(key, value)
    models: list[ModelEntry] = []
    for i, entry in enumerate(entries):
        where = f"models[{i}]"
        if not isinstance(entry.get("model"), str) or not entry["model"].strip():
            raise ValueError(f'{where}: "model" names the model file')
        entry_model: dict[str, list[str]] = {}
        entry_engine: dict[str, list[str]] = {}
        for key, value in entry.items():
            name = config_name(key)
            if name in ENTRY_OPTIONS or name in MODEL_OPTIONS:
                entry_model[name] = option_words(where, key, value, known[name], here)
            elif name in known:
                raise ValueError(f'{where}.{key}: a server option, set it under "server"')
            else:
                entry_engine[name] = engine_words(key, value)
        argv = [w for k, words in shared_model.items() if k not in entry_model for w in words]
        argv += [w for words in entry_model.values() for w in words]
        s_words = [w for k, words in shared_engine.items() if k not in entry_engine for w in words]
        own_words = [w for words in entry_engine.values() for w in words]
        vision_exe = entry.get("vision-exe") or entry.get("vision_exe")
        if vision_exe is not None and not isinstance(vision_exe, str):
            raise ValueError(f'{where}.vision-exe: expected a string path')
        models.append(ModelEntry(str(here / os.path.expanduser(entry["model"])), argv, s_words, own_words, vision_exe))
    return ConfigFile(server_argv, models)


def model_settings(ap: argparse.ArgumentParser, cli: list[str], refused=None) -> list[tuple]:
    """parse_settings() for each model the server runs: the --config file's entries, else the command line's one.
    `refused(path, group)` says a model has no such engine flag; a top-level setting it refuses is left out of that model's
    words and named in `a.skipped`. With --config the command line's settings apply to every entry."""
    a_cli = ap.parse_known_args(cli)[0]
    if not a_cli.config:
        return [parse_settings(ap, cli)]
    given = [f for f, v in (("--model", a_cli.model), ("--alias", a_cli.alias)) if v]
    if given:
        verb = "is" if len(given) == 1 else "are"
        raise ValueError(f"{' and '.join(given)} {verb} not supported when using a config file")
    cfg = load_config_file(a_cli.config, ap)
    # the engine probes of every entry run at once; one probe per distinct (model file, flag group)
    probes = list(dict.fromkeys((entry.path, tuple(group)) for entry in cfg.models for group in engine_groups(entry.shared_words)))
    answers = dict(zip(probes, parallel_map(lambda p: refused(p[0], list(p[1])), probes))) if refused is not None else {}
    out = []
    for entry in cfg.models:
        kept, skipped = [], []
        for group in engine_groups(entry.shared_words):
            if answers.get((entry.path, tuple(group))):
                skipped.append(group[0])
            else:
                kept += group
        settings = parse_settings(ap, cli, cfg.server_argv, entry.argv, kept + entry.own_words)
        settings[0].skipped = skipped
        out.append(settings)
    return out


def parse_settings(ap: argparse.ArgumentParser, cli: list[str], server_argv=(), model_argv=(), words=()):
    """(args, argv, file_words, cli_words): parsed options, their source words and the engine words from each.
    The engine reads its flags in order and a later one wins, so file words then command-line words keep
    command line > config file > defaults; SystemExit(2) for a bad value, ValueError for a stray word or a clash."""
    a_cli, extras = ap.parse_known_args(cli)
    cli_words = split_engine_extras(extras)
    file_argv, file_words = [*server_argv, *model_argv], list(words)
    a = ap.parse_known_args(file_argv + cli)[0]
    a.skipped = []
    a.sampling_launch = {k: getattr(a, k) for k in SAMPLING_KEYS if getattr(a, k) is not None}
    a.sampling_cli = {k for k in a.sampling_launch if getattr(a_cli, k) is not None}
    a.pricing_cli = set()
    for flag, attr in (("--cost-in", "cost_in"), ("--cost-out", "cost_out"),
                       ("--cost-cache-write", "cost_cache_write"), ("--cost-cache-hit", "cost_cache_hit")):
        if any(w == flag or w.startswith(flag + "=") for w in cli):
            a.pricing_cli.add(attr)
    if a.vision == "":                                     # a bare --vision
        ap.error(VISION_USAGE)
    for act in ap._actions:                                # a repeatable command-line option replaces the file's
        if isinstance(act, argparse._AppendAction) and getattr(a_cli, act.dest) != act.default:
            setattr(a, act.dest, getattr(a_cli, act.dest))
    # the engine takes it as its flag (a model of one slot has none and refuses it)
    if a.max_running:
        (cli_words if a_cli.max_running else file_words).extend(["--max-running", str(a.max_running)])
    if a.kv_pool != "on":   # a floor of KV held from start (full: every slot's whole context; off: the old word for full)
        (cli_words if a_cli.kv_pool != "on" else file_words).extend(["--kv-pool", a.kv_pool])
    return a, file_argv + cli, file_words, cli_words


def check_engine_flags(words: list[str], known: set[str] | None, where: str) -> None:
    """ValueError naming the first flag (a word starting with `--`) the engine rejects; value words are not names
    (unchecked when the binary is unreadable)."""
    for word in words:
        if word in ("--gpu", "--gpu-mode", "--gpu-share"):
            raise ValueError(f"{where}: {word[2:]} is a server setting ({word}, or \"{word[2:]}\" in a model entry)")
        if known is not None and word.startswith("--") and word not in known:
            raise ValueError(f"{where}: {word} is not an engine flag")


def engine_groups(words: list[str]) -> list[list[str]]:
    """`words` as [flag, value, ...] groups, each starting at a word that begins with `--`."""
    groups: list[list[str]] = []
    for word in words:
        if word.startswith("--") or not groups:
            groups.append([word])
        else:
            groups[-1].append(word)
    return groups


# flag -> the console's name; a -mib or -gib flag's unit follows its value
ENGINE_NAMES = {"max-context": "ctx", "pool-workers": "pool", "conversation-cache-disk-mib": "disk-cache",
                "conversation-cache-mib": "ram-cache", "vram-reserve-mib": "reserve"}
UNIT_SUFFIXES = {"-mib": "MiB", "-gib": "GiB"}


def engine_item(group: list[str]) -> str:
    """One engine flag with its values as `name=value`; a switch is its bare name."""
    flag, values = group[0][2:], group[1:]
    unit = next((u for suffix, u in UNIT_SUFFIXES.items() if flag.endswith(suffix) and len(values) == 1), "")
    name = ENGINE_NAMES.get(flag, flag[:-4] if unit else flag)
    return f"{name}={','.join(values)}{unit}" if values else name


def start_items(file_words: list[str], cli_words: list[str], grammar: tuple[bool, str] | None = None,
                debug: bool = False) -> list[str]:
    """The engine words from --config and the command line as key=value items for a model's startup line, a flag given
    twice shown once with the value that wins. `grammar` is (on, origin), None when left at its default. The
    conversation folder shows only with --debug."""
    groups = engine_groups(file_words) + engine_groups(cli_words)
    last = {g[0]: i for i, g in enumerate(groups)}
    items = []
    for i, g in enumerate(groups):
        if last[g[0]] != i or (g[0] == "--conversation-cache-dir" and not debug):
            continue
        items.append(engine_item(g))
    if grammar is not None:
        items.append(f"grammar={'on' if grammar[0] else 'off'}")
    return items


def slots_text(slots: int, per_slot: int, kv_pool: str) -> str:
    """The startup slot line: the slots and the context each one can reach (the KV pool) or holds (--kv-pool full)."""
    return f"slots {slots} \u00d7 {'' if kv_pool in ('full', 'off') else 'up to '}{per_slot} ctx"


def with_spec(items: list[str], spec) -> list[str]:
    """A model's items with `spec=N` the window the engine will run (its --gpu-plan answer), not the flag as given."""
    return items if not isinstance(spec, int) else [x for x in items if not x.startswith("spec=")] + [f"spec={spec}"]


def shared_line(shared: list[str], sleeps: list) -> tuple[str, bool]:
    """The items every model shares, with the idle sleep when all of several models sleep after the same time; and
    whether it took the sleep (the models then do not say it each)."""
    s = {x or 0 for x in sleeps}
    sleep = len(sleeps) > 1 and len(s) == 1 and next(iter(s)) > 0
    return " ".join(shared + ([f"sleep={next(iter(s)):g}s"] if sleep else [])), sleep


def model_line(name: str, width: int, items: list[str]) -> str:
    """A model's startup line: its name padded to the column of the longest name, then its items."""
    return f"[server] {name:<{width}} {' '.join(items)}".rstrip()


def _num(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, float) and math.isfinite(v)


def _whole(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, float) and math.isfinite(v) and v.is_integer()


# the engine's penalty window holds at most this many tokens (src/program/serve/state.hpp, kPenaltyWindowCap)
PENALTY_WINDOW_MAX = 4096
# sampling key -> (converter, test, what is expected); the model file, the launch options and every request share it
SAMPLING_KEYS = {
    "temperature": (float, lambda v: _num(v) and v >= 0, "a number >= 0 (0 = greedy)"),
    "top_p": (float, lambda v: _num(v) and 0 < v <= 1, "0 < top_p <= 1"),
    "min_p": (float, lambda v: _num(v) and 0 <= v <= 1, "0 <= min_p <= 1"),
    "top_k": (int, lambda v: _whole(v) and v >= -1, "an integer >= 0 (0 or -1 = off: every token)"),
    "presence_penalty": (float, _num, "a number"),
    "frequency_penalty": (float, _num, "a number"),
    "repetition_penalty": (float, lambda v: _num(v) and v > 0, "a number > 0 (1 = off)"),
    "penalty_last_n": (int, lambda v: _whole(v) and 0 <= v <= PENALTY_WINDOW_MAX,
                       f"an integer 0..{PENALTY_WINDOW_MAX} (the engine's penalty window)"),
    "seed": (int, lambda v: _whole(v) and -2 ** 63 <= v < 2 ** 64, "an integer"),
    # the horde/koboldcpp samplers (koboldcpp's semantics, on the engine's narrow path: top_k 1..64)
    "tfs": (float, lambda v: _num(v) and 0 <= v <= 1, "a number 0..1 (0 or 1 = off)"),
    "typical": (float, lambda v: _num(v) and 0 <= v <= 1, "a number 0..1 (0 or 1 = off)"),
    "top_a": (float, lambda v: _num(v) and 0 <= v <= 1, "a number 0..1 (0 = off)"),
    "xtc_threshold": (float, lambda v: _num(v) and 0 <= v <= 0.5, "a number 0..0.5"),
    "xtc_probability": (float, lambda v: _num(v) and 0 <= v <= 1, "a number 0..1 (0 = off)"),
    "dynatemp_min": (float, lambda v: _num(v) and v >= 0, "a number >= 0"),
    "dynatemp_max": (float, lambda v: _num(v) and v >= 0, "a number >= 0"),
    "dynatemp_exponent": (float, lambda v: _num(v) and v >= 0, "a number >= 0"),
    "smoothing_factor": (float, lambda v: _num(v) and v >= 0, "a number >= 0 (0 = off)"),
    "smoothing_curve": (float, _num, "a number"),
    # per-phase sampling: the thinking block's temperature, `temperature` from the closing tag on
    "thinking_temperature": (float, lambda v: _num(v) and v >= 0,
                            "a number >= 0 (the thinking block's temperature; temperature applies after </think>)"),
}
# the samplers --more-samplers on lets a request set (off: a request that switches one on is refused); the value
# that switches each one on
MORE_SAMPLERS = {
    "tfs": lambda v: _num(v) and 0 < v < 1,
    "typical": lambda v: _num(v) and 0 < v < 1,
    "top_a": lambda v: _num(v) and v > 0,
    "xtc_probability": lambda v: _num(v) and v > 0,
    "dynatemp_min": None,             # on when dynatemp_min differs from dynatemp_max (checked_sampling_more)
    "smoothing_factor": lambda v: _num(v) and v > 0,
}


def more_samplers_on(req: dict) -> list[str]:
    """The MORE_SAMPLERS names the request (or a defaults dict) switches on, in MORE_SAMPLERS order; [] when none."""
    on = [k for k, ok in MORE_SAMPLERS.items() if ok is not None and ok(req.get(k))]
    lo, hi = req.get("dynatemp_min"), req.get("dynatemp_max")
    if _num(lo) and _num(hi) and float(lo) != float(hi) and "dynatemp_min" not in on:
        on.insert(list(MORE_SAMPLERS).index("dynatemp_min"), "dynatemp_min")
    return on


def checked_sampling(req: dict) -> None:
    """A request's sampling fields against SAMPLING_KEYS (the model file's rules): ValueError naming the first one out
    of range, so the request gets a 400 before streaming; a field left out or null takes the defaults.  A value is
    never changed: what passes reaches the engine as sent."""
    for key, (_, ok, expected) in SAMPLING_KEYS.items():
        value = req.get(key)
        if value is not None and not ok(value):
            raise ValueError(f"{key}: expected {expected}, not {value!r}")
    rd = req.get("relaxed_drafting")
    if rd is not None and rd is not False and not (_num(rd) and 0 <= rd <= 1):
        raise ValueError(f"relaxed_drafting: expected false or a number 0..1, not {rd!r}")
    sf_mode = req.get("script_filter")
    if sf_mode is not None and sf_mode not in ("off", "auto", "ban-cjk"):
        raise ValueError(f"script_filter: expected 'off', 'auto', or 'ban-cjk', not {sf_mode!r}")
    m = req.get("mirostat")
    if m is not None and _num(m) and m > 0:
        raise ValueError("mirostat: not supported (its state spans the reply, which the speculative windows "
                         "cannot follow); use top_k/top_p/min_p or the horde list filters")
    order = req.get("samplers_order")
    if order is not None:
        # koboldcpp's KCPP_SAMPLER_* enum (top_k=0, top_a=1, top_p=2, tfs=3, typ=4, temp=5, rep_pen=6) or names
        kcpp = ["top_k", "top_a", "top_p", "tfs", "typical", "temp", "rep_pen"]
        default = ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"]
        names = None
        if isinstance(order, list) and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 6 for v in order):
            names = [kcpp[v] for v in order]
        elif isinstance(order, list) and all(isinstance(v, str) for v in order):
            names = order
        if names != default:
            raise ValueError("samplers_order: only the default order (koboldcpp's [6,0,1,3,4,2,5] = "
                             "rep_pen,top_k,top_a,tfs,typical,top_p,temp) is supported; the engine's chain is fixed")
    if _num(req.get("rep_pen_slope")) and float(req["rep_pen_slope"]) not in (0.0, 1.0):
        print("[server] warning: rep_pen_slope is ignored (the engine's repetition penalty has no slope)",
              flush=True)


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The model file's sampling defaults (its GGUF metadata's general.sampling.* keys, serve/engine/modelfile.py):
    defaults for fields a request omits (temperature, top_p, top_k, min_p,
    presence/repetition/frequency penalties, penalty_last_n, seed). Request fields win; a bad value refuses to
    start; unknown keys are named and ignored."""
    out = {}
    for key, value in (cfg.get("sampling") or {}).items():
        if value is None or (key == "top_k" and value == 0):   # 0: no top-k cut
            continue
        if key in SAMPLING_KEYS:
            convert, ok, expected = SAMPLING_KEYS[key]
            if not ok(value):
                raise SystemExit(f"[server] error: sampling.{key}={value!r}: expected {expected}")
            out[key] = convert(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise SystemExit(f"[server] error: sampling.{key}={value!r}: expected true or "
                                 "false (the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        else:
            print(f"[server] warning: sampling.{key} is not a known key, ignored", flush=True)
    return out


def sampling_option(key: str):
    """argparse type for the launch option of one sampling key: the model file's check on the typed value."""
    convert, ok, expected = SAMPLING_KEYS[key]

    def parse(text: str):
        try:
            value = int(text) if convert is int else float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected {expected}, not {text!r}") from None
        if not ok(value):
            raise argparse.ArgumentTypeError(f"expected {expected}, not {text!r}")
        return convert(value)
    return parse


SAMPLING_NAMES = {"temperature": "temp", "presence_penalty": "pres", "frequency_penalty": "freq",
                  "repetition_penalty": "rep", "thinking_temperature": "think_temp"}   # the console's short names
SAMPLING_OFF = {"min_p": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1, "top_k": -1}


def sampling_items(effective: dict) -> list[str]:
    """The effective sampling defaults as items, leaving out those that change nothing."""
    return [f"{SAMPLING_NAMES.get(k, k)}={v}" for k, v in effective.items()
            if not (k in SAMPLING_OFF and v == SAMPLING_OFF[k]) and not (k == "top_k" and v == 0)]


def vision_setting(text: str) -> str:
    """argparse type: one of the --vision modes."""
    try:
        return vision_mode(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def image_url_host(text: str) -> str:
    """argparse type: HOST or HOST:PORT an image URL from another machine may name."""
    try:
        parse_url_host(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return text.strip()


KV_POOL_TOKENS = re.compile(r"[1-9][0-9]{0,11}[kKM]?")


def kv_pool_setting(text: str) -> str:
    """argparse type: on, off (the old word for full), full, or a count of tokens: a whole number, with k (x1000) or M (x1000000)."""
    t = text.strip()
    if t in ("on", "off", "full") or KV_POOL_TOKENS.fullmatch(t):
        return t
    raise argparse.ArgumentTypeError(f"expected on, full or a count of tokens (300000, 300k, 1M; k is x1000, M is x1000000), not {text!r}")


def running_count(text: str) -> int:
    """argparse type: a whole number of request slots, 1..RUNNING_MAX."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number 1..{RUNNING_MAX}, not {text!r}") from None
    if not 1 <= n <= RUNNING_MAX:
        raise argparse.ArgumentTypeError(f"expected 1..{RUNNING_MAX}, not {n}")
    return n


def budget_count(text: str) -> int:
    """argparse type: a token count, a whole number >= 0 (0: none)."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number >= 0, not {text!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"expected a whole number >= 0, not {n}")
    return n


def answer_room(text: str) -> str | int:
    """argparse type: auto, or a whole number of tokens >= 0 (0: none)."""
    if text == "auto":
        return text
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected auto or a whole number of tokens >= 0, not {text!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"expected auto or a whole number of tokens >= 0, not {n}")
    return n


def cost_rate(text: str) -> float:
    """argparse type: a per-million-token price in USD, a finite number >= 0."""
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a non-negative number, not {text!r}") from None
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative number, not {text!r}")
    return v


def video_tokens(text: str) -> int:
    """argparse type: a video's token budget, a whole number from 64 to 262144."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number from 64 to 262144, not {text!r}") from None
    if not 64 <= n <= 262144:
        raise argparse.ArgumentTypeError(f"expected a whole number from 64 to 262144, not {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--mock-engine", action="store_true",
                    help="run a scripted engine instead of the model, for clients and tests (no --model needed)")
    ap.add_argument("--model", help="the .basalt model file: the engine, tokenizer, sampling and vision come from it")
    ap.add_argument("--engine-bin", help=argparse.SUPPRESS)      # set by `basalt serve`
    ap.add_argument("--alias", help="the model name the API reports (default: the name stored in the model file)")
    ap.add_argument("--max-running", type=running_count, metavar="N",
                    help="the most requests that run at once, "
                         f"1..{RUNNING_MAX} (default 1); the rest queue and are admitted as the pool has room, beside one "
                         "conversation of the whole --max-context that the pool always holds. The batch windows are sized "
                         "for N at start, so more costs more memory. With --kv-pool full: the slots, each with the whole "
                         "context's cache held from start. A model of one slot refuses it")
    ap.add_argument("--kv-pool", type=kv_pool_setting, default="on", metavar="on|full|N",
                    help="back every slot's KV cells from one pool (for a model that has one), each slot reaching the whole "
                         "--max-context. on (default): the pool grows as conversations grow and shrinks as they end. N "
                         "(a count of tokens: 300000, 300k or 1M; k is x1000, M is x1000000): the KV of N tokens is "
                         "allocated at start and held, a floor; above it the pool grows and shrinks as with on, never "
                         "below N. full: the floor is --max-running x --max-context, all allocated at start and never "
                         "trimmed. A start whose floor does not fit is refused with the largest N that does. "
                         "--no-kv-pool is the old word for full")
    ap.add_argument("--no-kv-pool", dest="kv_pool", action="store_const", const="off", help=argparse.SUPPRESS)
    ap.add_argument("--config", metavar="FILE",
                    help="a JSON file {\"server\": {...}, \"engine\": {...}, \"models\": [{\"model\": FILE, ...}]}: settings "
                         "named without the dashes. \"server\" holds what the server shares, \"engine\" what applies to "
                         "every model that takes it, a model entry that model's own; a list gives a flag several "
                         "values; the command line wins over it, for every model")
    ap.add_argument("--vision", nargs="?", const="", default="off", type=vision_setting, metavar="MODE|GPU",
                    help="image input: off (default), dynamic (inside the engine: it borrows expert-cache slots "
                         "on the main GPU while it reads an image, no standing VRAM), cpu (no VRAM, slow) or a "
                         "GPU number, as nvidia-smi numbers them: the encoder sidecar, always on that card")
    ap.add_argument("--vision-exe", metavar="PATH",
                    help="custom path to the basalt-vision executable for a sidecar --vision (cpu or a GPU number); "
                         "default: basalt-vision beside the engine binary")
    ap.add_argument("--media-cache", action="store_true", default=False,
                    help="reuse in-memory image embeddings with --vision dynamic when the engine supports it")
    ap.add_argument("--image-url-host", action="append", default=[], metavar="HOST[:PORT]", type=image_url_host,
                    help="let requests from other machines name http(s) image URLs on exactly this host (repeatable; "
                         "without a port, 80 and 443). A name must resolve to public addresses; an IP address is "
                         "taken as written. Requests from this machine need no flag")
    ap.add_argument("--image-dir", action="append", default=[], metavar="DIR",
                    help="let requests from other machines name image files under this directory (repeatable). "
                         "Requests from this machine need no flag")
    ap.add_argument("--image-remote-only", action="store_true",
                    help="treat requests from this machine as remote too, so they get only data: URLs and what "
                         "--image-url-host and --image-dir allow. For a server behind anything on this machine that "
                         "forwards other people's requests")
    ap.add_argument("--host", default="127.0.0.1",
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other "
                         "devices on your network (give --api-key)")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8080, help="the TCP port to listen on (default 8080)")
    ap.add_argument("--gpu", help="the GPUs to use, as nvidia-smi numbers them: a number (0), a list whose first is the main "
                                  "card (0,1), or all (default: GPU 0 alone)")
    ap.add_argument("--gpu-mode", help="what the GPUs do together, required with two or more: peer (the main card runs every "
                                       "layer, the others help), split (the layers are divided), tensor or pool (one replica per GPU)")
    ap.add_argument("--gpu-share", help="the cards' relative shares, one positive number per card in the order of --gpu "
                                        "(3,1); default: by the mode")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="tokenizer directory for the mock engine (a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request with 400")
    ap.add_argument("--grammar", action=argparse.BooleanOptionalAction, default=GRAMMAR_DEFAULT,
                    help="hold every tool call and JSON response format to a grammar in the engine (on by default; a request "
                         "with strict: true gets it either way); --no-grammar turns it off")
    ap.add_argument("--more-samplers", choices=("on", "off"), default=None,
                    help="on: a request may set tfs, typical, top_a, xtc, dynatemp and smoothing (they need top_k 1..64); "
                         "off (the default) such a request gets a 400. Command line only")
    ap.add_argument("--gbnf-grammar", choices=("on", "off"), default=None,
                    help="on: a request on any generation API may hold its text to its own `grammar` (GBNF text) or "
                         "`grammar_schema` (a JSON schema); off (the default) such a request gets a 400. The chat APIs' "
                         "grammar for tools and response formats is --grammar's either way. Command line only")
    ap.add_argument("--api-key", default="",
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); command line only, "
                         "not allowed in a --config file")
    ap.add_argument("--api-key-file", default="", metavar="FILE",
                    help="read that key from the first line of FILE, which keeps it out of the process list; command "
                         "line only")
    ap.add_argument("--allowed-host", action="append", default=[], metavar="NAME",
                    help="also answer to this Host name (repeatable; \"*\" turns the check off)")
    ap.add_argument("--cors-origin", action="append", default=[], metavar="ORIGIN",
                    help="let web pages from this origin use /v1/* (repeatable)")
    ap.add_argument("--session-headers", default="", metavar="NAMES",
                    help="comma-separated HTTP header names prepended to the session-id lookup order")
    ap.add_argument("--max-payload-mib", type=int, default=256, metavar="MIB",
                    help="the largest request body the server reads, in MiB; a bigger one gets a 413 (default 256)")
    ap.add_argument("--debug", action="store_true",
                    help="log one line per request and the raw model text after each reply, and the engine's decode-gap warnings (--gap-warnings)")
    ap.add_argument("--request-lines", action="store_true",
                    help="echo the engine's per-request summary on stdout, for a supervisor that only sees this output")
    ap.add_argument("--lazy", action="store_true", help="start the API unloaded; load on first request; a sidecar image encoder is dropped, --vision dynamic stays")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests; the next request loads it again")
    ap.add_argument("--model-cache-mib", type=int, default=0, metavar="MIB",
                    help="park a model the router switches away from in RAM, up to this many MiB across all parked "
                         "models (least recently used out first), so switching back is a RAM copy and not a load from the "
                         "SSD; 0 = off (Linux; the driver suspends the engine's GPU state)")
    ap.add_argument("--idle-sleep", type=float, default=None, metavar="SECONDS",
                    help="put the model to sleep after this many seconds without requests: its VRAM is freed, its RAM "
                         "copy, conversations and learned expert placement stay, and the next request wakes it in a few "
                         "seconds (Linux; the driver suspends the engine's GPU state)")
    for key, text in (
            ("temperature", "0 = greedy; higher is more random"),
            ("top-p", "nucleus cutoff, 0 < value <= 1 (1 = off)"),
            ("top-k", "keep the K likeliest tokens (0 = off: every token)"),
            ("min-p", "drop tokens less likely than this times the likeliest, 0..1 (0 = off)"),
            ("presence-penalty", "flat penalty on a token seen in the window"),
            ("frequency-penalty", "penalty growing with how often a token was seen"),
            ("repetition-penalty", "multiplicative penalty on seen tokens, > 0 (1 = off)"),
            ("penalty-last-n", "the window the penalties look back over, in tokens (at most 4096)"),
            ("seed", "fix the random draw, an integer"),
            ("tfs", "tail-free cutoff 0..1 (0 or 1 = off)"),
            ("typical", "locally typical cutoff 0..1 (0 or 1 = off)"),
            ("top-a", "keep p >= top_a * p_max^2, 0..1 (0 = off)"),
            ("xtc-threshold", "xtc's drop threshold 0..0.5"),
            ("xtc-probability", "xtc's drop chance 0..1 (0 = off)"),
            ("dynatemp-min", "dynamic temperature floor >= 0 (off when = dynatemp-max)"),
            ("dynatemp-max", "dynamic temperature ceiling >= 0"),
            ("dynatemp-exponent", "dynamic temperature entropy exponent >= 0"),
            ("smoothing-factor", "koboldcpp smoothing strength >= 0 (0 = off)"),
            ("smoothing-curve", "koboldcpp smoothing curve (a number)"),
            ("thinking-temperature", "the thinking block's temperature; temperature applies after </think>")):
        ap.add_argument(f"--{key}", type=sampling_option(key.replace("-", "_")), metavar="N", default=None,
                        help=f"default {key.replace('-', '_')} for requests that leave it out, over the model file's: {text}")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503")
    ap.add_argument("--reasoning-effort", type=str.lower, choices=("none", "low", "medium", "high", "xhigh", "max"),
                    default=None, help="default reasoning effort for requests that name none (no effort, thinking "
                                       "switch or budget); unset, the model's template decides")
    ap.add_argument("--reasoning-budget-tokens", type=budget_count, default=None, metavar="N",
                    help="default thinking budget for requests that leave reasoning_budget_tokens out (0 = none): at "
                         "the budget the thinking is closed and the answer starts, so set it below the request's "
                         "max_tokens")
    ap.add_argument("--thinking-loop-tokens", type=budget_count, default=256, metavar="N",
                    help="end the thinking and let the model answer when it repeats one token this many times in a "
                         "row inside the thinking (0 = never)")
    ap.add_argument("--thinking-max-codeblocks", type=budget_count, default=0, metavar="N",
                    help="end the thinking and let the model answer once it completes N fenced code blocks inside the "
                         "thinking (0 = off; e.g. 6-8 stops runaway draft-rewrite loops)")
    ap.add_argument("--force-call-on-reopen", action="store_true", default=False,
                    help="for models that think in blocks: when tools are offered and the model opens a second thinking "
                         "block before saying anything or calling a tool, close it and force a call, as tool_choice "
                         "required would (default: the model decides)")
    ap.add_argument("--video-max-tokens", type=video_tokens, default=None, metavar="N",
                    help=f"the most image tokens one video may take over all its frames (default: the model's own "
                         f"budget, else {VIDEO_MAX_TOKENS}): "
                         "frames are sampled at 2 a second (4 to 768; a request's video part may ask fps and "
                         "max_frames) and scaled down together to fit")
    ap.add_argument("--answer-room", type=answer_room, default="auto", metavar="auto|N",
                    help="output tokens kept for closing the thinking and the answer: auto (a quarter of the cap, at "
                         "least 512, at most half) or a whole number of tokens (0 = none); an explicit request budget "
                         "of 0 opts out")
    ap.add_argument("--totals-file", default="", metavar="PATH",
                    help="file for persistent token counts (default: <config>.totals.json next to the config, and with several "
                         "models <config>.totals.<model>.json, the name lowercased with spaces dropped; "
                         "'none' disables)")
    ap.add_argument("--health-loading", choices=("200", "503"), default="200",
                    help="GET /health while a model loads (the start-up load, a swap, a wake): 200 (the default) answers 200 with "
                         "\"loaded\": false and the load's percent, as the web page reads; 503 answers 503 with the same fields "
                         "plus \"progress\" (0..1), \"message\" and a Retry-After, for a proxy in front that takes any 200 as ready")
    ap.add_argument("--totals-reset", action="store_true",
                    help="reset the persistent counters: move the current file to .prev.json and start fresh")
    ap.add_argument("--cost-in", type=cost_rate, default=0, metavar="USD",
                    help="price per million input tokens in US dollars (default 0)")
    ap.add_argument("--cost-out", type=cost_rate, default=0, metavar="USD",
                    help="price per million output tokens in US dollars (default 0)")
    ap.add_argument("--cost-cache-write", type=cost_rate, default=None, metavar="USD",
                    help="price per million new (cache-write) input tokens (default: same as --cost-in)")
    ap.add_argument("--cost-cache-hit", type=cost_rate, default=None, metavar="USD",
                    help="price per million reused (cache-hit) input tokens (default: same as --cost-in)")
    return ap


def bench_args(path: str, engine_bin: str) -> list[str]:
    """Engine arguments for a benchmark. Server options and request settings stay with the server."""
    settings = model_settings(build_parser(), ["--config", path])
    if len(settings) != 1:
        raise ValueError("basalt-bench needs exactly one model in the config file")
    args, _, words, _ = settings[0]
    known = engine_flags_of(engine_bin)
    if known is None:
        raise ValueError(f"cannot run {engine_bin} --list-flags")
    check_engine_flags(words, known, "engine")
    out = ["--model", args.model]
    for flag, value in (("--gpu", args.gpu), ("--gpu-mode", args.gpu_mode), ("--gpu-share", args.gpu_share)):
        if value is not None:
            out += [flag, value]
    out += words
    if any(not word or "\0" in word for word in out):
        raise ValueError("empty argument or NUL in an engine argument")
    return out


if __name__ == "__main__":
    try:
        words = bench_args(*sys.argv[1:])
    except ValueError as e:
        raise SystemExit(str(e)) from None
    # Preserve spaces and newlines in paths. An empty final word marks a complete reply.
    sys.stdout.buffer.write(("\0".join(words) + "\0\0").encode("utf-8"))
