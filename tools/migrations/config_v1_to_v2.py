#!/usr/bin/env python3
"""Turn a single-model server config into the v2 shape with "models": prints it, or writes it to a new file.

    python3 tools/migrations/config_v1_to_v2.py basalt_config.json [-o NEW.json]

The input is only read. What says which model it is goes in the model entry; the rest goes in the top-level "engine", where
it applies to every model added later; what the whole server shares stays in "server".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import flag_table  # noqa: E402
from serve.util.config_json import load_config_json  # noqa: E402

VERSION = 2
# the server options that are a model's (data/flags.toml: the scope of each), and so leave "server"
PER_MODEL = {key for key, entry in flag_table.load()["server"].items()
             if flag_table.facts(entry).get("scope") in ("entry", "model-entry")}
SHARED = {"idle-sleep", "idle-unload", "min-free-vram-mib"}    # of those, what applies to every model added later
WITH_MODEL = {"max-context", "kv"}                             # the engine flags that stay with the model
# v1 settings v2 has no key for: slot-full-context gave each slot the whole --max-context, which every slot reaches
# from the KV pool, so it is left out
GONE = {"slot-full-context"}
# stays with the model: its identity, what it costs and how it answers
ENTRY_KEYS = (PER_MODEL - SHARED) | WITH_MODEL
# server options that apply per model and leave "server"
MODEL_OPTIONS = ENTRY_KEYS | PER_MODEL


def name_of(key) -> str:
    return str(key).strip().lower().replace("_", "-").removeprefix("--")


def migrated(old) -> dict:
    """The v2 object for a v1 one; ValueError when `old` is not a v1 config that names its model."""
    if not isinstance(old, dict) or "models" in old:
        raise ValueError("not a v1 config: it already has \"models\"" if isinstance(old, dict) else "expected a JSON object")
    # a "version" key on the single-model shape (a v1 file marked 2 by hand) is what the server sends here too
    extra = set(old) - {"v", "version", "server", "engine"}
    if extra:
        raise ValueError(f"not a v1 config: unexpected key {sorted(extra)[0]!r}")
    for sec in ("server", "engine"):
        if sec in old and not isinstance(old[sec], dict):
            raise ValueError(f'not a v1 config: "{sec}" must be a JSON object')
    server, engine, entry, shared = {}, {}, {}, {}
    for key, value in old.get("server", {}).items():
        name = name_of(key)
        if name in GONE:
            continue
        if name in ENTRY_KEYS:
            entry[name] = value
        elif name in MODEL_OPTIONS:
            shared[name] = value
        else:
            server[name] = value
    for key, value in old.get("engine", {}).items():
        name = name_of(key)
        if name in GONE:
            continue
        (entry if name in ENTRY_KEYS else shared)[name] = value
    if "model" not in entry:
        raise ValueError("this config names no model (\"model\" in \"server\"): add it first")
    engine = shared
    out = {"version": VERSION, "models": [entry]}
    if engine:
        out["engine"] = engine
    if server:
        out["server"] = server
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="the old config file; only read")
    ap.add_argument("-o", "--output", help="write here instead of printing; the file must not exist")
    a = ap.parse_args(argv)
    try:
        new = migrated(load_config_json(a.config))
    except (OSError, ValueError) as e:
        print(f"{a.config}: {e}", file=sys.stderr)
        return 2
    text = json.dumps(new, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if not a.output:
        sys.stdout.write(text)
        return 0
    try:
        with Path(a.output).open("x", encoding="utf-8") as f:
            f.write(text)
    except OSError as e:
        print(f"{a.output}: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
