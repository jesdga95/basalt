"""The adapters of a config file: the `adapter` of a model entry, which that model always runs with, and the entries that name a
`base`, each a model name of its own on the base entry's engine (docs/configuration/adapters.md)."""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

# what an adapter entry may set beside `alias`, `base` and `adapter`: how its requests are sampled and how they think.
# Everything else belongs to the engine, which is the base entry's.
OPTIONS = frozenset({
    "temperature", "top-p", "top-k", "min-p", "presence-penalty", "frequency-penalty", "repetition-penalty", "penalty-last-n",
    "seed", "no-think-sampling", "reasoning-effort", "reasoning-budget-tokens", "reasoning-wrap-up", "thinking-loop-tokens", "thinking-max-codeblocks",
    "answer-room", "max-output-tokens", "fit-max-tokens"})
KEYS = ("file", "scale", "layers", "mode", "decode-only")
MODES = ("add", "project")


@dataclass
class AdapterEntry:
    """An entry with a `base`: its place in the file, its base's place, its server options as command-line words and the engine
    words that load it under its name."""
    index: int
    alias: str
    base: int
    argv: list[str] = field(default_factory=list)
    words: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    auto_route: bool = False

    @property
    def name(self) -> str:
        return engine_name(self.alias)


def engine_name(alias: str) -> str:
    """The alias as the engine's `name=` and a request line's `adapter=` take it: one word without a comma."""
    return quote(alias, safe="/:@+")


def read(where: str, value, here: Path, alias: str | None = None) -> tuple[list[str], list[str]]:
    """The `--adapter` words of an `adapter` setting, and its files: a file, {"file": ..., "scale": ..., "layers": [A, B],
    "mode": ..., "decode-only": ...}, or a list of these, which are summed. ValueError for anything else."""
    words: list[str] = []
    files: list[str] = []
    items = value if isinstance(value, list) else [value]
    if not items:
        raise ValueError(f"{where}: an empty list names no file")
    decode_only_seen: bool | None = None
    for item in items:
        spec = {"file": item} if isinstance(item, str) else item
        if not isinstance(spec, dict):
            raise ValueError(f'{where}: a file, {{"file": FILE, ...}} or a list of these, not {json.dumps(item)}')
        unknown = [k for k in spec if k not in KEYS]
        if unknown:
            raise ValueError(f"{where}: {unknown[0]!r} is not a setting of an adapter ({', '.join(KEYS)})")
        file, scale, layers, mode, decode_only = (spec.get(k) for k in KEYS)
        if not isinstance(file, str) or not file.strip() or any(c in file for c in "\0\r\n"):
            raise ValueError(f'{where}: "file" names the adapter\'s file or folder')
        path = str(here / os.path.expanduser(file))
        if re.search(r",(name|scale|layers|mode|decode-only)=", path):
            raise ValueError(f"{where}: {path}: a path with ,name= ,scale= ,layers= ,mode= or ,decode-only= in it cannot be given to the engine")
        text = path
        if "scale" in spec:
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale == 0:
                raise ValueError(f"{where}: scale is a number other than 0, not {json.dumps(scale)}")
            text += f",scale={scale}"
        if "layers" in spec:
            if not (isinstance(layers, list) and len(layers) == 2 and all(type(x) is int for x in layers) and 0 <= layers[0] <= layers[1]):
                raise ValueError(f"{where}: layers is [first, last], not {json.dumps(layers)}")
            text += f",layers={layers[0]}-{layers[1]}"
        if "mode" in spec:
            if mode not in MODES:
                raise ValueError(f"{where}: mode is {' or '.join(MODES)}, not {json.dumps(mode)}")
            text += f",mode={mode}"
        item_decode_only = False
        if "decode-only" in spec:
            if not isinstance(decode_only, bool):
                raise ValueError(f"{where}: decode-only is true or false, not {json.dumps(decode_only)}")
            item_decode_only = decode_only
        if decode_only_seen is None:
            decode_only_seen = item_decode_only
        elif decode_only_seen != item_decode_only:
            raise ValueError(f"{where}: decode-only must match across every file of the same adapter")
        if item_decode_only:
            text += ",decode-only=1"
        if alias is not None:
            text += f",name={engine_name(alias)}"
        words += ["--adapter", text]
        files.append(path)
    return words, files


def base_of_entry(i: int, entries: list[dict]) -> int:
    """The place of the entry that entry `i` names as its `base`; ValueError when no model entry has that alias."""
    where, name = f"models[{i}].base", entries[i]["base"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where}: the alias of the model entry it adapts")
    found = [k for k, e in enumerate(entries) if e.get("alias") == name]
    if not found:
        have = [json.dumps(e["alias"], ensure_ascii=False) for e in entries if isinstance(e.get("alias"), str) and "base" not in e]
        raise ValueError(f"{where}: no model entry has the alias {json.dumps(name, ensure_ascii=False)}" +
                         (f" (there is {', '.join(have)})" if have else " (give the model entry an alias)"))
    if "base" in entries[found[0]]:
        raise ValueError(f"{where}: {json.dumps(name, ensure_ascii=False)} is an adapter entry itself; name a model entry, and list "
                         "every file to sum under \"adapter\"")
    return found[0]


def routes(where: str, value, entries: list[AdapterEntry]) -> list[tuple[re.Pattern, str, str | None]]:
    """Compile literal terms once. Only named adapters on this engine are selectable."""
    names = {entry.alias: entry.name for entry in entries}
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list of adapter routes")
    out = []
    seen = {"BASE"}
    for i, rule in enumerate(value):
        if not isinstance(rule, dict) or set(rule) - {"marker"} != {"adapter", "match"}:
            raise ValueError(f"{where}[{i}]: expected adapter and match")
        alias, terms = rule["adapter"], rule["match"]
        marker = rule.get("marker")
        if "marker" in rule:
            if not isinstance(marker, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]{0,31}", marker) or marker in seen:
                raise ValueError(f"{where}[{i}].marker: use a unique uppercase identifier other than BASE")
            seen.add(marker)
        if not isinstance(alias, str) or alias not in names:
            raise ValueError(f"{where}[{i}].adapter: expected an adapter alias on this model")
        if not isinstance(terms, list) or not terms:
            raise ValueError(f"{where}[{i}].match: expected a non-empty list of terms")
        patterns = []
        for term in terms:
            if not isinstance(term, str) or not term.removesuffix("*").strip() or "*" in term[:-1]:
                raise ValueError(f"{where}[{i}].match: expected text with an optional final *")
            literal = re.escape(" ".join(term.removesuffix("*").split()))
            patterns.append(literal if term.endswith("*") else literal + r"(?!\w)")
        out.append((re.compile(r"(?<!\w)(?:" + "|".join(patterns) + ")", re.I), names[alias], marker))
    return out
