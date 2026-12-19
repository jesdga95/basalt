"""The Manage page's config writes: a downloaded pack registered as a model entry, and settings edits saved. Both go
through the same pipeline: the candidate file is written to a temporary beside the config, read back the way the
server itself reads a config at start, and its engine words are checked against the engine's own flag list; only a
candidate that would start is swapped in, the old file kept as a numbered backup beside it.

Every setting here takes effect when the server is restarted: the model set and each engine's arguments are fixed at
start, so the answers name what changed for the page's pending-changes banner."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from serve.config import (build_parser, check_engine_flags, config_dir, engine_flags_of, engine_groups,
                          load_config_file, read_config, without_secrets)

BACKUPS = 3                                 # the rolling <config>.bak-N kept beside the file
# a pack file's name as the catalog lists it: one path step, nothing above the models folder (serve/manage.py reads
# the same shape from the repos' trees)
PACK_RE = re.compile(r"^[\w.-]+/[\w.-]+$")                 # an owner/repo pair as the HF API names them
FILE_RE = re.compile(r"^[\w][\w.-]*\.basalt$")


def configured_paths(config_path: str | None) -> dict[str, str]:
    """The model files a config names, as absolute paths: {path: alias or ""}. An entry that names no file is left
    out; a missing file stays (the catalog marks the pack not installed against it)."""
    if not config_path:
        return {}
    try:
        raw = read_config(config_path)
    except ValueError:
        return {}
    here = config_dir(config_path)
    out: dict[str, str] = {}
    for entry in raw.get("models") or []:
        if isinstance(entry, dict) and isinstance(entry.get("model"), str) and entry["model"].strip():
            p = str(here / os.path.expanduser(entry["model"]))
            out.setdefault(p, str(entry.get("alias") or ""))
    return out


def view(config_path: str | None) -> dict:
    """The config as the settings editor shows it: the file's object, secrets dropped, with the file's own path."""
    if not config_path:
        return {"config": None, "path": None}
    return {"config": without_secrets(read_config(config_path)), "path": str(Path(config_path).resolve())}


def suggest_alias(pack_file: str, taken: list[str]) -> str:
    """A model entry's alias from the pack's file name (Qwen4-35B-A3B-NVFP4.basalt -> qwen4-35b-a3b-nvfp4), the first
    free one of the series when the name is taken."""
    stem = re_lower(Path(pack_file).name.removesuffix(".basalt"))
    alias, n = stem, 1
    while alias in taken:
        n += 1
        alias = f"{stem}-{n}"
    return alias


def re_lower(text: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")


def _backup(config_path: str) -> Path:
    """The current file as <config>.bak-N, N rolling 1..BACKUPS, oldest dropped."""
    oldest = Path(f"{config_path}.bak-{BACKUPS}")
    if oldest.exists():
        oldest.unlink()
    for n in range(BACKUPS - 1, 0, -1):
        p, nxt = Path(f"{config_path}.bak-{n}"), Path(f"{config_path}.bak-{n + 1}")
        if p.exists():
            p.rename(nxt)
    backup = Path(f"{config_path}.bak-1")
    shutil.copy2(config_path, backup)
    return backup


def _text(raw: dict) -> str:
    return json.dumps(raw, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _validate(raw: dict, config_path: str, engine_bin: str | None) -> None:
    """ValueError unless the candidate would start: the file read back through the server's own config loader, and its
    engine words checked against the engine binary's flag list. Paths resolve beside the real config, so a candidate
    is validated exactly where it will live."""
    here = config_dir(config_path)
    fd, tmp = tempfile.mkstemp(dir=here, prefix=".config-validate-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_text(raw))
        cfg = load_config_file(tmp, build_parser())
        known = engine_flags_of(engine_bin) if engine_bin else None
        for i, entry in enumerate(cfg.models):
            for group in engine_groups([w for words in (entry.shared_words, entry.own_words) for w in words]):
                check_engine_flags(group, known, f"models[{i}]")
    finally:
        Path(tmp).unlink(missing_ok=True)


def _changed(old: dict, new: dict) -> list[str]:
    """What a save touches, as the pending-changes names the page lists."""
    out = []
    for section in ("server", "engine"):
        a, b = old.get(section) or {}, new.get(section) or {}
        for k in sorted({*a, *b}):
            if a.get(k) != b.get(k):
                out.append(f"{section}.{k}")
    old_m, new_m = old.get("models") or [], new.get("models") or []
    for i in range(max(len(old_m), len(new_m))):
        a = old_m[i] if i < len(old_m) else None
        b = new_m[i] if i < len(new_m) else None
        if a is None and b is not None:
            out.append(f"models[{i}] added ({b.get('alias') or Path(str(b.get('model'))).name})")
        elif a is not None and b is None:
            out.append(f"models[{i}] removed ({a.get('alias') or Path(str(a.get('model'))).name})")
        else:
            for k in sorted({*a, *b}):
                if a.get(k) != b.get(k):
                    out.append(f"models[{i}].{k}")
    return out


def save(config_path: str | None, raw, engine_bin: str | None) -> dict:
    """A settings edit, the whole config object replaced: validated, the current file backed up, the candidate swapped
    in atomically. ValueError carries the loader's own wording, so the page shows what the server would say at start."""
    if not config_path:
        raise ValueError("this server runs without a config file; start it with --config to manage settings")
    if not isinstance(raw, dict):
        raise ValueError("config: the config file's object")
    before = read_config(config_path)                  # ValueError: the running file is broken; refuse to build on it
    _validate(raw, config_path, engine_bin)
    if _text(raw) == _text(before):
        return {"status": "saved", "changed": []}
    backup = _backup(config_path)
    _write(config_path, raw)
    return {"status": "saved", "backup": str(backup), "changed": _changed(before, raw)}


def register(config_path: str | None, pack_file: str, models_dir: str, alias, settings,
             engine_bin: str | None) -> dict:
    """A downloaded pack as a new model entry: {model, alias, ...settings}, where settings are the entry keys the page
    collected (kv, max-context, ...). The alias defaults to the pack's name; the entry is appended, validated with the
    rest of the file, and saved. ValueError for anything the server would refuse at start."""
    if not config_path:
        raise ValueError("this server runs without a config file; start it with --config to register models")
    if not isinstance(pack_file, str) or not FILE_RE.match(pack_file):
        raise ValueError("file: the pack's file name, as the catalog lists it")
    before = read_config(config_path)
    entries = before.get("models") or []
    taken = [str(e.get("alias")) for e in entries if isinstance(e, dict) and e.get("alias")]
    alias = suggest_alias(pack_file, taken) if alias is None else str(alias).strip()
    if not alias:
        raise ValueError("alias: a name")
    if any(str(e.get("alias")) == alias for e in entries if isinstance(e, dict)):
        raise ValueError(f"alias: {alias!r} is already a model's name")
    rel = os.path.relpath(str(Path(models_dir) / pack_file), config_dir(config_path))
    entry: dict = {"model": rel, "alias": alias}
    if isinstance(settings, dict):
        entry.update(settings)
    elif settings is not None:
        raise ValueError("settings: an object of entry keys")
    raw = {**before, "models": [*entries, entry]}
    _validate(raw, config_path, engine_bin)
    backup = _backup(config_path)
    _write(config_path, raw)
    return {"status": "registered", "alias": alias, "model": entry["model"], "backup": str(backup),
            "changed": [f"models[{len(entries)}] added ({alias})"]}


def remove_entry(config_path: str | None, alias: str, engine_bin: str | None) -> dict:
    """Drop one model entry by its alias, through the same validated, backed-up write a settings save takes. The
    config loader refuses a models list emptied of entries, so deleting the last model is an error, not an accident."""
    if not config_path:
        raise ValueError("this server runs without a config file; start it with --config to manage models")
    before = read_config(config_path)
    entries = before.get("models") or []
    keep = [e for e in entries if not (isinstance(e, dict) and str(e.get("alias")) == alias)]
    if len(keep) == len(entries):
        raise ValueError(f"alias: no model entry named {alias!r}")
    raw = {**before, "models": keep}
    out = save(config_path, raw, engine_bin)
    out["status"] = "removed"
    return out


def _write(config_path: str, raw: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=config_dir(config_path), prefix=".config-write-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_text(raw))
        os.replace(tmp, config_path)
    except OSError:
        Path(tmp).unlink(missing_ok=True)
        raise
