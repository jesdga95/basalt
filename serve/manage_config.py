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
from serve.engine.vision import check_gpu, model_plan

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
        for entry in _entries_of(raw):                   # the engine's own gpu rule: a mode needs two or more cards
            check_gpu(entry.get("gpu"), entry.get("gpu-mode"), entry.get("gpu-share"))
    finally:
        Path(tmp).unlink(missing_ok=True)


def _entries_of(raw: dict) -> list:
    return raw.get("models") or []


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
    for a, b in zip(_entries_of(before), _entries_of(raw)):
        if not isinstance(a, dict) or not isinstance(b, dict):
            continue
        if b.get("gpu") != a.get("gpu") or b.get("gpu-mode") != a.get("gpu-mode"):
            _probe_candidate(config_path, str(b.get("model")), b.get("gpu"), b.get("gpu-mode"), engine_bin)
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
    _probe_candidate(config_path, entry["model"], entry.get("gpu"), entry.get("gpu-mode"), engine_bin)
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


def pack_capabilities(engine_bin: str, path: str, gpu: str) -> dict:
    """What the engine itself says this pack runs: the KV formats with their default, the spec default, the context
    ceiling, and each gpu-mode's verdict on the intended cards, with the engine's own refusal text. Three --gpu-plan
    runs that parse the pack by the model's own rules and load nothing. The engine's own error on a mode — an arch
    cap like "takes at most 2 cards" as much as "does not run it" — refuses the mode; a verdict the page could not
    ask for (no engine binary, a run that failed on the machine) reads allowed, so the page never narrows a choice
    on what it does not know."""
    def one(mode: str) -> dict:
        try:
            model_plan(engine_bin, path, gpu or None, [], mode=mode)
            return {"ok": True, "reason": None}
        except ValueError as e:
            reason = str(e)
            return {"ok": "could not check" in reason, "reason": reason}
    modes = {mode: one(mode) for mode in ("peer", "split")}
    try:
        plan = model_plan(engine_bin, path, None, [])
    except ValueError as e:
        return {"modes": modes, "kv_supported": [], "kv_default": None, "spec_default": None,
                "max_context": None, "arch": None, "error": str(e)}
    kv = plan.get("kv") if isinstance(plan.get("kv"), dict) else {}
    return {"modes": modes, "kv_supported": kv.get("supported") or [], "kv_default": kv.get("default"),
            "spec_default": plan.get("spec"), "max_context": plan.get("max_context"), "arch": plan.get("arch")}


def _probe_candidate(config_path: str, model_str: str, gpu, gpu_mode, engine_bin: str | None) -> None:
    """A candidate the engine itself would refuse at start is refused here, with the engine's own words: the gpu-mode
    verdict comes from the same --gpu-plan probe the start runs. Only "does not run" class answers block a save; a
    capacity answer while the cards are busy is the start's to make."""
    if not engine_bin or not gpu_mode:
        return
    path = Path(config_dir(config_path) / os.path.expanduser(str(model_str)))
    if not path.is_file():
        return
    verdict = pack_capabilities(engine_bin, str(path), str(gpu or ""))["modes"].get(str(gpu_mode))
    if verdict is not None and verdict["ok"] is False:
        raise ValueError(verdict["reason"])


def entry_probe_inputs(config_path: str | None, alias: str) -> dict | None:
    """What a registered entry needs for a capability probe: its pack's absolute path, the file's mtime and the cards
    it names. None when no config, no such alias, or no file."""
    if not config_path:
        return None
    try:
        raw = read_config(config_path)
    except ValueError:
        return None
    entry = next((e for e in raw.get("models") or [] if isinstance(e, dict) and e.get("alias") == alias), None)
    if entry is None or not isinstance(entry.get("model"), str):
        return None
    path = Path(config_dir(config_path) / os.path.expanduser(entry["model"]))
    if not path.is_file():
        return None
    return {"path": str(path), "mtime": path.stat().st_mtime, "gpu": str(entry.get("gpu") or "")}


def _write(config_path: str, raw: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=config_dir(config_path), prefix=".config-write-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_text(raw))
        os.replace(tmp, config_path)
    except OSError:
        Path(tmp).unlink(missing_ok=True)
        raise
