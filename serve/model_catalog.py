"""The models page's catalog: every model the docs list and the packs this machine has for it.

The list is docs/models/models.json, the same file the model index is built from. A local pack belongs to a model
when the file name's letters and digits start with the model id's ("Qwen4-35B-A3B" takes "Qwen4-35B-A3B-NVFP4"), with
one alias for a pack whose name abbreviates its model ("Qwen3.8-FN-..." is Qwen3.8-Flash-Next). The downloader
promotes a pack in parts with its first part last, so a NAME-01.basalt on disk means the pack is whole. A pack is
"registered" when a model entry of the --config file names it: only registered packs are loaded. A pack the config does not name is
still listed when it sits in the directory the configured packs live in, as registered: false.

The folder downloads go to is the page's own setting, kept in serve-settings.json beside the --config file (or under
the user's Basalt cache when the server has no config). That folder is scanned like the configured packs' directory,
so a pack copied there shows up on the page without a config edit, and the page can show and change the folder. The
same file keeps the folders a failed deletion left a pack with no config entry in, so a restart still scans them.
"""
from __future__ import annotations

import copy
import json
import os
import re
import threading
from pathlib import Path

from serve.config import config_dir, read_config
from serve.util.atomic_file import create_temp_file

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "models" / "models.json"
ALIASES = {"qwen3.8-flash-next": ("qwen3.8-fn",)}   # this model's packs abbreviate Flash-Next as FN
SETTINGS_FILE = "serve-settings.json"               # the models page's own settings, beside the --config file
PART_TAIL = re.compile(r"-(?!01)\d\d\.basalt$")     # a part after the first: a pack in parts is named by its -01
_SETTINGS_LOCK = threading.RLock()                  # guards the settings file's read-modify-writes (folder, leftovers)


def _squash(text) -> str:
    """Letters and digits only, lower-cased: a model id and a pack name differ in punctuation and spacing."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def belongs(model_id: str, file_name: str) -> bool:
    """Whether file_name is a pack of model_id: the pack's squashed name starts with the model's, or with a known alias
    of it. Only that way: a pack named after no model ("Qwen.basalt") is nobody's."""
    want = _squash(model_id)
    have = _squash(Path(str(file_name)).stem)
    if not want or not have:
        return False
    if have.startswith(want):
        return True
    return any(have.startswith(_squash(alias)) for alias in ALIASES.get(str(model_id).lower(), ()))


def _path(entry: dict, base) -> Path | None:
    value = str(entry.get("model") or "")
    if not value:
        return None
    # the config loader expands a leading ~ against the user's home: the catalog must name the same file
    path = Path(os.path.expanduser(value))
    return path if path.is_absolute() else Path(base or ".") / path


def _file_key(path) -> tuple:
    """What names one file on disk: its device and inode, or its real absolute name when it is gone."""
    try:
        st = os.stat(path)
        if st.st_ino:
            return ("file", st.st_dev, st.st_ino)
    except OSError:
        pass
    return ("path", os.path.normcase(os.path.realpath(str(path))))


def pack_size(path: Path) -> int | None:
    """The bytes of a pack: its one file's, or every part's of NAME-01.basalt, NAME-02.basalt, ...; None when the
    pack's own file is not there."""
    try:
        if not path.is_file():
            return None
        if not path.name.endswith("-01.basalt"):
            return path.stat().st_size
        parts = [p for p in path.parent.iterdir() if re.fullmatch(re.escape(path.name[:-len("01.basalt")]) +
                                                                   r"\d\d\.basalt", p.name)]
        return sum(p.stat().st_size for p in parts) or None
    except OSError:
        return None


def pack_files(path: Path) -> list[Path]:
    """The files a pack is made of: its one file, or every part of NAME-01.basalt, NAME-02.basalt, ... that is there."""
    try:
        if not path.name.endswith("-01.basalt"):
            return [path] if path.is_file() else []
        return sorted(p for p in path.parent.iterdir()
                      if re.fullmatch(re.escape(path.name[:-len("01.basalt")]) + r"\d\d\.basalt", p.name))
    except OSError:
        return []


def scan_dirs(entries, base, model_dir=None, extra=()) -> list[Path]:
    """The folders the catalog scans for packs: each configured pack's folder, then the one the page chose, then any
    folder in `extra` (one a failed deletion left a pack with no config entry in)."""
    dirs: list[Path] = []
    for entry in entries or []:
        if isinstance(entry, dict):
            path = _path(entry, base)
            if path is not None and path.parent not in dirs:
                dirs.append(path.parent)
    for value in (model_dir, *extra):
        if value is not None and Path(value) not in dirs:
            dirs.append(Path(value))
    return dirs or [ROOT / "model"]


def _packs(entries, base, model_dir=None, extra=()) -> list[dict]:
    """Every local pack the config names — one row per entry, so two aliases of one pack are two rows, each with its
    own runtime name — then every pack root in the folder the page chose and the one the configured packs live in
    that no entry names."""
    rows: list[dict] = []
    seen: set[tuple] = set()
    named: set[tuple] = set()

    def row(path: Path, alias, registered: bool) -> None:
        key = (_file_key(path), str(alias or ""))
        if key in seen:
            return
        seen.add(key)
        # The server's runtime name for an unaliased entry is the file name (server.py Registry); an unregistered
        # file is only shown until it has a config entry, so it keeps the shorter stem the page displays.
        rows.append({"alias": alias or (path.name if registered else path.stem), "file": path.name,
                     "path": str(path), "size": pack_size(path), "registered": registered})

    for entry in entries or []:
        if isinstance(entry, dict):
            path = _path(entry, base)
            if path is not None:
                named.add(_file_key(path))
                row(path, entry.get("alias"), True)
    for directory in scan_dirs(entries, base, model_dir, extra):
        try:
            files = sorted(directory.glob("*.basalt"))
        except OSError:
            files = []
        for path in files:
            if not PART_TAIL.search(path.name) and _file_key(path) not in named:
                row(path, None, False)
    return rows


def pack_file(entries, base, model_dir, value, extra=()) -> Path | None:
    """The pack file the catalog row's `path` names, when it is one the catalog scans: a pack root — a single
    NAME.basalt or the first part NAME-01.basalt of a pack in parts — directly in one of the folders it looks in. None
    for any other path — a pack of the same name in another folder, a file the page was not given, or a later part of
    a pack in parts, which the catalog never lists as a row."""
    path = Path(str(value or ""))
    if (not path.is_absolute() or not path.name.endswith(".basalt") or PART_TAIL.search(path.name)
            or not path.is_file()):
        return None
    want = _file_key(path)
    for directory in scan_dirs(entries, base, model_dir, extra):
        candidate = directory / path.name
        if _file_key(candidate) == want:
            return candidate
    return None


def naming_entries(entries, base, path) -> list[int]:
    """The indices of the model entries of the config that name the pack file at path."""
    want = _file_key(path)
    out = []
    for i, entry in enumerate(entries or []):
        if isinstance(entry, dict):
            named = _path(entry, base)
            if named is not None and _file_key(named) == want:
                out.append(i)
    return out


def pack_aliases(entries, base, path) -> list[str]:
    """The names the config's entries that name the pack file at path load it under: their alias, or the file's own
    name for an entry without one."""
    want = _file_key(path)
    out: list[str] = []
    for entry in entries or []:
        if isinstance(entry, dict):
            named = _path(entry, base)
            if named is not None and _file_key(named) == want:
                name = str(entry.get("alias") or path.name)
                if name not in out:
                    out.append(name)
    return out


def names_pack(entries, base, path) -> bool:
    """Whether a model entry of the config names the pack file at path."""
    return bool(naming_entries(entries, base, path))


def pack_dir(entries=None, base=None, model_dir=None) -> Path:
    """Where a download goes: the folder the page chose, else the directory of the configured packs, else model/."""
    if model_dir is not None:
        return Path(model_dir)
    for entry in entries or []:
        if isinstance(entry, dict):
            path = _path(entry, base)
            if path is not None:
                return path.parent
    return ROOT / "model"


def pack_count(directory) -> int:
    """How many packs a folder holds: one per pack root, so a pack in parts (NAME-01.basalt, NAME-02.basalt, ...) is
    one pack and a .part download is none."""
    try:
        return sum(1 for path in Path(directory).glob("*.basalt")
                   if path.is_file() and not PART_TAIL.search(path.name))
    except OSError:
        return 0


def settings_path(shared) -> Path:
    """Where the models page keeps its settings: beside the --config file, else in the user Basalt cache."""
    override = str(getattr(shared, "settings_file", "") or "")
    if override:
        return Path(override)
    base = str(getattr(shared, "config_dir", "") or "")
    if base:
        return Path(base) / SETTINGS_FILE
    return Path.home() / ".cache" / "basalt" / SETTINGS_FILE


def read_settings(path) -> dict:
    """The settings file object; {} when it is absent, unreadable or not JSON."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_settings(path, data: dict) -> None:
    """Replace the settings file atomically through a temp name of its own; ValueError when it cannot be written."""
    path = Path(path)
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = create_temp_file(path.parent, prefix=f".{path.name}-", suffix=".tmp")
        tmp = Path(name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except OSError as e:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise ValueError(f"cannot save the model folder: {e.strerror or e}") from None


def _change_settings(path: Path, change) -> None:
    """Read, change and write the settings file as one step under the settings lock, so a folder change and a
    failed delete's leftover update (different routes, different locks) cannot lose each other's key."""
    with _SETTINGS_LOCK:
        data = read_settings(path)
        change(data)
        if data:
            write_settings(path, data)
        else:
            path.unlink(missing_ok=True)


def attach(shared, config) -> None:
    """The models page's starting state on shared: the --config file's model entries and directory, the folder the
    page chose for packs, and the folders a failed deletion left a pack with no config entry in. Read once here; the
    page's routes re-read the config file as the console saves it."""
    if config:
        shared.config_entries = copy.deepcopy(read_config(config)["models"])
        shared.config_dir = str(config_dir(config))
    shared.model_dir = load_dir(shared)
    shared.pack_leftovers = load_leftovers(shared)


def load_dir(shared):
    """The folder the page chose, or None when it never did: keeps the setting across server restarts."""
    with _SETTINGS_LOCK:
        value = read_settings(settings_path(shared)).get("model_dir")
    return Path(value) if isinstance(value, str) and value else None


def save_dir(shared, path: Path) -> Path:
    """Keep path as the download folder, in the settings file and on shared, and return it."""
    _change_settings(settings_path(shared), lambda data: data.__setitem__("model_dir", str(path)))
    shared.model_dir = path
    return path


def load_leftovers(shared) -> set[str]:
    """The folders a failed deletion left a pack with no config entry in, kept across server restarts: a folder that
    holds no pack root any more is dropped."""
    with _SETTINGS_LOCK:
        value = read_settings(settings_path(shared)).get("pack_leftovers")
    dirs = {item for item in value if isinstance(item, str) and item} if isinstance(value, list) else set()
    return {folder for folder in dirs if pack_count(folder)}


def save_leftovers(shared, dirs) -> None:
    """Keep the leftover folders in the settings file beside the chosen folder, so a restart still scans them; when
    the file cannot be written they stay in memory only."""
    def change(data: dict) -> None:
        if dirs:
            data["pack_leftovers"] = sorted(dirs)
        else:
            data.pop("pack_leftovers", None)
    try:
        _change_settings(settings_path(shared), change)
    except (OSError, ValueError):
        pass


def clear_dir(shared) -> None:
    """Forget the chosen folder: downloads and the scan go back to the configured packs directory."""
    try:
        _change_settings(settings_path(shared), lambda data: data.pop("model_dir", None))
    except OSError as e:
        raise ValueError(f"cannot clear the model folder: {e.strerror or e}") from None
    shared.model_dir = None


def checked_dir(value) -> Path:
    """The absolute, existing, writable folder value names; created when it is missing. ValueError otherwise."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("dir: a folder path")
    path = Path(os.path.expanduser(value.strip()))
    if not path.is_absolute():
        raise ValueError("dir: an absolute path")
    if path.exists() and not path.is_dir():
        raise ValueError(f"dir: {path} is not a folder")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ValueError(f"dir: cannot create {path}: {e.strerror or e}") from None
    path = path.resolve()
    if not os.access(path, os.W_OK | os.X_OK):
        raise ValueError(f"dir: {path} is not writable")
    return path


def documented_packs(model_id, docs: Path | None = None) -> list:
    """The pack names the docs list for model_id, in the docs' order (smallest first): the order the models page offers
    them in. Empty for a model the docs name no packs for."""
    try:
        with open(docs or DOCS, "r", encoding="utf-8") as f:
            models = json.load(f)["models"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    for model in models:
        if isinstance(model, dict) and str(model.get("id")) == str(model_id):
            packs = model.get("packs")
            return [str(p) for p in packs if isinstance(p, str) and p] if isinstance(packs, list) else []
    return []


def catalog(entries=None, base=None, docs: Path = DOCS, model_dir=None, extra=()) -> dict:
    """The models page data: every documented model with its local packs, then the packs no model claims."""
    with open(docs, "r", encoding="utf-8") as f:
        models = json.load(f)["models"]
    packs = _packs(entries, base, model_dir, extra)
    used: set[str] = set()
    rows = []
    for model in models:
        mine = [pack for pack in packs if belongs(str(model.get("id", "")), pack["file"])]
        used.update(pack["file"] for pack in mine)
        rows.append({**model,
                     "downloaded": any(pack["size"] is not None for pack in mine),
                     "configured": any(pack["registered"] for pack in mine),
                     "packs": mine})
    return {"models": rows, "local": [pack for pack in packs if pack["file"] not in used],
            "configured": bool(entries), "dir": str(pack_dir(entries, base, model_dir)), "custom": model_dir is not None}
