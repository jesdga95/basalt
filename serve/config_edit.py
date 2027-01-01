"""Changes to the --config file that the console chat's Salty proposes and a person applies (/api/salty/propose and save).

A proposal is a target block ("engine", "server", a model entry, or "new" for another one) and the keys to set in it, null
removing one, or the removal of the whole block. The server makes the edit itself on the text on disk, so comments, order and
formatting stay, and checks the result as a start does. A flag marked `by_hand` in data/flags.toml (who may use the server,
a program, a diagnostic) is refused: only a person changes those, in the file. The file is read at start only, so a saved
change waits for the server's restart.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import shlex
import stat
import subprocess
from serve.util.atomic_file import create_temp_file
import threading
import unicodedata
from pathlib import Path

from serve.config import (ENGINE_FLAGS, ENTRY_OPTIONS, MODEL_OPTIONS, SERVER_FLAGS, check_engine_values, config_dir,
                          config_name, engine_words, model_settings, option_words, read_config, server_options, without_secrets)
from serve.config_check import problems, raising_parser
from serve.engine.vision import flag_refused, gpu_text
from serve.flag_table import by_hand, facts
from serve.start_checks import check_start, model_file_problems
from serve.util.config_json import without_comments

BLOCKS = ("engine", "server")
NEW = "new"                                 # the target that adds a model entry
# the keys of each block, as the config reader takes them (load_config_file), and those only a person changes (`by_hand`)
SERVER_KEYS = tuple(k for k, e in SERVER_FLAGS.items() if facts(e).get("scope", "server") == "server")
ENGINE_KEYS = tuple(sorted(MODEL_OPTIONS)) + tuple(
    k for k, e in ENGINE_FLAGS.items() if k not in SERVER_FLAGS and k != "help" and not facts(e).get("command"))
ENTRY_KEYS = (*sorted(ENTRY_OPTIONS), *ENGINE_KEYS)
BY_HAND = frozenset(k for k, e in {**ENGINE_FLAGS, **SERVER_FLAGS}.items() if by_hand(k, e))
API_KEYS = ("api-key", "api-key-file")
MAX_CHANGES = 64
MAX_TEXT = 4096
MAX_PACKS = 100
BOM = b"\xef\xbb\xbf"
EXAMPLE = 'like {"max-context": 65536}'


class Conflict(ValueError):
    """The file is not the one the proposal was made from."""


# ---- the text edit ----

def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _member(key: str, value) -> str:
    return f"{_dump(key)}: {_dump(value)}"


def _object_text(entry: dict) -> str:
    return "{ " + ", ".join(_member(k, v) for k, v in entry.items()) + " }"


class _Block:
    """The members of the JSON object or list that opens at `at`, as positions in the text; `blank` is the text without
    comments. A list's members have no name and start at their value."""

    def __init__(self, blank: str, at: int):
        decode, skip = json.JSONDecoder().raw_decode, lambda i: re.compile(r"\s*").match(blank, i).end()
        self.open, self.members = at, []                # (name, where it starts, where its value starts and ends)
        i, keyed = skip(at + 1), blank[at] == "{"
        while blank[i] not in "]}":
            name, start = None, i
            if keyed:
                name, end = decode(blank, i)
                start = skip(skip(end) + 1)             # over the colon
            _, stop = decode(blank, start)
            self.members.append((name, i, start, stop))
            i = skip(stop)
            if blank[i] == ",":
                i = skip(i + 1)
        self.close = i

    def find(self, name: str, same=lambda key: key):
        return [m for m in self.members if same(m[0]) == name]


def _line_start(text: str, at: int) -> int:
    return text.rfind("\n", 0, at) + 1


def _indent(text: str, at: int) -> str:
    return re.match(r"[ \t]*", text[_line_start(text, at):]).group()


def _insert(text: str, blank: str, block: _Block, item: str) -> str:
    """`text` with a new last member: on a line of its own when the last one has one, else beside it."""
    nl, inside = "\r\n" if "\r\n" in text else "\n", (block.open + 1, block.close)
    if not block.members:
        indent = _indent(text, block.open)
        if "\n" in text[slice(*inside)]:
            return f"{text[:inside[0]]}{nl}{indent}  {item}{text[inside[0]:]}"
        if text[block.open] == "[" and "\n" in text:
            return f"{text[:inside[0]]}{nl}{indent}  {item}{nl}{indent}{text[block.close:]}"
        pad = " " if text[block.open] == "{" else ""
        return f"{text[:inside[0]]}{pad}{item}{pad}{text[block.close:]}"
    _, at, _, end = block.members[-1]
    if blank[_line_start(blank, at):at].strip():
        return f"{text[:end]}, {item}{text[end:]}"
    eol = blank.find("\n", end)
    if eol < 0 or blank[end:eol].strip():
        eol = end                                       # the block closes on this line
    elif text[eol - 1] == "\r":
        eol -= 1
    return f"{text[:end]},{text[end:eol]}{nl}{_indent(text, at)}{item}{text[eol:]}"


def _remove(text: str, blank: str, obj: _Block, member) -> str:
    """`text` without one member and its comma; a line that held nothing else goes whole."""
    i = obj.members.index(member)
    _, at, _, end = member
    last = i == len(obj.members) - 1
    stop = end if last else blank.index(",", end) + 1
    start, eol = _line_start(blank, at), blank.find("\n", stop)
    if not blank[start:at].strip() and eol >= 0 and not blank[stop:eol].strip():
        at, stop = start, eol + 1
    elif last:
        at -= len(text[:at]) - len(text[:at].rstrip(" \t"))
    else:
        stop += len(text[stop:]) - len(text[stop:].lstrip(" \t"))
    out = text[:at] + text[stop:]
    if last and i:
        comma = blank.index(",", obj.members[i - 1][3])
        out = out[:comma] + out[comma + 1:]
    return out


def _root(text: str) -> tuple[str, _Block]:
    blank = without_comments(text)
    return blank, _Block(blank, blank.index("{"))


def _entries(blank: str, root: _Block) -> _Block:
    return _Block(blank, root.find("models")[-1][2])


def _entry_like(text: str, blank: str, entries: _Block, entry: dict) -> str:
    """A model entry's text in the shape of the one before it: a line for each key where that one has them so."""
    last = entries.members[-1][2] if entries.members else 0
    keys = _Block(blank, last).members if entries.members else []
    if not keys or "\n" not in blank[last:keys[0][1]]:
        return _object_text(entry)
    nl = "\r\n" if "\r\n" in text else "\n"
    indent = nl + _indent(text, keys[0][1])
    return "{" + indent + ("," + indent).join(_member(k, v) for k, v in entry.items()) + nl + _indent(text, last) + "}"


def edit_text(text: str, target: str | int, changes: dict) -> str:
    """The config's text with `changes` made in one block: "engine", "server" or the index of a model entry; NEW adds an entry
    of them. Everything else keeps its bytes."""
    if target == NEW:
        blank, root = _root(text)
        entries = _entries(blank, root)
        return _insert(text, blank, entries, _entry_like(text, blank, entries, changes))
    for key, value in changes.items():
        while True:
            blank, root = _root(text)
            if isinstance(target, int):
                at = _entries(blank, root).members[target][2]
            else:
                found = root.find(target)
                at = found[-1][2] if found else None
            if at is None:
                text = text if value is None else _insert(text, blank, root, f"{_dump(target)}: {_object_text({key: value})}")
                break
            block = _Block(blank, at)
            found = block.find(key, config_name)
            if found and (value is None or len(found) > 1):     # of a key set twice the last one counts
                text = _remove(text, blank, block, found[0])
                continue
            if found:
                text = text[:found[0][2]] + _dump(value) + text[found[0][3]:]
            elif value is not None:
                text = _insert(text, blank, block, _member(key, value))
            break
    return text


def remove_block(text: str, target: str | int) -> str:
    """The config's text without one model entry, or without its "engine" or "server" block."""
    if isinstance(target, int):
        blank, root = _root(text)
        entries = _entries(blank, root)
        return _remove(text, blank, entries, entries.members[target])
    while (found := (at := _root(text))[1].find(target)):
        text = _remove(text, *at, found[0])
    return text


# ---- what may be proposed ----

def _known_words(key: str) -> list[str]:
    """The words an engine flag of a fixed set takes: its `choices`, or for one the engine reads as text those of its docs
    row; [] when the table does not list them or the flag takes a path."""
    entry = ENGINE_FLAGS.get(key, {}) if key not in SERVER_FLAGS else {}
    if facts(entry).get("type") == "string" and "by_hand" not in facts(entry):
        return list(dict.fromkeys(re.findall(r"`([^`]+)`", entry.get("doc", {}).get("type", ""))))
    return list(facts(entry).get("choices", []))


def _checked_text(key: str, text: str) -> None:
    """A text value stays one value of its key: on the engine's command line a leading dash would make it another flag, and
    a character that does not show would make the card say something else than the file."""
    if not text.strip() or len(text) > MAX_TEXT:
        raise ValueError(f"{key}: the text is empty or too long; null removes the key")
    if text.startswith("-") and not re.fullmatch(r"-[0-9.]+", text):
        raise ValueError(f"{key}: a value can't start with a dash (write a path like that as ./-name)")
    if any(unicodedata.category(c)[0] == "C" or unicodedata.category(c) in ("Zl", "Zp") for c in text):
        raise ValueError(f"{key}: the value holds a line break or a character that does not show")


def _checked_value(key: str, value) -> None:
    items = value if isinstance(value, list) else [value]
    for x in items or [None]:
        if not isinstance(x, (bool, int, float, str)) or isinstance(x, float) and not math.isfinite(x) \
                or isinstance(value, list) and isinstance(x, bool):
            raise ValueError(f"{key}: give a number, a string, true or false, a list of numbers or strings where the key takes "
                             "several, or null to remove the key")
        if isinstance(x, str):
            _checked_text(key, x)
    if key not in SERVER_FLAGS:                         # the server's own parser reads its options' types
        flag = facts(ENGINE_FLAGS[key])
        if "value" not in flag and not isinstance(value, bool):
            raise ValueError(f"{key} is a switch: true or false")
        if "value" in flag and flag.get("form") != "optional" and isinstance(value, bool):
            raise ValueError(f"{key} takes a value ({flag['value']}), not {json.dumps(value)}")
        if flag.get("type") == "f64" and isinstance(value, str):
            raise ValueError(f"{key} takes a number")
    words = _known_words(key)
    if words and value not in words:
        raise ValueError(f"{key}: {value!r} is not one of {', '.join(words)}")


def by_hand_text(keys: list[str]) -> str:
    """The refusal of `by_hand` keys of one block, with where a person sets the first of them."""
    key = keys[0]
    if key in API_KEYS:
        where = "only on the command line, with --api-key or --api-key-file; a config file can't hold an API key"
    elif facts(SERVER_FLAGS.get(key, {})).get("scope") == "command-line":
        where = "on the command line only"
    else:
        block = 'under "server"' if key in SERVER_KEYS else 'in the model\'s entry or under "engine"'
        where = f"in the config file {block}, or on the command line with --{key}"
    return f"{', '.join(keys)} can't be changed from the chat. Tell the user to set it by hand {where}"


def checked_changes(block: str, changes) -> dict:
    """The proposed changes under the table's spelling of each key; ValueError, worded for the model that proposed them,
    for a key or value the block does not take. `block`: "engine", "server" or "entry"."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError(f"changes must be an object of config keys and their new values, {EXAMPLE}")
    if len(changes) > MAX_CHANGES:
        raise ValueError(f"at most {MAX_CHANGES} keys in one call")
    allowed = {"server": SERVER_KEYS, "engine": ENGINE_KEYS}.get(block, ENTRY_KEYS)
    out = {}
    for given, value in changes.items():
        key = config_name(given)
        if key in BY_HAND:
            raise ValueError(by_hand_text([key]))
        if key not in allowed:
            if key in SERVER_KEYS or key in ENTRY_KEYS:
                raise ValueError(f"{key} is a setting of " + ("the whole server: use target server" if key in SERVER_KEYS else
                                 "one model: use its name as target" if key in ENTRY_OPTIONS else
                                 "a model: use target engine, or the name of one model"))
            near = difflib.get_close_matches(key, [k for k in dict.fromkeys((*allowed, *SERVER_KEYS, *ENTRY_KEYS)) if k not in BY_HAND], 3)
            raise ValueError(f"{key[:80]!r} is not a setting" + (f"; did you mean {' or '.join(near)}?" if near else
                             ": look the key up with search_docs"))
        if key in out:
            raise ValueError(f"{key} is given twice")
        if key == "model" and value is None:
            raise ValueError("an entry needs its model: to remove the whole entry send remove: true and no changes")
        if value is not None:
            _checked_value(key, value)
        out[key] = value
    return out


def entry_name(entry: dict) -> str:
    return str(entry.get("alias") or re.split(r"[/\\]", str(entry.get("model", "")))[-1])


def served_matches(entry, path) -> bool:
    """Whether a served metadata entry — (name, file name[, full pack path]) — names the pack at `path`. The server
    records the pack's full startup path; an existing full path is compared as the same file (a symlinked folder or
    link is the same pack), and only metadata without one falls back to the file's own name."""
    full = str(entry[2]) if len(entry) > 2 and entry[2] else ""
    if full and os.path.isabs(full):
        try:
            return os.path.samefile(full, path)
        except OSError:                       # the file is gone: the spelling is all that is left to compare
            return os.path.abspath(full) == os.path.abspath(str(path))
    file = str(entry[1]) if len(entry) > 1 and entry[1] else ""
    return bool(file) and Path(file).name == Path(str(path)).name


def find_target(target, models: list[dict], served: list[tuple], base=None) -> str | int:
    """The block a proposal names: "engine", "server", NEW, or a model entry's index, by its alias, its file, the name the
    server lists it under (`served`: (name, file name[, full pack path]) of each entry at start) or its place,
    models[N]. A full served path is compared with the entry's path, relative to `base`; without one, the file name
    is compared with the entry's file name."""
    if target in (*BLOCKS, NEW):
        return target
    if not isinstance(target, str) or not target.strip():
        raise ValueError('target must be "engine", "server", "new" or a model\'s name')
    want = target.strip()
    place = re.fullmatch(r"models\[(\d{1,4})\]", want)
    if place and int(place[1]) < len(models):
        return int(place[1])
    file_names = [re.split(r"[/\\]", str(m.get("model", "")))[-1] for m in models]

    def model_path(model) -> Path | None:
        given = str(model.get("model") or "")
        if not given:
            return None
        path = Path(os.path.expanduser(given))
        return path if path.is_absolute() else Path(base or ".") / path

    def is_this_model(entry, model) -> bool:
        path = model_path(model)
        return path is not None and served_matches(entry, path)

    # A recorded full path maps a served name to its own model wherever it sits; a bare (name, file) record and
    # repeated files keep the old aligned-position mapping, where the server's order is the file's order.
    listed = [None] * len(models)
    for i, model in enumerate(models):
        path = model_path(model)
        if path is not None and len(served) == len(models) and served_matches(served[i], path):
            listed[i] = served[i][0]
            continue
        matches = [entry[0] for entry in served if len(entry) > 2 and entry[2] and is_this_model(entry, model)]
        if len(matches) == 1:
            listed[i] = matches[0]
    for names in ([m.get("alias") for m in models], [m.get("model") for m in models], listed, file_names,
                  [b.rsplit(".", 1)[0] for b in file_names]):
        found = [i for i, n in enumerate(names) if isinstance(n, str) and n.lower() == want.lower()]
        if len(found) == 1:
            return found[0]
        if found:
            raise ValueError(f"{len(found)} entries are called {want}. Use one of these as target: "
                             + ", ".join(f"models[{i}] ({entry_name(models[i])})" for i in found))
    raise ValueError(f"no model is called {want[:80]!r}. Use one of these as target: "
                     + ", ".join(dict.fromkeys(["engine", "server", *map(entry_name, models)])) + ', or "new" to add one')


# ---- the file ----

def _put(path: str, data: bytes, like: os.stat_result) -> None:
    """Write `path` atomically, readable by whoever could read the file `like` describes and by nobody else."""
    fd, tmp = create_temp_file(os.path.dirname(os.path.abspath(path)), prefix=".basalt-config-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        now = os.stat(tmp)
        if (now.st_uid, now.st_gid) != (like.st_uid, like.st_gid):
            os.chown(tmp, like.st_uid, like.st_gid)     # a server run by another user keeps the file its owner's
        os.chmod(tmp, stat.S_IMODE(like.st_mode))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _entry_lines(entry: dict) -> str:
    return "{\n" + ",\n".join(f"  {_member(k, v)}" for k, v in entry.items()) + "\n}"


class ConfigEditor:
    """The config file of a running server. `cli` is the command line it was started with; `served` gives the names of
    its models and, where known, their packs' full startup paths; `cards` the machine's cards (telemetry.machine_cards;
    none: not known). Without a file a proposal is words for the command line."""

    def __init__(self, path: str | None, cli: list[str], engine_bin: str | None = None, served=lambda: [], cards=list):
        self.path = os.path.abspath(path) if path else None
        self.cli, self.engine_bin, self.served, self.cards = list(cli), engine_bin, served, cards
        # reentrant: a deletion holds it across its saves and the file unlinks, so no other save lands in between
        self.lock = threading.RLock()
        self.written: str | None = None                 # the revision this server saved last

    @property
    def backup(self) -> str:
        """Where a save keeps the file it replaces: basalt_config.prev.json, beside the file itself."""
        return str(Path(os.path.realpath(self.path)).with_suffix(".prev.json"))

    def _read(self) -> tuple[str, str]:
        """(text without a byte order mark, revision) of the file on disk."""
        try:
            data = Path(self.path).read_bytes()
            return data.removeprefix(BOM).decode("utf-8"), hashlib.sha256(data).hexdigest()
        except (OSError, UnicodeDecodeError) as e:
            raise ValueError(f"the config file can't be read: {e}") from None

    def view(self, started: dict) -> dict:
        """`started` (settings_view) with the packs the config does not name yet, and the file on disk where it is no longer
        the one the server started with."""
        out = dict(started)
        cards = self.cards()
        if cards:
            out["cards"] = cards
        if self.path:
            try:
                raw = read_config(self.path)
            except ValueError:
                return out
            now = without_secrets(raw)
            if now != started.get("config"):
                out["config_on_disk"] = now
            out["packs"] = self.packs(raw["models"])
        return out

    def packs(self, models) -> list[str]:
        """The model files in the folders the config's entries name that no entry uses; of one in parts, its first."""
        here = config_dir(self.path)
        used = [os.path.abspath(here / os.path.expanduser(m["model"])) for m in (models if isinstance(models, list) else [])
                if isinstance(m, dict) and isinstance(m.get("model"), str)]
        out = []
        for folder in sorted({os.path.dirname(u) for u in used}):
            try:
                names = sorted(os.listdir(folder))
            except OSError:
                continue
            out += [os.path.join(folder, n) for n in names if n.endswith(".basalt") and os.path.join(folder, n) not in used
                    and not re.search(r"-(?!01)\d\d\.basalt$", n)]
        return out[:MAX_PACKS]

    def writable(self) -> bool:
        real = os.path.realpath(self.path)
        return os.path.isfile(real) and os.access(real, os.W_OK) and os.access(os.path.dirname(real), os.W_OK)

    def _check_start(self, text: str, files: bool) -> None:
        """ValueError for a file the next start would refuse, by the start's own checks and with this command line. `files`:
        also whether the model files are there."""
        found = problems(self.path, self.engine_bin, text)
        if found:
            raise ValueError((found[0]["path"] + ": " if found[0]["path"] else "") + found[0]["message"])
        self._checked(model_settings(raising_parser(), self.cli, text=text), files)

    @staticmethod
    def _checked(settings, files: bool) -> None:
        check_start(settings)
        missing = model_file_problems(settings) if files else []
        if missing:
            raise ValueError(missing[0])

    def _check_cards(self, changes: dict) -> None:
        """ValueError for a card this machine does not have, where the server knows its cards."""
        cards = self.cards()
        for key in ("gpu", "vision") if cards else ():
            if key == "vision" and "CUDA_VISIBLE_DEVICES" in os.environ:
                continue                                # nvidia-smi's own numbers, not places in that list
            asked = [int(x) for x in gpu_text(changes.get(key)).split(",") if x.strip().isascii() and x.strip().isdigit()]
            missing = [n for n in asked if n not in [c["index"] for c in cards]]
            if missing:
                have = ", ".join(f"{c['index']} ({c['name']}" + (f", {c['gib']} GiB)" if c["gib"] else ")") for c in cards)
                raise ValueError(f"{key}: this machine has no card {', '.join(map(str, missing))}. Its cards: {have}")

    def _pack_size(self, given: str) -> int | None:
        """The bytes of a model's file, or of all its parts when it names the first of several."""
        path = config_dir(self.path) / os.path.expanduser(given)
        try:
            parts = [path] if not path.name.endswith("-01.basalt") else [
                p for p in path.parent.iterdir() if re.fullmatch(re.escape(path.name[:-len("01.basalt")]) + r"\d\d\.basalt", p.name)]
            return sum(p.stat().st_size for p in parts) or None
        except OSError:
            return None

    def _model_path(self, given: str, models: list) -> str:
        """The path of a pack named by its file name alone, where only one of packs() has it; else what was given."""
        if os.path.exists(config_dir(self.path) / os.path.expanduser(given)):
            return given
        found = [p for p in self.packs(models) if given.lower() in (os.path.basename(p).lower(), Path(p).stem.lower())]
        return found[0] if len(found) == 1 else given

    def _edit(self, target, changes, remove: bool, files: bool = True) -> tuple[str, dict]:
        """(the file's new text, the proposal) of a change against the file on disk. Without `files` no path of the change is
        looked at, so a caller who may not save learns nothing about this machine's disk."""
        text, revision = self._read()
        raw = read_config(self.path, text)
        models = raw["models"]
        if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
            raise ValueError("the config file's models is not a list of entries")
        at = find_target(target, models, self.served(), config_dir(self.path))
        block = "entry" if isinstance(at, int) or at == NEW else at
        old = {} if at == NEW else models[at] if isinstance(at, int) else raw.get(at, {})
        if not isinstance(old, dict):
            raise ValueError(f"the config file's {at} is not an object")
        have = {config_name(k): v for k, v in old.items()}
        if remove:
            if changes:
                raise ValueError("send remove: true without changes, which removes the whole entry; to remove one key give it null")
            if at == NEW or not (isinstance(at, int) or at in raw):
                raise ValueError("there is nothing to remove")
            if isinstance(at, int) and len(models) == 1:
                raise ValueError("this is the only model, and the server does not start without one: add another first")
            kept = [k for k in have if k in BY_HAND]
            if kept and not isinstance(at, int):
                raise ValueError(by_hand_text(kept))
            want, new = dict.fromkeys(have), remove_block(text, at)
        else:
            want = checked_changes(block, changes)
            if at == NEW and not want.get("model"):
                raise ValueError('a new entry needs "model", the path of its .basalt file (live_state lists the packs on disk)')
            if files and isinstance(want.get("model"), str):
                want["model"] = self._model_path(want["model"], models)
            want = {k: v for k, v in want.items() if (k in have if v is None else k not in have
                                                      or type(have[k]) is not type(v) or have[k] != v)}
            if not want:
                raise ValueError("nothing to change: the config file already says so. If the server doesn't show it yet, it "
                                 "needs a restart")
            if at == NEW:
                want = {k: want[k] for k in sorted(want, key=lambda k: ("model", "alias").index(k) if k in ("model", "alias") else 2)}
            new = edit_text(text, at, want)
        if files:
            self._check_cards(want)
        try:
            self._check_start(new, files)
        except ValueError as e:
            try:
                self._check_start(text, files)
            except ValueError as before:
                if str(before) == str(e):
                    raise ValueError(f"the config file already has an error, which has to be fixed first: {before}") from None
            raise ValueError(f"the server would not start with this change: {e}") from None
        if files and not remove and block == "entry":
            self._check_model(len(models) if at == NEW else at, new, want)
        proposal = {"target": f"models[{at}]" if isinstance(at, int) else at, "block": block,
                    "op": "remove" if remove else "add" if at == NEW else "set", "file": os.path.basename(self.path),
                    "name": entry_name(want if at == NEW else old) if block == "entry" else at, "revision": revision,
                    "changes": [{"key": k, "from": have.get(k), "to": v} for k, v in want.items()],
                    "notes": [] if remove else self._notes(at, want, models)}
        size = self._pack_size(want["model"]) if files and want.get("model") else None
        if size:
            proposal["pack"] = {"gib": round(size / 2**30, 1), "cards": self.cards()}
        return new, proposal

    def _edit_removal(self, targets: list[int], files: bool = True) -> tuple[str, dict]:
        """(the file's new text, the proposal) of removing the model entries at targets in one save. Every entry is
        checked before the text changes, so a refused removal leaves the file as it was."""
        text, revision = self._read()
        raw = read_config(self.path, text)
        models = raw["models"]
        if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
            raise ValueError("the config file's models is not a list of entries")
        ats = sorted(set(targets))
        if not ats or ats[0] < 0 or ats[-1] >= len(models):
            raise ValueError("there is nothing to remove")
        if len(ats) == len(models):
            raise ValueError("this is the only model, and the server does not start without one: add another first")
        changes, names = [], []
        for at in ats:
            have = {config_name(k): v for k, v in models[at].items()}
            names.append(entry_name(models[at]))
            changes += [{"key": k, "from": have.get(k), "to": None} for k in have]
        new = text
        for at in reversed(ats):
            new = remove_block(new, at)
        try:
            self._check_start(new, files)
        except ValueError as e:
            try:
                self._check_start(text, files)
            except ValueError as before:
                if str(before) == str(e):
                    raise ValueError(f"the config file already has an error, which has to be fixed first: {before}") from None
            raise ValueError(f"the server would not start with this change: {e}") from None
        proposal = {"target": ", ".join(f"models[{at}]" for at in ats), "block": "entry", "op": "remove",
                    "file": os.path.basename(self.path), "name": ", ".join(names), "revision": revision,
                    "changes": changes, "notes": []}
        return new, proposal

    def propose_removal(self, targets: list[int], local: bool) -> dict:
        """What removing the model entries at targets together would do, with nothing written: one proposal for
        one save, so a validation failure leaves the file unchanged."""
        if not self.path:
            raise ValueError("the server was started without a config file, with one model on its command line")
        proposal = self._edit_removal(targets, files=local)[1]
        why = "" if local and self.writable() else "read-only" if local else "remote"
        if why:
            del proposal["revision"]
            proposal.update(paste=why, add="")
        return proposal

    def save_removal(self, targets: list[int], revision: str) -> dict:
        """Remove the model entries at targets in one write. Conflict when the file is not the one revision names."""
        with self.lock:
            if not self.path:
                raise ValueError("the server was started without a config file")
            if revision != self._read()[1]:
                raise Conflict("the config file changed since this was proposed")
            new, proposal = self._edit_removal(targets)
            if revision != proposal["revision"]:
                raise Conflict("the config file changed since this was proposed")
            self.write(new, revision)
            return {"status": "saved", "file": proposal["file"], "changes": proposal["changes"],
                    "backup": os.path.basename(self.backup)}

    def _check_model(self, at: int, text: str, changes: dict) -> None:
        """A flag its model does not have stops an entry's start: ask the engine, which reads the file's header only."""
        if not self.engine_bin:
            return
        path = model_settings(raising_parser(), self.cli, text=text)[at][0].model
        for key, value in changes.items():
            if key not in SERVER_FLAGS and value is not None:
                words = engine_words(key, value)
                if words and flag_refused(self.engine_bin, path, words):
                    raise ValueError(f"this model has no setting {key}")

    def _notes(self, at, changes: dict, models: list[dict]) -> list[dict]:
        """What keeps a change from taking effect: a command-line flag wins over the file, an entry over "engine"."""
        typed = {re.sub(r"^--(no-)?", "", w.partition("=")[0]) for w in self.cli if w.startswith("--")}
        out = [{"kind": "command-line", "key": k} for k in changes if k in typed]
        if at == "engine":
            for key in changes:
                names = [entry_name(m) for m in models if key in map(config_name, m)]
                if names:
                    out.append({"kind": "own", "key": key, "names": names})
        return out

    def propose(self, target, changes, local: bool, remove: bool = False) -> dict:
        """What a change would do, with nothing written: its `changes` with the values they replace, and as `revision` the
        file they were made from. For a change that can't be saved here `paste` says why and `add` is the text to add by
        hand. `local`: this caller may save."""
        if not self.path:
            return self._words(target, changes, remove, local)
        proposal = self._edit(target, changes, remove, files=local)[1]
        why = "" if local and self.writable() else "read-only" if local else "remote"
        if why:
            del proposal["revision"]
            new = {c["key"]: c["to"] for c in proposal["changes"] if c["to"] is not None}
            proposal.update(paste=why, add=_entry_lines(new) if proposal["op"] == "add" else
                            ",\n".join(_member(k, v) for k, v in new.items()))
        return proposal

    def _words(self, target, changes, remove: bool, files: bool) -> dict:
        """A proposal for a server started without a file: the flags to add to its command line."""
        server = target == "server"
        if remove or target == NEW:
            raise ValueError("the server was started without a config file, with one model on its command line")
        want = checked_changes("server" if server else "entry", changes)
        if None in want.values():
            raise ValueError("the server was started without a config file, so there is no key to remove: tell the user which "
                             "flag to leave out of the command line")
        ap = raising_parser()
        known, words = server_options(ap), []
        for key, value in want.items():
            if key in SERVER_FLAGS:
                words += option_words("command line", key, value, known[key], Path.cwd())
            else:
                words += (flag := engine_words(key, value))
                check_engine_values(flag, "command line")
        if files:
            self._check_cards(want)
        self._checked(model_settings(ap, [*self.cli, *words]), files)
        return {"target": "server" if server else "engine", "block": "command-line", "op": "set", "name": "", "file": "", "notes": [],
                "changes": [{"key": k, "from": None, "to": v} for k, v in want.items()], "paste": "no-file",
                "add": (subprocess.list2cmdline if os.name == "nt" else shlex.join)(words)}

    def write(self, new: str, revision: str) -> None:
        """Put `new` in the place of the file `revision` names, which is kept as `backup`; the caller holds `lock`."""
        real = os.path.realpath(self.path)
        like, old = os.stat(real), Path(real).read_bytes()
        if hashlib.sha256(old).hexdigest() != revision:
            raise Conflict("the config file changed since this was proposed")
        data = (BOM if old.startswith(BOM) else b"") + new.encode("utf-8")
        if revision != self.written or not os.path.exists(self.backup):
            _put(self.backup, old, like)
        _put(real, data, like)
        self.written = hashlib.sha256(data).hexdigest()

    def save(self, target, changes, revision, remove: bool = False) -> dict:
        """Make a proposed change in the file. Conflict when the file is not the one `revision` names. The file it replaces
        is kept as `backup`, unless that is this server's own last save: the backup stays the version from before Salty's
        changes."""
        with self.lock:
            if not self.path:
                raise ValueError("the server was started without a config file")
            if revision != self._read()[1]:
                raise Conflict("the config file changed since this was proposed")
            new, proposal = self._edit(target, changes, remove)
            if revision != proposal["revision"]:
                raise Conflict("the config file changed since this was proposed")
            self.write(new, revision)
            return {"status": "saved", "file": proposal["file"], "changes": proposal["changes"],
                    "backup": os.path.basename(self.backup)}
