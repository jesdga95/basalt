"""Changes to the --config file that the console chat's Salty proposes and a person saves (/api/salty/propose, /api/salty/save).

A proposal is a target block ("engine", "server" or a model entry) and the keys to set in it; null removes one. The server
makes the edit itself on the text on disk, so comments, order and formatting stay, and checks the result as a start does.
Only keys marked `salty` in data/flags.toml can be set, to plain values: nothing that reaches here can name a file, a
program, an address or a key. The file is read at start only, so a saved change waits for the server's restart.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import threading
from pathlib import Path

from serve.config import (ENGINE_FLAGS, MODEL_OPTIONS, SERVER_FLAGS, check_engine_values, config_name, engine_words,
                          model_settings, option_words, read_config, server_options, without_secrets)
from serve.config_check import problems, raising_parser
from serve.engine.vision import flag_refused
from serve.flag_table import facts
from serve.start_checks import check_start
from serve.util.config_json import without_comments

BLOCKS = ("engine", "server")
SERVER_KEYS = tuple(k for k, e in SERVER_FLAGS.items() if facts(e).get("salty") and k not in MODEL_OPTIONS)
MODEL_KEYS = tuple(k for k, e in SERVER_FLAGS.items() if facts(e).get("salty") and k in MODEL_OPTIONS) + tuple(
    k for k, e in ENGINE_FLAGS.items() if facts(e).get("salty") and k not in SERVER_FLAGS)
# a value written as text: a word, a number or a comma-separated list; never a path, a URL or another flag
PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.,:_-]{0,63}")
MAX_CHANGES = 16
BOM = b"\xef\xbb\xbf"
EXAMPLE = 'like {"max-context": 65536}'


class Conflict(ValueError):
    """The file is not the one the proposal was made from."""


# ---- the text edit ----

class _Object:
    """The members of the JSON object that opens at `at`, as positions in the text; `blank` is the text without comments."""

    def __init__(self, blank: str, at: int):
        decode, skip = json.JSONDecoder().raw_decode, lambda i: re.compile(r"\s*").match(blank, i).end()
        self.open, self.members = at, []                # (name, start of the key, start of the value, end of the value)
        i = skip(at + 1)
        while blank[i] != "}":
            name, end = decode(blank, i)
            start = skip(skip(end) + 1)                 # over the colon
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


def _insert(text: str, blank: str, obj: _Object, key: str, value: str) -> str:
    """`text` with a new last member: on a line of its own when the last one has one, else beside it."""
    item, nl = f"{json.dumps(key)}: {value}", "\r\n" if "\r\n" in text else "\n"
    if not obj.members:
        if "\n" in text[obj.open:obj.close]:
            return f"{text[:obj.open + 1]}{nl}{_indent(text, obj.open)}  {item}{text[obj.open + 1:]}"
        return f"{text[:obj.open]}{{ {item} }}{text[obj.close + 1:]}"
    _, at, _, end = obj.members[-1]
    if blank[_line_start(blank, at):at].strip():
        return f"{text[:end]}, {item}{text[end:]}"
    eol = blank.find("\n", end)
    if eol < 0 or blank[end:eol].strip():
        eol = end                                       # the object closes on this line
    elif text[eol - 1] == "\r":
        eol -= 1
    return f"{text[:end]},{text[end:eol]}{nl}{_indent(text, at)}{item}{text[eol:]}"


def _remove(text: str, blank: str, obj: _Object, member) -> str:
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


def edit_text(text: str, target: str | int, changes: dict) -> str:
    """The config's text with `changes` made in one block: "engine", "server" or the index of a model entry. Everything
    else keeps its bytes. ValueError for a key the block sets twice."""
    for key, value in changes.items():
        blank = without_comments(text)
        root = _Object(blank, blank.index("{"))
        if isinstance(target, int):
            at = root.find("models")[-1][2] + 1         # inside the list
            for _ in range(target):
                _, end = json.JSONDecoder().raw_decode(blank, re.compile(r"[\s,]*").match(blank, at).end())
                at = end
            at = blank.index("{", at)
        else:
            found = root.find(target)
            if not found:
                if value is not None:
                    text = _insert(text, blank, root, target, f"{{ {json.dumps(key)}: {json.dumps(value)} }}")
                continue
            at = found[-1][2]
        obj = _Object(blank, at)
        found = obj.find(key, config_name)
        if len(found) > 1:
            raise ValueError(f"the file sets {key} twice in this block; it has to be edited by hand")
        if value is None:
            text = _remove(text, blank, obj, found[0]) if found else text
        elif found:
            text = text[:found[0][2]] + json.dumps(value) + text[found[0][3]:]
        else:
            text = _insert(text, blank, obj, key, json.dumps(value))
    return text


def changed_lines(old: str, new: str) -> list[dict]:
    """The lines that differ, as {"op": "-" or "+", "text"}, in the file's order."""
    a, b = old.splitlines(), new.splitlines()
    out = []
    for op, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            out += [{"op": "-", "text": x} for x in a[i:j]] + [{"op": "+", "text": x} for x in b[k:m]]
    return out


# ---- what may be proposed ----

def _known_words(key: str) -> list[str]:
    """The words an engine flag of a fixed set takes: its `choices`, or for one the engine reads as text those of its docs
    row; [] when the table does not list them."""
    entry = ENGINE_FLAGS.get(key, {}) if key not in SERVER_FLAGS else {}
    if facts(entry).get("type") == "string":
        return list(dict.fromkeys(re.findall(r"`([^`]+)`", entry.get("doc", {}).get("type", ""))))
    return list(facts(entry).get("choices", []))


def _checked_value(key: str, value) -> None:
    for x in value if isinstance(value, list) and value else [value]:
        if isinstance(x, str) and not PLAIN.fullmatch(x):
            raise ValueError(f"{key}: {x[:80]!r} is not a value this tool can set (one plain word or number)")
        if not isinstance(x, (bool, int, float, str)) or isinstance(x, float) and not math.isfinite(x) \
                or isinstance(value, list) and isinstance(x, (bool, str)):
            raise ValueError(f"{key}: give one value (a number, a string, true or false), or null to remove the key")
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


def checked_changes(block: str, changes) -> dict:
    """The proposed changes under the table's spelling of each key; ValueError, worded for the model that proposed them,
    for a key or value that cannot be set. `block`: "engine", "server" or "entry"."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError(f"changes must be an object of config keys and their new values, {EXAMPLE}")
    if len(changes) > MAX_CHANGES:
        raise ValueError(f"at most {MAX_CHANGES} keys in one call")
    allowed, other = (SERVER_KEYS, MODEL_KEYS) if block == "server" else (MODEL_KEYS, SERVER_KEYS)
    out = {}
    for given, value in changes.items():
        key = config_name(given)
        if key in other:
            raise ValueError(f'{key} is a setting of {"the whole server: use target server" if key in SERVER_KEYS else "a model: use target engine, or the name of one model"}')
        if key not in allowed:
            if key in SERVER_FLAGS or key in ENGINE_FLAGS:
                raise ValueError(f"{key} can't be changed from the chat. Tell the user to edit the config file or the "
                                 "command line for it")
            near = difflib.get_close_matches(key, allowed, 3)
            raise ValueError(f"{key[:80]!r} is not a setting" + (f"; did you mean {' or '.join(near)}?" if near else
                             f". Settings that can be changed here: {', '.join(allowed)}"))
        if key in out:
            raise ValueError(f"{key} is given twice")
        if value is not None:
            _checked_value(key, value)
        out[key] = value
    return out


def entry_name(entry: dict) -> str:
    return str(entry.get("alias") or re.split(r"[/\\]", str(entry.get("model", "")))[-1])


def find_target(target, models: list[dict], served: list[tuple[str, str]]) -> str | int:
    """The block a proposal names: "engine", "server", or a model entry's index, by its alias, its file, the name the
    server lists it under (`served`: (name, file name) of each entry at start) or its place, models[N]."""
    if target in BLOCKS:
        return target
    if not isinstance(target, str) or not target.strip():
        raise ValueError('target must be "engine", "server" or a model\'s name')
    want = target.strip()
    place = re.fullmatch(r"models\[(\d{1,4})\]", want)
    if place and int(place[1]) < len(models):
        return int(place[1])
    base = [re.split(r"[/\\]", str(m.get("model", "")))[-1] for m in models]
    listed = [n if len(served) == len(models) and f == b else None for (n, f), b in zip(served, base)] or [None] * len(models)
    for names in ([m.get("alias") for m in models], [m.get("model") for m in models], listed, base,
                  [b.rsplit(".", 1)[0] for b in base]):
        found = [i for i, n in enumerate(names) if isinstance(n, str) and n.lower() == want.lower()]
        if len(found) == 1:
            return found[0]
        if found:
            raise ValueError(f"{len(found)} entries are called {want}. Use one of these as target: "
                             + ", ".join(f"models[{i}] ({entry_name(models[i])})" for i in found))
    raise ValueError(f"no model is called {want[:80]!r}. Use one of these as target: "
                     + ", ".join(dict.fromkeys(["engine", "server", *map(entry_name, models)])))


# ---- the file ----

def _put(path: str, data: bytes, like: os.stat_result) -> None:
    """Write `path` atomically, readable by whoever could read the file `like` describes and by nobody else."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".basalt-config-", suffix=".tmp")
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


class ConfigEditor:
    """The config file of a running server. `cli` is the command line it was started with; `served` gives the names of
    its models. Without a file a proposal is words for the command line."""

    def __init__(self, path: str | None, cli: list[str], engine_bin: str | None = None, served=lambda: []):
        self.path = os.path.abspath(path) if path else None
        self.cli, self.engine_bin, self.served = list(cli), engine_bin, served
        self.lock = threading.Lock()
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
        """`started` (settings_view) with what a proposal may set, and the file on disk where it is no longer the one the
        server started with."""
        out = {**started, "editable": {"server": list(SERVER_KEYS), "model": list(MODEL_KEYS)}}
        if self.path:
            try:
                now = without_secrets(read_config(self.path))
            except ValueError:
                return out
            if now != started.get("config"):
                out["config_on_disk"] = now
        return out

    def writable(self) -> bool:
        real = os.path.realpath(self.path)
        return os.path.isfile(real) and os.access(real, os.W_OK) and os.access(os.path.dirname(real), os.W_OK)

    def _check_start(self, text: str) -> None:
        """ValueError for a file the next start would refuse, by the start's own checks and with this command line."""
        found = problems(self.path, self.engine_bin, text)
        if found:
            raise ValueError((found[0]["path"] + ": " if found[0]["path"] else "") + found[0]["message"])
        check_start(model_settings(raising_parser(), self.cli, text=text))

    def _edit(self, target, changes) -> tuple[str, str, dict, str | int]:
        """(text, new text, proposal, the block) of a proposal against the file on disk."""
        text, revision = self._read()
        raw = read_config(self.path, text)
        models = raw["models"]
        if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
            raise ValueError("the config file's models is not a list of entries")
        at = find_target(target, models, self.served())
        block = "entry" if isinstance(at, int) else at
        want = checked_changes(block, changes)
        old = models[at] if isinstance(at, int) else raw.get(at, {})
        if not isinstance(old, dict):
            raise ValueError(f"the config file's {at} is not an object")
        have = {config_name(k): v for k, v in old.items()}
        want = {k: v for k, v in want.items() if (k in have if v is None else k not in have or type(have[k]) is not type(v)
                                                  or have[k] != v)}
        if not want:
            raise ValueError("nothing to change: the config file already says so. If the server doesn't show it yet, it "
                             "needs a restart")
        new = edit_text(text, at, want)
        try:
            self._check_start(new)
        except ValueError as e:
            try:
                self._check_start(text)
            except ValueError as before:
                raise ValueError(f"the config file already has an error, which has to be fixed by hand first: {before}") from None
            raise ValueError(f"the server would not start with this change: {e}") from None
        if isinstance(at, int):
            self._check_model(at, new, want)
        proposal = {"target": f"models[{at}]" if isinstance(at, int) else at, "block": block, "file": os.path.basename(self.path),
                    "name": entry_name(old) if isinstance(at, int) else at, "revision": revision,
                    "changes": [{"key": k, "from": have.get(k), "to": v} for k, v in want.items()],
                    "notes": self._notes(at, want, models)}
        return text, new, proposal, at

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

    def propose(self, target, changes, local: bool) -> dict:
        """What a change would do, with nothing written. `lines` are the file's lines that change and `revision` the file
        they were made from; for a change that can't be saved here `paste` says why and `lines` are only what to add.
        `local`: this caller may save."""
        if not self.path:
            return self._words(target, changes)
        text, new, proposal, _ = self._edit(target, changes)
        why = "" if local and self.writable() else "read-only" if local else "remote"
        if not why:
            return {**proposal, "lines": changed_lines(text, new)}
        del proposal["revision"]
        lines = [{"op": "-", "text": json.dumps(c["key"])} if c["to"] is None else
                 {"op": "+", "text": f"{json.dumps(c['key'])}: {json.dumps(c['to'])}"} for c in proposal["changes"]]
        return {**proposal, "lines": lines, "paste": why}

    def _words(self, target, changes) -> dict:
        """A proposal for a server started without a file: the flags to add to its command line."""
        server = target == "server"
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
        check_start(model_settings(ap, [*self.cli, *words]))
        return {"target": "server" if server else "engine", "block": "command-line", "name": "", "file": "", "notes": [],
                "changes": [{"key": k, "from": None, "to": v} for k, v in want.items()],
                "lines": [{"op": "+", "text": " ".join(words)}], "paste": "no-file"}

    def save(self, target, changes, revision) -> dict:
        """Make a proposed change in the file. Conflict when the file is not the one `revision` names. The file it replaces
        is kept as `backup`, unless that is this server's own last save: the backup stays the version from before Salty's
        changes."""
        with self.lock:
            if not self.path:
                raise ValueError("the server was started without a config file")
            if revision != self._read()[1]:
                raise Conflict("the config file changed since this was proposed")
            _, new, proposal, _ = self._edit(target, changes)
            if revision != proposal["revision"]:
                raise Conflict("the config file changed since this was proposed")
            real = os.path.realpath(self.path)
            like, old = os.stat(real), Path(real).read_bytes()
            if hashlib.sha256(old).hexdigest() != revision:
                raise Conflict("the config file changed since this was proposed")
            data = (BOM if old.startswith(BOM) else b"") + new.encode("utf-8")
            if revision != self.written or not os.path.exists(self.backup):
                _put(self.backup, old, like)
            _put(real, data, like)
            self.written = hashlib.sha256(data).hexdigest()
            return {"status": "saved", "file": proposal["file"], "changes": proposal["changes"],
                    "backup": os.path.basename(self.backup)}
