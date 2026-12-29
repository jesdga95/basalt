"""The --config file as text, for the console's config editor (/api/config/read, check, merge, save): its problems by line, an
edit put on a file that changed meanwhile, and the write. serve/config_edit.py makes Salty's changes; both write through it.

A value whose key may hold a secret (secret_name) reaches the page as dots, inside comments too, and dots that come back
under such a key stand for the value in the file. A browser that may not save sees the settings without the comments, which
no other route shows either.
"""
from __future__ import annotations

import difflib
import hashlib
import hmac
import json
import os
import re
from collections import Counter

from serve.config import ENGINE_FLAGS, SERVER_FLAGS, config_name, model_settings, read_config, secret_name
from serve.config_check import problems, raising_parser
from serve.config_edit import BY_HAND, ENGINE_KEYS, ENTRY_KEYS, SERVER_KEYS, ConfigEditor, Conflict, _Block
from serve.start_checks import check_start, model_file_problems
from serve.util.config_json import without_comments

DOTS = "•" * 8
SALT, BOOT = os.urandom(16), os.urandom(4).hex()    # dots and revisions of an earlier run of the server are not this one's
# Match a key and colon first so non-secret list keys (such as "models": [...]) are not swallowed as a single value.
KEY_COLON = re.compile(r'"((?:[^"\\\n]|\\.)*)"\s*:\s*')
VALUE = re.compile(r'"(?:[^"\\\n]|\\.)+"|\[[^\]]*\]|[^\s,"\[\]{}/]+')
# what the config may hold in each block, for the page to complete
KEYS = {"server": sorted(SERVER_KEYS), "engine": sorted(ENGINE_KEYS), "entry": sorted(ENTRY_KEYS)}
# the JSON reader's words, for a person
SYNTAX = {"Expecting ',' delimiter": "a comma is missing after this", "Expecting ':' delimiter": "a colon is missing after the key",
          "Expecting value": "a value is missing here", "Extra data": "the file already ended before this",
          "Expecting property name enclosed in double quotes": "a key in double quotes belongs here",
          "Unterminated string starting at": "this text has no closing quote", "Invalid control character at": "this text has no closing quote",
          "Illegal trailing comma before end of object": "this comma is one too many",
          "Illegal trailing comma before end of array": "this comma is one too many"}


def _hides(key: str) -> bool:
    return secret_name(key) and config_name(key) not in ENGINE_FLAGS       # the engine's token flags are token ids


def _dots(value: str) -> str:
    """The dots that stand for a value: always the same ones, which say nothing about it."""
    return DOTS + hmac.new(SALT, value.encode(), hashlib.sha256).hexdigest()[:6]


def hide(text: str) -> tuple[str, list[str]]:
    """`text` with its secret values as dots, and the values as written."""
    values: list[str] = []
    out: list[str] = []
    pos = 0
    while (km := KEY_COLON.search(text, pos)) is not None:
        if not _hides(km[1]):
            out.append(text[pos:km.end()])
            pos = km.end()
            continue
        vm = VALUE.match(text, km.end())
        if vm is None:
            out.append(text[pos:km.end()])
            pos = km.end()
            continue
        values.append(vm[0])
        out.append(text[pos:km.end()])
        out.append(f'"{_dots(vm[0])}"')
        pos = vm.end()
    out.append(text[pos:])
    return "".join(out), values


def unhide(text: str, values: list[str]) -> str:
    """`text` with the values of `values` in place of their dots. Only under a key that hides its value: anywhere else the
    dots stay, and a check refuses them, or a move to another key would show the value."""
    of = {f'"{_dots(v)}"': v for v in values}
    out: list[str] = []
    pos = 0
    while (km := KEY_COLON.search(text, pos)) is not None:
        if not _hides(km[1]):
            out.append(text[pos:km.end()])
            pos = km.end()
            continue
        vm = VALUE.match(text, km.end())
        if vm is None:
            out.append(text[pos:km.end()])
            pos = km.end()
            continue
        out.append(text[pos:km.end()])
        out.append(of.get(vm[0], vm[0]))
        pos = vm.end()
    out.append(text[pos:])
    return "".join(out)


def bare(text: str) -> str:
    """`text` without its comments, and without the lines that held nothing else."""
    return "\n".join(b.rstrip() for a, b in zip(text.split("\n"), without_comments(text).split("\n")) if b.strip() or not a.strip())


# ---- an edit and a file that changed under it ----

COMMA = re.compile(r",(\s*(?://.*)?)$")


def _same(lines: list[str]) -> list[str]:
    """Lines without the comma after them, which comes and goes with the line below."""
    return [COMMA.sub(r"\1", x) for x in lines]


KEY = re.compile(r'\s*("(?:[^"\\\n]|\\.)*")\s*:')


def _hunks(base: list[str], new: list[str], side: int) -> list[tuple]:
    """What `new` changes in `base`: (from, to, side, lines), the lines base[from:to] became. In a run of changed lines one that
    sets the same key on both sides is a hunk of its own, and so is each line where both sides have as many."""
    out = []

    def differ(i, i2, j, j2):
        if i2 - i == j2 - j:
            out.extend((i + k, i + k + 1, side, new[j + k:j + k + 1]) for k in range(i2 - i))
        elif i < i2 or j < j2:
            out.append((i, i2, side, new[j:j2]))
    keys = lambda lines: [m[1] if (m := KEY.match(x)) else object() for x in lines]
    for op, i, i2, j, j2 in difflib.SequenceMatcher(None, _same(base), _same(new), autojunk=False).get_opcodes():
        if op == "equal":
            continue
        a, b = i, j
        for m in difflib.SequenceMatcher(None, keys(base[i:i2]), keys(new[j:j2]), autojunk=False).get_matching_blocks():
            differ(a, i + m.a, b, j + m.b)
            differ(i + m.a, i + m.a + m.size, j + m.b, j + m.b + m.size)
            a, b = i + m.a + m.size, j + m.b + m.size
    return out


def _applied(base: list[str], hunks: list[tuple], start: int, stop: int) -> list[str]:
    out, at = [], start
    for i, i2, _, lines in hunks:
        out += base[at:i] + lines
        at = i2
    return out + base[at:stop]


def merge(base: str, mine: str, disk: str) -> list[tuple]:
    """The lines of `base` with the changes of both texts: ("", lines), or ("?", the disk's lines, mine) where both changed the
    same ones. What both add at one place stays, the disk's first."""
    a = base.split("\n")
    hunks = sorted(_hunks(a, disk.split("\n"), 0) + _hunks(a, mine.split("\n"), 1), key=lambda h: h[:3])
    out, at = [], 0
    while hunks:
        start, stop = hunks[0][:2]
        group = [hunks.pop(0)]
        while hunks and (hunks[0][0] < stop or hunks[0][:2] == (start, stop)):
            stop = max(stop, hunks[0][1])
            group.append(hunks.pop(0))
        out.append(("", a[at:start]))
        theirs, ours = (_applied(a, [h for h in group if h[2] == side], start, stop) for side in (0, 1))
        sides = {h[2] for h in group}
        if len(sides) == 1:
            out.append(("", ours if sides == {1} else theirs))
        elif _same(ours) == _same(theirs):
            out.append(("", theirs))
        elif start == stop:
            out.append(("", theirs + ours))
        else:
            out.append(("?", theirs, ours))
        at = stop
    return [*out, ("", a[at:])]


def commas(text: str) -> str:
    """`text` with a comma between two members of a block and none after the last: lines of two versions beside each other
    bring one too many or too few."""
    fixes, before = [], None
    for m in re.finditer(r'"(?:[^"\\\n]|\\.)*"|[{}\[\]:,]|[^\s"{}\[\]:,]+', without_comments(text)):
        if before and before[0] == "," and m[0] in "}]":
            fixes.append((before.start(), before.end(), ""))
        elif before and before[0] not in "{[:," and m[0] not in "}]:,":
            fixes.append((before.end(), before.end(), ","))
        before = m
    for start, stop, comma in reversed(fixes):
        text = text[:start] + comma + text[stop:]
    return text


def _settled(parts: list[tuple], picks: list[bool]) -> tuple[str, list | None]:
    """(the text, None) once `picks` (True: mine) answer every "?" of merge()'s parts in order, else ("", the lines to show:
    [" ", line], both versions of an open place as "-" the disk's and "+" mine, and ["?", its number] after them)."""
    left, lines, view, open_ = list(picks), [], [], 0
    for part in parts:
        if part[0] and not left:
            view += [["-", x] for x in part[1]] + [["+", x] for x in part[2]] + [["?", str(open_)]]
            open_ += 1
            continue
        got = part[2 if left.pop(0) else 1] if part[0] else part[1]
        lines += got
        view += [[" ", x] for x in got]
    return ("", view) if open_ else (commas("\n".join(lines)), None)


def _reads(text: str) -> bool:
    try:
        return isinstance(json.loads(without_comments(text)), dict)
    except ValueError:
        return False


# ---- what is wrong, and where ----

class _Lines:
    """Where the settings of a config text stand: line numbers from 1."""

    def __init__(self, text: str):
        self.blank = without_comments(text)
        self.twice: list[tuple[int, str]] = []          # (line, key) of a key its block already sets
        self.blocks = {}                                # "server", "engine", "models[0]" -> (its line, {key as written: line})
        for name, at, start, _ in _Block(self.blank, self.blank.index("{")).members:
            if name == "models" and self.blank[start] == "[":
                for i, (_, entry, *_) in enumerate(_Block(self.blank, start).members):
                    self._add(f"models[{i}]", entry, entry)
            else:
                self._add(name, at, start)

    def _add(self, name: str, at: int, start: int) -> None:
        keys: dict[str, int] = {}
        for key, i, *_ in _Block(self.blank, start).members if self.blank[start] == "{" else ():
            if key in keys:
                self.twice.append((self.line(i), key))
            keys[key] = self.line(i)
        self.blocks[name] = (self.line(at), keys)

    def line(self, at: int) -> int:
        return self.blank.count("\n", 0, at) + 1

    def find(self, path: str | None, message: str) -> int:
        """The line a problem is about, 0 when nothing says: its path, else the one place that sets a key its words name."""
        block, _, key = (path or "").partition(".")
        if block in self.blocks:
            line, keys = self.blocks[block]
            return keys.get(key, line)
        for word in re.findall(r"[a-z][\w-]+", f"{path or ''} {message}"):
            at = [line for _, keys in self.blocks.values() for name, line in keys.items() if config_name(name) == word]
            if len(at) == 1:
                return at[0]
        return 0


def unknown(lines: _Lines) -> dict[str, str]:
    """{place: words} of every key that no flag has, with the closest one its block takes."""
    out = {}
    for block, (_, keys) in lines.blocks.items():
        known = KEYS["entry" if block.startswith("models[") else block] if block in ("server", "engine") or "[" in block else []
        for key in keys if known else ():
            name = config_name(key)
            if name not in SERVER_FLAGS and name not in ENGINE_FLAGS and not name.replace("-", "").startswith("apikey"):
                near = difflib.get_close_matches(name, known, 1, 0.6)
                out[f"{block}.{key}"] = "not a setting" + (f"; did you mean {near[0]}?" if near else "")
    return out


def _by_hand(text: str) -> Counter:
    """What a config's blocks set of the flags marked `by_hand` (who may use the server, programs, files written over,
    diagnostics): each key with the kind of block it is in and its value."""
    if not _reads(text):
        return Counter()
    cfg = json.loads(without_comments(text))
    models = cfg.get("models") if isinstance(cfg.get("models"), list) else []
    blocks = [("server", cfg.get("server")), ("engine", cfg.get("engine")), *(("entry", m) for m in models)]
    return Counter((config_name(k), kind, json.dumps(v)) for kind, b in blocks if isinstance(b, dict) for k, v in b.items()
                   if config_name(k) in BY_HAND)


class ConfigText:
    def __init__(self, editor: ConfigEditor):
        self.editor = editor
        self.started = self._settings()
        self._seen: tuple | None = None                 # what pending() last read: (the file's stat, its answer)

    def _settings(self):
        """What the file on disk sets, comments aside; None when it can't be read."""
        try:
            return read_config(self.editor.path) if self.editor.path else None
        except ValueError:
            return None

    def pending(self) -> bool:
        """Whether the file sets other things than the server started with, so a restart would change them. Asked with every
        state frame: the file is read only when its stat is another one."""
        if self.started is None:
            return False
        try:
            st = os.stat(self.editor.path)
            now = (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            now = ()
        if self._seen is None or self._seen[0] != now:
            self._seen = (now, self._settings() != self.started)
        return self._seen[1]

    def _disk(self) -> tuple[str, str]:
        """(the file's text with plain line ends, as a page's field holds it, its revision for the page)"""
        text, revision = self.editor._read()
        return text.replace("\r\n", "\n"), f"{revision}.{BOOT}"

    @staticmethod
    def _shown(text: str, local: bool) -> str:
        return hide(text if local else bare(text))[0]

    @staticmethod
    def _text(text) -> str:
        if not isinstance(text, str):
            raise ValueError('send {"text": TEXT}')
        return text.replace("\r\n", "\n")

    def _editable(self, local: bool) -> None:
        if not local or not self.editor.path:
            raise ValueError("this file can't be edited here")

    def read(self, revision, local: bool) -> dict:
        """The file for the page. `why` says what keeps it from being edited; only the revision when the page has this one."""
        if not self.editor.path:
            return {"why": "no-file"}
        text, now = self._disk()
        out = {"revision": now, "restart": self.started is not None and self._settings() != self.started}
        if revision == now:
            return out
        why = "" if local and self.editor.writable() else "read-only" if local else "remote"
        return {**out, "file": self.editor.path, "text": self._shown(text, local), "why": why, "keys": KEYS}

    def _problems(self, text: str, old: str, here: bool) -> list[dict]:
        """[{line, message}] of a text, `line` 0 for the file as a whole, by the checks a start makes. Without `here`, a browser
        on this machine, also what it changes of `old` that only such a one may (`by_hand` names the key)."""
        try:
            raw = json.loads(without_comments(text))
        except json.JSONDecodeError as e:
            comma = e.msg == "Expecting ',' delimiter"      # the reader stops at the next word: the comma belongs before it
            at = len(without_comments(text)[:e.pos].rstrip()) - 1 if comma else e.pos
            return [{"line": text.count("\n", 0, max(at, 0)) + 1, "message": SYNTAX.get(e.msg, e.msg)}]
        lines = _Lines(text) if isinstance(raw, dict) else None
        found = [(p["path"], p["message"]) for p in problems(self.editor.path, self.editor.engine_bin, text)]
        strange = unknown(lines) if lines else {}
        found = [(p, m) for p, m in found if p not in strange]
        if not found and not strange:
            try:
                settings = model_settings(raising_parser(), self.editor.cli, text=text)
                check_start(settings)
                for i, one in enumerate(settings):
                    found += [(f"models[{i}].model", m.partition(": ")[2].partition(' (the "model"')[0]) for m in model_file_problems([one])]
            except ValueError as e:
                found.append((None, str(e)))
        out = [{"line": lines.find(p, m) if lines else 0, "message": f"{p.rpartition('.')[2]}: {m}" if p and "." in p else m}
               for p, m in [*found, *strange.items()]]
        out += [{"line": i, "message": f"{key}: already set in this block"} for i, key in (lines.twice if lines else ())]
        out += [{"line": i, "message": "a hidden value can't move to another key"}
                for i, line in enumerate(text.split("\n"), 1) if DOTS in line]
        now, before = (Counter(), Counter()) if here else (_by_hand(text), _by_hand(old))
        for key in sorted({k for k, *_ in (now - before) + (before - now)}):
            out.append({"line": lines.find(None, key) if lines else 0, "by_hand": key,
                        "message": f"{key} can only be changed on the server's machine"})
        return sorted(out, key=lambda p: p["line"])

    def check(self, text, local: bool, here: bool) -> dict:
        """The problems of an edited text."""
        self._editable(local)
        old, revision = self._disk()
        return {"revision": revision, "problems": self._problems(unhide(self._text(text), hide(old)[1]), old, here)}

    def merge(self, base, text, picks, local: bool, change: tuple | None = None) -> dict:
        """An edit made from `base`, put on the file as it is now (`base` in the answer), or the lines both changed (`rows`) until
        `picks`, "mine" or "file" for each in order, say which stay. `wait`: the edit can't be read as JSON yet. With `change`,
        one of Salty's (target, changes, remove), on the file as that would make it."""
        self._editable(local)
        base, mine = self._text(base), self._text(text)
        old, revision = self._disk()
        disk = self._shown(old, True)
        if not _reads(mine):
            return {"revision": revision, "wait": True}
        theirs = disk
        if change:
            got = self.preview(*change, local)
            if got["revision"] != revision:
                raise ValueError("the config file is changing: try again")
            theirs = got["text"]
        picks = [p == "mine" for p in picks] if isinstance(picks, list) else []
        parts = merge(base, mine, theirs)
        out, view = _settled(parts, picks)
        if view is None and not _reads(out):                # the lines fit and the file does not: one version or the other
            left = picks[sum(1 for p in parts if p[0]):]
            out, view = _settled([("?", theirs.split("\n"), mine.split("\n"))], left)
        return {"revision": revision, **({"rows": view} if view else {"base": disk, "text": out})}

    def preview(self, target, changes, remove: bool, local: bool) -> dict:
        """The file's text with a change Salty proposes."""
        if not self.editor.path:
            raise ValueError("the server was started without a config file")
        with self.editor.lock:
            new, proposal = self.editor._edit(target, changes, remove, files=local)
        return {"revision": f"{proposal['revision']}.{BOOT}", "text": self._shown(new.replace("\r\n", "\n"), local)}

    def save(self, text, revision, here: bool) -> dict:
        """Write an edited text over the file `revision` names; Conflict when it is another one by now, ValueError for a text
        with problems. `here`: the browser is on this machine."""
        text = self._text(text)
        with self.editor.lock:
            if not self.editor.path:
                raise ValueError("the server was started without a config file")
            raw, now = self.editor._read()
            if revision != f"{now}.{BOOT}":
                raise Conflict("the config file changed on disk")
            old = raw.replace("\r\n", "\n")
            new = unhide(text, hide(old)[1])
            found = self._problems(new, old, here)
            if found:
                raise ValueError((f"line {found[0]['line']}: " if found[0]["line"] else "") + found[0]["message"])
            self.editor.write(new.replace("\n", "\r\n") if "\r\n" in raw else new, now)
        return {"status": "saved", "file": os.path.basename(self.editor.path), "backup": os.path.basename(self.editor.backup)}
