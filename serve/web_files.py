"""The web console's files: each read once per change, with a hash for its version and a gzip copy where it pays.

A file is cached by (path, mtime_ns, size), so an edit shows on the next request. The page names its files with their
hash (web/NAME?v=HASH), which lets the server cache a versioned file for good; a plain name is served with no cache."""
from __future__ import annotations

import gzip
import hashlib
import re
import stat
import threading
from dataclasses import dataclass
from pathlib import Path

from serve import ROOT

WEB = ROOT / "serve" / "web"
GZIP_EXTS = (".js", ".css", ".svg", ".html")
HASH_CHARS = 10
REF = re.compile(rb'"web/([^"?#/\\]+)"')
PAGES_KEPT = 8                                  # built pages held at once (one per api_script the server runs with)

_lock = threading.Lock()
_files: dict[Path, tuple[tuple[int, int], "Asset"]] = {}
_pages: dict[tuple, "Asset"] = {}


@dataclass(frozen=True)
class Asset:
    body: bytes
    hash: str                                   # the first HASH_CHARS of the body's sha256
    gz: bytes | None                            # the gzip copy, for the text types
    stamp: tuple[int, int] | None               # (mtime_ns, size) of the file the body was read from


def _asset(body: bytes, ext: str, stamp) -> Asset:
    gz = gzip.compress(body, compresslevel=9, mtime=0) if ext in GZIP_EXTS else None
    return Asset(body, hashlib.sha256(body).hexdigest()[:HASH_CHARS], gz, stamp)


def load(path: Path) -> Asset | None:
    """The file at `path`, or None when there is no such file. Thread-safe."""
    try:
        st = path.stat()
    except (OSError, ValueError):               # ValueError: a NUL byte in the name
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    with _lock:
        hit = _files.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        body = path.read_bytes()
    except OSError:
        return None
    asset = _asset(body, path.suffix, stamp)
    with _lock:
        _files[path] = (stamp, asset)
    return asset


def page(api_script: bytes = b"") -> Asset | None:
    """The console page with its web/NAME references versioned, and `api_script` put before its first script. Built
    once per state of its files (a stat each), so an edited file shows on the next load."""
    index = load(WEB / "index.html")
    if index is None:
        return None
    names = {m.decode() for m in REF.findall(index.body)}
    files = {name: load(WEB / name) for name in names}
    key = (index.stamp, api_script, tuple(sorted((n, a.stamp if a else None, a.hash if a else None)
                                                 for n, a in files.items())))
    with _lock:
        hit = _pages.get(key)
    if hit is not None:
        return hit

    def versioned(m):
        a = files.get(m.group(1).decode())
        return m.group(0) if a is None else b'"web/' + m.group(1) + b'?v=' + a.hash.encode() + b'"'

    body = REF.sub(versioned, index.body)
    if api_script:
        body = body.replace(b"<script", api_script + b"<script", 1)
    built = _asset(body, ".html", None)
    with _lock:
        if len(_pages) >= PAGES_KEPT:
            _pages.clear()
        _pages[key] = built
    return built


def accepts_gzip(value: str) -> bool:
    """Whether an Accept-Encoding header takes gzip: a q of 0 refuses it, and `*` covers it unless gzip is named."""
    gzip_q = None
    star_q = None
    for item in value.split(","):
        name, *params = item.split(";")
        q = 1.0
        for p in params:
            key, _, v = p.strip().partition("=")
            if key.strip().lower() == "q":
                try:
                    q = float(v)
                except ValueError:
                    q = 0.0
        name = name.strip().lower()
        if name == "gzip":
            gzip_q = q
        elif name == "*":
            star_q = q
    if gzip_q is not None:
        return gzip_q > 0
    return bool(star_q)


def not_modified(if_none_match: str | None, etag: str) -> bool:
    """Whether an If-None-Match header names `etag` (or `*`); weak tags compare as strong ones here."""
    if not if_none_match:
        return False
    for tag in if_none_match.split(","):
        tag = tag.strip()
        if tag.startswith("W/"):
            tag = tag[2:]
        if tag in (etag, "*"):
            return True
    return False
