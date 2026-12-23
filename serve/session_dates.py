"""Per-session pinning of a template's clock-dependent text.

A session keeps the date its first render saw, so the prompt prefix (and the cached KV behind it) stays
byte-identical across midnight. The pin lives only in memory: a restart or an eviction costs one re-read.
"""
from __future__ import annotations

import collections
import hashlib
import threading
from datetime import date


class _Any:
    """`seed`'s default: write over whatever the pin holds."""


_ANY = _Any()


class SessionDates:
    """Session id -> `YYYY-MM-DD`, keyed by a fixed-size hash so a client's string length bounds nothing.

    Thread-safe and LRU-bounded: `seed` refreshes recency, `lookup` does not touch the order.
    """

    def __init__(self, limit: int = 1024):
        self.limit = limit
        self._lock = threading.Lock()
        self._dates: collections.OrderedDict[bytes, str] = collections.OrderedDict()

    @staticmethod
    def _key(session: str) -> bytes:
        return hashlib.blake2b(session.encode("utf-8", "surrogatepass"), digest_size=16).digest()

    def seed(self, session: str, date: str, *, unless=_ANY) -> None:
        """Pin (or re-pin) `session` to `date`. `unless`: leave the pin untouched unless it still holds that
        value, so a render that read the session before a concurrent request moved it on does not undo that."""
        with self._lock:
            key = self._key(session)
            if unless is not _ANY and self._dates.get(key) != unless:
                return
            self._dates[key] = date
            self._dates.move_to_end(key)
            while len(self._dates) > self.limit:
                self._dates.popitem(last=False)

    def lookup(self, session: str) -> str | None:
        """The session's pinned date, or None when it has none: no entry is created and recency is untouched."""
        with self._lock:
            return self._dates.get(self._key(session))

    def __len__(self) -> int:
        with self._lock:
            return len(self._dates)


def session_date_kw(store: SessionDates, dialect, kw: dict, req: dict, session, *, pin: bool = True):
    """(`kw`, commit): the template kwargs with the date the template writes, and the call that pins it once the
    engine has the prompt — None when nothing should be stored. The resolved date is passed on for every render, so
    a render that crosses midnight keeps the date the request read. An explicit non-null `chat_template_kwargs`
    date wins and becomes the session's pin; without one, a session renders its pinned date and a request with no
    session renders today's. A preview (`pin=False`) resolves the same way and stores none. A dialect with no
    clock-dependent text leaves `kw` untouched."""
    info = dialect.session_date()
    if info is None:
        return kw, None
    name, today = info
    explicit = kw.get(name)
    if explicit is None:
        template_kw = req.get("chat_template_kwargs")
        if isinstance(template_kw, dict):
            explicit = template_kw.get(name)
    if explicit is not None:
        try:
            if not isinstance(explicit, str) or date.fromisoformat(explicit).isoformat() != explicit:
                raise ValueError
        except ValueError:
            raise ValueError(f"chat_template_kwargs.{name} must be a date in YYYY-MM-DD format") from None
        out = kw if name in kw else {**kw, name: explicit}
        commit = None if not session or not pin else lambda: store.seed(session, explicit)
        return out, commit
    if not session:
        return {**kw, name: today}, None
    pinned = store.lookup(session)
    chosen = today if pinned is None else pinned
    out = {**kw, name: chosen}                     # the resolved date, not the template's own clock
    commit = None if not pin else lambda: store.seed(session, chosen, unless=pinned)
    return out, commit
