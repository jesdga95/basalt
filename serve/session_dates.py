"""Per-session pinning of a template's clock-dependent text.

A session keeps the date its first render saw, so the prompt prefix (and the cached KV behind it) stays
byte-identical across midnight. The pin lives only in memory: a restart or an eviction costs one re-read.
"""
from __future__ import annotations

import collections
import hashlib
import threading
from datetime import date


class SessionDates:
    """Session id -> `YYYY-MM-DD`, keyed by a fixed-size hash so a client's string length bounds nothing.

    Thread-safe and LRU-bounded: `get_or_pin` and `seed` refresh recency, `lookup` does not touch the order.
    """

    def __init__(self, limit: int = 1024):
        self.limit = limit
        self._lock = threading.Lock()
        self._dates: collections.OrderedDict[bytes, str] = collections.OrderedDict()

    @staticmethod
    def _key(session: str) -> bytes:
        return hashlib.blake2b(session.encode("utf-8", "surrogatepass"), digest_size=16).digest()

    def get_or_pin(self, session: str, today: str) -> str:
        """The session's pinned date, pinning `today` on its first render."""
        with self._lock:
            key = self._key(session)
            if key in self._dates:
                self._dates.move_to_end(key)
                return self._dates[key]
            self._dates[key] = today
            while len(self._dates) > self.limit:
                self._dates.popitem(last=False)
            return today

    def seed(self, session: str, date: str) -> None:
        """Pin (or re-pin) `session` to `date`: an explicit date from a request wins over the pin it replaces."""
        with self._lock:
            key = self._key(session)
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


def session_date_kw(store: SessionDates, dialect, kw: dict, req: dict, session, *, pin: bool = True) -> dict:
    """`kw` with the date the template writes, pinned per session so the prefix survives midnight. An explicit
    non-null `chat_template_kwargs` date wins and (with `pin`) becomes the session's pin; without one, a session
    renders its pinned date and a request with no session renders today's. A preview (`pin=False`) reads an
    existing pin but creates none. A dialect with no clock-dependent text leaves `kw` untouched."""
    info = dialect.session_date()
    if info is None:
        return kw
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
        if session and pin:
            store.seed(session, explicit)
        return kw if name in kw else {**kw, name: explicit}
    if not session:
        return kw
    pinned = store.get_or_pin(session, today) if pin else store.lookup(session)
    return {**kw, name: pinned} if pinned is not None else kw
