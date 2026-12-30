"""Coordinate requests whose long prompt starts are still being read."""
from __future__ import annotations

import hashlib
import threading
import time
from bisect import insort
from dataclasses import dataclass, field

from serve.engine.errors import EngineDied, EngineError
from serve.engine.slots import held_slots, priority_of
from serve.prompt import ADAPTER_KEY, REPLY_KEY


@dataclass(eq=False)
class PrefixFlight:
    handle: int
    born: int
    size: int
    key: tuple
    heads: dict[int, int] = field(default_factory=dict)
    pending: bool = True
    ready: bool = False
    available: int = 0
    read: int = 0                 # how far its own read has come
    priority: int = 0


def prefix_key(sampling, embeddings, session, pin_session):
    """State-changing request keys and immutable media bytes, never image pad tokens alone."""
    media = None
    if embeddings:
        digest = hashlib.sha256()
        try:
            with open(embeddings, "rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
        except OSError:
            media = object()  # the engine reports the unreadable media; it cannot share an admission
        else:
            media = digest.digest()
    adapter = sampling.get(ADAPTER_KEY) or ""
    thinking = tuple(str(sampling.get(k)) for k in ("thinking_temperature", "think_close", "think_close_seq", REPLY_KEY))
    return session, bool(pin_session), adapter, thinking, media


class EnginePrefixes:
    """Prompt matching stays in the engine; followers own neither control lines nor an admission ticket."""

    PREFIX_BEAT_S = 10.0

    def _reserve_prompt(self, cancel, permit=None, priority=0):
        """Bound live handles to the engine's held-prompt table, including requests waiting on a prefix."""
        permit = object() if permit is None else permit
        entry = (priority, permit)
        with self.slot_cv:
            permits = self.__dict__.setdefault("prompt_permits", {})
            waiters = self.__dict__.setdefault("prompt_waiters", [])
            if permits.get(permit) == self.gen and not getattr(self, "starting", False):
                return permit
            insort(waiters, entry, key=lambda w: w[0])
            self.prompt_waiting = len(waiters)

        def wake():
            with self.slot_cv:
                self.slot_cv.notify_all()

        callbacks = hasattr(cancel, "add_callback")
        if callbacks:
            cancel.add_callback(wake)
        beat, ping = time.monotonic(), True
        try:
            while True:
                with self.slot_cv:
                    if cancel.is_set():
                        return None
                    if not self.alive() and not getattr(self, "starting", False):
                        raise EngineDied("the engine stopped while this request waited; it was not sent")
                    cap = 64 + 4 * self.batch - (held_slots(self.priority_slots, self.batch) if priority >= 0 else 0)
                    used = sum(born == self.gen for born in permits.values())
                    room = used < cap and (permit in permits or len(permits) < cap)
                    first = next((w for w in waiters if w[1] in permits or len(permits) < cap), None)
                    if not getattr(self, "starting", False) and first is entry and room:
                        permits[permit] = self.gen
                        return permit
                    self.slot_cv.wait(timeout=0.5 if not ping else 0)
                if ping or time.monotonic() - beat >= self.PREFIX_BEAT_S:
                    beat, ping = time.monotonic(), False
                    yield None
        finally:
            if callbacks:
                cancel.remove_callback(wake)
            with self.slot_cv:
                waiters.remove(entry)
                self.prompt_waiting = len(waiters)
                self.slot_cv.notify_all()

    def _release_prompt(self, permit):
        with self.slot_cv:
            self.__dict__.get("prompt_permits", {}).pop(permit, None)
            self.slot_cv.notify_all()

    def _free_prompt(self, held):
        with self.slot_cv:
            getattr(self, "held_tokens", {}).pop((held["gen"], held["handle"]), None)
            if held["gen"] != self.gen or getattr(self, "starting", False) or not self.alive():
                return
            target = self.proc, self._wlock()
        try:
            self._send(f"PFREE {held['handle']}", target=target)
        except EngineDied:
            pass

    def _head(self, handle, candidates, born):
        if not candidates or born != self.gen:
            return {}
        line, answered = self._prompt_exchange(f"PHEAD {handle} " + ",".join(map(str, candidates)) + "\n", expected_gen=born)
        if answered != born or self.gen != born:
            return {}
        fields = line.split()
        try:
            if fields[:2] != ["PHEAD", str(handle)]:
                raise ValueError
            result = {}
            for pair in fields[2:]:
                other, count = (int(v) for v in pair.split(":"))
                if other not in candidates or other in result or count < 0:
                    raise ValueError
                result[other] = count
            if set(result) != set(candidates):
                raise ValueError
            return result
        except ValueError:
            raise EngineError(f"the engine's reply to a shared prompt was not understood: {line}") from None

    def _begin_prefix(self, ids, embeddings, sampling, session, pin_session, expected_gen=None):
        minimum = int(self.info.get("prefix_min") or 0)
        key = prefix_key(sampling or {}, embeddings, session, pin_session) if self.batch > 1 and minimum > 0 else None
        # The order of registration is the order of the handles, including a request paused at its first heartbeat.
        lock = self.__dict__.setdefault("prefix_lock", threading.Lock())
        with lock:
            handle, size, born = self._hold_prompt(ids, embeddings, expected_gen=expected_gen)
            held = {"handle": handle, "gen": born}
            self._ask_left(held, size, (sampling or {}).get(ADAPTER_KEY))
            if self.batch < 2 or minimum <= 0 or size <= minimum:
                return held, size
            try:
                with self.slot_cv:
                    flights = self.__dict__.setdefault("prefix_flights", [])
                    peers = [f for f in flights if f.born == held["gen"] and f.key == key and (f.pending or f.ready)]
                candidates = [f.handle for f in peers[-(64 + 4 * self.batch):]]
                heads = self._head(handle, candidates, held["gen"])
                flight = PrefixFlight(handle, held["gen"], size, key, heads, priority=priority_of(sampling))
                with self.slot_cv:
                    flight.available = max((min(f.size - 1, size - 1, heads.get(f.handle, 0))
                                            for f in peers if f.ready or f.read >= min(f.size - 1, size - 1, heads.get(f.handle, 0))),
                                           default=0)
                    flight.available = max(flight.available, self._held_of(held))   # its own start: it waits for no one's
                    flights.append(flight)
                    held["flight"] = flight
                    self.slot_cv.notify_all()
                return held, size
            except BaseException:
                self._free_prompt(held)
                raise

    def _prefix_blocked(self, flight):
        """Called under slot_cv. Dependencies point only to earlier handles, so they cannot form a cycle."""
        if flight is None or flight.born != self.gen:
            return False
        minimum = int(self.info.get("prefix_min") or 0)
        peers = [f for f in self.prefix_flights if f.handle < flight.handle and f.born == flight.born and f.key == flight.key]
        ready = max((min(f.size - 1, flight.size - 1, flight.heads.get(f.handle, 0))
                     for f in peers if f.ready), default=flight.available)
        ready = max(ready, flight.available)
        # A much shorter read does not follow: it can ask the leader to yield.
        # A less urgent leader may wait long for its turn, so the follower then reads the start on its own.
        return any(f.pending and f.priority <= flight.priority and flight.size * 2 > f.size and
                   min(f.size - 1, flight.size - 1, flight.heads.get(f.handle, 0)) >= minimum and
                   min(f.size - 1, flight.size - 1, flight.heads.get(f.handle, 0)) > ready for f in peers)

    def _take_prefix_control(self, cancel, size, whole, held, ids, embeddings, sampling, session, pin_session,
                             after_epoch=None, on_restart=None, seated=False, goes_on=False):
        """Re-elect on a fresh engine before reserving a slot or entering the admission queue."""
        priority = priority_of(sampling)
        while True:
            turn = after_epoch if held["gen"] == self.gen else None
            key = (held["gen"], held["handle"])
            asked = {"asked": key} if whole and key in getattr(self, "held_tokens", {}) else {}
            if not (yield from self._take_control(cancel, size, after_epoch=turn, priority=priority, seated=seated,
                                                  goes_on=goes_on, **asked)):
                return False
            if held["gen"] == self.gen and not getattr(self, "starting", False):
                return True
            if on_restart is not None:
                on_restart()
            self._release_control()
            self._prefix_release(held)
            permit = held.get("permit")
            if permit is not None and not (yield from self._reserve_prompt(cancel, permit, priority)):
                return False
            expected_gen = self.prompt_permits[permit] if permit is not None else None
            current, _ = self._begin_prefix(ids, embeddings, sampling, session, pin_session, expected_gen=expected_gen)
            held.clear()
            held.update(current)
            if permit is not None:
                held["permit"] = permit
            if not (yield from self._wait_prefix(held.get("flight"), cancel)):
                return False

    def _wait_prefix(self, flight, cancel):
        with self.slot_cv:
            if cancel.is_set():
                return False
            if not self._prefix_blocked(flight):
                return True
            self.prefix_waiting = getattr(self, "prefix_waiting", 0) + 1
            self.slot_cv.notify_all()

        def wake():
            with self.slot_cv:
                self.slot_cv.notify_all()

        callbacks = hasattr(cancel, "add_callback")
        if callbacks:
            cancel.add_callback(wake)
        beat = time.monotonic()
        try:
            yield None
            while True:
                with self.slot_cv:
                    if cancel.is_set():
                        return False
                    if not self._prefix_blocked(flight):
                        return True
                    if not self.alive() and not getattr(self, "starting", False):
                        raise EngineDied("the engine stopped while this request waited; it was not sent")
                    self.slot_cv.wait(timeout=0.5)
                if time.monotonic() - beat >= self.PREFIX_BEAT_S:
                    beat = time.monotonic()
                    yield None
        finally:
            if callbacks:
                cancel.remove_callback(wake)
            with self.slot_cv:
                self.prefix_waiting -= 1
                self.slot_cv.notify_all()

    def _prefix_ready(self, held):
        flight = held.get("flight")
        if flight is not None:
            with self.slot_cv:
                flight.pending, flight.ready = False, True
                for follower in self.prefix_flights:
                    if follower.born == flight.born and follower.key == flight.key:
                        shared = min(flight.size - 1, follower.size - 1, follower.heads.get(flight.handle, 0))
                        follower.available = max(follower.available, shared)
                self.slot_cv.notify_all()

    def _prefix_read(self, held, at):
        """This prompt's read has reached `at`: the starts it shares up to there are ready, before its first token."""
        flight = held.get("flight")
        if flight is None or at <= flight.read:
            return
        with self.slot_cv:
            flight.read = at
            for follower in self.prefix_flights:
                if follower.born == flight.born and follower.key == flight.key:
                    shared = min(flight.size - 1, follower.size - 1, follower.heads.get(flight.handle, 0))
                    if follower.available < shared <= at:
                        follower.available = shared
                        self.slot_cv.notify_all()

    def _prefix_release(self, held):
        flight = held.get("flight")
        if flight is not None:
            with self.slot_cv:
                flight.pending = False
                if flight in self.prefix_flights:
                    self.prefix_flights.remove(flight)
                self.slot_cv.notify_all()
