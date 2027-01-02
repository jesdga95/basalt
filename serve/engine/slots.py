"""Admission to the batch slots: by priority, then by arrival, among eligible requests."""
from __future__ import annotations

import itertools
import math
import time
from bisect import insort
from collections.abc import Callable, Set


def priority_of(sampling: dict | None) -> int:
    """A request's `priority`: a lower number is more urgent, 0 when it names none."""
    return int((sampling or {}).get("priority") or 0)


def held_slots(count: int, slots: int) -> int:
    """How many of `slots` are kept for priorities below 0 when `count` are asked for. One is always left to the others."""
    return max(0, min(count, slots - 1))


def has_room(priority: int, slots: int, held: int, ordinary: int, urgent: int) -> bool:
    """Whether a request of `priority` finds a free slot. The last `held` of the `slots` are kept for priorities below 0.
    `urgent` counts the running requests with a priority below 0, `ordinary` the others."""
    if priority < 0:
        return min(ordinary, slots - held) + urgent < slots
    return ordinary + max(held, urgent) < slots


class Reply:
    """A request's place across the engine passes of its reply. `slot` is the one it last ran in, None before the first
    pass. `gen` is the engine generation of that slot. `idle_since` is when the last pass ended, None while a
    pass runs or waits for the engine."""
    __slots__ = ("priority", "slot", "gen", "idle_since")

    KEEP_S = 10.0   # a client that stops taking its stream between two passes holds the slot no longer than this

    def __init__(self, priority: int = 0):
        self.priority, self.slot, self.gen, self.idle_since = priority, None, None, None

    @property
    def goes_on(self) -> bool:
        return self.slot is not None

    def left(self) -> float:
        """Seconds the slot still waits for the next pass. Infinite while a pass runs or waits for the engine."""
        return math.inf if self.idle_since is None else self.idle_since + self.KEEP_S - time.monotonic()


class Waiter:
    __slots__ = ("ticket", "pinned_session", "blocked", "priority", "goes_on")

    def __init__(self, ticket: int, pinned_session: str | None, blocked: Callable[[], bool] | None = None,
                 priority: int = 0, goes_on: bool = False):
        self.ticket = ticket
        self.pinned_session = pinned_session
        self.blocked = blocked
        self.priority = priority
        self.goes_on = goes_on


class RoomWaiter:
    """A request's place in the line for KV room. The order is the priority of its `reply`, then replies that go on, then
    `arrival`. `ends` is the slot-end count when it last asked."""
    __slots__ = ("arrival", "ends", "reply")

    def __init__(self, arrival: int, reply: Reply):
        self.arrival, self.ends, self.reply = arrival, None, reply


class AdmissionQueue:
    """The most urgent eligible request takes the next free slot. Within one priority, a reply that goes on is first, then
    the oldest request. All calls are made under the caller's lock."""

    def __init__(self):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()
        self.replies: list[Reply] = []              # the replies open in `reply_place`; each may need another pass

    def join(self, pinned_session: str | None = None, blocked: Callable[[], bool] | None = None,
             priority: int = 0, goes_on: bool = False) -> Waiter:
        w = Waiter(next(self._tickets), pinned_session, blocked, priority, goes_on)
        insort(self.waiters, w, key=lambda x: (x.priority, not x.goes_on))
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, busy_sessions: Set[str] = frozenset(), kept_sessions: Set[str] = frozenset()) -> bool:
        """Some waiters keep their place without blocking free slots: those pinned to a busy session, those pinned to one of
        `kept_sessions` (its slot waits for the next pass of a reply), and those whose prompt waits for a read that gave
        way. `kept_sessions` do not hold back a reply that goes on. Recheck eligibility as cached prefix lengths change."""
        if not self.waiters:
            return True
        first = next((waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions and
                      (waiter.goes_on or waiter.pinned_session not in kept_sessions) and
                      not (waiter.blocked and waiter.blocked())), None)
        return first is w

    def kept_slots(self, priority: int, gen: int) -> set[int]:
        """The slots of engine `gen` that wait for the next pass of a reply at least as urgent as `priority`."""
        return {r.slot for r in self.replies if r.goes_on and r.gen == gen and r.priority <= priority and r.left() > 0}

    def hold_left(self) -> float:
        """Seconds until the first slot that waits for a next pass is free for others."""
        return min((left for r in self.replies if r.goes_on and (left := r.left()) > 0), default=math.inf)

    def arrive(self, reply: Reply | None = None) -> RoomWaiter:
        """A request's place for KV room, fixed for its pass."""
        return RoomWaiter(next(self._arrivals), reply or Reply())

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: (x.reply.priority, not x.reply.goes_on, x.arrival))

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """Whether `w` may ask the engine for room now. With nobody waiting for room any request may; once one waits,
        only the first in line asks, and only after a slot ended since its last ask (or when no slot runs)."""
        if not self.room:
            return True
        self._room_enter(w)
        return self.room[0] is w and (w.ends is None or w.ends != ends or idle)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next in line asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
