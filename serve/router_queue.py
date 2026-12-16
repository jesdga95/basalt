"""Replica affinity, queue admission and swap scheduling under the router condition."""
from __future__ import annotations

import time

from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy

WAITING, GRANTED, FAILED, LEFT = "waiting", "granted", "failed", "left"

POOL_SESSION_LIMIT = 1024
POOL_PREFIX_LIMIT = 16
POOL_PREFIX_CHARS = 4096


def prefix_length(prompt: str, previous: str) -> int:
    """Find the shared prefix, ignoring short incidental matches."""
    if prompt == previous:
        return len(prompt)
    low, high = 32, min(len(prompt), len(previous))
    if high < low or not previous.startswith(prompt[:low]):
        return 0
    while low < high:
        middle = (low + high + 1) // 2
        if previous.startswith(prompt[:middle]):
            low = middle
        else:
            high = middle - 1
    return low


class Turn:
    """A request's place: waiting in the queue, then granted until it leaves. A preload holds nothing once granted."""
    __slots__ = ("svc", "state", "error", "holds", "at", "replica", "generation", "forced", "session", "prefix")

    def __init__(self, svc, holds: bool = True, *, generation: bool = False, session: bytes | None = None, prefix: str = "",
                 forced: bool = False, at: float | None = None):
        self.svc, self.holds, self.state, self.error = svc, holds, WAITING, None
        self.at = time.time() if at is None else at
        self.replica, self.generation, self.session = svc, generation, session
        self.forced = forced
        self.prefix = prefix[:POOL_PREFIX_CHARS]


def load_failure(name: str, e: Exception) -> Exception:
    """The error a waiting request gets for a failed load: the kind the API maps to its status, naming the model."""
    text = f"{name} did not load: {e}"
    if isinstance(e, EngineStartError):
        return EngineStartError(text, e.log)
    return (type(e) if isinstance(e, (GpuBusy, EngineStuck)) else EngineDied)(text)


class RouterQueue:
    def _grant(self, turn: Turn) -> None:
        replicas = self.pools.get(turn.svc)
        if replicas and turn.generation:
            pool = replicas
            new_session = bool(turn.session and turn.session not in self.pool_sessions[turn.svc])
            if new_session:
                # Rotate a local sequence so unseen sessions alternate across equal replicas.
                cursor = self.pool_session_cursors[turn.svc] % len(pool)
                replicas = pool[cursor:] + pool[:cursor]
            # The least loaded replica: one with a free slot, then one reading no prompt (an engine reads one prompt
            # at a time, so a turn sent to a reading card waits for that read whatever slots are free), then by how
            # full it is (requests over its slots, or over its pool weight when one is set: weights steer the share
            # while the engine's own slots bound its running requests), so a card with fewer slots
            # ("max-running": "16,8") gets its share and not half; a full replica never wins over one with a slot
            # free, whatever its weight. Once every replica is full the queue follows slots, so a weight cannot
            # strand requests on one card while a sibling's slot sits idle. Ties go to the larger denominator.
            # With equal denominators this orders exactly as the raw request count did.
            any_free = any(self.in_flight[x] < self._replica_slots(x) for x in replicas)

            def _denom(r):
                if any_free:
                    w = getattr(r, "pool_weight", None)
                    return w if isinstance(w, int) and w > 0 else self._replica_slots(r)
                return self._replica_slots(r)

            reading = {r: self._reading(r) for r in replicas}
            least = min(replicas, key=lambda r: (self.in_flight[r] >= self._replica_slots(r), reading[r] > 0,
                                                 self.in_flight[r] / _denom(r), -_denom(r)))
            preferred = None
            if turn.session:
                sessions = self.pool_sessions[turn.svc]
                preferred = sessions.get(turn.session)
            elif turn.prefix:
                def affinity(replica):
                    length = max((prefix_length(turn.prefix, p) for p in self.pool_prefixes[replica]), default=0)
                    busy, idle = self.in_flight[replica], not reading[replica]
                    room = busy < self._replica_slots(replica)
                    return (room, idle, -busy, length) if self.pool_spread else (length, idle, -busy)

                best, candidate = max(((affinity(r), r) for r in replicas), key=lambda item: item[0])
                if self.pool_spread and any(isinstance(getattr(r, "pool_weight", None), int) and r.pool_weight > 0
                                            for r in replicas):
                    # spread by weighted fullness: the free-slot tier and the weight denominator apply as in
                    # the load selector above, with the shared prefix breaking ratio ties
                    def spread_key(r):
                        length = max((prefix_length(turn.prefix, p) for p in self.pool_prefixes[r]), default=0)
                        return (self.in_flight[r] >= self._replica_slots(r), reading[r] > 0,
                                self.in_flight[r] / _denom(r), -length, -_denom(r))

                    least = min(replicas, key=spread_key)
                elif self.pool_spread:
                    least = candidate
                elif best[0] and not (reading[candidate] and not reading[least]):
                    # a prompt head is a weak hint of where the K/V sits: it does not hold a turn behind a read
                    # while a card that reads nothing has room
                    preferred = candidate
            turn.replica = least
            if preferred is not None and self._affinity_takes(preferred, least):
                turn.replica = preferred
            if turn.session:
                if new_session:
                    # Advance past the selected replica in original order for unseen sessions only.
                    self.pool_session_cursors[turn.svc] = (pool.index(turn.replica) + 1) % len(pool)
                sessions[turn.session] = turn.replica
                sessions.move_to_end(turn.session)
                if len(sessions) > POOL_SESSION_LIMIT:
                    sessions.popitem(last=False)
            elif turn.prefix:
                recent = self.pool_prefixes[turn.replica]
                if turn.prefix in recent:
                    recent.remove(turn.prefix)
                recent.append(turn.prefix)
        if turn.generation and turn.holds:
            self.in_flight[turn.replica] += 1
            if turn.forced:
                self.forced_in_flight[turn.svc] += 1
        turn.state = GRANTED
        self.running += bool(turn.holds)
        self.busy[turn.svc] += bool(turn.holds)
        if turn.svc in self.active:
            self.active.move_to_end(turn.svc)          # the most recently used

    def _affinity_takes(self, preferred, least) -> bool:
        """Whether the replica a session or a prompt head prefers takes the turn from the least loaded one. It does
        while it has a free slot; once it is full the turn goes to a sibling with room. A turn is granted only while
        some replica has room (`_has_slot`), so it is never bound to a full card while another one idles."""
        if self.in_flight[preferred] < self._replica_slots(preferred):
            return True
        return self.in_flight[least] >= self._replica_slots(least)

    @staticmethod
    def _reading(replica) -> int:
        """The requests on `replica` with no token yet: reading their prompt, or waiting for the engine's one read."""
        lock, live = getattr(replica, "status_lock", None), getattr(replica, "live_reqs", None)
        if lock is None or not isinstance(live, dict):
            return 0
        with lock:
            return sum(1 for st, _ in live.values() if st.get("busy") and st.get("first_token") is None)

    def _replica_slots(self, replica) -> int:
        """The slots a replica generates at once: its engine's count (while it starts, the one it will have); one
        when it says nothing."""
        engine = getattr(replica, "engine", None)
        slots = getattr(engine, "expected_slots", None) or getattr(engine, "batch", 0)
        return slots if isinstance(slots, int) and slots > 0 else 1

    def _has_slot(self, turn: Turn) -> bool:
        """Whether `turn` finds a free slot for it on its model: a generation needs one on some replica, anything else
        none. Pools, queue limits and forced calls wait here for a slot. Otherwise a request goes at once and
        waits for its slot in its model (the engine's own first-come admission). Caller holds the lock."""
        # A forced call can release its engine slot between thinking and the tool pass. Keep later generations
        # here too until the whole turn ends, so they cannot take that slot between passes.
        wait_here = (turn.svc in self.pools or self.max_queue or self.queue_timeout
                     or turn.forced or self.forced_in_flight[turn.svc])
        return not (turn.generation and turn.holds and wait_here) or any(
            self.in_flight[r] < self._replica_slots(r) for r in self.replicas_for(turn.svc))

    def _grant_batch(self, svc) -> None:
        """The queued requests for `svc` go now, in order, while each finds a slot. Caller holds the lock."""
        for turn in [t for t in self.queue if t.svc is svc]:
            if not self._has_slot(turn):
                if svc in self.pools:
                    continue   # a non-generation turn needs no replica slot
                break
            self.queue.remove(turn)
            self._grant(turn)
        self.cv.notify_all()

    def _fail_batch(self, svc, error: Exception) -> None:
        for turn in [t for t in self.queue if t.svc is svc]:
            self.queue.remove(turn)
            turn.state, turn.error = FAILED, error
        self.cv.notify_all()

    def _next_swap(self):
        """(the model to load next, the loaded models it ends) once its swap may start, else None; the queued requests
        of loaded models that nothing holds back go first. Caller holds the lock."""
        for svc in dict.fromkeys(t.svc for t in self.queue):
            if not self._held_back(svc):
                self._grant_batch(svc)
        head = next((t.svc for t in self.queue if t.svc not in self.active), None)
        if head is None or self._unloading:
            return None
        victims = self._victims(head)
        return None if any(self.busy[v] for v in victims) else (head, victims)

    def _run(self) -> None:
        while True:
            with self.cv:
                while True:
                    if self.stopping:
                        return
                    step = self._next_swap()
                    if step is not None:
                        break
                    self.cv.wait()
                head, victims = step
                self.swap = {"svc": head, "from": ", ".join(v.model for v in victims) or None, "victims": victims,
                             "phase": "unloading" if victims else "loading", "since": time.time()}
                waiting = len(self.queue)
            failure = self._swap(victims[0] if victims else None, head, waiting, victims[1:])
            with self.cv:
                if failure is None:
                    self.active[head] = None
                    self.swaps += 1
                    self.errors.pop(id(head), None)
                    self._grant_batch(head)
                else:
                    self.errors[id(head)] = str(failure)
                    self._fail_batch(head, load_failure(head.model, failure))
                self.swap = None
                self.cv.notify_all()
