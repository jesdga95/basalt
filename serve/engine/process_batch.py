"""A batched run: several requests decoded together in the engine's slots."""
from __future__ import annotations

import queue
import time
from dataclasses import dataclass, field

from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine.errors import EngineDied
from serve.engine.process_control import DeadlinePassed, ProgressDeadline, ProgressPump, _NO_LINE
from serve.engine.slots import Reply, priority_of
from serve.prompt import ADAPTER_KEY, PromptText, room_error


SLOT_MARGIN = 8       # tokens the engine keeps free in a slot's context beyond prompt and answer
SLOT_BEAT_S = 10.0    # heartbeat while waiting for admission to a busy batch


@dataclass
class BatchStats:
    """The request owns its DONE figures, even when another thread closes its stream."""
    last: dict = field(default_factory=dict)
    request_passes: list | None = None
    read_ms: float = 0.0
    read_tokens: int | None = None
    net_read: tuple[float, int] | None = None


@dataclass
class BatchRuns:
    """Request counters that survive a handover from solo to a slot or back."""
    last0: dict | None
    state: object
    carry: list[int] = field(default_factory=lambda: [0, 0, 0])  # accepted drafts, offered drafts, windows
    first: list[int] = field(default_factory=list)              # initial cached prefix, furthest prompt position
    totals: dict = field(default_factory=lambda: {
        "prompt_tokens": None, "generated": 0, "decode_ms": 0.0, "carried_last": None,
    })

    def has_result(self) -> bool:
        return isinstance(self.state.last, dict) and self.state.last is not self.last0


@dataclass(frozen=True)
class SlotDrain:
    """Only this child can finish the interrupted slot, including the whole last BT window."""
    slot: int
    owner: object
    generation: int
    prompt_size: int
    received: int


class EngineBatch:
    """ProcessEngine's batched generation."""

    @property
    def _batch_stats(self) -> BatchStats:
        tl = self._tl
        if not hasattr(tl, "stats"):
            tl.stats = BatchStats()
        return tl.stats

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                         pin_session=False, stamps=None):
        """--batch: run solo (GEN) while alone, move to a batch slot (BGEN) when others arrive, and return to solo
        when left alone. Prompt reads and admissions take the control lines one at a time; a long read may give way
        to a much shorter waiting one, any read to a more urgent one (BYIELD). An early-leaving consumer is
        STOPped/BSTOPped and drained. The prompt goes to the engine once, as a text it tokenizes or as ids, and every
        run of the request names it by handle."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self._reset_read()
        self._reset_windows()
        priority = priority_of(sampling)
        own = (stamps or {}).get("reply")       # the reply this pass belongs to (see reply_place)
        reply = own or Reply(priority)
        reply.idle_since = None
        permit = yield from self._reserve_prompt(cancel, permit=reply, priority=priority)
        if permit is None:
            return
        held = None
        try:
            held, n = self._begin_prefix(ids, embeddings, sampling, session, pin_session,
                                         expected_gen=self.prompt_permits[permit])
            held["permit"] = permit
            if isinstance(ids, PromptText):     # counted: an over-long prompt is refused here, before the stream starts
                max_new = ids.settle(n, int(max_new), self.max_context)
                yield None
            # A reply that goes on must not wait here: the request it would wait for may be waiting for its slot.
            if not reply.goes_on and not (yield from self._wait_prefix(held.get("flight"), cancel)):
                return
            yield from self._generate_batched(ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                                              pin_session=pin_session, stamps=stamps, reply=reply)
        finally:
            try:
                if held is not None:
                    self._prefix_release(held)
                    self._free_prompt(held)
            finally:
                with self.slot_cv:
                    reply.idle_since = time.monotonic()
                    self.slot_cv.notify_all()       # waiters start the KEEP_S countdown now
                if own is None:
                    self._release_prompt(permit)

    def _generate_batched(self, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                          pin_session=False, stamps=None, reply=None):
        keys = self.sampling_keys(sampling or {})
        if isinstance(ids, PromptText) and ids.clip:
            keys += " clip=1"
        out: list[int] = []
        pending: list[int] = []
        cap_limit = left = int(max_new)
        eff_prompt: int | None = None
        eff_cap_seen = False
        resume_synced = False
        extra: list[int] = []         # the tokens an earlier run of this request generated: the held prompt, then these
        meet, epoch = [], []          # per slot: the tokens of the prompt it covers, and the slot's epoch when it said so
        turns = set()                 # a match of the latest turn belongs to this prompt and epoch only
        adapter = (sampling or {}).get(ADAPTER_KEY) or ""
        handle = held["handle"]
        priority = priority_of(sampling)
        reply = reply or Reply(priority)

        def attach(match: bool = True) -> None:       # the control lines are held: the prompt on this engine, and what its slots cover of it
            nonlocal handle, meet, epoch, turns
            if held["gen"] != self.gen or getattr(self, "starting", False):
                raise EngineDied("the engine restarted before this request reached its slot")
            if handle != held["handle"]:
                handle, meet, epoch, turns = held["handle"], [], [], set()
            if match and (not meet or epoch != self.slot_epoch):
                snap = list(self.slot_epoch)
                meet, turns = self._meet(handle, self.gen, adapter) if adapter else self._meet(handle, self.gen)
                epoch = snap

        def gen_keys() -> str:      # a run that continues after tokens were generated tells the grammar where the prompt ends
            return keys + (f" gprompt={n}" if out and " grammar=" in keys and " gprompt=" not in keys else "")

        def can_yield() -> bool:
            return not embeddings or self.info.get("prefill_yield_media") == 1

        def size() -> int:
            return n + len(extra)

        def ref() -> str:           # where a GEN line has its ids
            return f"#{handle}" + ("+" + ",".join(str(int(t)) for t in extra) if extra else "")

        def meets() -> list[int]:   # what each slot still covers of the prompt: nothing once the slot changed
            return [m if e == self.slot_epoch[b] else 0 for b, (m, e) in enumerate(zip(meet, epoch))]

        def note(slot: int) -> None:     # the slot now holds a start of the prompt: its own run's tokens
            meet[slot], epoch[slot] = self.slot_held[slot], self.slot_epoch[slot]

        def to_read() -> int:
            return max(1, size() - (max(meets(), default=0) or self._held_of(held)))

        def behind_read() -> bool:
            # LEFT can arrive or a slot can change while this request waits in the slot line.
            return held["gen"] != self.gen or self._behind_read(to_read(), priority, bool(out))

        def wake_slot():
            with self.slot_cv:
                self.slot_cv.notify_all()

        def pass_room() -> int | None:       # what may still pass this read (None: nothing has)
            return whole - passed if passed else None

        def token(t):
            self._prefix_ready(held)
            pending.append(t)

        def sync_resume(base_out: int) -> None:
            nonlocal cap_limit, eff_prompt, eff_cap_seen, resume_synced
            if resume_synced:
                return
            pp = self.prompt_progress()
            if not pp.get("cap") and not pp.get("prompt"):
                return
            resume_synced = True
            if pp.get("prompt"):
                eff_prompt = max(1, int(pp["prompt"]) - base_out)
                runs.totals["prompt_tokens"] = eff_prompt
            if pp.get("cap"):
                cap_limit = min(cap_limit, base_out + int(pp["cap"]))
                eff_cap_seen = True
            self._set_resume_effective(eff_prompt, cap_limit if eff_cap_seen else None)
            stamp_eff()

        def stamp_eff() -> None:
            if runs.has_result():
                last = runs.state.last
                if eff_cap_seen:
                    last["effective_cap"] = cap_limit
                if eff_prompt is not None:
                    last["effective_prompt"] = eff_prompt

        holding, born = False, self.gen
        # A failed start can replace the queues without advancing gen. Pin the child when we claim
        # the slot, including a solo reservation that can turn into a batch slot.
        run = None
        slot, slot_gen, reserved, reserved_gen = None, None, None, None
        solo_slot, run0, admit0, run_size, ctl_epoch = None, 0, 0, 0, 0
        phase = "none"            # solo -> admit -> slot; "none" once the engine is done with it
        ticket, place = None, None
        callbacks = hasattr(cancel, "add_callback")

        def owns(index, generation):    # caller holds slot_cv through the slot update
            return (index is not None and self._run is run and self.gen == generation
                    and not getattr(self, "starting", False))

        def restarted():
            nonlocal slot, slot_gen, reserved, reserved_gen, ticket, meet, epoch, turns, phase
            with self.slot_cv:
                for owned, generation in ((slot, slot_gen), (reserved, reserved_gen)):
                    if owns(owned, generation):
                        self.slot_busy[owned] = False
                slot, slot_gen, reserved, reserved_gen = None, None, None, None
                if ticket is not None:
                    self.admission.leave(ticket)
                    ticket = None
                if place is not None:
                    self.admission.room_leave(place)
                meet, epoch, turns, phase = [], [], set(), "none"
                self._yielded = None
                self.slot_cv.notify_all()

        def take_control(after_epoch=None):
            covered = max(meets(), default=0)       # what the slots said last, else the engine's answer to LEFT, when it comes
            return (yield from self._take_prefix_control(cancel, max(1, size() - covered), covered == 0, held, ids, embeddings, sampling,
                                                         session, pin_session, after_epoch=after_epoch,
                                                         on_restart=restarted, seated=slot is not None,
                                                         goes_on=reply.goes_on))

        ok = yield from take_control()
        if not ok:
            return
        holding, born = True, self.gen                  # born: engine generation holding the control lines
        stop_sent = False
        place = self.admission.arrive(reply)   # this request's place in the line for KV room
        solo_again = 0
        whole, passed, passing = 0, 0, 0   # tokens this request had to read, of the reads that passed it, of the one passing now
        # _start clears batch while loading. Keep the request's counters through a restart or a
        # close on another thread, without looking them up again on the thread doing the cleanup.
        last0 = self.last
        state = self
        if self.batch:
            state = self._tl.stats = BatchStats(last0, getattr(self._tl, "request_passes", None))
        runs = BatchRuns(last0, state)
        self.read_ms = 0.0             # the prompt-read time of every run this request makes
        self.read_tokens = None        # ... and the prompt tokens read across every run
        self.net_read = None           # ... and the time and tokens of the runs that report a net read
        try:
            attach()
            while True:   # loops when a request alone in a slot returns to solo
                if not holding:
                    ok = yield from take_control()
                    if not ok:
                        return
                    holding, born = True, self.gen
                    attach()
                solo_slot = None
                with self.slot_cv:
                    # With slot 0 as the solo session, a solo run on another slot's state is only possible when the
                    # engine runs it there (solo_any_slot); else every conversation stays in its own slot (a solo run
                    # would copy its conversation into slot 0 over the one that slot holds) and a lone request is a
                    # batch of one.
                    any_slot = bool(self.info.get("solo_any_slot"))
                    # a continuous engine runs every request in a slot (a lone one's window is the solo window)
                    alone = not any(self.slot_busy) and self.waiting == 0 and getattr(self, "prefix_waiting", 0) == 0 \
                        and getattr(self, "prompt_waiting", 0) == 0 \
                        and not self.admission.waiters and not self.admission.room \
                        and (any_slot or not self.info.get("slot0_solo")) \
                        and not self.info.get("continuous")
                    if alone and left > 1 and any_slot:
                        solo_meets = meets()
                        solo_slot = self.pick_slot(solo_meets, size(), session, pin_session, turns,
                                                   self.slot_hint(stamps), priority=priority, goes_on=reply.goes_on)
                        if solo_slot is None:
                            alone = False
                        else:
                            self.note_slot_choice(solo_slot, solo_meets, size(), session, turns, priority)
                            self.slot_busy[solo_slot] = True
                            self.claim_slot(solo_slot, session)
                            reserved, reserved_gen, run = solo_slot, self.gen, self._run
                            reply.slot, reply.gen = solo_slot, self.gen
                if alone and left > 1:
                    if solo_slot is not None:
                        head = f"SGENI {solo_slot} {left}{gen_keys()} {embeddings}" if embeddings else \
                            f"SGEN {solo_slot} {left}{gen_keys()}"
                    else:
                        head = f"GENI {left}{gen_keys()} {embeddings}" if embeddings else f"GEN {left}{gen_keys()}"
                    self._start_read()
                    resume_synced = False
                    self._send(f"{head} {ref()}")
                    if stamps is not None:                  # a solo run reads the prompt at once
                        stamps.setdefault("admitted", time.time())
                    run0, run_size, yield_sent, reading = len(out), size(), False, to_read()
                    whole = max(whole, reading)
                    if solo_slot is not None:
                        self._hold(solo_slot, 0)                # the run overwrites what the slot held
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():       # a request waiting moves this one into a slot, if one can ever hold it
                        with self.slot_cv:
                            return (self.waiting > 0 or getattr(self, "prefix_waiting", 0) > 0
                                    or getattr(self, "prompt_waiting", 0) > 0)
                    for x in self._control(cancel, token, stop_when=others, stop_soon=stop_soon,
                                           prompt_len=size()):
                        if pending:
                            sync_resume(run0)
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # heartbeat
                            if (not yield_sent and not out and can_yield() and
                                    (passing := self._shorter_waiting(self._unread(reading), pass_room(), 2 if solo_slot is None else 1,
                                                                     priority))):
                                if solo_slot is None:
                                    with self.slot_cv:      # slot the partial read will wait in
                                        yield_meets = meets()
                                        reserved = self.pick_slot(yield_meets, size(), session, pin_session, turns,
                                                                  priority=priority)
                                        if reserved is not None:
                                            self.note_slot_choice(reserved, yield_meets, size(), session, turns, priority)
                                            self.slot_busy[reserved] = True
                                            self.claim_slot(reserved, session)
                                            reserved_gen, run = self.gen, self._run
                                if reserved is not None:    # (a solo run in a slot parks its read in that slot)
                                    self._send(f"BYIELD {reserved}")
                                    yield_sent = True
                            yield None
                    phase = "none"                          # DONE was read
                    if self._yielded is None:
                        sync_resume(run0)
                    self._note_first_reused(runs.first, runs.last0, runs.totals, base=runs.state.last)
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        slot, slot_gen, reserved, reserved_gen = reserved, reserved_gen, None, None
                    elif reserved is not None:              # did not give way: release the slot
                        with self.slot_cv:
                            if owns(reserved, reserved_gen):
                                self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                                if solo_slot is not None:
                                    note(solo_slot)
                                    self.stamp_slot(stamps, solo_slot)
                                self.slot_busy[reserved] = False
                                self.slot_cv.notify_all()
                        reserved, reserved_gen = None, None
                    if slot is None:
                        finish = runs.state.last.get("finish") if runs.has_result() else None
                        left = cap_limit - len(out)
                        soft = stop_soon is not None and stop_soon.is_set()
                        if cancel.is_set() or soft or left <= 0 or finish in ("stop", "length", "error") or (out and out[-1] in self.eos_ids()):
                            return
                        self._carry_run(runs.carry, runs.first, runs.last0, False, totals=runs.totals, state=runs.state)
                        extra = list(out)                   # continues in a batch slot
                ticket = None
                yielded_read = None
                watching = False
                slot_beat = time.monotonic() + SLOT_BEAT_S
                try:
                    while True:
                        if slot is None:
                            # prefer the slot holding this prompt's start, else the longest unused
                            refresh = False
                            while True:
                                with self.slot_cv:
                                    if cancel.is_set():
                                        return
                                    if held["gen"] != self.gen or getattr(self, "starting", False):
                                        if ticket is not None:
                                            self.admission.leave(ticket)
                                            ticket = None
                                        self.admission.room_leave(place)
                                        refresh = True
                                        self.slot_cv.notify_all()
                                        break
                                    if any(self.slot_held[b] > 0 and (b >= len(epoch) or epoch[b] != self.slot_epoch[b])
                                           for b in self._free_slots(priority, reply.goes_on)):
                                        refresh = True
                                        break
                                    # a request not yet entitled to ask for room holds no place in the slot line
                                    if self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        if ticket is None:
                                            ticket = self.admission.join(session if pin_session else None, behind_read, priority,
                                                                         goes_on=reply.goes_on)
                                    elif ticket is not None:
                                        self.admission.leave(ticket)
                                        ticket = None
                                    cur_meets = meets()
                                    slot = self.pick_slot(cur_meets, size(), session, pin_session, turns,
                                                          self.slot_hint(stamps), priority=priority, goes_on=reply.goes_on)
                                    if ticket is not None and slot is not None:
                                        busy_sessions = {self.slot_owner[b] for b in self.slot_order
                                                         if self.slot_busy[b] and b in self.slot_owner}
                                        kept_sessions = {self.slot_owner[b] for b in self._between_passes(priority)
                                                         if b in self.slot_owner}
                                        if self.admission.may_go(ticket, busy_sessions, kept_sessions):
                                            self.note_slot_choice(slot, cur_meets, size(), session, turns, priority)
                                            self.slot_busy[slot] = True
                                            self.claim_slot(slot, session)
                                            slot_gen, run = self.gen, self._run
                                            if reply.goes_on:       # its old slot is free for others from now on
                                                reply.slot, reply.gen = slot, slot_gen
                                            self.admission.leave(ticket)
                                            ticket = None
                                            self.slot_cv.notify_all()
                                            break
                                    slot = None
                                    if holding:
                                        # never wait for a slot holding the control lines: a read that gave way
                                        # waits in its slot for them, and only its end frees that slot
                                        self._release_control()
                                        holding = False
                                    if watching or not callbacks:
                                        left_s = min(slot_beat - time.monotonic(), self.admission.hold_left())
                                        if left_s > 0:
                                            self.slot_cv.wait(timeout=left_s if watching else min(0.5, left_s))
                                            continue
                                # Neither registration (which may wake immediately) nor a
                                # heartbeat holds a lock. Recheck eligibility with the same ticket.
                                if callbacks and not watching:
                                    cancel.add_callback(wake_slot)
                                    watching = True
                                    continue
                                yield None
                                slot_beat = time.monotonic() + SLOT_BEAT_S
                            if refresh:
                                if holding and (held["gen"] != self.gen or getattr(self, "starting", False)):
                                    self._release_control()
                                    holding = False
                                if not holding:
                                    ok = yield from take_control()
                                    if not ok:
                                        return
                                    holding, born = True, self.gen
                                attach()
                                continue
                        if not holding:                         # waited for the slot: take the control lines again
                            ok = yield from take_control()
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                self._yielded = None
                                continue
                        if self._yielded is not None:           # gave way: waiting requests go first
                            with self.slot_cv:
                                yielded, self._yielded = self._yielded, None
                                if not owns(slot, slot_gen):
                                    raise EngineDied("the engine restarted during the request")
                                self._hold(slot, yielded[1])
                                note(slot)
                            # The next RESUME includes tokens this request already read before giving way.
                            pp = self.prompt_progress()
                            reached = max(yielded[1], pp.get("read", 0))
                            # PP/PL and DONE prompt_ms share a clock, rounded to different precisions.
                            elapsed = max(runs.state.read_ms, pp.get("ms", 0))
                            yielded_read = (runs.first[0] if runs.first else pp.get("cache", 0), reached, elapsed)
                            passed += max(passing, self.PASS_MIN)
                            self._release_control()
                            holding = False
                            with self.slot_cv:
                                ctl_epoch = self.ctl_epoch
                            ok = yield from take_control(after_epoch=ctl_epoch)
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                continue
                        slot_ctx = int((self.info or {}).get("slot_context") or 0) or self.max_context
                        room = slot_ctx - size() - SLOT_MARGIN
                        left = cap_limit - len(out)
                        if left < 1 or room < 1:
                            if out or left < 1:
                                return
                            raise room_error(size(), slot_ctx)
                        left = min(left, room)                  # the slot's room
                        while not self.slot_q[slot].empty():
                            self.slot_q[slot].get_nowait()
                        with self.slot_cv:              # another request waits to be admitted: the engine waits for it
                            # A peer handing its prompt to the engine has not joined _take_control yet.
                            # Include it in the first admission without delaying a lone request.
                            incoming = (not out and self.info.get("continuous") and self.batch > 1
                                        and self.prompt_lock.locked() and sum(self.slot_busy) == 1)
                            # A read that gave way does not count: this request's first token comes before its rest.
                            coming = self.waiting > sum(1 for e in self.wait_lens if e.gave_way)
                            more = " more=1" if coming or incoming else ""
                        head = (f"BGENI {slot} {left}{gen_keys()}{more} {embeddings}" if embeddings
                                else f"BGEN {slot} {left}{gen_keys()}{more}")
                        self._start_read(yielded_read if not out else None)
                        resume_synced = False
                        admit0 = len(out)
                        self._send(f"{head} {ref()}")
                        # admitted from here, unless the KV pool sends it back to wait (below)
                        stamped = stamps is not None and "admitted" not in stamps
                        if stamped:
                            stamps["admitted"] = time.time()
                        reading = to_read()
                        whole = max(whole, reading)
                        self._hold(slot, 0)                     # admission overwrites the slot
                        phase = "admit"
                        self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                        self._ctl_erred = False
                        asked = False

                        def ask_yield():    # a shorter or more urgent request waits: the read gives way at its next chunk boundary
                            nonlocal asked, passing
                            # A resumed request can have displayed more than the current engine has read.
                            progress = self.progress
                            if progress:
                                self._prefix_read(held, progress[0])
                            # a read about to end gives way only to a more urgent request
                            may_pass = 0 if self._ends_soon(reading) else pass_room()
                            if (not asked and can_yield() and
                                    (passing := self._shorter_waiting(self._unread(reading), may_pass, priority=priority))):
                                self._send(f"BYIELD {slot}")
                                asked = True
                        for x in self._control(cancel, token, idle=ask_yield, prompt_len=size()):
                            if pending:
                                sync_resume(admit0)
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask_yield()
                                yield None
                        if self._ctl_result and self._ctl_result[0] == "wait":
                            self._prefix_release(held)
                            # no KV room for it now: the slot goes back and the request asks again once a slot ends
                            self._reset_read()
                            phase = "none"
                            if stamped:                         # it waits again: not admitted yet
                                stamps.pop("admitted", None)
                            with self.slot_cv:
                                if not owns(slot, slot_gen):
                                    raise EngineDied("the engine restarted during the request")
                                ends = self.slot_ends
                                self.admission.room_refused(place, ends)
                                self.slot_busy[slot] = False
                                self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            self._release_control()
                            holding = False
                            beat = time.monotonic()
                            while not cancel.is_set():
                                with self.slot_cv:
                                    if self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        break
                                    self.slot_cv.wait(timeout=1.0)
                                if time.monotonic() - beat >= 10.0:
                                    beat = time.monotonic()
                                    yield None
                            if cancel.is_set():
                                return
                            if held["gen"] == self.gen:
                                # the engine holds a bounded number of prompts and newer requests' may have pushed this
                                # one out while it waited: it is held again before the request asks again, and before
                                # the old handle goes, so a read of it that gave way waits for the new one
                                old_held = dict(held)
                                handle, _, generation = self._hold_prompt(ids, embeddings, expected_gen=held["gen"])
                                held.update(handle=handle, gen=generation)
                                self._free_prompt(old_held)
                            continue
                        reply.slot, reply.gen = slot, slot_gen
                        cont = bool(self._ctl_result and self._ctl_result[1])
                        yielded_here = (not cont and self._yielded is not None and self._yielded[0] == slot
                                        and not cancel.is_set())
                        if not yielded_here:
                            sync_resume(admit0)
                        self._note_first_reused(runs.first, runs.last0, runs.totals, base=runs.state.last)
                        phase = "slot" if cont else "none"
                        # Count this admission's T before another request takes the control channel.
                        received = len(out) - admit0 + len(pending)
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if yielded_here:
                            continue                            # gave way: retry after the shorter request
                        if not cont and self._yielded is not None and self._yielded[0] == slot:
                            self._yielded = None                # gave way, then cancelled: not the next admission's
                        break
                finally:
                    if watching:
                        cancel.remove_callback(wake_slot)
                    with self.slot_cv:
                        if ticket is not None:
                            self.admission.leave(ticket)
                        self.admission.room_leave(place)
                        self.slot_cv.notify_all()
                self._release_control()
                holding = False
                if not cont:
                    return
                going_solo = False
                slot_lp: list = []                       # BP lines waiting for their BT line
                # Slot numbers are reused after a restart. Keep the queue and every BSTOP on the same child.
                if not owns(slot, slot_gen):
                    raise EngineDied("the engine restarted during the request")
                target = run.proc, run.wlock
                clock = ProgressDeadline(self.silence_s)
                pump = ProgressPump(run.slot_q[slot], clock, lambda: run.batch_progress)
                beat = time.monotonic()
                while True:
                    if not stop_sent and not going_solo and stop_soon is not None and stop_soon.is_set():
                        self._send(f"BSTOP {slot}", target=target)             # the windows under way still come, then BDONE
                        stop_sent = True
                    try:
                        line = pump.next()
                    except DeadlinePassed:
                        raise self._batch_timeout(target[0], f"the engine stopped answering batch slot {slot}")
                    if self._run is not run:
                        raise EngineDied("the engine restarted during the request")
                    if line is _NO_LINE:               # no line within the wait: heartbeat/cancel only
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}", target=target)
                            stop_sent = True
                        if time.monotonic() - beat >= 10.0:
                            beat = time.monotonic()
                            yield None
                        continue
                    beat = time.monotonic()
                    pump.note_line()
                    if line is None:
                        raise self._died()
                    if line.startswith("BP "):                  # a kept pick's logprobs, ahead of its BT line
                        slot_lp.append(logprob_line(line.split()[2:]))
                        continue
                    if line.startswith("BT "):
                        self._prefix_ready(held)
                        f = line.split()
                        tokens = f[2:]
                        received += len(tokens)   # the consumer can close partway through this window
                        clock.window(len(tokens))           # a window with tokens: genuine progress
                        self._count_window(len(tokens))
                        lps, slot_lp[:] = list(slot_lp), []
                        tok_ids = [int(x) for x in tokens]
                        burst_state = self._burst_state()
                        n_tok = len(tok_ids)
                        try:
                            for k, t in enumerate(tok_ids):   # a window's tokens for this slot, in order
                                t = logprob_token(t, lps[k] if k < len(lps) else None)
                                out.append(t)
                                if cancel.is_set():
                                    if not stop_sent:
                                        self._send(f"BSTOP {slot}", target=target)
                                        stop_sent = True
                                    continue
                                burst_state.more = (k + 1 < n_tok)
                                yield t
                                if self._run is not run:      # a client may pause partway through a window
                                    raise EngineDied("the engine restarted during the request")
                        finally:
                            burst_state.more = False
                        if not going_solo and not stop_sent and not cancel.is_set() and \
                                self._may_go_solo(cap_limit - len(out), solo_again, embeddings):
                            self._send(f"BSTOP {slot}", target=target)         # alone now: continue solo
                            going_solo = True
                    elif line.startswith("BDONE "):
                        f = line.split()
                        with self.slot_cv:
                            if not owns(slot, slot_gen):
                                raise EngineDied("the engine restarted during the request")
                            phase = "none"
                            self._note_bdone(slot, f)
                            self._bdone_last(f)
                            self._check_bdone(slot, f, received, cancel.is_set(), stop_sent or going_solo)
                            # the slot holds the prompt and every token fed (all but the last)
                            self._hold(slot, size() + received - 1 if received else 0, cancelled=cancel.is_set())
                            note(slot)
                            self.stamp_slot(stamps, slot)       # this request's next pass looks for its conversation here
                        again = (going_solo and f[3] == "cancel" and not cancel.is_set() and len(out) < cap_limit
                                 and not (out and out[-1] in self.eos_ids())
                                 and not (stop_soon is not None and stop_soon.is_set()))
                        if again:
                            self._carry_run(runs.carry, runs.first, runs.last0, False, totals=runs.totals, state=runs.state)
                            # continue on the solo path
                            with self.slot_cv:
                                if owns(slot, slot_gen):
                                    self.slot_used[slot] = time.time()
                                    self.slot_busy[slot] = False
                                    self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            extra, left = list(out), cap_limit - len(out)
                            solo_again += 1
                            break
                        return
        except EngineDied:
            if phase == "slot":                   # the admission DONE predates every BT window
                phase = "none"
                if runs.has_result():
                    runs.state.last = self._slot_result(runs.state.last, received, "error")
            raise
        finally:
            drain = None
            delivered = len(out) - run0 if phase == "solo" else len(out) - admit0 if phase == "admit" else 0
            try:
                # A closed stream can leave _control suspended. Clear before giving up control,
                # never from a decoding slot while another request could be reading.
                if phase in ("solo", "admit"):
                    self._end_read()
                # consumer left early or errored: keep engine and server in step
                try:
                    if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                        phase = "none"                      # engine gone: nothing to drain
                    if phase in ("solo", "admit") and self._ctl_erred:
                        phase = "none"                      # it ended on the engine's ERR: no DONE to wait for
                    drained = phase in ("solo", "admit")    # this run's DONE is read below
                    admit_line = None
                    if phase == "solo":
                        self._send("STOP")
                        self._drain_control("DONE", born=born, state=runs.state)
                    elif phase == "admit":
                        self._send("STOP")
                        admit_line = self._drain_control(("BADM", "BWAIT"), born=born, state=runs.state)
                        if admit_line and admit_line.startswith("BADM ") and admit_line.split()[2:3] in (["1"], ["2"]):
                            sync_resume(admit0)
                            # The control drain can consume the admission token before BADM.
                            received = int(admit_line.split()[2] == "1")
                            phase = "slot"
                    if drained and phase != "slot":
                        waited = bool(admit_line and admit_line.startswith("BWAIT")) or bool(
                            self._ctl_result and self._ctl_result[0] == "wait"
                        )
                        if not waited and self._yielded is None:
                            sync_resume(run0 if phase == "solo" else admit0)
                except EngineDied:
                    pass
            finally:
                if holding:
                    self._release_control()
                    holding = False
                with self.slot_cv:
                    if owns(reserved, reserved_gen):
                        if reserved == solo_slot:
                            self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                        self.slot_busy[reserved] = False
                        self.slot_cv.notify_all()
                    if owns(slot, slot_gen):
                        self.slot_used[slot] = time.time()
                        if phase == "slot":
                            self._hold(slot, 0)
                            drain = SlotDrain(slot, run, slot_gen, size(), received)
                        else:
                            self.slot_busy[slot] = False
                            self.slot_cv.notify_all()
                    elif phase == "slot" and runs.has_result():
                        # A restart while suspended at yield leaves only the old child's admission and BT windows.
                        runs.state.last = self._slot_result(runs.state.last, received, "cancel")
            # A restarted child cannot send DONE for a continuation. Count the tokens
            # already delivered only if the last record still belongs to the previous pass.
            if delivered and runs.state.last is runs.totals["carried_last"]:
                runs.totals["generated"] += delivered
                runs.state.last["finish"] = "cancel" if cancel.is_set() else "error"
            # Wait outside slot_cv. The reader needs it to deliver BDONE.
            self._finish_batch(runs, drain, cancel, stamp_eff)

    def _finish_batch(self, runs: BatchRuns, drain: SlotDrain | None, cancel, stamp_eff) -> None:
        """Settle the request once. A late BDONE owns only the final log, never the caller's next request."""
        if drain is not None:
            self._note_first_reused(runs.first, runs.last0, runs.totals, base=runs.state.last)

            def incomplete(count, deferred):
                if not runs.has_result():
                    return None
                runs.state.last = self._slot_result(runs.state.last, count, "cancel")
                if deferred:
                    stamp_eff()
                    return self._defer_batch_log(runs)

            fields = self._release_slot_when_done(
                drain.slot, drain.prompt_size, wait_s=self.BDONE_WAIT_S, cancel=cancel,
                born=drain.generation, received=drain.received, owner=drain.owner, on_incomplete=incomplete,
            )
            if fields is not None:
                runs.state.last = self._bdone_last(fields, base=runs.state.last)
        if not runs.totals.get("echoed") and runs.has_result():
            self._carry_run(runs.carry, runs.first, runs.last0, True, totals=runs.totals, state=runs.state)
            stamp_eff()

    def _defer_batch_log(self, runs: BatchRuns):
        """Snapshot the admission before adding earlier runs to the caller's known counts."""
        admission = dict(runs.state.last)
        read_ms, net_read, read_tokens = runs.state.read_ms, runs.state.net_read, runs.state.read_tokens
        passes = getattr(runs.state, "request_passes", None)
        prior_passes = list(passes or ())
        if passes is not None:
            passes.clear()
        self._merge_final(runs.state.last, runs.first, runs.totals, read_ms, net_read)
        runs.totals["echoed"] = True

        def finish(fields, drained):
            last = self._bdone_last(fields, base=admission) if fields else dict(admission, generated=drained)
            self._merge_final(last, runs.first, runs.totals, read_ms, net_read)
            self._carry_drafts(runs.carry, True, base=last)
            self._echo_request(last, prompt_read=read_tokens, prior_passes=prior_passes)

        return finish
