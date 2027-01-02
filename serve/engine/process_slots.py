"""The engine's slots: releasing one when its request is done, the batch's bookkeeping, holds, and picking a slot."""
from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager

from serve.engine.errors import EngineDied, EngineError
from serve.prompt import PromptText
from serve.engine.process_lines import request_err
from serve.engine.slots import Reply, held_slots


# A prompt that shares at least this many tokens with an idle slot's conversation (up to a checkpoint, as a common
# system prompt) goes to that slot rather than an empty one, though it does not continue all the slot holds - unless
# that conversation is more than twice as long as the shared start (`pick_slot`).
SHARED_HEAD_MIN = 1024


class ReadWaiter:
    """A request waiting for the control lines: the tokens it has `left` to read of `size`, its key in held_tokens,
    whether its read gave way, whether it holds its slot already, whether its reply `goes_on` after an earlier pass,
    and the tokens that `passed` it (_count_passed)."""
    __slots__ = ("left", "gave_way", "key", "size", "priority", "seated", "goes_on", "passed")

    def __init__(self, size: int, gave_way: bool = False, key=None, priority: int = 0, seated: bool = False,
                 goes_on: bool = False):
        self.left, self.size, self.passed = max(1, size), size, 0
        self.gave_way, self.key, self.priority, self.seated, self.goes_on = gave_way, key, priority, seated, goes_on

    def passes(self, left: int, priority: int) -> bool:
        """Whether it goes before a request of `priority` with `left` tokens to read. A more urgent one always does. One of
        the same priority does when it has at most half as much to read."""
        return self.priority < priority or (self.priority == priority and self.left * 2 <= left)


class EngineSlots:
    """ProcessEngine's slot bookkeeping around a batched run."""

    @staticmethod
    def _check_bdone(slot: int, f: list[str], received: int, cancelled: bool, stop_sent: bool) -> None:
        if cancelled:
            return
        if len(f) < 4 or not f[2].isdigit():
            raise EngineError(f"slot {slot} sent an invalid BDONE")
        if f[3] in ("error", "room"):
            return
        if int(f[2]) != received:
            raise EngineError(f"slot {slot} ended with {f[3]} after {f[2]} tokens, received {received}")
        if f[3] == "cancel" and not stop_sent:
            raise EngineError(f"slot {slot} cancelled without BSTOP after {received} tokens")

    def _release_slot_when_done(self, slot: int, prompt_size: int | None = None, wait_s: float = 0.0, cancel=None,
                                born: int | None = None, received: int | None = None, owner=None, on_incomplete=None):
        """BSTOP a slot whose consumer left and free it at BDONE. Waits up to `wait_s` (or, while `cancel` is unset, until the
        slot finishes or `cancel` fires) and returns its fields (None when it has not come: the rest is freed in the
        background). When supplied, received includes the entire BT window where the consumer stopped.
        If no BDONE came, on_incomplete settles the known counts on the caller's thread and can return a
        callback for the background drain."""
        with self.slot_cv:
            gone = ((owner is not None and self._run is not owner) or getattr(self, "starting", False)
                    or (born is not None and self.gen != born) or slot >= len(self.slot_q))
            if not gone:
                slots = self.slot_q
                target = (self.proc, self._wlock())
        if gone:
            if on_incomplete is not None:
                on_incomplete(received, False)
            return None
        try:
            self._send(f"BSTOP {slot}", target=target)
        except EngineDied:
            pass
        proc, q = target[0], slots[slot]
        silence = float(self.silence_s or 0)
        heard = time.monotonic()

        def drain(end, stop_ev=None):   # "done" (fields) | "gone" (engine ended) | "wait" (not yet)
            nonlocal heard, received
            while time.monotonic() < end:
                if self.slot_q is not slots or getattr(self, "starting", False):
                    return "gone", None
                if stop_ev is not None and stop_ev.is_set():
                    return "wait", None
                step = 0.2 if stop_ev is not None else 5.0
                wait = min(step, end - time.monotonic())
                if silence:
                    deadline = max(heard, getattr(self, "batch_progress", 0.0)) + silence
                    wait = min(wait, deadline - time.monotonic())
                try:
                    line = q.get(timeout=max(0.0, wait))
                except queue.Empty:
                    if silence and time.monotonic() >= max(heard, getattr(self, "batch_progress", 0.0)) + silence:
                        self._batch_timeout(proc, f"the engine stopped answering BSTOP for slot {slot}")
                        return "gone", None
                    if stop_ev is not None and not self.alive():
                        return "gone", None
                    continue
                if line is None:
                    return "gone", None
                heard = time.monotonic()
                if received is not None and line.startswith("BT "):
                    received += len(line.split()) - 2
                if line.startswith("BDONE "):
                    f = line.split()
                    return "done", f
            return "wait", None

        def free(fields):
            with self.slot_cv:
                if self.slot_q is not slots or getattr(self, "starting", False):
                    return None
                cancelled = bool(cancel is not None and cancel.is_set())
                try:
                    if fields is not None:
                        self._note_bdone(slot, fields)
                        if received is not None:
                            self._check_bdone(slot, fields, received, cancelled, stop_sent=True)
                    generated = int(fields[2]) if fields and len(fields) > 2 and fields[2].isdigit() else 0
                    self._hold(slot, prompt_size + generated - 1 if prompt_size is not None and generated else 0,
                               cancelled=cancelled)
                    return fields
                finally:
                    self.slot_busy[slot] = False
                    self.slot_cv.notify_all()

        if cancel is not None and not cancel.is_set():
            state, fields = drain(float("inf"), stop_ev=cancel)
        else:
            state, fields = drain(time.monotonic() + wait_s) if wait_s > 0 else ("wait", None)
        if state != "wait":
            res = free(fields)
            if res is None and on_incomplete is not None:
                on_incomplete(received, False)
            return res

        on_done = on_incomplete(received, True) if on_incomplete is not None else None

        def wait():
            _, fields = drain(float("inf"))
            res = free(fields)
            if on_done is not None:
                on_done(res, received)
        threading.Thread(target=wait, daemon=True).start()
        return None

    def _note_bdone(self, slot: int, f: list[str]):
        """Keep a slot's draft counts from its BDONE line (optional trailing accepted, offered; None when absent)."""
        known = len(f) >= 7 and f[5].isdigit() and f[6].isdigit()
        counts = (int(f[5]) if known else None, int(f[6]) if known else None, time.time())
        lock = getattr(self, "_slot_drafts_lock", None)
        if lock is not None:
            with lock:
                self.slot_drafts[slot] = counts
        else:
            self.slot_drafts[slot] = counts

    @staticmethod
    def _slot_result(admission: dict, generated: int, finish: str) -> dict:
        """Keep prompt and timing data. Only BDONE can supply the slot's counters."""
        result = {k: v for k, v in admission.items()
                  if k not in ("drafts_accepted", "drafts_offered", "windows", "hits", "lookups", "offloaded", "file_reads")}
        result.update(generated=generated, finish=finish)
        return result

    def _bdone_last(self, f: list[str], *, base: dict | None = None):
        """Merge a BDONE line into `base` (default: this thread's `last`), adding the slot's decode time to the
        admission's and keeping only the slot's own draft counts, windows and expert lookups."""
        cur = self.last if base is None else base
        if len(f) < 5 or not isinstance(cur, dict):
            return cur
        counts = {"drafts_accepted": int(f[5]), "drafts_offered": int(f[6])} \
            if len(f) >= 7 and f[5].isdigit() and f[6].isdigit() else {}
        if len(f) >= 8 and f[7].isdigit():
            counts["windows"] = int(f[7])
        if len(f) >= 11 and all(x.isdigit() for x in f[8:11]):   # the request's expert lookups (none counted: all zero)
            counts.update(hits=int(f[8]), lookups=int(f[9]), offloaded=int(f[10]))
            if len(f) >= 12 and f[11].isdigit():                  # the lookups whose expert came off the SSD
                counts.update(file_reads=int(f[11]))
        # BDONE times only the slot after admission (slot_window.cpp adds sl.sum_ms to it); f[2] already includes
        # the admission token when BADM 1 sent one.
        merged = self._slot_result(cur, int(f[2]) if f[2].isdigit() else cur.get("generated"), f[3])
        merged.update(counts, decode_ms=float(cur.get("decode_ms") or 0.0) + float(f[4]))
        if base is None:
            self.last = merged
        return merged

    def _carry_drafts(self, carry: list[int], final: bool, *, base: dict | None = None):
        """Draft counts and windows of a request that ran in several engine runs (solo, then a slot, ...): the run
        just read adds to `carry`; at the request's last run `carry` joins its counts."""
        last = self.last if base is None else base
        if not isinstance(last, dict):
            last = {}
        drafts = last.get("drafts_offered") is not None and last.get("drafts_accepted") is not None
        windows = last.get("windows") is not None
        if final:
            if drafts:
                last["drafts_accepted"] += carry[0]
                last["drafts_offered"] += carry[1]
            if windows:
                last["windows"] += carry[2]
            carry[:] = [0, 0, 0]
        else:
            if drafts:
                carry[0] += last["drafts_accepted"]
                carry[1] += last["drafts_offered"]
            if windows:
                carry[2] += last["windows"]

    def _note_live(self, line: str):
        """A `PL <position> <total> <ms> <tok/s>` line: the display's position and speed inside a chunk."""
        f = line.split()
        if len(f) >= 5 and f[1].isdigit() and f[2].isdigit():
            self._note_read(f)
            try:
                self.prefill_tok_s_mean = float(f[4])
            except ValueError:
                pass

    def _note_first_reused(self, first: list, last0, totals: dict | None = None, *, base: dict | None = None):
        """Keep the first engine run's prompt length and reused-prefix progress: later runs of the same request
        (solo, then a slot; a read that gave way) find its own prompt and tokens in the slot, which is not an
        earlier cache."""
        last = self.last if base is None else base
        if not isinstance(last, dict) or last is last0:
            return
        if totals is not None and totals.get("prompt_tokens") is None and last.get("prompt_tokens") is not None:
            totals["prompt_tokens"] = last["prompt_tokens"]
        if last.get("reused") is None:
            return
        if not first:
            first.extend((last["reused"], last["reused"]))
        # A resumed read can start at an earlier checkpoint. Count each prompt position once for cancellation,
        # while net_read still counts every token processed for the read rate.
        if last.get("prompt_read") is not None:
            first[1] = max(first[1], last["reused"] + last["prompt_read"])

    def _merge_final(self, last: dict, first: list, totals: dict | None, read_ms: float, net_read,
                     *, already_carried: bool = False):
        """Apply request-level first-run reuse, read timing and multi-pass output totals onto `last`."""
        if totals is not None and totals.get("prompt_tokens") is not None:
            last["prompt_tokens"] = totals["prompt_tokens"]
        if first:
            cached, reached = first
            last["reused"] = cached
            if last.get("finish") == "cancel" and last.get("prompt_read") is not None:
                # A continuation can read back generated tokens beyond the original prompt.
                last["prompt_read"] = max(0, min(reached, last.get("prompt_tokens", reached)) - cached)
        if read_ms > 0:
            # the read count of the whole request belongs beside the read time of all its runs, else a later run
            # that re-reads almost nothing reports a stamp-sized prompt_ms for the whole prompt
            last["prompt_ms"] = read_ms
        if net_read is not None:
            last["read_ms"], last["read_n"] = net_read
        if totals is not None:
            if already_carried:
                last["generated"] = totals["generated"]
                last["decode_ms"] = totals["decode_ms"]
            else:
                if last.get("generated") is not None:
                    last["generated"] = totals["generated"] + int(last["generated"])
                if last.get("decode_ms") is not None:
                    last["decode_ms"] = totals["decode_ms"] + float(last["decode_ms"])
        return last

    def _carry_run(self, carry: list[int], first: list, last0, final: bool, *, totals: dict | None = None, state=None):
        """After an engine run: carry draft, window and output totals and, at the request's last run, report the
        first run's reuse, the prompt-read time of all its runs, and the --request-lines summary once."""
        state = self if state is None else state
        last = state.last
        self._note_first_reused(first, last0, totals, base=last)
        fresh = isinstance(last, dict) and last is not last0
        already = bool(totals is not None and fresh and last is totals.get("carried_last"))
        if final:
            if fresh:
                self._merge_final(last, first, totals, state.read_ms, state.net_read, already_carried=already)
                first.clear()
            if already:
                if last.get("drafts_offered") is not None and last.get("drafts_accepted") is not None:
                    last["drafts_accepted"], last["drafts_offered"] = carry[0], carry[1]
                if last.get("windows") is not None:
                    last["windows"] = carry[2]
                carry[:] = [0, 0, 0]
            else:
                self._carry_drafts(carry, True, base=last)
            if totals is not None:
                totals["generated"] = 0
                totals["decode_ms"] = 0.0
                totals["carried_last"] = None
            if fresh and (totals is None or not totals.get("echoed")):
                if totals is not None:
                    totals["echoed"] = True
                self._echo_request(last, prompt_read=state.read_tokens, batch_stats=None if state is self else state)
        else:
            self._carry_drafts(carry, False, base=last)
            if totals is not None and fresh and not already:
                totals["generated"] += int(last.get("generated") or 0)
                totals["decode_ms"] += float(last.get("decode_ms") or 0.0)
                totals["carried_last"] = last

    BDONE_WAIT_S = 2.0   # a leaving consumer waits this long for its slot's BDONE (the request's draft counts)

    PASS_MIN = 2048   # a prompt read may give way until the reads that passed it, each at least this long, add up to its own
    WAIT_MIN = 256    # what a request that passes a waiting one counts at least (_count_passed)

    def _ask_left(self, held: dict, size: int, adapter: str | None) -> None:
        """Ask the engine what it holds of a prompt (LEFT). It answers between two chunks of a read; until then the prompt
        counts in full. Nothing waits for the answer (_note_left)."""
        if self.batch < 2 or size < self.PASS_MIN or (self.info or {}).get("left") != 1:
            return
        with self.slot_cv:
            self.__dict__.setdefault("held_tokens", {})[(held["gen"], held["handle"])] = None
        suffix = f" adapter={adapter}" if adapter else ""
        self._send(f"LEFT {held['handle']}{suffix}")

    def _held_of(self, held: dict) -> int:
        with self.slot_cv:
            return getattr(self, "held_tokens", {}).get((held["gen"], held["handle"])) or 0

    def _note_left(self, born: int, line: str) -> None:
        """`LEFT <handle> <tokens held>`, on the engine's reader thread: the prompt's place in the line, and what it need not
        wait for another prompt to read."""
        try:
            handle, count = (int(v) for v in line.split()[1:3])
        except ValueError:
            return
        with self.slot_cv:
            known = getattr(self, "held_tokens", {})
            if (born, handle) not in known:                 # its request is over
                return
            known[(born, handle)] = count
            for e in self.wait_lens:
                if e.key == (born, handle):
                    e.left = max(1, e.size - count)
            for f in getattr(self, "prefix_flights", ()):
                if (f.born, f.handle) == (born, handle):
                    f.available = max(f.available, count)
            self.slot_cv.notify_all()

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None, asked=None, priority: int = 0,
                      seated: bool = False, goes_on: bool = False):
        """Wait for the control lines, yielding None heartbeats; False when cancelled. `plen`: the tokens left to read, the
        whole prompt while the engine has not answered (`asked`, its key in held_tokens). `after_epoch`: this read gave way.
        A request goes before it when `passes` says so. One of its priority does until those that came after it add up to its
        own length (to PASS_MIN when its read gave way); then it is next of its priority. Longer ones of its priority wait for
        it, so long reads do not take turns. `seated`: the request has its slot already. `goes_on`: see `_free_slots`."""
        entry = ReadWaiter(plen, after_epoch is not None, asked, priority, seated, goes_on)

        def due(e) -> bool:         # enough has passed it, and nothing it may not pass goes before it (slot_cv held)
            if e.gave_way:
                return e.passed >= self.PASS_MIN and not any(o.priority < e.priority for o in self.wait_lens)
            return e.passed >= e.left and not self._behind_read(e.left, e.priority)

        def passed() -> bool:       # a request that goes first waits (slot_cv held)
            return any(e is not entry and (e.passes(entry.left, priority) or due(e)) for e in self.wait_lens)

        def gave_way() -> bool:     # a read this request may not pass waits (slot_cv held)
            return not entry.gave_way and self._behind_read(entry.left, priority)
        with self.slot_cv:
            self.waiting += 1
            if asked is not None:
                entry.left = max(1, plen - (getattr(self, "held_tokens", {}).get(asked) or 0))
            self.wait_lens.append(entry)
            if entry.gave_way:      # a shorter request may now pass the longer ones in the slot line
                self.slot_cv.notify_all()
        beat = time.monotonic()
        acquired = False
        try:
            while True:
                if not self.alive() and not getattr(self, "starting", False):
                    # engine gone and not restarting: end now rather than wait for lines nobody will answer
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or not passed()
                if turn and self.ctl.acquire(timeout=0.5):
                    # a more urgent or much shorter request goes first:
                    # a decoder asking again waits for no long read of its own priority
                    with self.slot_cv:
                        behind = not due(entry) and (passed() or gave_way())
                    if self.alive() and not getattr(self, "starting", False) and not behind:
                        acquired = True
                        break
                    self.ctl.release()                  # died or restarting while acquiring, or another goes first
                    turn = False
                if not turn:
                    with self.slot_cv:
                        self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # heartbeat every 10 s
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                self.waiting = max(0, self.waiting - 1)
                at = next((i for i, e in enumerate(self.wait_lens) if e is entry), len(self.wait_lens))
                del self.wait_lens[at:at + 1]
                if acquired:
                    if not entry.gave_way:              # (one that goes on was counted when it began)
                        self._count_passed(entry.left, priority, self.wait_lens[:at])
                    self.admitting = getattr(self, "admitting", 0) + 1
                    self.ctl_epoch += 1
                    self.ctl_priority = priority
                self.slot_cv.notify_all()           # requests held back by this one look again, also when it left
        return True

    def _count_passed(self, tokens: int, priority: int, before: list) -> None:
        """A request of `tokens` takes the control lines and passes those of `before` that have its `priority` and are twice as
        long (slot_cv held). It counts for the one that would go first of them, so for none that waits for a read that gave way:
        counted for all, a few short ones would make every long one next."""
        passed = [e for e in before if e.priority == priority and tokens * 2 <= e.left
                  and (e.gave_way or not self._behind_read(e.left, priority))]
        if passed:
            least = min(e.left for e in passed)
            next(e for e in passed if e.left < least * 2).passed += max(tokens, self.WAIT_MIN)

    def _release_control(self):
        with self.slot_cv:
            self.admitting = max(0, getattr(self, "admitting", 0) - 1)
            self.ctl_priority = None
            self.slot_cv.notify_all()
        self.ctl.release()

    SOLO_AGAIN_MAX = 2      # times a request alone in a slot returns to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... and only with this many tokens still allowed

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """Whether a request alone in a slot should go back to the solo path (needs INFO slot_cache=1; never on a
        continuous engine, whose lone slot runs the solo window where it is)."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or (self.info or {}).get("continuous") or
                ((self.info or {}).get("slot0_solo") and not (self.info or {}).get("solo_any_slot"))):
            return False
        with self.slot_cv:
            return (sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0
                    and getattr(self, "prefix_waiting", 0) == 0
                    and getattr(self, "prompt_waiting", 0) == 0
                    and getattr(self, "admitting", 0) == 0 and len(self.admission) == 0
                    and not getattr(self.admission, "room", None))

    def _behind_read(self, plen: int, priority: int = 0, replying: bool = False) -> bool:
        """Whether a prompt of this length waits for a read that gave way, or for a more urgent request that holds the control
        lines or waits for them. A request already `replying` does not wait for more urgent ones. Caller holds slot_cv."""
        if any(e.priority == priority and e.gave_way and e.left < plen * 2 for e in self.wait_lens):
            return True
        holder = getattr(self, "ctl_priority", None)
        return not replying and ((holder is not None and holder < priority) or any(e.priority < priority for e in self.wait_lens))

    def _unread(self, plen: int) -> int:
        """What the read of `plen` tokens under way still has to go, by its last progress line (a resumed one's own, not the
        furthest its client saw): a waiting prompt is weighed against that, not against what is already read."""
        at = self.progress
        return max(1, min(plen, at[1] - at[0])) if at else plen

    def _ends_soon(self, plen: int) -> bool:
        """Whether the read of `plen` tokens under way is past its half with at most two PASS_MIN to go: it gives way a
        chunk after it is asked, and would then wait with next to nothing left."""
        at = self.progress
        return at is not None and 0 <= at[1] - at[0] <= min(2 * self.PASS_MIN, plen // 2)

    def _slots_for(self, priority: int) -> list[int]:
        """The slots a request of `priority` may take: all below 0, else all but the last `priority_slots`."""
        held = held_slots(self.priority_slots, len(self.slot_order))
        return self.slot_order if priority < 0 or not held else self.slot_order[:-held]

    def _between_passes(self, priority: int, goes_on: bool = False) -> set[int]:
        """The slots a new request of `priority` may not take because a reply there waits for its next pass. Empty for a
        request that `goes_on`: it is such a reply itself. Caller holds slot_cv."""
        return set() if goes_on else self.admission.kept_slots(priority, self.gen)

    def _free_slots(self, priority: int, goes_on: bool = False) -> list[int]:
        """The free slots a request of `priority` may take (caller holds slot_cv)."""
        kept = self._between_passes(priority, goes_on)
        return [b for b in self._slots_for(priority) if not self.slot_busy[b] and b not in kept]

    @contextmanager
    def reply_place(self, stamps: dict, priority: int):
        """The engine passes of one reply; each pass gets `stamps`. Between two passes a new request may take
        the slot only if it is more urgent, and the next pass goes before new requests of the same priority."""
        reply = stamps["reply"] = Reply(priority)
        with self.slot_cv:
            self.admission.replies.append(reply)
        try:
            yield
        finally:
            with self.slot_cv:
                self.admission.replies.remove(reply)
            self._release_prompt(reply)

    def _shorter_waiting(self, plen: int, room: int | None = None, free: int = 1, priority: int = 0) -> int:
        """The tokens of the waiting read this one gives way to, else 0: a more urgent read of any length, or one of the same
        priority with at most half this length that fits `room` (None: no limit yet). `free` slots must be free: one for that
        read, and one for this read if it has none. A more urgent read that holds its slot needs one less."""
        def idle(p: int, goes_on: bool = False) -> int:
            return len(self._free_slots(p, goes_on))

        with self.slot_cv:
            def worth(e) -> bool:
                if free > 1 and not idle(priority):
                    return False
                if e.priority < priority:
                    return idle(e.priority, e.goes_on) >= free - e.seated
                return (e.passes(plen, priority) and idle(priority, e.goes_on) >= free
                        and (room is None or max(e.left, self.PASS_MIN) <= room))
            first = min((e for e in self.wait_lens if worth(e)), key=lambda e: (e.priority, e.left), default=None)
            return first.left if first else 0

    def _hold(self, slot: int, count: int, *, cancelled: bool = False) -> None:
        """`slot` now holds `count` tokens (the epoch moves: what a prompt's held prefix said of it is stale)."""
        with self.slot_cv:
            self.slot_held[slot] = max(0, int(count))
            self.slot_epoch[slot] += 1
            sc = getattr(self, "slot_cancelled", None)
            if sc is not None and slot < len(sc):
                sc[slot] = bool(cancelled)
            self.slot_cv.notify_all()

    def _solo_kept(self, slot, run_size: int, gen: list[int], *, cancelled: bool = False) -> None:
        """A solo run in `slot` ended: the engine keeps its prompt (`run_size` tokens) and every token it fed (all but
        the last) there."""
        if slot is None:
            return
        self._hold(slot, run_size + len(gen) - 1 if gen else 0, cancelled=cancelled)
        self.slot_used[slot] = time.time()

    def _hold_prompt(self, ids, embeddings, expected_gen=None):
        """Hand the engine the prompt once: its text to tokenize, or its ids (a picture's request, a continued one).
        The engine answers at once, whatever it is doing. Returns (handle, tokens, owning generation)."""
        if isinstance(ids, PromptText):
            payload = f"PROMPT {ids.nbytes}{ids.header_words()}\n{ids.text}"
        else:
            cached = getattr(ids, "geni_str", None)
            id_text = cached if isinstance(cached, str) else ",".join(str(int(t)) for t in ids)
            payload = "PROMPTI" + (" img" if embeddings else "") + " " + id_text + "\n"
        line, born = self._prompt_exchange(payload, expected_gen=expected_gen)
        f = line.split()
        if f[1:2] == ["ERR"]:
            err = line[len("PROMPT ERR "):].strip()
            raise request_err(err, ids.explain(err) if isinstance(ids, PromptText) else None)
        try:
            return int(f[1]), int(f[2]), born
        except (IndexError, ValueError):
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None

    def _prompt_exchange(self, payload, expected_gen=None):
        """One input-thread command and its reply, independent of the model's control lines."""
        with self.prompt_lock:                  # the answers come in the order the prompts were sent
            try:
                proc, wlock = self.proc, self._wlock()
                with wlock:
                    q, gen = self.prompt_q, self.gen
                    if proc is not self.proc or getattr(self, "starting", False) or \
                            (expected_gen is not None and gen != expected_gen):
                        raise EngineDied("the engine restarted before this request's prompt was sent")
                    proc.stdin.write(payload)
                    proc.stdin.flush()
            except (OSError, ValueError, AttributeError):
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            silence = float(self.silence_s or 0)
            end = time.monotonic() + silence if silence else float("inf")
            while True:
                try:
                    line = q.get(timeout=max(0.0, min(1.0, end - time.monotonic())))
                    break
                except queue.Empty:
                    if self.gen != gen or not self.alive():
                        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
                    if time.monotonic() >= end:
                        raise self._batch_timeout(proc, "the engine did not answer the held prompt") from None
        if line is None or self.gen != gen:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        return line, gen

    def _meet(self, handle: int, born: int, adapter: str = "") -> tuple[list[int], set[int]]:
        """The tokens each slot covers and the slots whose latest turn this prompt keeps. The caller holds the
        control lines. The engine's counts of what each idle slot holds also correct ours."""
        self._send(f"PMATCH {handle} adapter={adapter}" if adapter else f"PMATCH {handle}")
        line = self._drain_control("PMATCH", born=born)
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        if line.startswith("ERR"):
            raise request_err(line[4:].strip())
        meet = [0] * self.batch
        turns = set()
        try:
            for b, w in enumerate(line.split()[2:self.batch + 2]):
                if w.endswith(":turn"):
                    turns.add(b)
                    w = w.removesuffix(":turn")
                match, held = (int(v) for v in w.split(":"))
                meet[b] = match
                if not self.slot_busy[b]:
                    self.slot_held[b] = held
        except ValueError:
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None
        return meet, turns

    def queue_depth(self) -> int:
        """Requests waiting for the engine or a free slot."""
        with self.slot_cv:
            return (self.waiting + getattr(self, "prefix_waiting", 0) + getattr(self, "prompt_waiting", 0)
                    + len(self.admission))

    def pick_slot(self, meet: list[int], size: int, session: str | None = None, pin_session: bool = False,
                  turns=(), prefer: int | None = None, priority: int = 0, goes_on: bool = False) -> int | None:
        """A free slot for a prompt of `size` tokens (caller holds slot_cv; `meet`: the tokens of it each slot's idle
        conversation covers, as the engine matched them): one of this session's own slots whose conversation this
        prompt continues first (the longest held prefix - a conversation stays where its K/V sits), then an unowned
        slot (the longest held prefix, else an empty one, then the least recently used), then a free empty slot before
        displacing an idle conversation of our own. A parallel agent can reclaim a shorter spare conversation
        from an older, entirely idle session first. With all slots idle and owned, a new session can take an older
        conversation of comparable size instead of replacing a newer one for a short shared start.
        A sessionless request can reclaim an older, entirely idle session's slot holding under `SHARED_HEAD_MIN` tokens
        rather than evicting a much larger unowned conversation.
        None when none is free.
        With `pin_session` (per-request `x-session-conversations: 1`), the session stays on its own slot: waits if
        that slot is busy and reuses it on a new conversation rather than taking an unowned slot.
        A session may also continue its own latest turn checkpoint when the client omits the reply's thinking.
        A shared system prompt alone does not continue a conversation.
        A shared start does not take the slot of a conversation more than twice as long while a slot the
        prompt may take (the session's own included) is empty, or holds next to nothing else and costs far
        less to take.
        `prefer` (see `slot_hint`): the slot this request's last pass ended in. Where no free slot holds a start of the
        prompt, it is taken instead of the least recently used one (that would wipe another conversation), when it covers
        some of the prompt and is this session's or unowned.
        Only the slots a request of `priority` may take count. One below 0 takes a free slot kept for it, unless its last
        pass ended in another or its session is pinned to another. `goes_on`: see `_free_slots`.
        Read-only: `claim_slot` records the choice."""
        if pin_session and session is not None:
            kept = self._between_passes(priority, goes_on)
            if any((self.slot_busy[b] or b in kept) and self.slot_owner.get(b) == session for b in self.slot_order):
                return None
        order = self._slots_for(priority)
        free = self._free_slots(priority, goes_on)
        if not free:
            return None
        if priority < 0:
            shared = self._slots_for(0)
            kept = [b for b in free if b not in shared]
            pinned = pin_session and session is not None and any(self.slot_owner.get(b) == session for b in free)
            if kept and not pinned and (prefer is None or prefer in kept):
                free = kept

        cancelled = getattr(self, "slot_cancelled", None)

        def is_cancelled(b):
            return bool(cancelled and b < len(cancelled) and cancelled[b])

        def held_prefix(b):
            m = meet[b]
            # Rank an unowned turn for a sessionless chat before choosing the best slot.
            own_turn = b in turns and self.slot_owner.get(b) == session
            return m if 0 < m < size and (m >= self.slot_held[b] or own_turn) else 0

        def shared_head(b):
            # a start the prompt shares with a slot's idle conversation without continuing all of it (a system prompt
            # both start with, or a cancelled turn's checkpoint after the client drops the aborted reply)
            m = meet[b]
            return m if 0 < m < size and (m >= SHARED_HEAD_MIN or is_cancelled(b)) else 0

        def best(pool: list[int]) -> int:
            top = max(pool, key=held_prefix)
            if held_prefix(top) > 0:
                return top
            head = max(pool, key=lambda b: (shared_head(b), is_cancelled(b), -self.slot_used[b]))
            if shared_head(head) > 0:
                return head
            if prefer in pool and 0 < meet[prefer] and self.slot_owner.get(prefer) in (None, session):
                return prefer
            return min(pool, key=lambda b: (self.slot_held[b] > 0, self.slot_used[b]))

        def place(pool: list[int], own=(), new_session: bool = False) -> int:
            # a shared start is not worth a conversation more than twice as long, which would be read again when it goes on
            # (a slot whose latest turn the prompt continues, or where this request's last pass ended, stays its choice
            # unless another session owns it)
            top = best(pool)
            own_turn = (top == prefer or top in turns) and self.slot_owner.get(top) in (None, session)
            head = 0 if own_turn or held_prefix(top) > 0 or is_cancelled(top) else shared_head(top)
            if not 0 < head * 2 < self.slot_held[top]:
                return top
            pool = [*pool, *own]
            empty = [b for b in pool if self.slot_held[b] == 0]
            if empty:
                return min(empty, key=lambda b: self.slot_used[b])

            def cost(b):   # tokens to read again: the slot's own beyond the shared start, and the start this slot lacks
                return self.slot_held[b] + head - 2 * shared_head(b)
            # else one with next to nothing of its own: short chats may take turns in it, and part once they have grown
            low = min((b for b in pool if b == top or self.slot_held[b] - shared_head(b) < SHARED_HEAD_MIN),
                      key=lambda b: (cost(b), self.slot_used[b]))
            if cost(low) * 8 < cost(top):
                return low
            if new_session and head * 2 < size and top not in turns and top != prefer:
                # A short shared start can make successive new sessions replace one another while older
                # sessions keep their slots. The shared start bounds how much more history may be displaced.
                owner = self.slot_owner[top]
                older = (b for b in pool if self.slot_owner[b] != owner and self.slot_used[b] < self.slot_used[top]
                         and self.slot_held[b] <= self.slot_held[top] + head)
                return min(older, key=lambda b: self.slot_used[b], default=top)
            return top

        mine = [b for b in free if session is not None and self.slot_owner.get(b) == session]
        unowned = [b for b in free if b not in self.slot_owner]   # slot_owner is keyed by slot
        if mine:
            top = best(mine)
            # the hint only stands in for the least recently used slot: an unowned slot holding a start of the prompt
            # ranks above it, as it ranks above that slot
            hinted = top == prefer and meet[top] > 0 and not any(held_prefix(b) or shared_head(b) for b in unowned)
            if pin_session or held_prefix(top) > 0 or (is_cancelled(top) and shared_head(top) > 0) or self.slot_held[top] == 0 \
                    or hinted:
                return top
        if unowned:
            top = place(unowned, mine)
            if (session is None and self.slot_held[top] >= SHARED_HEAD_MIN
                    and top != prefer and top not in turns and not is_cancelled(top)):
                head = meet[top]
                protected = {self.slot_owner.get(b) for b in self.slot_order
                             if self.slot_busy[b] or self.slot_used[b] >= self.slot_used[top]}
                tiny = (b for b in free if b in self.slot_owner and self.slot_owner[b] not in protected
                        and self.slot_held[b] < SHARED_HEAD_MIN
                        and (self.slot_held[b] + head) * 8 < self.slot_held[top] - head)
                return min(tiny, key=lambda b: (self.slot_held[b], self.slot_used[b]), default=top)
            return top
        if mine:
            # An idle slot holding no tokens has no conversation to protect.
            empty = [b for b in free if self.slot_held[b] == 0]
            if empty:
                return min(empty, key=lambda b: (self.slot_owner.get(b) != session, self.slot_used[b]))
            # A subagent need not displace its parent for a short common prefix. Protect the last
            # slot of every other session and all slots of sessions still running or more recent.
            if any(self.slot_busy[b] and self.slot_owner.get(b) == session for b in self.slot_order):
                top = place(mine)
                head = shared_head(top)
                if head * 2 < min(size, self.slot_held[top]):
                    protected = {self.slot_owner.get(b) for b in self.slot_order
                                 if self.slot_busy[b] or self.slot_used[b] >= self.slot_used[top]}
                    spare = {}
                    for b in free:
                        owner = self.slot_owner[b]
                        if owner not in protected:
                            spare.setdefault(owner, []).append(b)
                    candidates = [b for group in spare.values() if len(group) > 1 for b in group
                                  if self.slot_held[b] + head < self.slot_held[top]]
                    if candidates:
                        return min(candidates, key=lambda b: self.slot_used[b])
        new_session = session is not None and not mine and not any(self.slot_busy[b] for b in order)
        return place(mine or free, new_session=new_session)

    def stamp_slot(self, stamps, slot: int) -> None:
        """A request's pass ended in `slot` (which `_hold` just updated): the next pass finds its conversation there.
        `stamps` is the request's own dict, so no other request reads it."""
        if stamps is not None:
            stamps["last_slot"] = (slot, self.gen, self.slot_epoch[slot])

    def slot_hint(self, stamps) -> int | None:
        """The slot a request's last pass ended in, if nobody has used it since: same engine generation, the epoch the
        pass left, not busy (caller holds slot_cv).  None otherwise."""
        h = stamps.get("last_slot") if stamps is not None else None
        if h is None or h[1] != self.gen:
            return None
        b = h[0]
        if not 0 <= b < min(len(self.slot_epoch), len(self.slot_busy)) or self.slot_epoch[b] != h[2] or self.slot_busy[b]:
            return None
        return b

    def slot_choice_note(self, slot: int, meet: list[int], size: int, session: str | None = None,
                         turns=(), priority: int = 0) -> str | None:
        """Why a prompt of `size` tokens went to `slot` while another slot of this session (or one no session owns) holds
        a longer start of it (at least SHARED_HEAD_MIN tokens), else None. Moving off that slot reads the start again unless the engine can copy it
        from there, so the server log says which rule moved it."""
        if not meet:
            return None
        eligible = [b for b in range(len(meet)) if self.slot_owner.get(b) in (None, session)]
        if not eligible:
            return None
        best = max(eligible, key=lambda b: meet[b])
        m = meet[best]
        if best == slot or m < SHARED_HEAD_MIN or m <= meet[slot]:
            return None
        held = self.slot_held[best]
        if self.slot_busy[best]:
            why = "it is busy"
        elif best not in self._slots_for(priority):
            why = "it is kept for requests with a priority below 0"
        elif best in self._between_passes(priority):
            why = "the reply that ran in it goes on"
        elif slot not in self._slots_for(0) and best in self._slots_for(0):
            why = "a free slot kept for requests with a priority below 0 ranks first"
        elif m < held and best not in turns:
            why = f"the prompt parts from it at token {m} of {held} and no turn checkpoint of it ends there"
        else:
            why = "a slot that holds less of it ranks first"
        return (f"slot {slot} takes a prompt of {size} tokens (holds {meet[slot]} of it); slot {best} holds {m} of "
                f"them ({held} held) but is not continued: {why}")

    def note_slot_choice(self, slot: int, meet: list[int], size: int, session: str | None = None, turns=(),
                         priority: int = 0) -> None:
        line = self.slot_choice_note(slot, meet, size, session, turns, priority)
        if line is not None:
            print(f"[server] {line}", flush=True)

    def claim_slot(self, slot: int, session: str | None) -> None:
        """Bind `slot` to `session` (caller holds slot_cv), dropping whoever held it: one slot, one owner.  A session
        keeps every slot it took: its agents' conversations may run in several at once."""
        self.slot_thread[slot] = threading.get_ident()
        if session is None:
            self.slot_owner.pop(slot, None)
            return
        self.slot_owner[slot] = session

    def slot_view(self) -> list[dict]:
        """Per batch slot: the thread whose request runs in it (None when idle) and the tokens it holds for the
        next turn."""
        if not self.batch:
            return []
        with self.slot_cv:
            return [{"owner": self.slot_thread[b] if self.slot_busy[b] else None, "held": self.slot_held[b]}
                    for b in range(self.batch)]
