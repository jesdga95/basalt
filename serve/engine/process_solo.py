"""A single run: one request on the engine's request line."""
from __future__ import annotations

from collections import deque
import queue
import re
import threading
import time

from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine.errors import EngineDied, EngineError
from serve.engine.media_file import MEDIA_NEEDED, MediaFile
from serve.prompt import PromptText
from serve.engine.process_control import ProgressDeadline, _WAKE, _attach_wake
from serve.engine.process_lines import request_err

_BURST_MAX = 64


class EngineSolo:
    """ProcessEngine's single-request generation."""

    def _burst_state(self):
        state = getattr(self, "_burst_local", None)
        if state is None:
            state = threading.local()
            self._burst_local = state
        return state

    def has_buffered_token(self) -> bool:
        """True when at least one more token from the current engine burst is already queued."""
        return bool(getattr(self._burst_state(), "more", False))

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                 pin_session=False, stamps=None):
        """Yield token ids, and None as a 10 s heartbeat while the engine is quiet. An early-leaving consumer or
        `cancel` makes the engine STOP. `stop_soon` (an Event), once set, makes it STOP too, but the tokens of the
        windows already under way still come and the generator ends at the DONE: the engine holds exactly the prompt
        and every token yielded but the last, so a next request that extends them reads only its new tokens.
        `stamps` (a dict): the request's `admitted` time (time.time()) is set in it when the engine first starts reading
        its prompt, and taken back should the KV pool send it back to wait; a later pass keeps the first one."""
        self.net_read = None
        if isinstance(embeddings, MediaFile):
            if getattr(self, "info", {}).get("engine") in ("glimmer-tp2", "sfnx"):
                yield from self._generate_once(ids, max_new, sampling, cancel, embeddings.sve_path(), session,
                                               stop_soon, pin_session, stamps)
                return
            yield from self._generate_media(ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session,
                                            stamps)
            return
        fallback = getattr(embeddings, "legacy_path", None)
        if fallback is None:
            yield from self._generate_once(ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session,
                                           stamps)
            return
        emitted = False
        try:
            for token in self._generate_once(ids, max_new, sampling, cancel, embeddings, session, stop_soon,
                                             pin_session, stamps):
                emitted |= token is not None
                yield token
        except EngineError as e:
            if emitted or str(e) != "media cache miss":
                raise
            if not cancel.is_set():
                yield from self._generate_once(ids, max_new, sampling, cancel, fallback(), session, stop_soon,
                                               pin_session, stamps)

    def _generate_media(self, ids, max_new, sampling, cancel, media: MediaFile, session, stop_soon, pin_session, stamps):
        """A request with pictures or videos. Those the engine has read before go by name; when it has to read one again
        (its conversation is gone) it says so, and the request is sent again with their rows. That can happen after the
        first token, when the request moved from the solo run to a slot: it goes on after the tokens it has."""
        if isinstance(ids, PromptText):
            ids, max_new = ids.resolve(int(max_new), self.max_context)
        started = False
        while True:
            out = []
            try:
                for token in self._generate_once(ids, max_new, sampling, cancel, media, session, stop_soon, pin_session,
                                                 stamps):
                    if token is not None:
                        out.append(token)
                        if not started:
                            started = True
                            media.read()
                    yield token
                return
            except EngineError as e:
                if not started and str(e) == "bad embeddings file":
                    version = self.info.get("engine")
                    if re.fullmatch(r"0\.(?:[0-9]|10)\.[0-9]+", str(version)):
                        raise EngineError(f"{e}: engine {version} rejected the named media file (SVI1, added in 0.11.0). "
                                          "Use the engine binary and server from the same release.") from e
                if not str(e).startswith(MEDIA_NEEDED):
                    raise
                if cancel.is_set():
                    return
                if not media.supply(str(e)):
                    raise
            if out:
                if sampling and sampling.get(GRAMMAR_KEY) and not sampling.get(GPROMPT_KEY):
                    sampling = {**sampling, GPROMPT_KEY: len(ids)}     # where the prompt ends and the reply starts
                ids, max_new = [*ids, *out], int(max_new) - len(out)
                if max_new < 1:
                    return

    def _generate_once(self, ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session, stamps=None):
        run = self._run
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        text = ids if isinstance(ids, PromptText) else None
        if text is not None and (embeddings or not self.info.get("text_prompt")):
            ids, max_new = text.resolve(int(max_new), self.max_context)    # this engine takes ids
            text = None
        if getattr(self, "batch", 0):
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings, session, stop_soon,
                                             pin_session=pin_session, stamps=stamps)
            return
        self._start_read()
        if text is not None:
            clip = " clip=1" if text.clip else ""
            payload = (f"GENT {int(max_new)}{self.sampling_keys(sampling or {})}{clip} "
                       f"{text.nbytes}{text.header_words()}\n{text.text}")
        else:
            head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else \
                f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}"
            cached = getattr(ids, "geni_str", None)
            id_text = cached if isinstance(cached, str) else ",".join(str(int(t)) for t in ids)
            payload = f"{head} {id_text}\n"
        # A generator can be resumed or closed after restart. Keep both directions on its original child.
        proc, wlock, lines = run.proc, run.wlock, run.lines
        try:
            with wlock:
                proc.stdin.write(payload)
                proc.stdin.flush()
        except (OSError, ValueError, AttributeError):    # the pipe is gone: the engine died
            raise self._died() from None
        if stamps is not None:                            # the engine reads the prompt from here on
            stamps.setdefault("admitted", time.time())
        done = False
        clock = ProgressDeadline(self.silence_s, len(ids))
        beat = time.monotonic()
        soft_sent = False
        lp = None                                         # the P line of the next T line (logprobs)
        pending_lines: deque = deque()                    # non-T/P lines popped during a burst drain
        ready_tokens: deque = deque()                     # immediately queued T tokens (with paired P)
        burst_state = self._burst_state()
        burst_state.more = False
        detach_cancel = _attach_wake(cancel, lines)
        detach_stop = _attach_wake(stop_soon, lines)
        try:
            while True:
                if self._run is not run:
                    done = True
                    raise EngineDied("the engine restarted during the request")
                if not soft_sent and stop_soon is not None and stop_soon.is_set():
                    if not self.can_stop:
                        return                            # an engine that cannot stop early: STOP and drain below
                    try:
                        with wlock:
                            proc.stdin.write("STOP\n")
                            proc.stdin.flush()
                    except (OSError, ValueError, AttributeError):
                        pass
                    soft_sent = True
                if cancel.is_set():
                    return
                if ready_tokens:
                    tok = ready_tokens.popleft()
                    burst_state.more = bool(ready_tokens)
                    yield tok
                    continue
                burst_state.more = False
                wait = 10.0
                if clock.allow > 0:
                    wait = min(wait, clock.deadline() - time.monotonic())
                    if wait <= 0:
                        done = True                       # nothing is listening: no STOP, no drain
                        raise self._silent(f"the engine said nothing for "
                                           f"{time.monotonic() - clock.progress_at:.0f} s during "
                                           "the request", run)
                if pending_lines:
                    line = pending_lines.popleft()
                else:
                    try:
                        line = lines.get(timeout=min(wait, 0.5))     # polls plain Event; WakeEvent wakes at once
                    except queue.Empty:
                        if cancel.is_set():
                            return
                        if clock.expired(time.monotonic()):
                            continue                          # enforce the expired deadline before another heartbeat
                        if time.monotonic() - beat >= 10.0:
                            beat = time.monotonic()
                            yield None                        # 10 s heartbeat
                        continue
                if line is _WAKE:
                    continue
                if line is None:
                    done = True
                    raise self._died()
                beat = time.monotonic()                   # transport liveness for the heartbeat
                if line.startswith("P "):
                    lp = logprob_line(line.split()[1:])
                    continue
                if line.startswith("T "):
                    if self.progress is not None:
                        self._end_read()
                    clock.token()
                    if cancel.is_set():
                        return
                    first_tok = logprob_token(int(line[2:]), lp)
                    lp = None
                    # Drain immediately queued P/T lines without blocking so bursts coalesce cleanly.
                    drained_n = 0
                    while not cancel.is_set() and drained_n < _BURST_MAX:
                        try:
                            nxt = lines.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is _WAKE:
                            continue
                        if nxt is None:
                            pending_lines.append(nxt)
                            break
                        if nxt.startswith("P "):
                            lp = logprob_line(nxt.split()[1:])
                        elif nxt.startswith("T "):
                            clock.token()
                            ready_tokens.append(logprob_token(int(nxt[2:]), lp))
                            lp = None
                            drained_n += 1
                        else:
                            pending_lines.append(nxt)
                            break
                    burst_state.more = bool(ready_tokens)
                    yield first_tok
                elif line.startswith("PT ") and text is not None:   # the engine tokenized the text
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].lstrip("-").isdigit():
                        text.set_counted(int(f[1]), int(f[2]), self.max_context)
                        clock.pt(int(f[1]), int(f[2]))
                    yield None
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self._note_read(f)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        clock.pp(f[1], self.prefill_tok_s_mean or 0.0)
                    if cancel.is_set():
                        return
                    yield None                            # PP lines reset the 10 s wait, so heartbeat here
                elif line.startswith("PL "):              # live progress inside a chunk: only the display moves
                    self._note_live(line)
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        clock.live(f[1], f[2])
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("RESUME "):          # reused tokens: the first chunk starts after them
                    self._note_resume(line)
                    try:
                        clock.resume(int(line.split()[1]))
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    err = line[4:].strip()
                    raise request_err(err, text.explain(err) if text is not None else None)
        finally:
            burst_state.more = False
            self._end_read()
            detach_cancel()
            detach_stop()
            if not done and self._run is run:             # consumer left early: STOP and drain to DONE
                if self.can_stop:
                    try:
                        with wlock:
                            proc.stdin.write("STOP\n")
                            proc.stdin.flush()
                    except (OSError, ValueError, AttributeError):
                        pass
                # never wait untimed: this holds the request FIFO. With STOP the whole drain gets the current
                # allowance; without it the engine runs to max_new, so each line only has to come in time.
                drain_allow = clock.allow
                heard = time.monotonic()
                while True:
                    left = drain_allow - (time.monotonic() - heard) if drain_allow > 0 else None
                    if pending_lines:
                        line = pending_lines.popleft()
                    else:
                        try:
                            if left is not None and left <= 0:
                                raise queue.Empty
                            line = lines.get(timeout=left)
                        except queue.Empty:
                            raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                               f"within {drain_allow:.0f} s", run) from None
                    if line is _WAKE:
                        continue
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()
