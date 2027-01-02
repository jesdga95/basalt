"""Service: the engine behind a lock, with request bookkeeping and the metrics the stats page reads."""
from __future__ import annotations

import collections
import contextlib
import inspect
import threading
import time
from pathlib import Path
from typing import Iterator

from serve.engine.errors import EngineDied, EngineError, EngineSilent, KvRoomRefused
from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
from serve.frontend import Event, OutputParser, ends_in_a_quote, forced_call
from serve.prompt import CLIP_KEY, CTX_SLACK, REPLY_KEY, PromptText
from serve.markup import TOOL_RETRY_MIN_ROOM, ToolMarkupHold, dead_markup_tail, markup_names, tool_retry_note
from serve.util.text import IM_END, Detokenizer, StopMatcher, stop_strings
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, Channels as LogprobChannels, entry as logprob_entry
from serve.service_core import (KEEPALIVE_S, KV_GROW_ERR, QUOTE_CONTINUE_MAX, RATE_SAMPLES, ServiceCore, WRAP_SOFT_MAX,
                                pass_effective)
from serve.service_load import ServiceLoad
from serve.service_status import ServiceStatus
from serve.service_prompt import ServicePrompt, continued_reply
from serve.service_raw import ServiceRaw
from serve.service_sleep import ServiceSleep
from serve.service_stream import ServiceStream
from serve.service_think import (LOOP_CHECK_EVERY, ServiceThink, ThinkWatch, at_text_boundary,
                                 can_close_thinking, phase_sampling, reasoning_repeat_coverage)
from serve.service_turn import ServiceTurn
from serve.service_finish import ServiceFinish


# the parser's states while no block, or message, of the reply is open yet: thinking may still come first.
# "content" is one of them for a dialect that stays there until the model opens thinking.
UNOPENED = ("between", "content", "header")


def still_thinking(state: str, thinking: bool, thinking_n: int, answered: bool) -> bool:
    """Whether a thinking reply is still in its thinking. After thinking has been written, "content" is the answer."""
    if state == "reasoning":
        return True
    if not (thinking and not answered and state in UNOPENED):
        return False
    return state != "content" or not thinking_n


# diagnostics, off unless the server flag sets them
DEBUG = False            # --debug: one line per request plus the raw model text


class Service(ServiceLoad, ServiceStatus, ServicePrompt, ServiceRaw, ServiceStream, ServiceTurn, ServiceFinish,
              ServiceThink, ServiceSleep, ServiceCore):
    def share_model_state(self, primary: Service) -> None:
        """Share request bookkeeping across replicas of one model."""
        self.pool_gpu = self.gpu_index
        primary.pool_gpu = primary.gpu_index
        self.accounting = primary
        self.status_lock = primary.status_lock
        self.history = primary.history
        self.monitor = primary.monitor
        self.request_ctx = primary.request_ctx

    def _stream_tool_args_enabled(self, sampling) -> bool:
        value = (sampling or {}).get("stream_tool_args")
        if value is not None and not isinstance(value, bool):
            with self.status_lock:
                if not getattr(self, "_stream_tool_args_warning_emitted", False):
                    print(f"[server] warning: stream_tool_args must be a boolean, got {value!r}; "
                          "using buffered tool arguments", flush=True)
                    self._stream_tool_args_warning_emitted = True
        return value is True

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None, session=None,
            live=None, stream_tools: bool = True, pin_session: bool = False, on_taken=None) -> Iterator[tuple[str, object]]:
        """Yield ("event", Event) as text arrives, ("ping", None) as heartbeat, then ("done", {...}).
        `force`: the opening of the call the reply must make (see prepare). `live` (serve.live.LiveRequest): the state
        this updates, and the answer-now signal that closes the thinking at its next clean point. A request with
        logprobs also gets ("logprobs", (channel, entry, index)) for each generated token ahead of the events of its
        text: channel "reasoning", "content" or "tool" (call `index`'s tokens), entry in OpenAI's shape
        (serve/api/logprobs.py). `on_taken` (a call, or None): run on the engine's first token, the moment it has
        the prompt and answers it. A progress line or a heartbeat is no evidence of that — the engine's PT line
        comes before it asks the KV pool for room — so a request that ends before a token never runs it."""
        if live is not None:
            live.thinking = bool(thinking)
        spec = (sampling or {}).get(GRAMMAR_KEY)
        if not thinking and self.grammar_engine and (self.dialect.thinks_in_blocks or (
                (self.dialect.grammar_bans_thinking or (force and self.dialect.closes_message_for_call))
                and isinstance(spec, dict))):
            # the grammar guard lets a reply think only when the request does: it holds the reply from its first token
            # and never opens a thinking block. A reply of blocks without a grammar gets the one that only forbids
            # thinking
            sampling = {**(sampling or {}), GRAMMAR_KEY: dict(
                spec if isinstance(spec, dict) else {"kind": "text", "calls": bool(tools)}, think=False)}
        budget = self.reasoning_budget(sampling) if thinking else None
        budget_asked = budget           # the request's own budget, before the answer room
        budget_req = sampling
        budget_ready = False
        sampling = self.with_defaults(sampling)
        stream_tool_args = (self._stream_tool_args_enabled(sampling) and stream_tools
                            and bool((sampling or {}).get("stream")))
        # A request that runs its thinking at its own temperature needs the tag that ends it: the engine reads the
        # reply's picks, so the serve sends the token id, or the ordinary tokens that spell it. Apply the model and
        # launch defaults first so they get the same IDs as an explicit request.
        if thinking and sampling is not None and sampling.get("thinking_temperature") is not None:
            sampling = dict(sampling)
            if sampling.get("think_close") is None:
                sampling["think_close"] = self.think_close_id()
            if sampling.get("think_close_seq") is None:
                seq = self.think_close_seq()
                if 1 < len(seq) <= 4:
                    sampling["think_close_seq"] = ",".join(str(i) for i in seq)
        parser = self.dialect.parser_for_prompt(ids, self.tok, thinking, tools, stream_tools=stream_tools, grammar=spec)
        self.dialect.configure_streaming(parser, stream_tool_args=stream_tool_args)
        if force and hasattr(parser, "set_forced_opening"):
            parser.set_forced_opening(force)
        parallel = (sampling or {}).get("parallel_tool_calls") is not False
        if parallel and isinstance(spec, dict) and spec.get("parallel") is False:
            parallel = False
        self.dialect.configure_tool_calls(parser, force, parallel=parallel)
        declared = [t.get("name") for t in tools or [] if t.get("name")]
        # The answer's text from a call opener at the start of a line is held until the reply shows whether it was a
        # call, so a reply that ends in call markup the parser did not read can be written again (once) in its place.
        hold = ToolMarkupHold(armed=bool(declared) and isinstance(parser, OutputParser) and not force)
        buffered_calls = hasattr(parser, "call_retry_prompt")
        retry_call = buffered_calls and bool(declared) and not force and not hold.armed
        markup_retried = None                          # the retry's report for the done line
        parser_done = False                            # the retry finished the parser early
        deferred_evs = []                              # final parser events held until logprobs flush
        detok, n, finish = Detokenizer(self.tok, self.marks), 0, "length"
        lp_channels = LogprobChannels(thinking) if (sampling or {}).get(LOGPROBS_KEY) is not None else None
        thinking_n = 0                                 # tokens written while thinking
        wrap_up = None                                 # why the server closed the thinking itself: "budget" or "loop"
        answered = False                               # any content or tool event emitted (for block-structured dialects)
        call_start = None                              # first buffered call in this reply, across passes
        rejected = []                                  # earlier rejected calls and their logprobs, in wire order
        fallback = []                                  # original text and logprobs until the retry answers
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        def cut(evs):
            """The events with the answer text cut at a stop string, and the answer's own call markup held back."""
            if fallback and any(ev.kind in ("tool_start", "tool_call") or (ev.kind == "content" and ev.text)
                                for ev in evs):
                fallback.clear()
            if stops is None:
                return hold.push(evs)
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break                               # nothing after the stop string
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event("content", text))
                    continue
                held = stops.flush()                    # a stop string does not span a tool call or thinking
                if held:
                    out.append(Event("content", held))
                out.append(ev)
            return hold.push(out)
        has_grammar = isinstance((sampling or {}).get(GRAMMAR_KEY), dict)
        one_call = self.dialect.forced_call_ends_reply and bool(force) and force.rstrip().endswith(">")     # a named choice: the reply is that one call
        opening = []                                    # without thinking the prompt ends with the forced opening:
        forced_now = bool(force and not thinking)
        opening_text = (self.dialect.nothink_lead + force) if forced_now else ""
        if forced_now:                                  # the parser reads it as if the model had written it
            opening, force = parser.feed(self.as_written(opening_text)), None
        reopen_force = None                             # the opening that forces a call when thinking reopens (force_call_on_reopen)
        left_thinking = False                           # a thinking block closed with no answer or call after it
        was_thinking = False                            # the model has thought in this reply
        if self.force_call_on_reopen and thinking and tools and force is None and self.dialect.thinks_in_blocks:
            try:
                reopen_force = forced_call("required", tools, self.dialect.forced_opening)[1]
            except ValueError:
                reopen_force = None
        tail = ""                                       # the last characters written (the newlines before a call)
        reused0 = None                                  # reused prefix of the request's first engine run
        prompt_ms0 = None                               # the first engine run's prompt read time
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (--debug)
        emb = getattr(self.embeddings, "path", None)
        # identity token: only a DONE line replaces engine.last, so a request without one records no stale figures
        engine_last0 = getattr(self.engine, "last", None)
        path = getattr(self.request_ctx, "path", None)   # the API path serving this request
        # parallel requests keep their own status and rate window; otherwise self.status / self.rate
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=RATE_SAMPLES) if par else self.rate
        wait_key = object()                             # this request's entry in self.waiting
        arrived = getattr(self.request_ctx, "arrived", None) or time.time()
        # when the engine starts reading the prompt; an engine that does not say has no queue of its own, so the
        # request is admitted when the server hands it over
        stamps, takes_stamps = {}, "stamps" in inspect.signature(self.engine.generate).parameters
        kv_refused = None                               # "admit" or "grow": the KV pool had no room for it
        with self.status_lock:
            self.status["queued"] += 1
            if not par:
                self.waiting[id(wait_key)] = {"api": "anthropic" if path == "/v1/messages" else "openai",
                                              "model": getattr(self.request_ctx, "model", None) or self.model,
                                              "prompt_tokens": len(ids), "started": time.time()}
        try:
            turn = contextlib.ExitStack()
            if not (yield from self._wait_turn(cancel, wait_key, turn)):    # cancelled while queued
                yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                               "reasoning_tokens": 0}
                return
            with turn:
                if hasattr(self.engine, "request_lines"):
                    turn.enter_context(self.engine.request_lines())
                if tools and hasattr(parser, "pending_tool_call"):
                    # A retry replaces the parser. Poll the one decoding the current attempt.
                    self.monitor.watch_tool(turn, lambda limit: None if cancel.is_set() else parser.pending_tool_call(limit))
                try:
                    self._start_request(st, rate, par, wait_key, path, ids, max_new)
                    # restart a dead or unloaded engine; parallel requests serialize this start on the fifo
                    try:
                        with (self.fifo if par else contextlib.nullcontext()):
                            self.ensure_loaded()
                        gprompt0 = None
                        if forced_now and has_grammar:
                            if isinstance(ids, PromptText) and ids.tail:
                                tail_n = len(self.tok.encode(ids.tail, parse_special=True))
                                ids, max_new = ids.resolve(max_new, self.engine.max_context)
                                gprompt0 = len(ids) - tail_n
                            elif not isinstance(ids, PromptText):
                                tail_n = len(self.tok.encode(opening_text, parse_special=True))
                                gprompt0 = len(ids) - tail_n
                            if gprompt0 is not None and 0 < gprompt0 < len(ids):
                                sampling = {**(sampling or {}), GPROMPT_KEY: gprompt0}
                            else:
                                gprompt0 = None
                    except BaseException:
                        with self.status_lock:
                            st["busy"] = False
                        raise
                    with self.status_lock:
                        started = time.time()
                        st.update(prompt_tokens=len(ids), max_tokens=max_new, started=started)
                        if par and self.live_reqs and list(self.live_reqs.values())[-1][0] is st:
                            self.status.update(prompt_tokens=len(ids), max_tokens=max_new, started=started)
                        self.last_request_at = started
                    if not takes_stamps:
                        stamps["admitted"] = started
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    if live is not None:
                        live.state = "prompt"
                    prompt, thought = ids, 0            # reasoning tokens so far
                    # answer now stops an engine that takes `stop_soon` at its own pace (see the pass below)
                    soft_stops = "stop_soon" in inspect.signature(self.engine.generate).parameters
                    closed_early = False                # the thinking was already closed once
                    thinking_closed, reopen_closes = False, 0
                    quoted, quoted_n, marker = False, 0, ""   # the answer ended inside a quote: its marker is text
                    pt_settled = False                  # the engine's PT line was applied to the total cap
                    notified = False                    # `on_taken` has run: the engine has a token
                    watch = ThinkWatch()
                    reasoning_parts = []            # reasoning text for the repeated-passage guard
                    next_reasoning_check = LOOP_CHECK_EVERY
                    reply_at = None                     # the prompt's token count where this reply's own tokens begin (once a pass continues it)
                    room_exhausted = False
                    pass_hit_cap = False
                    for ev in opening:
                        yield "event", ev
                    while True:
                        # answer now stops the engine at its own pace: the tokens it still writes are kept, so the
                        # next pass extends exactly what it holds and reads only the close
                        soft = threading.Event() if soft_stops else None
                        more = {"stop_soon": soft} if soft is not None else {}
                        # A thinking budget caps the pass itself, so the engine stops on the budget's token and holds
                        # exactly what was kept: the next pass extends its live state instead of reading the overshoot
                        # again through the prompt path (which rounds differently from decoding). A text prompt the
                        # engine may clip learns its cap, and so its budget, from the engine's count (below).
                        # If the explicit reserve already leaves only one token, clipping cannot lower that
                        # budget further. Cap the first window before the engine can draft past the boundary.
                        fixed = max_new > 1 and self.answer_room != "auto" and self.answer_room >= max_new - 1
                        if thinking and not budget_ready and (fixed or not (isinstance(ids, PromptText) and ids.clip)):
                            budget = self.answer_budget(budget_req, max_new, budget)
                            budget_ready = True
                        cap = max_new - n
                        may_think = parser.state == "reasoning" or (
                            thinking and parser.state in UNOPENED and not thinking_n and not answered)
                        capped = bool(budget) and may_think and budget - thought < cap
                        if capped:
                            cap = max(1, budget - thought)
                        # The request's own budget may cap a clipped text prompt's pass before the answer room lowers
                        # that budget (below): the pass still ends on it, and the reply goes on after it.
                        cut_pass = capped
                        if pin_session:
                            more = {**more, "pin_session": True}
                        if takes_stamps:
                            more = {**more, "stamps": stamps}
                        pass_sampling, phase_thinking = phase_sampling(sampling, thinking, may_think)
                        phase_stopped = False
                        if isinstance(ids, PromptText) and ids.clip and not isinstance(prompt, PromptText):
                            pass_sampling = {**(pass_sampling or {}), CLIP_KEY: True}
                        pass_last0 = getattr(self.engine, "last", None)
                        gen = self.engine.generate(prompt, cap, pass_sampling, cancel, embeddings=emb,

                                                   session=session, **more) if emb \
                            else self.engine.generate(prompt, cap, pass_sampling, cancel, session=session, **more)
                        n_pass0 = n
                        seg, wrap, leaving = [], False, False   # this pass's tokens; budget reached; consumer left

                        def is_rest_of_ctx() -> bool:
                            ctx_now = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
                            if not (isinstance(ids, PromptText) and ids.clip and ctx_now > 0):
                                return False
                            if isinstance(prompt, PromptText):
                                if prompt.n is None:
                                    return False
                                prompt_n = prompt.n
                            else:
                                prompt_n = len(prompt)
                            return max_new - n_pass0 == ctx_now - CTX_SLACK - prompt_n
                        over = False                    # the budget was reached in a pass it does not cap: stopping soon
                        looped = False                  # the wrap is for a repeated token or code-block limit, not the budget
                        passage_loop = False            # the wrap is for a repeated reasoning passage
                        loop_reason = ""                # human-readable reason for the loop/stagnation wrap log line
                        reopened = False                # the wrap is for a second thinking block: write a forced call
                        asked = False                   # the wrap is the client's answer now
                        drained = False                 # the pass ran to the engine's DONE
                        resumed = False                 # stopped for answer now, but not at a point to close: go on
                        ended_thinking = False          # the turn ended inside the thinking
                        opens = False                   # the thinking is over: write the forced call's opening
                        forced_answer_lead = None       # overrides answer_lead_for(tools) when reopened thinking is closed
                        has_more = getattr(self.engine, "has_buffered_token", None)
                        mark_chars = tuple(dict.fromkeys((
                            "<",
                            "[",
                            *(s[0] for s in (getattr(self, "marks", None) or {}).values() if isinstance(s, str) and s),
                            *(s[0] for s in (
                                getattr(parser, "think_close", ""),
                                getattr(parser, "call_open", ""),
                                getattr(parser, "call_close", ""),
                                *(getattr(parser, "openers", ()) or ()),
                            ) if isinstance(s, str) and s),
                        )))
                        pending_pieces: list[str] = []
                        pending_ev: Event | None = None

                        def _coalesce(evs_in, flush_tail: bool):
                            nonlocal pending_ev
                            out_evs = []
                            for _ev in evs_in:
                                if lp_channels is None and _ev.kind in ("content", "reasoning"):
                                    if pending_ev is None:
                                        pending_ev = _ev
                                    elif pending_ev.kind == _ev.kind:
                                        pending_ev = Event(_ev.kind, pending_ev.text + _ev.text)
                                    else:
                                        out_evs.append(pending_ev)
                                        pending_ev = _ev
                                else:
                                    if pending_ev is not None:
                                        out_evs.append(pending_ev)
                                        pending_ev = None
                                    out_evs.append(_ev)
                            if flush_tail and pending_ev is not None:
                                out_evs.append(pending_ev)
                                pending_ev = None
                            return out_evs

                        def _drain_pending():
                            nonlocal answered, last_print, pending_ev
                            if pending_pieces:
                                merged = "".join(pending_pieces)
                                pending_pieces.clear()
                                evs_out = cut(parser.feed(merged))
                                if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs_out):
                                    answered = True
                                self._note(n, evs_out, st, rate)
                                last_print = self._progress(last_print, st=st)
                                return _coalesce(evs_out, True)
                            if pending_ev is not None:
                                ev_out = pending_ev
                                pending_ev = None
                                return [ev_out]
                            return []

                        try:
                            # a held-back tool argument can leave the stream silent for long: ping after a quiet spell
                            last_out = time.monotonic()
                            for t in gen:
                                if isinstance(ids, PromptText) and ids.n is not None and not pt_settled:
                                    pt_settled = True
                                    max_new, cap, budget, budget_ready = self._settle_text_cap(
                                        ids, thinking, max_new, cap, n_pass0, budget, budget_ready, budget_asked)
                                if thinking and not budget_ready and (not isinstance(ids, PromptText) or ids.n is not None):
                                    budget = self.answer_budget(budget_req, max_new, budget)
                                    budget_ready = True
                                    # the pass the engine settled ends on the budget only if the budget is past its cap;
                                    # a block dialect is still "between" before its thinking block opens (same rule as may_think)
                                    capped = bool(budget) and may_think and budget - thought >= cap
                                if t is None:               # a progress line or a heartbeat, neither an answer
                                    for _ev in _drain_pending():
                                        yield "event", _ev
                                    if isinstance(ids, PromptText) and ids.n is not None and st.get("prompt_tokens") != ids.n:
                                        with self.status_lock:  # the engine has counted the prompt
                                            st.update(prompt_tokens=ids.n, max_tokens=max_new)
                                    self._note_read_reused(st)
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.monotonic()
                                    yield "ping", None
                                    continue
                                if on_taken is not None and not notified:
                                    notified = True
                                    on_taken()               # the engine has the prompt: it is answering it
                                n += 1
                                if t in self.stop_ids:
                                    for _ev in _drain_pending():
                                        yield "event", _ev
                                    # When calls close the current message, the close marker flushes any held text.
                                    if (not closed_early
                                            and (can_close_thinking(parser, detok)
                                                 or (self.dialect.closes_message_for_call
                                                     and (parser.state == "reasoning"
                                                          or getattr(parser, "continues_reasoning", lambda: False)())
                                                     and not detok.pending()))):
                                        n -= 1              # the end token is not part of the reply
                                        ended_thinking = True
                                        break
                                    if (force and not detok.pending()
                                            and ((self.dialect.thinks_in_blocks and not parser.buf
                                                  and parser.state in ("between", "content"))
                                                 or (self.dialect.closes_message_for_call
                                                     and (parser.state in ("content", "header")
                                                          or getattr(parser, "unmatched_empty_call", lambda: False)())))):
                                        n -= 1              # the end token is not part of the reply
                                        opens = True
                                        break
                                    if (parser.state == "content" and quoted_n < QUOTE_CONTINUE_MAX and not detok.pending()
                                            and not parser.buf.strip("\n") and ends_in_a_quote(parser)):
                                        # The marker is the text the model writes about, not the end of its turn: the
                                        # engine ends the turn on the marker wherever it stands, so the reply goes on
                                        # with it as text.
                                        n -= 1              # the end token is not part of the reply
                                        quoted, marker = True, self.tok.decode([t])
                                        quoted_n += 1
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                watch.token(t, parser.state == "reasoning")
                                thinking_n += parser.state == "reasoning"
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                state0 = parser.state
                                more_now = has_more is not None and has_more()
                                think_stagnated = None
                                if (more_now and len(pending_pieces) < 64
                                        and lp_channels is None
                                        and stops is None
                                        and not force
                                        and not reopen_force
                                        and not one_call
                                        and not (phase_thinking and not phase_stopped)
                                        and not budget
                                        and not thinking_closed
                                        and not rejected
                                        and state0 in ("content", "reasoning")
                                        and at_text_boundary(parser, detok)
                                        and not any(ch in piece for ch in mark_chars)):
                                    if state0 == "content":
                                        pending_pieces.append(piece)
                                        continue
                                    if not (live is not None and live.answer_now.is_set()):
                                        think_stagnated = watch.stagnated(piece, True, self.thinking_max_codeblocks)
                                        if not (watch.looping(self.thinking_loop_tokens) or think_stagnated):
                                            pending_pieces.append(piece)
                                            continue
                                raw_piece = piece
                                if pending_pieces:
                                    pending_pieces.append(piece)
                                    piece = "".join(pending_pieces)
                                    pending_pieces.clear()
                                evs = cut(parser.feed(piece))
                                if retry_call and call_start is None and parser.state == "call":
                                    call_start = len(raw_ids) - 1
                                # A buffered parser can reject a call at the next opener, before EOS. Hold
                                # that fallback, not the progress text before the first call. A valid call
                                # commits the whole turn: release earlier rejections before sending it.
                                if rejected and hold.calls:
                                    yield from rejected
                                    rejected.clear()
                                defer = (retry_call and bool(evs) and state0 == "call" and not hold.calls
                                         and stops is None and markup_retried is None and not thinking_closed)
                                if lp_channels is not None:
                                    lp = logprob_entry(self.tok, t) if getattr(t, "lp", None) is not None else None
                                    # When a tool call finishes leaving buffered text (e.g., the next call's opener),
                                    # keep those trailing chars in pending for the next channel instead of gluing them
                                    # onto the completed call.
                                    held = len(hold.text) + (
                                        len(parser.buf) if state0 == "call" and parser.state == "content"
                                        and any(ev.kind == "tool_call" for ev in evs) else 0)
                                    # A buffered call ends on the next call's control token. Its logprob
                                    # belongs to the next call even when a forced opening rules out a retry.
                                    if buffered_calls and evs and state0 == parser.state == "call" and lp is not None:
                                        held += len(lp["token"])
                                    for item in lp_channels.token(lp, state0, parser.state, evs, held_chars=held):
                                        if defer:
                                            rejected.append(("logprobs", item))
                                        else:
                                            yield "logprobs", item
                                if defer:
                                    rejected.extend(("event", ev) for ev in evs)
                                    evs = []
                                if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs):
                                    answered = True
                                self._note(n, evs, st, rate)
                                if st.get("reused") is None:    # the prefix reuse, once the engine reports it
                                    run_last = getattr(self.engine, "last", None)
                                    if isinstance(run_last, dict) and run_last is not engine_last0 \
                                            and run_last.get("reused") is not None:
                                        with self.status_lock:
                                            st["reused"] = min(int(run_last["reused"]), len(ids))
                                last_print = self._progress(last_print, st=st)
                                evs_out = _coalesce(evs, not more_now)
                                for ev in evs_out:
                                    if ev.kind == "reasoning":
                                        reasoning_parts.append(ev.text or "")
                                for ev in evs_out:
                                    yield "event", ev
                                if evs:
                                    last_out = time.monotonic()
                                elif time.monotonic() - last_out >= KEEPALIVE_S:
                                    last_out = time.monotonic()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine
                                    break
                                if think_stagnated is None:
                                    think_stagnated = watch.stagnated(raw_piece, parser.state == "reasoning",
                                                                      self.thinking_max_codeblocks)
                                repeated_passage = ""
                                if (self.thinking_loop_coverage > 0 and parser.state == "reasoning"
                                        and thinking_n >= next_reasoning_check and at_text_boundary(parser, detok)):
                                    next_reasoning_check = thinking_n + LOOP_CHECK_EVERY
                                    coverage = reasoning_repeat_coverage("".join(reasoning_parts))
                                    if coverage >= self.thinking_loop_coverage:
                                        repeated_passage = f"repeated reasoning passages (coverage {coverage:.2f})"
                                think_looped = watch.looping(self.thinking_loop_tokens) or think_stagnated or repeated_passage
                                if think_looped and can_close_thinking(parser, detok):
                                    wrap = looped = True
                                    passage_loop = bool(repeated_passage)
                                    loop_reason = repeated_passage or think_looped
                                    watch.reset_fences()
                                    break
                                if reopen_force:
                                    if any(ev.kind in ("tool_start", "tool_call")
                                           or (ev.kind == "content" and (ev.text or "").strip()) for ev in evs):
                                        reopen_force = None  # the model answered or called on its own: leave it
                                    elif parser.state != "reasoning":
                                        left_thinking = left_thinking or was_thinking   # a block that thought, then closed
                                    else:
                                        if left_thinking and at_text_boundary(parser, detok):
                                            force, reopen_force = reopen_force, None
                                            wrap = reopened = True   # a second thinking block with nothing said: close it, write the call
                                            break
                                        was_thinking = True
                                # Close a reopened reasoning message at most twice. Without tools, leave a grammar
                                # in control: the model may still write the header that starts its answer.
                                if (thinking_closed and reopen_closes < 2 and can_close_thinking(parser, detok)
                                        and self.dialect.closes_message_for_call and (tools or not has_grammar)):
                                    wrap = looped = True
                                    loop_reason = "reopened after closing"
                                    forced_answer_lead = self.dialect.answer_lead_for(None)
                                    reopen_closes += 1
                                    break
                                if one_call and any(ev.kind == "tool_call" for ev in evs):
                                    finish = "stop"         # no second call after a forced one
                                    break
                                if (phase_thinking and not phase_stopped and parser.state != "reasoning"
                                        and not (parser.state in UNOPENED and not thinking_n and not answered)
                                        and at_text_boundary(parser, detok)):
                                    if soft is not None:
                                        soft.set()      # the tag closed the thinking: the next pass answers
                                        phase_stopped = True
                                    elif n < max_new and not force:
                                        resumed = True  # no soft stop, end this pass at the phase boundary
                                        break
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    if thought >= budget and at_text_boundary(parser, detok):
                                        # Let a capped pass drain its DONE before wrapping. A soft stop can
                                        # keep the rest of the window, but must leave room for the answer.
                                        if over:
                                            wrap = thought >= budget + WRAP_SOFT_MAX
                                        elif not (capped and n - n_pass0 >= cap):
                                            wrap = self._wrap_at_budget(soft, capped, pass_last0, cap, max_new, n,
                                                                        len(seg), is_rest_of_ctx())
                                            over = not wrap
                                        if wrap:
                                            break
                                if live is not None:
                                    live.state = "thinking" if still_thinking(
                                        parser.state, thinking, thinking_n, answered) else "answering"
                                    if live.answer_now.is_set() and parser.state == "reasoning":
                                        if soft is not None:
                                            soft.set()      # the close follows the engine's last token
                                        elif at_text_boundary(parser, detok):
                                            wrap = asked = True
                                            break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif ((parser.state == "content"
                                           or (self.dialect.thinks_in_blocks and state0 == "reasoning"
                                               and parser.state == "between"))
                                          and at_text_boundary(parser, detok)):
                                        opens = True    # at a clean point right after the thinking
                                        break
                            else:
                                drained = True
                            for _ev in _drain_pending():
                                yield "event", _ev
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:             # the engine's ERR line
                            finish = "error"
                            if isinstance(e, KvRoomRefused):
                                kv_refused = "admit"
                            print(f"[server] error: engine reported {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away
                            leaving = True                  # an unacknowledged STOP below must not replace this
                            raise
                        finally:
                            try:
                                gen.close()             # STOP and drain to this request's DONE under the fifo
                            except EngineError as e:
                                if not leaving and not cancel.is_set():
                                    finish = "error"
                                    print(f"[server] error: engine reported {e}", flush=True)
                                    raise
                            except EngineSilent as e:   # the STOP was never acknowledged
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                            run_last = getattr(self.engine, "last", None)
                            self._count_pass(st, run_last, pass_last0, n - n_pass0)
                        rest_of_ctx = is_rest_of_ctx()
                        pass_cap, room_left, pass_hit_cap = pass_effective(
                            self.engine, pass_last0, cap, max_new, n, len(seg),
                            rest_of_ctx=rest_of_ctx, drained=drained,
                        )
                        if isinstance(run_last, dict) and run_last is not engine_last0 and run_last.get("finish") in ("error", "room"):
                            finish = "error"          # the engine ended the request itself
                            if run_last.get("finish") == "room":
                                kv_refused = "grow"
                            err = (KV_GROW_ERR if run_last.get("finish") == "room" else
                                   "the grammar allowed no token to continue the reply; the engine log has the state")
                            print(f"[server] error: engine reported {err}", flush=True)
                            raise EngineError(err)
                        if reused0 is None and isinstance(run_last, dict) and run_last is not engine_last0 \
                                and run_last.get("reused") is not None:
                            reused0 = min(int(run_last["reused"]), len(ids))    # later passes extend this reply
                            prompt_ms0 = run_last.get("prompt_ms")    # the prompt is read in that run only
                            if prompt_ms0 is not None:
                                with self.status_lock:
                                    st["prompt_ms"] = prompt_ms0
                        if drained and (capped or cut_pass) and not wrap and n - n_pass0 >= pass_cap and room_left >= 1 and not cancel.is_set():
                            if can_close_thinking(parser, detok) and thought >= budget:
                                wrap = True             # the budget's last token: close the thinking
                            else:                       # a split tag or character, or the thinking ended on it
                                resumed = True
                        if drained and soft is not None and soft.is_set() and room_left >= 1 and not cancel.is_set():
                            if can_close_thinking(parser, detok):
                                wrap = True
                                asked = not over
                            else:                       # a split tag or character, or the thinking ended meanwhile
                                resumed = True
                        # Prose can precede a fresh call. A client may already be acting on a tool event.
                        buffered = (retry_call and not hold.calls and not thinking_closed and parser.state == "call"
                                    and finish == "stop" and stops is None and not pass_hit_cap and markup_retried is None)
                        unclosed = (hold.armed and not hold.calls and parser.state == "call"
                                    and finish == "stop" and stops is None and not pass_hit_cap and markup_retried is None)
                        if ((buffered or unclosed or (hold.armed and parser.state == "content")) and not cancel.is_set()
                                and not (wrap or opens or ended_thinking or resumed or quoted)
                                and (stops is None or stops.hit is None)):
                            deferred_evs = cut(parser.finish())
                            parser_done = True
                            rewrite = parser.call_retry_prompt if buffered and not hold.calls else None
                            dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                            if rewrite or dead is not None:
                                if rewrite:
                                    names, kind = [], "embedded_call"
                                    extra = self.tok.encode(rewrite, parse_special=True)
                                else:
                                    names = [x for x in markup_names(hold.text) if x not in declared]
                                    kind = "rejected" if names else dead[1]
                                    note = tool_retry_note(kind, names[:3], declared)
                                    extra = self.tok.encode(IM_END + "\n<|im_start|>user\n" + note + IM_END
                                                            + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                                            parse_special=True)
                                if room_left - len(extra) >= TOOL_RETRY_MIN_ROOM:
                                    # Send the progress now. Keep the rejected tail as text until the retry replaces it.
                                    if rewrite:
                                        fallback, rejected = rejected, []
                                        retry_evs, held_evs = [], deferred_evs
                                    else:
                                        retry_evs = deferred_evs + hold.split(dead[0])
                                        held_evs = [Event("content", hold.drop())]
                                    held_chars = sum(len(ev.text or "") for channel, ev in fallback if channel == "event")
                                    held_chars += sum(len(ev.text or "") for ev in held_evs)
                                    if lp_channels is not None:
                                        if retry_evs:
                                            held_lp = lp_channels.drop_tail(held_chars)
                                            for item in lp_channels.finish(retry_evs):
                                                yield "logprobs", item
                                        else:
                                            held_lp = lp_channels.pending
                                        fallback.extend(("logprobs", ("content", entry, None)) for entry in held_lp)
                                        lp_channels.pending.clear()
                                        lp_channels.frame.clear()
                                    fallback.extend(("event", ev) for ev in held_evs)
                                    for ev in retry_evs:
                                        yield "event", ev
                                    deferred_evs = []
                                    hold.armed = False          # one retry: its own reply goes out as it is written
                                    markup_retried = {"reason": kind, "chars": held_chars, "names": names[:3]}
                                    print(f"[server] the reply ended in tool-call markup that is no call ({kind}"
                                          + (f": {', '.join(names[:3])}" if names else "")
                                          + f"; {held_chars} characters held back): writing the reply's end again"
                                          " once", flush=True)
                                    eos_dropped = max(0, (n - n_pass0) - len(seg))
                                    # the note replaces any uncounted EOS with its leading turn marker
                                    max_new -= len(extra) - (eos_dropped if rest_of_ctx else 0)
                                    # Keep the reasoning and progress, without giving the model the broken calls to copy.
                                    if rewrite and call_start is not None:
                                        prompt = ids + raw_ids[:call_start] + extra
                                    else:
                                        prompt = prompt + seg + extra
                                    parser = self.dialect.parser(thinking if rewrite else False, tools, stream_tools=stream_tools)
                                    self.dialect.configure_streaming(parser, stream_tool_args=stream_tool_args)
                                    detok, tail = Detokenizer(self.tok, self.marks), ""
                                    if not rewrite:    # the markup note already closed the thinking block
                                        closed_early, force, budget = True, None, None
                                    parser_done, finish = False, "length"
                                    continue
                            break
                        if not (wrap or opens or ended_thinking or resumed or quoted) or cancel.is_set():
                            break
                        # budget reached or turn ended in thinking: close it and continue; the next prompt extends this
                        # one, so the engine keeps its prefix
                        forced_here = bool(force) and (ended_thinking or wrap)
                        if ended_thinking:
                            closed_early = True
                            thinking_closed = True
                        elif wrap:
                            budget = None
                            thinking_closed = True
                        lead = forced_answer_lead if forced_answer_lead is not None else self.dialect.answer_lead_for(tools)
                        extra, close_n, force, stop = self._continuation(
                            ended_thinking=ended_thinking, wrap=wrap, resumed=resumed, quoted=quoted, force=force,
                            room_left=room_left, parser=parser, tail=tail, n=n, thought=thought, thinking_n=thinking_n,
                            looped=looped, passage_loop=passage_loop, asked=asked, reopened=reopened,
                            loop_reason=loop_reason, run_n=watch.run_n,
                            marker=marker, answer_lead=lead)
                        if stop == "stop":
                            finish = "stop"
                            break
                        if stop == "room":
                            room_exhausted = True
                            break                       # no room to answer: "length"
                        if wrap and not (ended_thinking or asked or reopened):
                            wrap_up = wrap_up or ("loop" if looped else "budget")
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state == "reasoning"
                            state0 = parser.state
                            evs = cut(parser.feed(detok.push(t)))
                            if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs):
                                answered = True
                            if lp_channels is not None:       # written by the server: no entry of its own
                                for item in lp_channels.token(None, state0, parser.state, evs, held_chars=len(hold.text)):
                                    yield "logprobs", item
                            self._note(n, evs, st, rate)
                            for ev in evs:
                                yield "event", ev
                        if ended_thinking or wrap:
                            sampling = self._ban_reasoning(sampling)
                        if live is not None:
                            live.state = "thinking" if still_thinking(
                                parser.state, thinking, thinking_n, answered) else "answering"
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        base_len = len(prompt.ids()) if isinstance(prompt, PromptText) else len(prompt)
                        prompt = prompt + seg + extra
                        # the engine takes no turn checkpoint inside the reply this prompt now carries
                        reply_at = base_len if reply_at is None else reply_at
                        sampling = {**(sampling or {}), REPLY_KEY: reply_at}
                        if has_grammar:
                            if resumed or quoted:
                                gprompt0 = gprompt0 if gprompt0 is not None else base_len
                            elif opens or forced_here:
                                gprompt0 = base_len + len(seg) + close_n
                                if self.dialect.closes_message_for_call and isinstance((sampling or {}).get(GRAMMAR_KEY), dict):
                                    sampling = {**(sampling or {}), GRAMMAR_KEY: dict(sampling[GRAMMAR_KEY], think=False)}
                            else:
                                gprompt0 = None
                            if gprompt0 is not None and 0 < gprompt0 < len(prompt):
                                sampling = {**(sampling or {}), GPROMPT_KEY: gprompt0}
                            elif sampling and GPROMPT_KEY in sampling:
                                sampling = {k: v for k, v in sampling.items() if k != GPROMPT_KEY}
                        quoted = False                  # one continuation per marker, not one per pass
                    if cancel.is_set():
                        finish = "cancel"
                    elif finish == "length" and not (pass_hit_cap or room_exhausted) and self.stopping.is_set():
                        finish = "error"                # the engine's QUIT ended the reply short of its cap
                        raise EngineDied("the server is stopping")
                except GeneratorExit:                  # client disconnected
                    finish = "disconnect"
                    raise
                finally:
                    if live is not None:            # generation is over: answer now hears "finished" from here on
                        live.state = "finished"
                    timings = self._settle_request(
                        st, par, path, ids=ids, n=n, finish=finish, cancel=cancel,
                        before=before, reused0=reused0, prompt_ms0=prompt_ms0, arrived=arrived,
                        admitted=stamps.get("admitted"), kv_refused=kv_refused,
                        cut_thinking=finish == "length" and parser.state == "reasoning",
                        raw_ids=raw_ids if DEBUG else None)
                    self.monitor.note_timings(timings)
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
        yield from rejected
        in_call = not parser_done and parser.state == "call"
        if parser_done:
            last_evs = deferred_evs
        elif (finish == "length" and (isinstance(parser, OutputParser) or self.dialect.capped_finish)) or (
                finish == "cancel" and self.dialect.cancel_capped_finish):
            last_evs = cut(parser.finish(capped=True))  # a call the cap cut (or cancel, where opted in) is dropped
        else:
            last_evs = cut(parser.finish())
        last_evs = last_evs + hold.release()
        if stops is not None and stops.hit is not None and finish == "length":
            finish = "stop"
        if lp_channels is not None:
            if stops is not None and stops.hit is not None:
                lp_channels.pending.clear()             # the stop string's tokens: not in the answer
            for item in lp_channels.finish(last_evs, dropped_call=in_call):
                yield "logprobs", item
        for ev in last_evs:
            yield "event", ev
        if fallback and finish in ("stop", "length"):
            yield from fallback
        if stops is not None and stops.hit is None and stops.held:
            yield "event", Event("content", stops.flush())     # the held tail was not a stop string
        # prompt_tokens: the engine's count, now known; a text prompt's length before the engine reads it is an estimate
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n, "prompt_tokens": len(ids)}
        if wrap_up is not None:
            done["reasoning_wrap_up"] = wrap_up
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
        if markup_retried is not None:
            done["tool_markup_retry"] = markup_retried
        if hold.armed and declared:                        # the reply the client got ends in markup that is no call
            tail_markup = dead_markup_tail(hold.reply_text())
            if tail_markup is not None:
                done["unread_tool_markup"] = {"reason": tail_markup[1],
                                              "chars": len(hold.reply_text()) - tail_markup[0],
                                              "names": markup_names(hold.reply_text()[tail_markup[0]:])[:3]}
        yield "done", done


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """--debug: one compact line per request."""
    if not DEBUG:
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[server] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)
