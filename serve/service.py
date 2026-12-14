"""Service: the engine behind a lock, with request bookkeeping and the metrics the stats page reads."""
from __future__ import annotations

import collections
import contextlib
import inspect
import threading
import time
from pathlib import Path
from typing import Iterator

from serve.engine.errors import EngineDied, EngineError, EngineSilent, KvRoomRefused, ModelBusy
from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.frontend import Event, OutputParser, ends_in_a_quote, forced_call
from serve.util import vram
from serve.util.console import paint
from serve.prompt import CLIP_KEY, CTX_SLACK, REPLY_KEY, PromptText, overflow_error
from serve.markup import TOOL_RETRY_MIN_ROOM, ToolMarkupHold, dead_markup_tail, markup_names, tool_retry_note
from serve.util.text import IM_END, Detokenizer, StopMatcher, stop_strings
from serve.engine.image_source import ImageRefused
from serve.engine.vision import IMAGE_WAITING_BYTES, VIDEO_REQUEST_BYTES
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, Channels as LogprobChannels, entry as logprob_entry
from serve.service_core import (KEEPALIVE_S, KV_GROW_ERR, QUEUE_BEAT_S, QUOTE_CONTINUE_MAX, RATE_SAMPLES, RamShort,
                                ServiceCore, WRAP_SOFT_MAX, done_line, pass_effective, prompt_tokens_seen, request_timings)
from serve.service_core import (LOG_FIRST_LINES, LOG_MAX_LINES, Outcome, REASONING_CLOSE,  # noqa: F401
                                REASONING_WRAP_UP, REQUESTS_SHOWN, spill_of)
from serve.service_load import ServiceLoad
from serve.service_status import ServiceStatus
from serve.service_prompt import ServicePrompt
from serve.service_raw import ServiceRaw


def meminfo_mib(field: str) -> int | None:
    """A field of /proc/meminfo in MiB; None where there is no such file."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) >> 10
    except (OSError, ValueError, IndexError):
        pass
    return None


def available_ram_mib() -> int | None:
    """MemAvailable, in MiB."""
    return meminfo_mib("MemAvailable")


# diagnostics, off unless the server flag sets them
DEBUG = False            # --debug: one line per request plus the raw model text


class Service(ServiceLoad, ServiceStatus, ServicePrompt, ServiceRaw, ServiceCore):
    def share_model_state(self, primary: Service) -> None:
        """Share request bookkeeping across replicas of one model."""
        self.pool_gpu = self.gpu_index
        primary.pool_gpu = primary.gpu_index
        self.accounting = primary
        self.status_lock = primary.status_lock
        self.history = primary.history
        self.monitor = primary.monitor
        self.request_ctx = primary.request_ctx

    def _vram_gate(self, cancel):
        """A request waits here while a resize is queued, with keep-alives; False when it was cancelled."""
        while True:
            with self.vram_cv:
                if self.vram_queued is None:
                    return True
                self.vram_cv.wait(timeout=QUEUE_BEAT_S)
                if self.vram_queued is None:
                    return True
            if cancel.is_set():
                return False
            yield "ping", None

    def park_refusal(self, floor_mib: int) -> ValueError | None:
        """Why this engine may not be held asleep (RAM): the sleep's own margin, and the RAM floor once its state is
        in RAM; None when it may."""
        why = self._sleep_fits()
        if why is not None:
            return why
        avail, state = available_ram_mib(), self._gpu_state_mib()
        if avail is not None and state is not None and avail - state < floor_mib:
            return RamShort(avail, state, floor_mib, floor=True)
        return None

    def _sleep_fits(self) -> ValueError | None:
        """Whether the GPU memory the engine still holds fits in RAM with the margin left; None if so, else why not
        (a RamShort carrying the numbers)."""
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        used = vram.process_mib(pid) if pid else None    # the engine's own memory: what the driver moves to RAM
        if used is None:
            used = self.used_vram_mib()
        avail = available_ram_mib()
        if used is None or avail is None:
            return None if avail is not None else ValueError("RAM unreadable")
        if avail - used < self.SLEEP_RAM_MARGIN_MIB:
            return RamShort(avail, used, self.SLEEP_RAM_MARGIN_MIB)
        return None

    def _encode_media(self, media, images, videos, image_access) -> list:
        """The request's images and videos read and encoded into one embeddings file in prompt order
        (self.embeddings.path); per item its result: an image's token count, a video's VideoRows."""
        if videos and getattr(self.vision, "in_engine", False):   # the engine's encoder says whether it reads video
            with self.fifo:
                self.ensure_loaded()
        if videos:
            self._video_state_check()
        try:                                            # before the fifo: a slow source must not hold the turn
            read = iter(self.vision.read(images, image_access)) if images else iter(())
            datas, video_bytes = [], 0
            for item in media:
                if item["type"] == "image":
                    datas.append(next(read))
                else:
                    data = self.vision.read_video(item["source"], image_access)
                    video_bytes += len(data)
                    if video_bytes > VIDEO_REQUEST_BYTES:
                        raise ValueError(f"the request's videos are larger than {VIDEO_REQUEST_BYTES >> 20} MiB")
                    datas.append(data)
        except ImageRefused as e:
            print(f"[server] error: {e.log_line}", flush=True)
            raise
        except ValueError as e:
            print(f"[server] error: {e}", flush=True)
            raise
        held = sum(len(d) for d in {id(d): d for d in datas}.values())
        with self.images_lock:
            if self.images_waiting + held > IMAGE_WAITING_BYTES:
                raise ModelBusy("too many images are waiting to be encoded; try again shortly")
            self.images_waiting += held
        try:
            # encode under the fifo: the encoder and a running engine must not use the GPU together
            with self.fifo:
                if getattr(self.vision, "in_engine", False) or self._vision_down():
                    self.ensure_loaded()
                try:
                    started = time.monotonic()
                    if not videos:
                        self.embeddings.path, results = self.vision.encode(datas)
                    else:
                        jobs = [(item["type"], data, None if item["type"] == "image" else
                                 {"max_tokens": self.video_max_tokens, **{k: item[k] for k in ("fps", "max_frames") if k in item}})
                                for item, data in zip(media, datas)]
                        self.embeddings.path, results = self.vision.encode_media(jobs)
                    ms = (time.monotonic() - started) * 1000
                except ValueError as e:                 # a refused image or video: the client gets the 400, the log says why
                    print(f"[server] error: {e}", flush=True)
                    raise
        finally:
            with self.images_lock:
                self.images_waiting -= held
        tokens = sum(r for r in results if isinstance(r, int))
        print(paint(f"[server] images={len(images)} videos={len(videos)} image_tokens={tokens} "
                    f"vision_mode={self.vision.mode} media_ms={ms:.1f}", "dim"), flush=True)
        return results

    def _finish_request(self, st, path, *, ids, n, finish, cancel, last, before, reused0, prompt_ms0,
                        arrived: float, admitted: float | None = None, kv_refused: str | None = None):
        """Settle a finished request before the next one sets its status. Call with status_lock held. `admitted`: when
        the engine began reading its prompt (None: it never did); `kv_refused`: "admit" or "grow" when the KV pool had
        no room for it."""
        if reused0 is not None and last.get("reused") is not None:
            last["reused"] = reused0
            if prompt_ms0 is not None:
                last["prompt_ms"] = prompt_ms0
        started = st.get("started", time.time())
        hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
        # experts read over PCIe or computed elsewhere are not in the hit rate's lookups
        routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
        pcie_share = round(last["offloaded"] / routed, 3) if last.get("offloaded") is not None and routed else None
        ssd_share = round(last["file_reads"] / routed, 3) if last.get("file_reads") and routed else None
        seen = prompt_tokens_seen(len(ids), last)   # less than len(ids) when cancelled mid-read
        account = self.accounting
        account.requests_done += 1
        for key, add in (("prompt", seen), ("reused", last.get("reused") or 0), ("written", n),
                         ("prompt_ms", last.get("prompt_ms") or 0.0), ("decode_ms", last.get("decode_ms") or 0.0)):
            account.totals[key] += add
        account._save_totals()
        if st.get("slot") is not None:
            self.slot_last[st["slot"]] = {"ctx": seen + n, "offered": last.get("drafts_offered"),
                                          "accepted": last.get("drafts_accepted"), "at": time.time()}
        ft = st.get("first_token")
        ttft = ft - st["started"] if ft and st.get("started") else None
        now_done = time.time()
        account.prom.record(
            finish=finish,
            ttft_s=(ft - arrived) if ft else None,
            duration_s=now_done - arrived,
            decode_ms=last.get("decode_ms"), output_tokens=n,
            drafts_offered=last.get("drafts_offered"), drafts_accepted=last.get("drafts_accepted"),
            queue_s=admitted - arrived if admitted is not None else None, kv_refused=kv_refused,
        )
        windows, window_tokens = st.get("windows") or 0, st.get("window_tokens") or 0
        dl = window_tokens / windows if windows else None
        self.history.append({
            **({"gpu": self.pool_gpu} if self.pool_gpu is not None else {}),
            "id": f"r_{account.requests_done:04d}", "path": path, "slot": self._slot_of(st),
            "time": started, "duration_s": round(now_done - started, 1), "finish": finish,
            "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
            "prompt_ms": last.get("prompt_ms"),
            "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
            if n and last.get("generated") and last.get("decode_ms") else None,
            "hit_rate": hit_rate, "pcie_share": pcie_share, "ssd_share": ssd_share,
            "drafts_offered": last.get("drafts_offered"), "drafts_accepted": last.get("drafts_accepted"),
            "ttft_s": round(ttft, 2) if ttft is not None else None,
            "draft_len": round(dl, 2) if dl is not None else None})
        self._note_best(self.history[-1])
        timings = None
        fresh = getattr(self.engine, "last", None)
        if fresh is not None and fresh is not before:      # a DONE line arrived for this request
            timings = request_timings(seen, n, last, windows=windows, window_tokens=window_tokens)
            self.last_timings = dict(timings, at=int(time.time())) if timings else None
        self.last_request_at = time.time()
        now = time.time()
        rate = n / max(1e-6, now - ft) if ft else 0.0
        print(done_line(self._slot_of(st), seen, n, finish, cancel.is_set(), timings, ttft, rate,
                        dl, hit_rate, pcie_share, ssd_share, color=True), flush=True)
        return timings

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None, session=None,
            live=None, stream_tools: bool = True, pin_session: bool = False) -> Iterator[tuple[str, object]]:
        """Yield ("event", Event) as text arrives, ("ping", None) as heartbeat, then ("done", {...}).
        `force`: the opening of the call the reply must make (see prepare). `live` (serve.live.LiveRequest): the state
        this updates, and the answer-now signal that closes the thinking at its next clean point. A request with
        logprobs also gets ("logprobs", (channel, entry, index)) for each generated token ahead of the events of its
        text: channel "reasoning", "content" or "tool" (call `index`'s tokens), entry in OpenAI's shape
        (serve/api/logprobs.py).
        # A request that runs its thinking at its own temperature needs the tag that ends it: the engine reads the
        # reply's picks, so the serve sends the token id, or the ordinary tokens that spell it.
        if sampling is not None and sampling.get("thinking_temperature") is not None:
            sampling = dict(sampling)
            sampling.setdefault("think_close", self.think_close_id())
            seq = self.think_close_seq()
            if 1 < len(seq) <= 4:
                sampling.setdefault("think_close_seq", ",".join(str(i) for i in seq))"""
        if live is not None:
            live.thinking = bool(thinking)
        spec = (sampling or {}).get(GRAMMAR_KEY)
        if not thinking and self.grammar_engine and (self.dialect.thinks_in_blocks or (
                self.dialect.grammar_bans_thinking and isinstance(spec, dict))):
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
        parser = self.dialect.parser(thinking, tools, stream_tools=stream_tools)
        declared = [t.get("name") for t in tools or [] if t.get("name")]
        # The answer's text from a call opener at the start of a line is held until the reply shows whether it was a
        # call, so a reply that ends in call markup the parser did not read can be written again (once) in its place.
        hold = ToolMarkupHold(armed=bool(declared) and isinstance(parser, OutputParser) and not force)
        markup_retried = None                          # the retry's report for the done line
        parser_done = False                            # the retry finished the parser early
        detok, n, finish = Detokenizer(self.tok, self.marks), 0, "length"
        lp_channels = LogprobChannels(thinking) if (sampling or {}).get(LOGPROBS_KEY) is not None else None
        thinking_n = 0                                 # tokens written while thinking
        answered = False                               # any content or tool event emitted (for block-structured dialects)
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        def cut(evs):
            """The events with the answer text cut at a stop string, and the answer's own call markup held back."""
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
        counted_last = engine_last0                     # the `last` whose windows are in st: a pass without a DONE adds none
        timed_last = engine_last0                       # the `last` whose decode time is in st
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
            try:
                open_gate = yield from self._vram_gate(cancel)   # a queued VRAM resize goes first
            except BaseException:                        # the consumer closed us at a ping: no longer queued
                with self.status_lock:
                    self.status["queued"] -= 1
                    self.waiting.pop(id(wait_key), None)
                raise
            if not open_gate:                            # cancelled while queued
                with self.status_lock:
                    self.status["queued"] -= 1
                    self.waiting.pop(id(wait_key), None)
                yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                               "reasoning_tokens": 0}
                return
            # batch slots run requests concurrently, so no fifo
            turn = contextlib.ExitStack()
            if not getattr(self.engine, "batch", 0):
                # A request waiting for the single turn sends a keep-alive now and then, so a client with a stream idle
                # timeout does not abort a healthy queued request; one that left while queued gives its place up.
                got = False
                try:
                    while not got and not cancel.is_set():
                        got = self.fifo.acquire(timeout=QUEUE_BEAT_S)
                        if got:
                            turn.callback(self.fifo.release)
                        elif cancel.is_set():
                            break
                        else:
                            yield "ping", None
                except BaseException:                    # the consumer closed us at a ping: no longer queued
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                    raise
                if not got or cancel.is_set():
                    turn.close()                        # cancellation may win while the FIFO is acquired
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                    yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                                   "reasoning_tokens": 0}
                    return
            with turn:
                try:
                    with self.status_lock:
                        self.status["queued"] -= 1
                        self.waiting.pop(id(wait_key), None)
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                                  generated=0, started=time.time(), first_token=None, tool=None, tail="",
                                  path=path, prompt_ms=None, decode_ms=None, decoded=None, passes=None, windows=None,
                                  window_tokens=None,
                                  max_tokens=max_new, slot=None, reused=None, thread=threading.get_ident(),
                                  api="anthropic" if path == "/v1/messages" else "openai",
                                  model=getattr(self.request_ctx, "model", None) or self.model)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()                    # drop the previous request's samples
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
                    quoted, quoted_n, marker = False, 0, ""   # the answer ended inside a quote: its marker is text
                    pt_settled = False                  # the engine's PT line was applied to the total cap
                    run_id, run_n = None, 0             # the token the thinking is repeating, and how often in a row
                    think_fences, think_fence_carry = 0, ""  # ``` fences counted across token boundaries in reasoning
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
                        if thinking and not budget_ready and not (isinstance(ids, PromptText) and ids.clip):
                            budget = self.answer_budget(budget_req, max_new, budget)
                            budget_ready = True
                        cap = max_new - n
                        may_think = parser.state == "reasoning" or (
                            self.dialect.thinks_in_blocks and parser.state == "between" and thought == 0 and not answered)
                        capped = bool(budget) and may_think and budget - thought < cap
                        if capped:
                            cap = max(1, budget - thought)
                        if pin_session:
                            more = {**more, "pin_session": True}
                        if takes_stamps:
                            more = {**more, "stamps": stamps}
                        # Per-phase sampling: a request may run its thinking block at `thinking_temperature` and its
                        # answer at `temperature`.  A pass that starts inside the block samples at the thinking
                        # temperature and keeps the closing tag with it (an engine that reads the reply's picks
                        # switches inside the window); the tag also ends the pass, so the next one starts in the
                        # answer phase and takes the answer temperature even on a model that cannot switch.
                        pass_sampling = sampling
                        think_t = sampling.get("thinking_temperature") if sampling else None
                        in_thinking = parser.state == "reasoning" or (
                            self.dialect.thinks_in_blocks and parser.state == "between" and thought == 0 and not answered)
                        numeric = isinstance(think_t, (int, float)) and not isinstance(think_t, bool)
                        phase_thinking = numeric and float(think_t) >= 0 and thinking and in_thinking
                        phase_stopped = False
                        if phase_thinking:
                            pass_sampling = {**(sampling or {}), "temperature": float(think_t)}
                        elif sampling and ("thinking_temperature" in sampling or "think_close" in sampling):
                            pass_sampling = {k: v for k, v in sampling.items()
                                             if k not in ("thinking_temperature", "think_close", "think_close_seq")}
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
                        loop_reason = ""                # human-readable reason for the loop/stagnation wrap log line
                        reopened = False                # the wrap is for a second thinking block: write a forced call
                        asked = False                   # the wrap is the client's answer now
                        drained = False                 # the pass ran to the engine's DONE
                        resumed = False                 # stopped for answer now, but not at a point to close: go on
                        ended_thinking = False          # the turn ended inside the thinking
                        opens = False                   # the thinking is over: write the forced call's opening
                        try:
                            # a held-back tool argument can leave the stream silent for long: ping after a quiet spell
                            last_out = time.monotonic()
                            for t in gen:
                                # The engine settles a text prompt's output cap before its first token. It answers
                                # with the cap of this pass: only a number below what the pass asked for is a clip
                                # (the context's room), and it lowers the total. A pass capped by the thinking budget
                                # comes back as the budget and must not replace the client's cap.
                                if isinstance(ids, PromptText) and ids.n is not None and not pt_settled:
                                    pt_settled = True
                                    # the engine checked this pass's cap, which a thinking budget may have lowered:
                                    # the whole cap must fit before a token goes out, as an id prompt's does
                                    ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
                                    if not ids.clip and ctx > 0 and ids.n + CTX_SLACK + max_new > ctx:
                                        raise overflow_error(ids.n, max_new, ctx)
                                    if ids.max_new and ids.max_new < cap:
                                        max_new = min(max_new, n_pass0 + ids.max_new)
                                        cap = ids.max_new
                                        if thinking and budget_ready:   # a budget set from the cap the engine cut
                                            budget, budget_ready = budget_asked, False
                                    # When pass 1 was capped by the thinking budget (cap < room), ids.max_new came back
                                    # unclipped and max_new stayed at ctx - CTX_SLACK; lower it to the actual room left
                                    # after ids.n so a wrap-up continuation pass does not overflow the context (#595).
                                    if ids.clip:
                                        ctx_now = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
                                        room = ctx_now - CTX_SLACK - ids.n
                                        if room >= 1:
                                            max_new = min(max_new, n_pass0 + room)
                                if thinking and not budget_ready and (not isinstance(ids, PromptText) or ids.n is not None):
                                    budget = self.answer_budget(budget_req, max_new, budget)
                                    budget_ready = True
                                    # the pass the engine settled ends on the budget only if the budget is past its cap;
                                    # a block dialect is still "between" before its thinking block opens (same rule as may_think)
                                    capped = bool(budget) and may_think and budget - thought >= cap
                                if t is None:               # heartbeat
                                    if isinstance(ids, PromptText) and ids.n is not None and st.get("prompt_tokens") != ids.n:
                                        with self.status_lock:  # the engine has counted the prompt
                                            st.update(prompt_tokens=ids.n, max_tokens=max_new)
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.monotonic()
                                    yield "ping", None
                                    continue
                                n += 1
                                if t in self.stop_ids:
                                    if (parser.state == "reasoning" and not closed_early and not parser.buf
                                            and not detok.pending()):
                                        n -= 1              # the end token is not part of the reply
                                        ended_thinking = True
                                        break
                                    if (force and self.dialect.thinks_in_blocks and not parser.buf
                                            and not detok.pending() and parser.state in ("between", "content")):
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
                                if parser.state == "reasoning":
                                    run_n = run_n + 1 if t == run_id else 1
                                    run_id = t
                                else:
                                    run_n = 0
                                thinking_n += parser.state == "reasoning"
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                state0 = parser.state
                                evs = cut(parser.feed(piece))
                                if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs):
                                    answered = True
                                if lp_channels is not None:
                                    lp = logprob_entry(self.tok, t) if getattr(t, "lp", None) is not None else None
                                    for item in lp_channels.token(lp, state0, parser.state, evs):
                                        yield "logprobs", item
                                self._note(n, evs, st, rate)
                                if st.get("reused") is None:    # the prefix reuse, once the engine reports it
                                    run_last = getattr(self.engine, "last", None)
                                    if isinstance(run_last, dict) and run_last is not engine_last0 \
                                            and run_last.get("reused") is not None:
                                        with self.status_lock:
                                            st["reused"] = min(int(run_last["reused"]), len(ids))
                                last_print = self._progress(last_print, st=st)
                                for ev in evs:
                                    yield "event", ev
                                if evs:
                                    last_out = time.monotonic()
                                elif time.monotonic() - last_out >= KEEPALIVE_S:
                                    last_out = time.monotonic()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine
                                    break
                                think_stagnated = ""
                                if parser.state != "reasoning":
                                    if think_fences or think_fence_carry:
                                        think_fences, think_fence_carry = 0, ""
                                elif self.thinking_max_codeblocks and piece:
                                    scan = think_fence_carry + piece
                                    pos_f = 0
                                    while True:
                                        idx_f = scan.find("```", pos_f)
                                        if idx_f < 0:
                                            break
                                        think_fences += 1
                                        pos_f = idx_f + 3
                                    rem_f = scan[pos_f:]
                                    think_fence_carry = rem_f[-2:] if rem_f.endswith("`") else ""
                                    if (think_fences // 2) >= self.thinking_max_codeblocks and (think_fences % 2) == 0:
                                        think_stagnated = f"completed {think_fences // 2} code blocks"
                                if (((self.thinking_loop_tokens and run_n >= self.thinking_loop_tokens) or think_stagnated)
                                        and parser.state == "reasoning" and not parser.buf and not detok.pending()):
                                    wrap = looped = True
                                    loop_reason = think_stagnated or f"repeated one token {run_n} times"
                                    think_fences, think_fence_carry = 0, ""
                                    break
                                if reopen_force:
                                    if any(ev.kind in ("tool_start", "tool_call")
                                           or (ev.kind == "content" and (ev.text or "").strip()) for ev in evs):
                                        reopen_force = None  # the model answered or called on its own: leave it
                                    elif parser.state != "reasoning":
                                        left_thinking = left_thinking or was_thinking   # a block that thought, then closed
                                    else:
                                        if left_thinking and not parser.buf and not detok.pending():
                                            force, reopen_force = reopen_force, None
                                            wrap = reopened = True   # a second thinking block with nothing said: close it, write the call
                                            break
                                        was_thinking = True
                                if one_call and any(ev.kind == "tool_call" for ev in evs):
                                    finish = "stop"         # no second call after a forced one
                                    break
                                if phase_thinking and not phase_stopped and soft is not None \
                                        and parser.state != "reasoning" and not parser.buf and not detok.pending():
                                    soft.set()      # the tag closed the thinking: the next pass answers
                                    phase_stopped = True
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    # only at a clean point: no held tag or split character; a pass the budget caps
                                    # drains to its own DONE/BDONE and wraps after it (below)
                                    if thought >= budget and not over and not parser.buf and not detok.pending() \
                                            and not (capped and n - n_pass0 >= cap):
                                        _, live_room, _ = pass_effective(
                                            self.engine, pass_last0, cap, max_new, n, len(seg),
                                            rest_of_ctx=is_rest_of_ctx(), live=True,
                                        )
                                        if capped or soft is None or live_room - self.wrap_up_cost() < 2 * WRAP_SOFT_MAX:
                                            wrap = True
                                            break
                                        # the pass goes on past the budget: the engine stops at its own pace and the
                                        # tokens it still writes are kept, so the next pass extends what it holds
                                        soft.set()
                                        over = True
                                    elif over and thought >= budget + WRAP_SOFT_MAX and not parser.buf and not detok.pending():
                                        wrap = True     # the engine did not stop soon enough: the answer keeps its room
                                        break
                                if live is not None:
                                    live.state = "thinking" if (
                                        parser.state == "reasoning"
                                        or (thinking and parser.state == "between" and not answered)) else "answering"
                                    if live.answer_now.is_set() and parser.state == "reasoning":
                                        if soft is not None:
                                            soft.set()      # the close follows the engine's last token
                                        elif not parser.buf and not detok.pending():
                                            wrap = asked = True
                                            break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif ((parser.state == "content"
                                           or (self.dialect.thinks_in_blocks and state0 == "reasoning"
                                               and parser.state == "between"))
                                          and not parser.buf and not detok.pending()):
                                        opens = True    # at a clean point right after the thinking
                                        break
                            else:
                                drained = True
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
                            except EngineSilent as e:   # the STOP was never acknowledged
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                        run_last = getattr(self.engine, "last", None)
                        rest_of_ctx = is_rest_of_ctx()
                        pass_cap, room_left, pass_hit_cap = pass_effective(
                            self.engine, pass_last0, cap, max_new, n, len(seg),
                            rest_of_ctx=rest_of_ctx, drained=drained,
                        )
                        with self.status_lock:
                            st["run_windows"] = st["run_tokens"] = 0
                            if isinstance(run_last, dict) and run_last is not counted_last and run_last.get("windows"):
                                # the pass's windows as the engine counted them over all its runs (solo and slot)
                                st["windows"] = (st.get("windows") or 0) + run_last["windows"]
                                st["window_tokens"] = (st.get("window_tokens") or 0) + n - n_pass0
                                counted_last = run_last
                            if isinstance(run_last, dict) and run_last is not timed_last and run_last.get("decode_ms"):
                                # a request that took several passes (a thinking budget closed, answer now) decoded in all
                                # of them: its rate is every pass's tokens over every pass's time, not the last pass's
                                st["decode_ms"] = (st.get("decode_ms") or 0.0) + float(run_last["decode_ms"])
                                st["decoded"] = (st.get("decoded") or 0) + int(run_last.get("generated") or 0)
                                st["passes"] = (st.get("passes") or 0) + 1
                                timed_last = run_last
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
                        if drained and capped and not wrap and n - n_pass0 >= pass_cap and room_left >= 1 and not cancel.is_set():
                            if parser.state == "reasoning" and thought >= budget and not parser.buf and not detok.pending():
                                wrap = True             # the budget's last token: close the thinking
                            else:                       # a split tag or character, or the thinking ended on it
                                resumed = True
                        if drained and soft is not None and soft.is_set() and room_left >= 1 and not cancel.is_set():
                            if parser.state == "reasoning" and not parser.buf and not detok.pending():
                                wrap = True
                                asked = not over
                            else:                       # a split tag or character, or the thinking ended meanwhile
                                resumed = True
                        if (hold.armed and not cancel.is_set() and not (wrap or opens or ended_thinking or resumed
                                                                     or quoted) and parser.state == "content"
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # The reply may end in tool-call markup the parser read as no call (a name that is no tool,
                            # a block cut off, a block inside a code fence the reply left open).  Read the rest of the
                            # output here, as the end would: a whole call there goes out as one; a reply that ends in
                            # markup that is no call is written again, once, in place of it.
                            for ev in cut(parser.finish()):
                                yield "event", ev
                            parser_done = True
                            dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                            if dead is not None:
                                names = [x for x in markup_names(hold.text) if x not in declared]
                                kind = "rejected" if names else dead[1]
                                note = tool_retry_note(kind, names[:3], declared)
                                extra = self.tok.encode(IM_END + "\n<|im_start|>user\n" + note + IM_END
                                                        + "\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                                        parse_special=True)
                                if room_left - len(extra) >= TOOL_RETRY_MIN_ROOM:
                                    for ev in hold.split(dead[0]):   # its prose before that block goes out as it is
                                        yield "event", ev
                                    dropped = hold.drop()
                                    hold.armed = False          # one retry: its own reply goes out as it is written
                                    markup_retried = {"reason": kind, "chars": len(dropped), "names": names[:3]}
                                    print(f"[server] the reply ended in tool-call markup that is no call ({kind}"
                                          + (f": {', '.join(names[:3])}" if names else "")
                                          + f"; {len(dropped)} characters held back): writing the reply's end again"
                                          " once", flush=True)
                                    eos_dropped = max(0, (n - n_pass0) - len(seg))
                                    # the note replaces any uncounted EOS with its leading turn marker
                                    max_new -= len(extra) - (eos_dropped if rest_of_ctx else 0)
                                    prompt = prompt + seg + extra
                                    parser = self.dialect.parser(False, tools, stream_tools=stream_tools)
                                    detok, tail = Detokenizer(self.tok, self.marks), ""
                                    closed_early, force, budget = True, None, None
                                    parser_done, finish = False, "length"
                                    continue
                            break
                        if not (wrap or opens or ended_thinking or resumed or quoted) or cancel.is_set():
                            break
                        # budget reached or turn ended in thinking: close it and continue; the next prompt extends this
                        # one, so the engine keeps its prefix
                        forced_here = bool(force) and (ended_thinking or wrap)
                        close_n = 0
                        if ended_thinking:
                            closed_early = True
                            if self.dialect.thinks_in_blocks and force:
                                close_ids = self.tok.encode(self.dialect.reasoning_close, parse_special=True)
                                close_n = len(close_ids)
                                extra = close_ids + self.tok.encode(force, parse_special=True)
                            else:
                                extra = self.tok.encode(self.dialect.reasoning_close + (force or self.dialect.answer_lead),
                                                        parse_special=True)
                            force = None
                            if room_left - len(extra) < 1:
                                finish = "stop"
                                break
                            print("[server] the model ended while thinking, closing it for an answer", flush=True)
                        elif wrap:
                            budget = None
                            close = self.dialect.reasoning_close if looped or asked else \
                                (self.dialect.reasoning_wrap_up or self.dialect.reasoning_close)
                            def closing(text):
                                if self.dialect.thinks_in_blocks and force:
                                    ids = self.tok.encode(text, parse_special=True)
                                    return ids, len(ids), ids + self.tok.encode(force, parse_special=True)
                                return [], 0, self.tok.encode(text + (force or self.dialect.answer_lead), parse_special=True)
                            close_ids, close_n, extra = closing(close)
                            if close != self.dialect.reasoning_close and (
                                    room_left - len(extra) < 1 or not self.wrap_up_fits(n + room_left)):
                                # the wrap-up must not cost the answer its room: a small cap closes the thinking plainly
                                close_ids, close_n, extra = closing(self.dialect.reasoning_close)
                            force = None
                            if room_left - len(extra) < 1:
                                room_exhausted = True
                                break                   # no room to answer: "length"
                            if asked:
                                notice = f"answer now: closing the thinking after {thinking_n} tokens"
                            elif looped:
                                reason = loop_reason or f"repeated one token {run_n} times"
                                notice = f"thinking {reason}, ending it"
                            elif reopened:
                                notice = (f"thinking reopened after {thinking_n} tokens with no answer or call, "
                                          "closing it and forcing a call")
                            else:
                                notice = f"thinking budget reached ({thought} tokens), wrapping up"
                            print(paint(f"[server] {notice}", "dim"), flush=True)
                        elif resumed:
                            extra = []
                        elif quoted:
                            # the marker as text, so the prompt does not hand the model its own turn-end token
                            extra = self.tok.encode(marker, parse_special=False)
                            if room_left - len(extra) < 1:
                                finish = "stop"
                                break
                            print(f"[server] the answer ended inside a quote, continuing after {marker}", flush=True)
                        else:
                            # the thinking closed itself: the call opens after the blank line the template puts
                            # before a call (or after closing an open block on a block-structured dialect)
                            if self.dialect.thinks_in_blocks and parser.state == "content":
                                close_ids = self.tok.encode(self.dialect.reasoning_close, parse_special=True)
                                close_n = len(close_ids)
                                extra = close_ids + self.tok.encode(force, parse_special=True)
                            else:
                                text = "\n" * max(0, self.dialect.call_newlines - (len(tail) - len(tail.rstrip("\n")))) + force
                                extra = self.tok.encode(text, parse_special=True)
                            force = None
                            if room_left - len(extra) < 1:
                                room_exhausted = True
                                break                   # no room for the call: "length"
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state == "reasoning"
                            state0 = parser.state
                            evs = cut(parser.feed(detok.push(t)))
                            if not answered and any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs):
                                answered = True
                            if lp_channels is not None:       # written by the server: no entry of its own
                                for item in lp_channels.token(None, state0, parser.state, evs):
                                    yield "logprobs", item
                            self._note(n, evs, st, rate)
                            for ev in evs:
                                yield "event", ev
                        # After a forced close the answer block is open, but the model can still write the thinking
                        # header itself and refill the whole window with thought (issue #588).  Ban it for the rest of
                        # the turn.  Not for a batched engine (one bias map serves every slot of the batch) and not
                        # for an engine that reports a context without logit_bias (an older engine ignores it).
                        if (ended_thinking or wrap) and self.dialect.reasoning_ban and not getattr(self.engine, "batch", 0):
                            einfo = getattr(self.engine, "info", None)
                            if not (isinstance(einfo, dict) and "context" in einfo and not einfo.get("logit_bias")):
                                ban_ids = self.tok.encode(self.dialect.reasoning_ban, parse_special=True)
                                if ban_ids:
                                    bias = dict(sampling.get(BIAS_KEY) or {})
                                    for tid in ban_ids:
                                        bias[tid] = -100.0
                                    sampling = {**sampling, BIAS_KEY: bias}
                        if live is not None:
                            live.state = "thinking" if (
                                parser.state == "reasoning"
                                or (thinking and parser.state == "between" and not answered)) else "answering"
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
                    # settle status and history under the fifo, before the next request sets its own
                    with self.status_lock:
                        if st.get("busy"):
                            # same object as before: no DONE arrived
                            last = dict(getattr(self.engine, "last", {}) or {}) \
                                if getattr(self.engine, "last", None) is not engine_last0 else {}
                            if (st.get("passes") or 0) > 1 and last.get("decode_ms") is not None:
                                last["decode_ms"], last["generated"] = st["decode_ms"], st["decoded"]
                            timings = self._finish_request(
                                st, path, ids=ids, n=n, finish=finish, cancel=cancel, last=last, before=before,
                                reused0=reused0, prompt_ms0=prompt_ms0, arrived=arrived,
                                admitted=stamps.get("admitted"), kv_refused=kv_refused,
                            )
                            if finish == "length" and parser.state == "reasoning":
                                print("[server] warning: max tokens reached while thinking, no answer "
                                      "(set reasoning_budget_tokens, or start with --reasoning-budget-tokens)",
                                      flush=True)
                            if DEBUG and raw_ids:
                                print(f"[server] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                        st["busy"] = False
                        st.pop("tail", None)                     # drop the tail once done
                        st.pop("tool", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:              # the newest request still running
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
                                self.status.pop("tool", None)
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
        if parser_done:
            last_evs = []
        elif finish == "length" and isinstance(parser, OutputParser):
            last_evs = cut(parser.finish(capped=True))  # a call the cap cut is dropped, not sent as text
        else:
            last_evs = cut(parser.finish())
        if stops is not None and stops.hit is not None and finish == "length":
            finish = "stop"
        if lp_channels is not None:
            if stops is not None and stops.hit is not None:
                lp_channels.pending.clear()             # the stop string's tokens: not in the answer
            for item in lp_channels.finish(last_evs):
                yield "logprobs", item
        for ev in last_evs:
            yield "event", ev
        for ev in hold.release():                          # the reply's own end: nothing held back any more
            yield "event", ev
        if stops is not None and stops.hit is None and stops.held:
            yield "event", Event("content", stops.flush())     # the held tail was not a stop string
        # prompt_tokens: the engine's count, now known; a text prompt's length before the engine reads it is an estimate
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n, "prompt_tokens": len(ids)}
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
