"""A request's prompt: rendering, thinking switches, encoding, images and video, fitting, and its progress lines."""
from __future__ import annotations

import contextlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from serve.api.grammar import tool_grammar_enabled
from serve.engine.errors import EngineStarting, ModelBusy
from serve.frontend import (EFFORT_TIERS, VIDEO_SAMPLING, ToolsWithDeferred, effort_kwargs, forced_call, images_of,
                            mark_think_literals, media_of, unmark_think_literals)
from serve.prompt import (CTX_SLACK, ContextOverflow, PromptText, log_shortening, overflow_error, pictures_error,
                          replace_surrogates, room_error)
from serve.prompt_prefix_cache import PromptPrefixCache
from serve.engine.image_source import POLICY, USAGE as IMAGE_USAGE, VIDEO as VIDEO_KIND, ImageRefused
from serve.engine.media_file import image_memo
from serve.engine.vision import IMAGE_WAITING_BYTES, VIDEO_REQUEST_BYTES, _unlink_quietly
from serve.engine.vision_debug import image_size
from serve.service_core import EFFORT_TEXT, LIVE_EVERY_S, LIVE_MIN_S, READ_PRINT_EVERY, _refuse_images, slot_tag


# what an earlier picture or video that cannot be read becomes in the prompt
OMITTED_IMAGE = "[image omitted: it could not be read]"
OMITTED_VIDEO = "[video omitted: it could not be read]"


def continued_reply(messages, thinking: bool) -> tuple[list, str]:
    """(the messages to render, the begun reply): a conversation that ends with the assistant's own text, no calls in it,
    with thinking off, asks the model to go on writing that reply (llama.cpp's prefill), so the last message is no turn of
    its own but the start of the reply after its header.  Anything else renders as it is, with no begun reply.  Thinking
    on is left alone: the reply's header opens the thinking, and a begun answer has no place before it."""
    if not messages or thinking:
        return messages, ""
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant" or last.get("tool_calls"):
        return messages, ""
    content = last.get("content")
    if isinstance(content, list):
        if not all(isinstance(p, dict) and p.get("type") in ("text", "output_text", None) for p in content):
            return messages, ""
        content = "".join(str(p.get("text") or "") for p in content)
    if not isinstance(content, str):
        return messages, ""
    return list(messages[:-1]), str(content)


@dataclass(frozen=True)
class _DisabledTools:
    """Declarations kept in the prompt prefix on a turn that cannot call them."""
    declarations: list[dict]


class ServicePrompt:
    """Service's prompt work: render and encode a request, place its media, fit it, note it and report progress."""

    def chat_tools(self, choice, tools, raw_tools=None):
        """Resolve tool choice once for prompt rendering, reply parsing and the forced opening."""
        def opening(name):
            guarded = self.grammar_engine and tool_grammar_enabled(self.grammar, raw_tools, tools)
            if name is None and guarded:
                return self.dialect.required_opening(tools, lambda text: self.tok.encode(text, parse_special=False))
            if name and not guarded:
                return self.dialect.unguarded_opening(name, tools)
            return self.dialect.forced_opening(name)

        offered, force = forced_call(choice, tools, opening)
        prompt_tools = _DisabledTools(tools) if tools and offered is None else tools
        return prompt_tools, offered, force

    def template_args(self, kwargs) -> dict:
        """The request's template kwargs as the model's template takes them."""
        kwargs = self.minimal_off(kwargs)
        if kwargs.get("reasoning_effort") not in (None, ""):
            kwargs = dict(kwargs, reasoning_effort=self.dialect.effort_level(kwargs["reasoning_effort"]))
        if self.terse and self.dialect.terse_block and "terse" not in kwargs:
            kwargs = dict(kwargs, terse=True)              # the server's terse default; a request's own value wins
        return self.dialect.template_kwargs(kwargs)

    def effort_tiers(self) -> tuple[list[str], str | None]:
        """(supported efforts, default effort) of this model, read from what its template does with each. Every client
        tier (`EFFORT_TIERS`, highest first) and `none` takes the request's path (`effort_kwargs`, `thinking_kwargs`,
        `render_text`) on a probe conversation; tiers that render the same prompt are one level, named by the dialect's
        resolved tier name where it is a client tier (else the highest client tier that reaches it). `minimal` is
        thinking off, so not a level, where the template has no such level; a tier the template refuses is not listed,
        and `none` comes last. The default is the level a request naming no effort renders as (the server's
        `--reasoning-effort` when set): `none` when it is thinking off, `None` for a model with no effort levels."""
        if not self.dialect.caps["supports_reasoning_effort"]:
            return ["none"], None
        key = (self.template, self.dialect, self.reasoning_effort)
        if self._effort_probe is not None and self._effort_probe[0] == key:
            return self._effort_probe[1]
        probe = [{"role": "user", "content": "hi"}]

        def request(spelling) -> tuple[dict, str | None]:
            """The kwargs a request naming `spelling` renders with, and that prompt (None: the template refuses it)."""
            kwargs = self.thinking_kwargs(effort_kwargs(spelling) if spelling else {})
            try:
                return kwargs, self.render_text(probe, None, kwargs)[0]
            except ValueError:
                return kwargs, None

        rejected = []
        levels: dict[str, str] = {}                  # rendered prompt -> the dialect's own tier name (highest first)
        for tier in EFFORT_TIERS:
            kwargs, rendered = request(tier)
            native_kwargs = self.dialect.template_kwargs({"enable_thinking": True, "reasoning_effort": tier})
            try:
                self.template.render(probe, None, **native_kwargs)
            except ValueError:
                rejected.append(tier)
            if rendered is not None and kwargs.get("enable_thinking") is not False:
                eff = kwargs.get("reasoning_effort")
                native = self.dialect.effort_level(eff) if eff not in (None, "") else tier
                label = native if isinstance(native, str) and native in EFFORT_TIERS else tier
                levels.setdefault(rendered, label)
        kwargs, rendered = request(None)
        default = "none" if kwargs.get("enable_thinking") is False else levels.get(rendered)
        # a template whose `none` still thinks (`none_effort`) and renders what a listed tier renders, as Mistral 5's does (it has no
        # switch: `none` asks for `low`), has no thinking-off level to list
        none_same = self.dialect.none_effort and request("none")[1] in levels
        if none_same and default == "none":
            default = levels[request("none")[1]]
        result = ([*levels.values(), *([] if none_same else ["none"])], default)
        self._effort_probe = (key, result, tuple(reversed(rejected)))
        return result

    def supported_efforts(self) -> list[str]:
        return self.effort_tiers()[0]

    def default_effort(self) -> str | None:
        return self.effort_tiers()[1]

    def reasoning_entry(self) -> dict:
        """The `reasoning` object of this model's row in /v1/models."""
        supported, default = self.effort_tiers()
        return {"supported_efforts": supported, "default_effort": default}

    def effort_caps(self) -> dict:
        """The reasoning-effort fields from llama.cpp's /props `chat_template_caps`."""
        if not self.dialect.caps["supports_reasoning_effort"]:
            return {"reasoning_effort_levels": [], "reasoning_effort_rejected": []}
        supported = self.supported_efforts()
        levels = [tier for tier in reversed(supported) if tier != "none"]
        return {"reasoning_effort_levels": levels,
                "reasoning_effort_rejected": list(self._effort_probe[2]) if levels else []}

    def render_prompt(self, messages, tools, kwargs) -> str:
        """Render the template. With `effort_end`, a non-default effort is rendered as the default up to the answer
        (same prefix, cache kept) and follows as a short system turn right before it."""
        kwargs = self.template_args(kwargs)
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False
        if not self.effort_end or not self.dialect.effort_turn or (not off and effort in (None, "", "xhigh", "high")):
            return self.template.render(messages, tools=tools, **kwargs)
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template that cannot be split: render as asked
            return full
        tail = "" if off else self.dialect.effort_turn.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def render_text(self, messages, tools, kwargs) -> tuple[str, list, list]:
        """(prompt, plain, cuts): the rendered prompt, the character spans in it where special-token text stays plain
        text, and the offsets where tokenizing starts afresh. A template of segments (a model's own encoder) says both:
        its data segments are text, and each segment is tokenized on its own as the model's tokenizer does. Otherwise
        think tags and control-token text inside messages are text, only the template's own are special, and the
        prompt is tokenized whole.
        A reply the request has begun (continued_reply) follows the reply's header as plain text, tokenized afresh from
        its start as the model's own reply would be: the model goes on writing it."""
        prompt, plain, cuts = self._render_segments(messages, tools, kwargs)
        return replace_surrogates(prompt), plain, cuts

    def _render_segments(self, messages, tools, kwargs) -> tuple[str, list, list]:
        messages, lead = continued_reply(messages, self.thinking_on(kwargs))
        disabled = isinstance(tools, _DisabledTools)
        if disabled:
            tools = tools.declarations
        if isinstance(tools, ToolsWithDeferred):
            tools = tools.eager
        if disabled and tools:
            # State the restriction after the shared history, before any assistant prefill.
            role = "system" if self.dialect.late_system else "user"
            messages = [*messages, {"role": role, "content": "Do not call tools on this turn. Answer directly."}]
        segmented = getattr(self.template, "render_spans", None)
        if segmented is not None:
            prompt, plain, cuts = segmented(messages, tools=tools, **self.template_args(kwargs))
        else:
            marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
            prompt = self.render_prompt(marked, marked_tools, kwargs)
            prompt, plain = unmark_think_literals(prompt, self.literals) if changed else (prompt, [])
            cuts = []
        if not lead:
            return prompt, plain, cuts
        start = len(prompt)
        return (prompt + lead, list(plain) + [(start, start + len(lead))],
                list(cuts) + ([start] if start else []))

    def thinking_on(self, kwargs: dict, force=None) -> bool:
        """Whether the reply may open a thinking block. A request's thinking off bans it, except on a template with
        its own `none` level (Inkling 2): there the level turns thinking down and the model still opens a short block,
        so banning the block as well changes the reply (a call turn opens as text and ends, #980). When a forced tool
        call is already prefilled onto the prompt with thinking off, the reply starts inside that call, not thinking."""
        if kwargs.get("enable_thinking", True) is not False:
            return True
        if force:
            return False
        return self.dialect.none_effort

    def minimal_off(self, kwargs: dict) -> dict:
        """`minimal` as thinking off, for a template without that level."""
        if kwargs.get("reasoning_effort") != "minimal" or self.dialect.minimal_effort:
            return kwargs
        return {**{k: v for k, v in kwargs.items() if k != "reasoning_effort"}, "enable_thinking": False}

    def thinking_kwargs(self, kwargs: dict) -> dict:
        """The request's template kwargs, with the server's default effort when it names no effort and no thinking
        switch (a request's budget already named a level); `minimal` is thinking off for a template without that level."""
        kwargs = self.minimal_off(kwargs)
        if self.reasoning_effort is None or "reasoning_effort" in kwargs or "enable_thinking" in kwargs:
            return kwargs
        return {**kwargs, **effort_kwargs(self.reasoning_effort)}

    def encode_prompt(self, messages, tools, kwargs, videos=None, force=None) -> list[int]:
        """The rendered, tokenized prompt (see render_text). `videos`: the text standing for each video in prompt order,
        put in place of the template's marker before the prompt is tokenized, so its timestamps are tokenized with the
        text around them as the reference processor's are. `force` (frontend.forced_call): with thinking off, the
        forced call's opening ends the prompt, as a generation reads it."""
        kwargs = self.thinking_kwargs(kwargs)
        prompt, plain, cuts = self.render_text(messages, tools, kwargs)
        if videos is not None:
            prompt, plain, cuts = self._splice_videos(prompt, plain, cuts, videos)
        if not plain and not cuts:
            ids = self.tok.encode(prompt, parse_special=True)
        else:
            ids = self.tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts)
        if force and kwargs.get("enable_thinking", True) is False:
            ids = ids + self.tok.encode(self.dialect.nothink_lead + force, parse_special=True)
        return ids

    def _splice_videos(self, prompt: str, plain: list, cuts: list, videos: list[str]) -> tuple[str, list, list]:
        """Each of the template's video markers replaced by its video's text, in order; the plain spans and cuts after
        each move with it. A marker inside message text is plain text, not a video's (render_text marked it)."""
        marker = self.dialect.video_marker
        found, at = [], 0
        while (j := prompt.find(marker, at)) >= 0:
            if not any(a < j + len(marker) and j < b for a, b in plain):
                found.append(j)
            at = j + 1
        if len(found) != len(videos):
            _refuse_images("the prompt and its videos do not match")
        out, at = [], 0
        for j, text in zip(found, videos):
            out += [prompt[at:j], text]
            at = j + len(marker)
        out.append(prompt[at:])
        growth = [(j, len(text) - len(marker)) for j, text in zip(found, videos)]

        def moved(a):
            return a + sum(d for j, d in growth if j < a)
        return "".join(out), [(moved(a), b + moved(a) - a) for a, b in plain], [moved(c) for c in cuts]

    def video_on(self) -> bool:
        """Video input works: image input is on, the model reads video and its encoder found FFmpeg."""
        if self.vision is None or not self.dialect.video_pad:
            return False
        state = getattr(self.vision, "video_state", lambda: None)()
        return bool(state) and state.startswith("on")

    def _check_videos(self, items) -> None:
        """Check video support, sources and per-part options before reading any media."""
        if self.vision is not None and not self.dialect.video_pad:
            _refuse_images("this model reads no video")
        for item in items:
            if item["role"] == "system":
                _refuse_images("a system prompt cannot hold a video")
            if not item.get("source"):
                _refuse_images(VIDEO_KIND.usage)
            fps, frames = item.get("fps"), item.get("max_frames")
            if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps <= 60):
                _refuse_images(f"a video's fps must be a number above 0 and at most 60, not {fps!r}")
            if frames is not None and (isinstance(frames, bool) or not isinstance(frames, int) or not 4 <= frames <= 768):
                _refuse_images(f"a video's max_frames must be a whole number from 4 to 768, not {frames!r}")
            offset = item.get("timestamp_offset")
            if offset is not None and (isinstance(offset, bool) or not isinstance(offset, (int, float))
                                       or not 0 <= offset <= sys.float_info.max):
                _refuse_images("a video's timestamp_offset must be a finite nonnegative number of seconds")

    def _video_state_check(self) -> None:
        """Refuse the video when the encoder process reads none (no FFmpeg found); the reason is its own."""
        if self.vision is None:                        # no encoder to ask: _encode_media refuses
            return
        state = getattr(self.vision, "video_state", lambda: None)() or "off its encoder has not said whether it reads video"
        if not state.startswith("on"):
            _refuse_images("this server cannot read video: " + state[4:].strip())

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, image_access=None):
        """Return (ids, thinking, max_new); an unset or non-positive max_new means the rest of the context.
        `force` (frontend.forced_call): the opening of the call the reply must make.  Without thinking it ends the
        prompt; with thinking, run() writes it once the thinking is over.  `image_access`: what this request's
        connection may name as an image; without one, the remote policy."""
        self.embeddings.path, self.embeddings.counts = None, False
        kwargs = self.thinking_kwargs(kwargs)
        try:
            return self._prepare(messages, tools, kwargs, max_new, force, image_access or self.image_sources)
        except BaseException:
            self.drop_embeddings()
            raise

    def drop_embeddings(self) -> None:
        """Remove the file of rows this thread's request was given for its images, if it is still there. A run removes it
        at its end; a request whose client left before the run began (a stream's first event) ends here."""
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path:
            _unlink_quietly(Path(path))

    def output_cap(self, requested: int) -> int:
        """Apply the model ceiling after resolving defaults, before enforcing context overflow."""
        return min(requested, self.max_output_tokens) if self.max_output_tokens else requested

    def floored_cap(self, requested: int, bound: int) -> int:
        """An explicit cap raised to the model floor, then under the ceiling and `bound`: the room known at this
        point. A cap at or above the floor takes the ceiling alone, so an overshoot past `bound` still reaches the
        context check; only a cap the floor itself lifts is held to `bound`. Zero floor, or no room in `bound` to
        floor into, takes the ceiling alone."""
        if not self.min_output_tokens or requested >= self.min_output_tokens or bound < 1:
            return self.output_cap(requested)
        return min(self.output_cap(self.min_output_tokens), bound)

    def _prepare_text(self, messages, tools, kwargs, max_new, force):
        """The text path: the engine tokenizes, so the server sends the rendered prompt as it is and settles the
        answer cap with the engine (clip: cut to the room the context leaves)."""
        # PromptText handles any surrogates when it measures the wire payload.
        text, plain, cuts = self._render_segments(messages, tools, kwargs)
        tail = self.dialect.nothink_lead + force if force and kwargs.get("enable_thinking", True) is False else ""
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        unset = max_new is None or max_new <= 0
        if unset:
            max_new = self.output_cap(ctx - CTX_SLACK)
        else:
            max_new = self.floored_cap(max_new, ctx - CTX_SLACK)
        prompt = PromptText(self.tok, text + tail, plain, tail, clip=unset or self.fit_max_tokens, cuts=cuts)
        prompt.max_new = max_new
        if self.fit_max_tokens and not unset:
            prompt.asked_max_new = max_new
        return prompt, self.thinking_on(kwargs, force), max_new

    def _check_images(self, messages, images) -> None:
        """Refuse, before rendering, a request whose images cannot reach the prompt."""
        if images_of(m for m in messages if m.get("role") == "system"):
            _refuse_images("a system prompt cannot hold an image")
        if not all(images):
            _refuse_images(IMAGE_USAGE)

    def count_media_tokens(self, messages, tools, kwargs, force, image_access, media):
        """Count even an over-context prompt. No generation will consume the embeddings."""
        self.embeddings.path, self.embeddings.counts = None, True
        try:
            return len(self._prompt_ids(messages, tools, self.thinking_kwargs(kwargs), force, image_access, media))
        finally:
            self.drop_embeddings()

    def _prepare(self, messages, tools, kwargs, max_new, force, image_access):
        media = media_of(messages)
        if not media and getattr(self.engine, "takes_text", False):
            return self._prepare_text(messages, tools, kwargs, max_new, force)
        ids = self._prompt_ids(messages, tools, kwargs, force, image_access, media)
        return self._fit(ids, kwargs, max_new, force=force)

    def _prompt_ids(self, messages, tools, kwargs, force, image_access, media, retry=True):
        images = [item["source"] for item in media if item["type"] == "image"]
        videos = [item for item in media if item["type"] == "video"]
        if images:
            self._check_images(messages, images)
        if videos:
            self._check_videos(videos)
            if getattr(self.vision, "in_engine", False):   # the engine's encoder says whether it reads video
                with self.fifo:
                    self.ensure_loaded()
            self._video_state_check()
        results, spliced = [], None
        if media:
            try:
                results, ms = self._encode_media(media, images, videos, image_access)
            except ContextOverflow as e:                # of the pictures alone: the text's tokens come on top
                text = self.encode_prompt(messages, tools, kwargs, [""] * len(videos) if videos else None, force)
                e.prompt += len(text) - len(images)
                print(f"[server] error: {e}", flush=True)
                raise
            except ValueError as e:                     # a refused image or video: the client gets the 400
                kept = self._without_unreadable(messages, image_access) if retry else None
                if kept is None:
                    print(f"[server] error: {e.log_line if isinstance(e, ImageRefused) else e}", flush=True)
                    raise
                return self._prompt_ids(kept, tools, kwargs, force, image_access, media_of(kept), retry=False)
            tokens = sum(r for r in results if isinstance(r, int))
            print(f"[server] images={len(images)} videos={len(videos)} image_tokens={tokens} "
                  f"vision_mode={self.vision.mode} media_ms={ms:.1f}", flush=True)
            # each video's marker becomes its groups' text before the prompt is tokenized
            if videos:
                spliced = []
                for item, result in zip(media, results):
                    if item["type"] == "video":
                        offset = item.get("timestamp_offset")
                        # Cached group times stay relative to the clip.
                        times = [t + offset for t in result.times] if offset else result.times
                        spliced.append(self.dialect.video_text(times, result.rows))
        img_counts = tuple(r for r in results if isinstance(r, int)) if images else None
        if media and type(self).encode_prompt is ServicePrompt.encode_prompt and "encode_prompt" not in self.__dict__:
            return self._encode_prompt_cached(messages, tools, kwargs, spliced, force, img_counts)
        ids = self.encode_prompt(messages, tools, kwargs, spliced, force)
        if images:
            ids = self._expand_images(ids, list(img_counts))
        return ids

    def _encode_prompt_cached(self, messages, tools, kwargs, videos=None, force=None, img_counts=None):
        cache = getattr(self, "_prompt_prefix_cache", None)
        if cache is None:
            cache = PromptPrefixCache(max_entries=8)
            self._prompt_prefix_cache = cache
        kwargs = self.thinking_kwargs(kwargs)
        prompt, plain, cuts = self.render_text(messages, tools, kwargs)
        if videos is not None:
            prompt, plain, cuts = self._splice_videos(prompt, plain, cuts, videos)
        tail_ids = ()
        if force and kwargs.get("enable_thinking", True) is False:
            tail_ids = tuple(self.tok.encode(self.dialect.nothink_lead + force, parse_special=True))
        img_spec = None
        if img_counts is not None:
            pad = self.tok.encode(self.dialect.image_pad, parse_special=True)[0]
            start = self.tok.encode(self.dialect.image_start, parse_special=True)[0] if self.dialect.image_start else None
            literal = tuple(self.tok.encode(self.dialect.image_pad, parse_special=False))
            img_spec = (pad, start, literal)
        return cache.encode(
            self.tok,
            prompt,
            plain,
            cuts,
            tail_ids=tail_ids,
            img_counts=img_counts,
            img_spec=img_spec,
            expand_fn=lambda p, cnt: self.dialect.image_ids(self.tok, p, cnt),
            refuse_fn=_refuse_images,
        )

    def _expand_images(self, ids: list[int], counts: list[int]) -> list[int]:
        """Each image's pad expanded to one per image token; a pad not after <|vision_start|> is message text."""
        pad = self.tok.encode(self.dialect.image_pad, parse_special=True)[0]
        start = self.tok.encode(self.dialect.image_start, parse_special=True)[0] if self.dialect.image_start else None
        literal = self.tok.encode(self.dialect.image_pad, parse_special=False)
        out, k = [], 0
        for j, t in enumerate(ids):
            if t == pad and (start is None or (j > 0 and ids[j - 1] == start)):
                if k == len(counts):                    # more markers than images
                    _refuse_images("the prompt and its images do not match")
                out += self.dialect.image_ids(self.tok, pad, counts[k])
                k += 1
            elif t == pad:
                out += literal
            else:
                out.append(t)
        if k != len(counts):
            _refuse_images("the prompt and its images do not match")
        return out

    def _fit(self, ids, kwargs, max_new, force=None):
        """(ids, thinking, max_new) with the answer cap settled against the context."""
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # starting, not an oversized prompt
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            # a failed restart leaves max_context 0: use the last known context so run() can restart the engine
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        unset = max_new is None or max_new <= 0
        if room < 1 and (unset or self.fit_max_tokens):
            raise room_error(len(ids), ctx)
        max_new = self.output_cap(room) if unset else self.floored_cap(max_new, room)
        if max_new > room:
            if not self.fit_max_tokens:
                raise overflow_error(len(ids), max_new, ctx)
            log_shortening(max_new, room, len(ids), ctx)
            max_new = max(1, room)          # fit_max_tokens: shorten rather than 400
        return ids, self.thinking_on(kwargs, force), max_new

    @staticmethod
    def _set_reused_from_progress(s: dict, pp: dict) -> None:
        """Record the active read's RESUME prefix count on `s` once, until DONE reports the final value."""
        cache = pp.get("cache")
        if s.get("reused") is None and isinstance(cache, int) and not isinstance(cache, bool) and cache >= 0:
            s["reused"] = min(cache, int(s.get("prompt_tokens") or cache))

    def _note_read_reused(self, st=None) -> None:
        """Publish this thread's RESUME prefix count on `st` during prefill so /slots can distinguish
        cached prefix tokens from newly read ones before the first generated token."""
        progress = getattr(self.engine, "prompt_progress", None)
        pp = (progress() or {}) if callable(progress) else {}
        cache = pp.get("cache")
        if not isinstance(cache, int) or isinstance(cache, bool) or cache < 0:
            return
        with self.status_lock:
            s = self.status if st is None else st
            if s.get("first_token") is None:
                self._set_reused_from_progress(s, pp)

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            run_windows = getattr(self.engine, "window_stats", None)
            if run_windows is not None:                  # the run in progress: its windows are known at its end
                s["run_windows"], s["run_tokens"] = run_windows()
            if s.get("first_token") is None:
                s["first_token"] = time.time()
                # the read time as the engine's last progress line has it; its DONE line gives the exact one later
                progress = getattr(self.engine, "prompt_progress", None)
                pp = (progress() or {}) if callable(progress) else {}
                ms = pp.get("ms")
                s["prompt_ms"] = round(ms, 1) if isinstance(ms, (int, float)) else s.get("prompt_ms")
                # the reused prefix as the engine's RESUME line said it, until its DONE line gives it
                self._set_reused_from_progress(s, pp)
            (self.rate if rate is None else rate).append((time.time(), n))   # live rate window
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _slot_of(self, st) -> int | None:
        """The slot a running request holds, as the slot table shows it (the lowest free one, kept to its end).
        Call with status_lock held."""
        total = max(1, int(getattr(self.engine, "batch", 0) or 0))
        if st.get("slot") is None or st["slot"] >= total:
            taken = {o["slot"] for o, _ in self.live_reqs.values()
                     if o is not st and o.get("slot") is not None and o["slot"] < total}
            st["slot"] = next((i for i in range(total) if i not in taken), None)
        return st["slot"]

    def live_line(self, now: float) -> str | None:
        """One line for every request that is generating; None when none is."""
        with self.status_lock:
            reqs = list(self.live_reqs.values()) or ([(self.status, list(self.rate))] if self.status.get("busy") else [])
            rows = []
            for st, rate in sorted(reqs, key=lambda x: x[0].get("started") or 0):
                if not st.get("busy") or st.get("first_token") is None:
                    continue
                slot = self._slot_of(st)
                rows.append((-1 if slot is None else slot, dict(st), list(rate)))
        if not rows:
            return None
        parts = []
        total: float | None = 0.0
        for slot, st, rate in sorted(rows, key=lambda r: r[0]):
            seen = now - st["first_token"]
            # the same last-RATE_WINDOW_S definition as the header's live.tok_s, not the mean since the
            # first token: too soon after the first token for a rate, until LIVE_MIN_S has passed
            rate = self._rate_of(st, rate, now) if seen >= LIVE_MIN_S else None
            # A partial sum would understate throughput while another slot warms up.
            total = total + rate if total is not None and rate is not None else None
            parts.append(f"{slot_tag(None if slot < 0 else slot)} tg={st['generated']}/{st.get('max_tokens')}"
                         + (f" {rate:.1f}t/s" if rate is not None else ""))
        speed = f"{total:.0f}t/s" if total is not None else "--"
        return "[server] live | " + " | ".join(parts) + f" | total {speed}"

    def _progress(self, last_print, every=1.0, st=None):
        """Print progress while a request runs: its prompt read, then the shared live line. The common case, nothing
        due, takes no lock and copies nothing: the two fields that decide it are plain scalar reads."""
        now = time.time()
        s = self.status if st is None else st
        if now - last_print < (READ_PRINT_EVERY if s.get("first_token") is None else every):
            return last_print
        if s.get("first_token") is None:
            with self.status_lock:
                cur = st if st is not None else self.status
                slot = self._slot_of(cur)
                prompt_tokens, started = cur.get("prompt_tokens", 0), cur.get("started", now)
            pr = getattr(self.engine, "progress", None)   # (position, prompt tokens); a reused prefix counts as read
            if pr and not getattr(self.engine, "owns_progress", True):
                pr = None   # a waiting slot also sends heartbeats while another slot reads
            done = f"{pr[0]}/{pr[1]}" if pr and pr[1] else f"{prompt_tokens}"   # as read
            # the engine's average over the tokens it read for this request (a reused prefix is not in it)
            pp = getattr(self.engine, "prefill_tok_s_mean", None) if pr and pr[1] else None
            speed = f" {pp:.0f}t/s" if pp and pp > 0 else ""
            print(f"[server] {slot_tag(slot)} read  pp={done}{speed} {now - started:.0f}s", flush=True)
        else:
            with self.live_lock:
                due = now - self.live_at >= LIVE_EVERY_S
                if due:
                    self.live_at = now
            line = self.live_line(now) if due else None
            if line:
                print(line, flush=True)
        return now

    def _without_unreadable(self, messages, image_access) -> list | None:
        """The conversation with each earlier picture or video that cannot be read on its own replaced by a note; None
        when there is none. Clients resend the whole conversation every turn, so one that does not read (a file gone, a
        link expired, a format another server took, a video past the encoder's limits) would fail every later request.
        Those from the last user message on, when the model has not replied after them, are the turn being asked and keep
        the refusal, as does a source the server's policy refuses in any turn. The note is the same every turn, so a
        reused prompt prefix stays valid. A server without vision reads none of them."""
        replied = max((i for i, m in enumerate(messages[:-1]) if m.get("role") == "assistant"), default=-1)
        asked = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        refusal_of: dict[tuple, ValueError | None] = {}
        out, left_out, unread = list(messages), False, 0
        for i, m in enumerate(messages[:max(asked, replied + 1)]):
            content = m.get("content")
            if not isinstance(content, list):
                continue
            parts = list(content)
            for n, item in enumerate(parts):
                if not isinstance(item, dict) or item.get("type") not in ("image", "video"):
                    continue
                what, note = ("picture", OMITTED_IMAGE) if item["type"] == "image" else ("video", OMITTED_VIDEO)
                if self.vision is None:
                    # With no read there is no policy verdict: only a source every policy lets through is left out.
                    source = item["source"]
                    if not (image_access.local or isinstance(source, str) and source[:5].lower() == "data:"):
                        return None
                    unread += 1
                else:
                    key = tuple(sorted(item.items()))     # a video's sampling is part of what is read
                    if key not in refusal_of:
                        refusal_of[key] = self._unreadable(item, image_access)
                    e = refusal_of[key]
                    if e is None:
                        continue
                    if str(e).startswith(POLICY):
                        return None
                    why = e.log_line if isinstance(e, ImageRefused) else e
                    print(f"[server] warning: an earlier {m.get('role')} {what} was left out of the prompt: {why}",
                          flush=True)
                parts[n] = {"type": "text", "text": note}
                out[i] = {**m, "content": parts}
                left_out = True
        if unread:
            print(f"[server] warning: earlier media was left out of the prompt ({unread} in all): this server was "
                  "started without image input (--vision)", flush=True)
        return out if left_out else None

    def _unreadable(self, item, image_access) -> ValueError | None:
        """The refusal one picture or video gets when read and encoded alone; None when it reads (its rows are then
        cached)."""
        images, videos = ([item["source"]], []) if item["type"] == "image" else ([], [item])
        try:
            self._encode_media([item], images, videos, image_access)
        except ValueError as e:
            return e
        finally:
            self.drop_embeddings()
        return None

    def _encode_media(self, media, images, videos, image_access) -> tuple[list, float]:
        """The request's images and videos read and encoded into one embeddings file in prompt order
        (self.embeddings.path); per item its result (an image's token count, a video's VideoRows), and the ms the
        encode took. A refusal is raised for the caller to log."""
        if self.vision is None:
            raise ValueError("this server was started without image input (--vision), so it cannot read "
                             + ("images" if images else "videos"))
        from serve import service
        if service.DEBUG and images:
            from serve.engine.vision_debug import reporting
            with reporting(len(images)):
                return self._encode_items(media, images, videos, image_access)
        return self._encode_items(media, images, videos, image_access)

    @contextlib.contextmanager
    def _queued(self):
        """A request that waits, for what must not unload the engine under it."""
        with self.status_lock:
            self.status["queued"] += 1
        try:
            yield
        finally:
            with self.status_lock:
                self.status["queued"] -= 1

    def _too_long(self, rows: dict[int, int], images: list[bytes]) -> ContextOverflow | None:
        """The refusal of a prompt whose pictures read so far (`rows` by place) do not fit the context, before the others are."""
        ctx = self.engine.max_context
        if 0 < ctx < sum(rows.values()) and len(rows) < len(images):
            return pictures_error(rows, [image_size(data) or (0, 0) for data in images], ctx)
        return None

    def _encode_items(self, media, images, videos, image_access):
        def encode() -> tuple[list, float]:
            started = time.monotonic()
            if not videos:
                self.embeddings.path, results = self.vision.encode(datas)
            else:
                jobs = [(item["type"], data, None if item["type"] == "image" else
                         {"max_tokens": self.video_max_tokens, **{k: item[k] for k in VIDEO_SAMPLING if k in item}})
                        for item, data in zip(media, datas)]
                self.embeddings.path, results = self.vision.encode_media(jobs)
            return results, (time.monotonic() - started) * 1000

        # before the fifo: a slow source must not hold the turn
        with image_memo(self.vision, None if getattr(self.embeddings, "counts", False) else self._too_long):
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
            held = sum(len(d) for d in {id(d): d for d in datas}.values())
            with self.images_lock:
                if self.images_waiting + held > IMAGE_WAITING_BYTES:
                    raise ModelBusy("too many images are waiting to be encoded; try again shortly")
                self.images_waiting += held
            try:
                # encode under the fifo: the encoder and a running engine must not use the GPU together. An engine with
                # batch slots orders its own encoder with its requests, and new ones have to reach it meanwhile.
                with contextlib.ExitStack() as waits:
                    with self.fifo:
                        if getattr(self.vision, "in_engine", False) or self._vision_down():
                            self.ensure_loaded()
                        beside = getattr(self.vision, "in_engine", False) and getattr(self.engine, "batch", 0)
                        if beside:
                            waits.enter_context(self._queued())
                        else:
                            results, ms = encode()
                    if beside:
                        results, ms = encode()
            finally:
                with self.images_lock:
                    self.images_waiting -= held
            return results, ms
