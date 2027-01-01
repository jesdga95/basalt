"""The raw routes: text completions and the streaming-input session, KoboldAI generate, tokenize,
detokenize, templates and token counts."""
from __future__ import annotations

import itertools
import json
import time
import uuid
from contextlib import closing

from serve.api.grammar import GBNF_MAX_GROUP_DEPTH, REQUEST_KEY as GRAMMAR_KEY, gbnf_group_depth
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, checked as checked_bias
from serve.api.mongrelkv import (CACHE_SALT_KEY, REQUEST_KEY as MONGREL_KV_KEY,
                                 checked as checked_mongrel_kv, tenant_from_headers)
from serve.config import PENALTY_WINDOW_MAX, _num, checked_sampling
from serve.frontend import anthropic_to_messages, media_of
from serve.api.openai import checked_n, finish_reason
from serve.api.structured import anthropic_format, check_format
from serve.prompt import CTX_SLACK, PromptText, primed, replace_surrogates
from serve.protocol import StreamingInput, validate_multi_modal_data
from serve.util.text import stop_strings
from serve.handler_body import (BodyInputStream, JSON_MAX_DEPTH, _checked_max_tokens, _finite_float,
                                _json_depth, _reject_constant)


def stream_request(handler):
    """POST /v1/completions/stream's first NDJSON line as the request object, and the generator of the lines
    after it: the session (Service's run_stream) reads them as it runs, so the body is not read whole. BadBody
    for a body that cannot be read; ValueError for a first line that is not a JSON object, or one the walkers
    that read it could not survive."""
    lines = handler._body_lines()
    first = next(lines, None)
    if first is None:
        raise ValueError("the request object is the body's first line")
    try:
        req = json.loads(first, parse_float=_finite_float, parse_constant=_reject_constant)
    except ValueError:
        raise ValueError("the request line is not valid JSON") from None
    except RecursionError:
        raise ValueError("the request line nests too deeply") from None
    if not isinstance(req, dict):
        raise ValueError("send a JSON object")
    if _json_depth(req) > JSON_MAX_DEPTH:
        raise ValueError(f"the request line nests more than {JSON_MAX_DEPTH} levels deep")
    return req, lines


def _chunks_of(lines):
    """The body's lines after the request's as StreamingInputs: blank lines skipped, each one a {"prompt":
    text} or {"prompt_tokens": [ids]} object, with its optional "sampling" overrides and "max_tokens" cap
    (0 or -1: the rest of the context). An ids chunk may also carry "multi_modal_data": {"image": "data:..."} -
    one data-URI image, the caller's ids holding the vision wrapper with one pad and any dialect-required
    closing marker. ValueError for a line that is not one; the pump carries it to the session, which ends with it."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line, parse_float=_finite_float, parse_constant=_reject_constant)
        except ValueError:
            raise ValueError("an input line is not valid JSON") from None
        except RecursionError:
            raise ValueError("an input line nests too deeply") from None
        if not isinstance(obj, dict):
            raise ValueError("an input line is a JSON object")
        if _json_depth(obj) > JSON_MAX_DEPTH:
            raise ValueError(f"an input line nests more than {JSON_MAX_DEPTH} levels deep")
        has_text, has_ids = "prompt" in obj, "prompt_tokens" in obj
        if has_text == has_ids:
            raise ValueError('an input line carries "prompt" (text) or "prompt_tokens" (ids), exactly one')
        prompt = obj["prompt"] if has_text else obj["prompt_tokens"]
        if has_text:
            if not isinstance(prompt, str):
                raise ValueError("prompt: a string")
        elif not isinstance(prompt, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
            raise ValueError("prompt_tokens: a list of token ids")
        mm = obj.get("multi_modal_data")
        if mm is not None:
            if has_text:
                raise ValueError("multi_modal_data: an image rides a token-id chunk; text and images meet on the chat route")
            validate_multi_modal_data(mm)
        sampling = obj.get("sampling")
        if sampling is not None and not isinstance(sampling, dict):
            raise ValueError("sampling: a JSON object")
        if sampling is not None:
            for k in sampling:
                if not isinstance(k, str) or k.startswith("_") or k in ("mongrel_kv", "cache_salt"):
                    raise ValueError(f"sampling.{k}: disallowed key in input chunk")
        own = dict(sampling) if sampling else None
        if obj.get("max_tokens") is not None:
            own = {**(own or {}), "max_new": _checked_max_tokens(obj, "max_tokens")}
        elif own and own.get("max_new") is not None:
            try:
                _checked_max_tokens(own, "max_new")
            except ValueError:
                raise ValueError("sampling.max_new: expected an integer >= -1") from None
        yield StreamingInput(prompt, own, mm)


class RawRoutes:
    """The Handler methods behind /v1/completions, the streaming-input session, the KoboldAI routes and the
    token routes."""

    def _request_grammar(self, req) -> dict | None:
        """The request's own `grammar` (GBNF text) or `grammar_schema` (a JSON schema) as the engine's grammar
        request, its `think` left to the caller; None when the request has neither. Every generation API takes
        the two fields, with --gbnf-grammar on."""
        text, schema = req.get("grammar"), req.get("grammar_schema")
        if text is None and schema is None:
            return None
        if not self.svc.gbnf_grammar:
            raise ValueError("grammar, grammar_schema: start the server with --gbnf-grammar on")
        if text is not None:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("grammar: a GBNF string")
            if gbnf_group_depth(text) > GBNF_MAX_GROUP_DEPTH:
                raise ValueError(f"grammar: groups nested more than {GBNF_MAX_GROUP_DEPTH} deep")
            return {"kind": "gbnf", "bnf": text}
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except (ValueError, RecursionError):    # a string nested deep enough overflows the decoder itself
                raise ValueError("grammar_schema: a JSON object, or a string holding one") from None
            if _json_depth(schema) > JSON_MAX_DEPTH:
                raise ValueError(f"grammar_schema nests more than {JSON_MAX_DEPTH} levels deep")
        if not isinstance(schema, dict):
            raise ValueError("grammar_schema: a JSON object, or a string holding one")
        return {"kind": "json_schema", "schema": schema}

    def _explicit_grammar(self, req, own: dict | None, tools=None) -> dict | None:
        """A chat request's grammar for the engine: its own `grammar` / `grammar_schema` when it has one, in
        place of what its response format asks for; else `own`, the grammar its tools and response format
        ask for (Service.grammar_for). A request cannot hold tools and a grammar of its own."""
        explicit = self._request_grammar(req)
        if explicit is None:
            return own
        if tools or (isinstance(own, dict) and own.get("kind") == "tools"):
            raise ValueError("grammar, grammar_schema: a request cannot hold both tools and a grammar")
        return explicit

    def _check_raw_sampling(self, s):
        lo, hi = s.get("dynatemp_min"), s.get("dynatemp_max")
        if _num(lo) and _num(hi) and float(lo) > float(hi):
            raise ValueError("dynatemp_min must not exceed dynatemp_max")
        checked_sampling(s)
        self.svc.require_more_samplers(s)

    def _sampling_from_raw(self, req, kobold: bool) -> dict:
        """The raw APIs' sampling fields into the engine's sampling dict; checked_sampling validates it.
        `kobold` adds the KoboldCpp/Horde field names (rep_pen, max_length as max_tokens elsewhere...)."""
        s = {}
        g = req.get
        for k in ("temperature", "top_p", "min_p", "top_k", "presence_penalty", "frequency_penalty",
                  "repetition_penalty", "penalty_last_n", "seed", "tfs", "typical", "top_a",
                  "xtc_threshold", "xtc_probability", "dynatemp_min", "dynatemp_max", "dynatemp_exponent",
                  "smoothing_factor", "smoothing_curve", "thinking_temperature"):
            v = g(k)
            if v is not None:
                s[k] = v
        if kobold:
            for k_src, k_dst in (("rep_pen", "repetition_penalty"), ("rep_pen_range", "penalty_last_n"),
                                 ("sampler_seed", "seed")):
                v = g(k_src)
                if v is not None:
                    s[k_dst] = v
            if (not isinstance(g("rep_pen_range"), bool) and g("rep_pen_range") == 0
                    and _num(g("rep_pen")) and float(g("rep_pen")) != 1.0):
                # koboldcpp reads a range of 0 as the whole context; the engine's cap is the window max
                s["penalty_last_n"] = PENALTY_WINDOW_MAX
            dr = g("dynatemp_range")
            if dr is not None and _num(dr) and float(dr) > 0 and "dynatemp_min" not in s:
                t = g("temperature")
                if t is None or _num(t):
                    temp = 1.0 if t is None else float(t)
                    s["dynatemp_min"] = max(0.0, temp - float(dr))
                    s["dynatemp_max"] = max(0.0, temp + float(dr))
        self._check_raw_sampling(s)
        # koboldcpp's field is singular, the horde's plural; both name the same thing
        order = g("samplers_order")
        if order is None:
            order = g("sampler_order")
        checked_sampling({"mirostat": g("mirostat"), "samplers_order": order,
                          "rep_pen_slope": g("rep_pen_slope")})
        return s

    def _completions(self, req):
        """OpenAI's POST /v1/completions: the raw prompt continues as the model writes it - no chat
        template, no thinking, no tools.  The samplers are the chat path's plus the horde set (--more-samplers
        on); `grammar` or `grammar_schema` holds the text to a GBNF grammar (--gbnf-grammar on).
        `suffix` is the text that follows the completion: the model reads it after the prompt (an infill) and
        the reply holds the completion alone, or the prompt, the completion and the suffix with `echo`.
        `stop` strings end the completion and are left out of it."""
        prompt = req.get("prompt")
        if isinstance(prompt, list):
            if not all(isinstance(x, str) for x in prompt):
                raise ValueError("prompt: a string or a list of strings (one completion; a list of one is taken)")
            if len(prompt) != 1:
                raise ValueError("prompt: a list names exactly one prompt (n is not supported)")
            prompt = prompt[0]
        if not isinstance(prompt, str):
            raise ValueError("prompt: a string or a list of strings")
        checked_n(req)                                # and an n other than 1, as in _openai
        suffix = req.get("suffix")
        if suffix is not None and not isinstance(suffix, str):
            raise ValueError("suffix: a string")
        echo = bool(req.get("echo"))
        max_new = _checked_max_tokens(req, "max_tokens", "max_completion_tokens")   # 0/-1: the rest of the context
        stop = req.get("stop")
        stop_strings(req)                                 # a bad stop is a 400 before streaming, as in _openai
        sampling = self._sampling_from_raw(req, kobold=False)
        spec = self._request_grammar(req)
        if spec is not None:
            sampling[GRAMMAR_KEY] = dict(spec, think=False)      # held from the first generated token
        if stop is not None:
            sampling["stop"] = stop
        sampling[BIAS_KEY] = checked_bias(req, self.svc.engine)
        mk_meta, cache_salt = checked_mongrel_kv(
            req, getattr(self.svc, "mongrel_kv", None), messages=None,
            page_store=getattr(self.svc, "mongrel_kv_pages", None),
            tenant_header=tenant_from_headers(self.headers))
        if mk_meta is not None:
            sampling[MONGREL_KV_KEY] = mk_meta
        if cache_salt:
            sampling[CACHE_SALT_KEY] = cache_salt
        self._open_live("cmpl-" + uuid.uuid4().hex[:24], req)
        self._take_turn(bool(req.get("stream")), prompt=prompt)
        self.svc.load()
        ctx = self.svc.engine.max_context
        if ctx <= 0:
            ctx = getattr(self.svc.engine, "known_ctx", 0)
        unset = max_new <= 0
        if unset:
            max_new = max(0, ctx - CTX_SLACK) if ctx else 4096
        prompt_text = PromptText(self.svc.tok, prompt + suffix if suffix else prompt, (), tail=suffix or "",
                                 clip=unset or self.svc.fit_max_tokens)
        prompt_text.max_new = max_new
        cancel = self._client_cancel()
        stream = bool(req.get("stream"))

        def chunk(text, done=None):
            choice = {"index": 0, "text": text, "finish_reason": None}
            out = {"id": self.live.id, "object": "text_completion.chunk" if stream else "text_completion",
                   "created": int(time.time()), "model": self.svc.model, "choices": [choice]}
            if done is not None:
                choice.update(finish_reason=finish_reason(done["finish"]), stop_reason=done.get("stop_sequence"))
                out["usage"] = {"prompt_tokens": done["prompt_tokens"], "completion_tokens": done["completion_tokens"],
                                "total_tokens": done["prompt_tokens"] + done["completion_tokens"]}
            return out

        raw_gen = self.svc.run_raw(prompt_text, max_new, sampling, cancel, session=self._session_id(req),
                                   live=self.live, pin_session=self._pin_session())
        if not stream:
            text = []
            with closing(raw_gen):
                for kind, x in raw_gen:
                    if kind == "piece":
                        text.append(x)
                    elif kind == "done":
                        done = x
            full = "".join(text)
            return self._json(200, chunk(prompt_text.body + full + prompt_text.tail if echo else full, done))
        stream_gen = primed(raw_gen, prompt_text)
        head = prompt_text.body if echo else ""        # with echo the prompt leads the stream and the suffix closes it
        tail = prompt_text.tail if echo else ""
        try:
            self._sse()
            for kind, x in stream_gen:
                if kind == "piece":
                    self.wfile.write(b"data: " + json.dumps(chunk(head + x)).encode() + b"\n\n")
                    head = ""
                elif kind == "done":
                    self.wfile.write(b"data: " + json.dumps(chunk(head + tail, x)).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()
        except OSError:
            cancel.set()
        finally:
            try:
                stream_gen.close()
            finally:
                raw_gen.close()

    def _completions_stream(self, req, lines):
        """POST /v1/completions/stream: a session whose input arrives as the body's lines - `req` is the first
        one (do_POST read it), `lines` the generator of the lines after, pumped into an InputStream while the
        session runs. Each chunk continues the session's context; the body's end ends the input."""
        max_new = _checked_max_tokens(req, "max_tokens", "max_completion_tokens")
        checked_n(req)                                    # a session completes one prompt, as /v1/completions
        stop = req.get("stop")
        stop_strings(req)                                 # a bad stop is a 400 before the stream begins
        sampling = self._sampling_from_raw(req, kobold=False)
        spec = self._request_grammar(req)
        if spec is not None:
            sampling[GRAMMAR_KEY] = dict(spec, think=False)      # held from the first generated token
        if stop is not None:
            sampling["stop"] = stop
        sampling[BIAS_KEY] = checked_bias(req, self.svc.engine)
        if any(req.get(k) is not None for k in ("mongrel_kv", "mongrel_kv_page_handle", "mongrelkv_page_handle")):
            raise ValueError("mongrel_kv: not supported on /v1/completions/stream")
        if req.get("cache_salt") is not None:
            _, cache_salt = checked_mongrel_kv({"cache_salt": req["cache_salt"]}, None)
            if cache_salt:
                sampling[CACHE_SALT_KEY] = cache_salt
        stream = bool(req.get("stream", True))
        self._open_live("strm-" + uuid.uuid4().hex[:24], req)
        self._take_turn(stream, prompt="")
        self.svc.load()
        cancel = self._client_cancel()

        def check_override(merged):
            # Chunks pass their fields straight to the engine, including ones outside the raw request's subset.
            if merged.get("samplers_order") is None and merged.get("sampler_order") is not None:
                merged = {**merged, "samplers_order": merged["sampler_order"]}
            try:
                self._check_raw_sampling(merged)
            except (ValueError, OverflowError) as exc:
                field = str(exc).partition(":")[0]
                where = f"sampling.{field}" if field.isidentifier() and field in merged else "sampling"
                raise ValueError(f"{where}: invalid or disabled sampler in input chunk") from None

        inp = BodyInputStream(lambda line: next(_chunks_of((line,))))
        gen = None
        try:
            self._start_body_feed(inp, (line for line in lines if line and not line.isspace()))
            gen = self.svc.run_stream(inp, max_new, sampling, cancel, session=self._session_id(req),
                                      live=self.live, pin_session=self._pin_session(),
                                      check_override=check_override)
            if stream:
                self._stream_session(gen, cancel)
            else:
                self._json(200, self._session_answer(gen))
        finally:
            try:
                close = getattr(gen, "close", None)       # also release session-owned media on disconnect
                if close is not None:
                    close()
            finally:
                try:
                    self._stop_body_feed()
                finally:
                    inp.cancel()                          # discard and close the pending input spool

    def _stream_session(self, gen, cancel):
        """The session as SSE: {"chunk": i, "text": ...} per piece, {"chunk": i, "done": ...} at each chunk's
        end, {"done": ...} for the session, keep-alives while it waits. The first event is read before the
        headers go out, so what the session finds wrong with the request is still answered as the request's
        own error; once the headers have gone, do_POST's answers reach the client as error events."""
        it = iter(gen)
        try:
            first = next(it)
        except StopIteration:
            first = None                                  # run_stream always ends with its done: unreachable
        index = 0                                         # the chunk the pieces being written belong to
        try:
            for kind, x in (itertools.chain((first,), it) if first is not None else it):
                if not self.sse_open:
                    self._sse()
                if kind == "ping":
                    self.wfile.write(b": keep-alive\n\n")
                elif kind == "piece":
                    self.wfile.write(b"data: " + json.dumps({"chunk": index, "text": x}).encode() + b"\n\n")
                elif kind == "chunk":
                    i, done = x
                    self.wfile.write(b"data: " + json.dumps({"chunk": i, "done": done}).encode() + b"\n\n")
                    index = i + 1
                elif kind == "done":
                    self.wfile.write(b"data: " + json.dumps({"done": x}).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
        except OSError:
            cancel.set()                                  # the client left mid-session: the engine hears STOP

    def _session_answer(self, gen):
        """The whole session as one JSON object ("stream": false): each chunk's text and done, the session's
        text, its totals."""
        chunks, parts, done = [], [], None
        for kind, x in gen:
            if kind == "piece":
                parts.append(x)
            elif kind == "chunk":
                i, d = x
                chunks.append({"chunk": i, "text": "".join(parts), **{k: d[k] for k in
                                                          ("finish", "completion_tokens", "prompt_tokens",
                                                           "reused") if k in d}})
                parts = []
            elif kind == "done":
                done = x
        prompt = (done or {}).get("prompt_tokens", 0)
        total = (done or {}).get("completion_tokens", 0)
        return {"id": self.live.id, "object": "completion.session", "created": int(time.time()),
                "model": self.svc.model, "text": "".join(c["text"] for c in chunks), "chunks": chunks,
                "usage": {"prompt_tokens": prompt, "completion_tokens": total, "total_tokens": prompt + total}}

    def _kobold_generate(self, req):
        """KoboldCpp's POST /api/v1/generate (sync) and /api/extra/generate/stream (SSE): the horde worker's
        text API.  The prompt continues raw; the samplers are the horde set (rep_pen, top_a, tfs, typical,
        dynatemp, smoothing, xtc; mirostat is refused).  `stop_sequence` strings end the generation and are
        left out of the text, as koboldcpp's `trim_stop` (its default, true) has them; with `trim_stop`
        false the stop string that ended the generation is the text's end."""
        kobold_stream = self.path.split("?")[0].rstrip("/") == "/api/extra/generate/stream"
        prompt = req.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("prompt: a string")
        max_new = _checked_max_tokens(req, "max_length")
        sampling = self._sampling_from_raw(req, kobold=True)
        spec = self._request_grammar(req)
        if spec is not None:
            sampling[GRAMMAR_KEY] = dict(spec, think=False)      # held from the first generated token
        stop = req.get("stop_sequence")
        if stop is not None and (not isinstance(stop, list) or not all(isinstance(x, str) for x in stop)):
            raise ValueError("stop_sequence: a list of strings")
        if stop:
            sampling["stop"] = stop
            stop_strings(sampling)
        trim_stop = req.get("trim_stop")
        if trim_stop is not None and not isinstance(trim_stop, bool):
            raise ValueError("trim_stop: true or false")
        if any(req.get(k) is not None for k in ("mongrel_kv", "mongrel_kv_page_handle", "mongrelkv_page_handle")):
            raise ValueError("mongrel_kv: not supported on KoboldAI generate routes")
        if req.get("cache_salt") is not None:
            _, cache_salt = checked_mongrel_kv({"cache_salt": req["cache_salt"]}, None)
            if cache_salt:
                sampling[CACHE_SALT_KEY] = cache_salt
        self._open_live("kcpp-" + uuid.uuid4().hex[:24], req)
        self._take_turn(kobold_stream, prompt=prompt)
        self.svc.load()
        ctx = self.svc.engine.max_context
        if ctx <= 0:
            ctx = getattr(self.svc.engine, "known_ctx", 0)
        unset = max_new <= 0
        if unset:
            max_new = max(0, ctx - CTX_SLACK) if ctx else 4096
        prompt_text = PromptText(self.svc.tok, prompt, (), clip=unset or self.svc.fit_max_tokens)
        prompt_text.max_new = max_new
        cancel = self._client_cancel()

        pieces = []

        def kept_stop(done):
            """The stop string the text keeps: koboldcpp leaves it in only with trim_stop false."""
            return (done.get("stop_sequence") or "") if trim_stop is False else ""

        def collect():
            text, done = [], None
            for kind, x in self.svc.run_raw(prompt_text, max_new, sampling, cancel,
                                            session=self._session_id(req), live=self.live, pin_session=self._pin_session()):
                if kind == "piece":
                    text.append(x)
                elif kind == "done":
                    done = x
            return "".join(text), done

        if not kobold_stream:
            text, done = collect()
            return self._json(200, {"results": [{"text": text + kept_stop(done)}]})
        raw_gen = self.svc.run_raw(prompt_text, max_new, sampling, cancel,
                                   session=self._session_id(req), live=self.live, pin_session=self._pin_session())
        stream_gen = primed(raw_gen, prompt_text)
        try:
            self._sse()
            for kind, x in stream_gen:
                if kind == "piece":
                    pieces.append(x)
                    self.wfile.write(b"data: " + json.dumps({"token": x}).encode() + b"\n\n")
                elif kind == "ping":
                    self.wfile.write(b": keep-alive\n\n")
                elif kind == "done":
                    text = "".join(pieces) + kept_stop(x)
                    self.wfile.write(b"data: " + json.dumps({"text": text, "events": None,
                                                             "finish_reason": x["finish"]}).encode() + b"\n\n")
                self.wfile.flush()
        except OSError:
            cancel.set()
        finally:
            try:
                stream_gen.close()
            finally:
                raw_gen.close()

    def _tokenize(self, req):
        """llama.cpp's /tokenize: the model's token ids for `content`, special-token text read as its token unless
        `parse_special` is false."""
        content, parse = req.get("content"), req.get("parse_special", True)
        if not isinstance(content, str):
            raise ValueError("content: a string")
        if not isinstance(parse, bool):
            raise ValueError("parse_special: true or false")
        self._json(200, {"tokens": self.svc.tok.encode(replace_surrogates(content), parse_special=parse)})

    def _detokenize(self, req):
        """llama.cpp's /detokenize: the text of `tokens`, a list of the model's token ids."""
        ids = req.get("tokens")
        if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids):
            raise ValueError("tokens: a list of token ids")
        try:
            text = self.svc.tok.decode(ids)
        except (IndexError, KeyError):
            raise ValueError("tokens: an id outside the model's vocabulary") from None
        self._json(200, {"content": text})

    def _apply_template(self, req):
        """llama.cpp's /apply-template: render the chat template for `messages` (and optional `tools`,
        `reasoning_effort`, `chat_template_kwargs`, etc.) without generating or taking a slot."""
        messages, tools, kw = self.svc.dialect.openai_to_messages(req)
        tools, _, _ = self.svc.chat_tools(req.get("tool_choice"), tools, req.get("tools"))
        check_format(req.get("response_format"))
        kw.update(self.svc.dialect.format_kwargs(req.get("response_format")))
        kw, _ = self._session_date_kw(kw, req, self._session_id(req), pin=False)
        prompt = self.svc.render_text(messages, tools, self.svc.thinking_kwargs(kw))[0]
        self._json(200, {"prompt": prompt})

    def _count_tokens(self, req):
        """Anthropic's token count: include visual rows without generating a reply."""
        messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked, self.svc.dialect.late_system)
        self._route_chat(messages)
        tools, _, force = self.svc.chat_tools(req.get("tool_choice"), tools, req.get("tools"))
        stop_strings(req)                                 # same 400 as the request itself
        kw.update(self.svc.dialect.format_kwargs(anthropic_format(req)))   # a schema the prompt states is counted
        kw, _ = self._session_date_kw(kw, req, self._session_id(req), pin=False)
        if media := media_of(messages):
            self._take_turn()
            count = self.svc.count_media_tokens(messages, tools, kw, force, self._image_access(), media)
        else:
            count = len(self.svc.encode_prompt(messages, tools, kw, force=force))
        self._json(200, {"input_tokens": count})
