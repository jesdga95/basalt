"""API request monitor: the recent calls' input, output, reasoning and raw response.

Always on, within RECORDS per model. Self-contained on purpose: the hooks in `serve/handler.py` and `serve/service.py`
are one call each, so a server update touches at most those few lines. The page lives at /api-monitor, data at
/api/monitor, assets at serve/web/monitor.{html,js}; the page uses the app's stylesheet.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque

RECORDS = 100                  # requests kept in memory, per model
CHARS = 131072                 # per field (input, output, reasoning, response, each tool call's arguments)
TOOLS = 128                    # offered tools kept per request
TOOL_PARAMS = 64               # parameters kept per tool
TOOL_TEXT = 240                # characters of a tool's or parameter's description, one line
TOOL_PREVIEW = 2048           # last characters of an unfinished call, on a live detail poll only
TOOL_CALLS = 64                # tool calls kept per request


def _truncate(value: str) -> tuple[str, bool]:
    return value[:CHARS], len(value) > CHARS


def _clip_for_dump(obj, budget: list[int], seen: set[int]):
    """Copy only the prefix needed for `budget[0]` JSON chars, capping oversized strings before encoding. The copy shares
    no container with `obj`, which may be changed or dropped afterwards.

    Every Unicode codepoint encodes to at least one JSON character with `ensure_ascii=False` (plus two quotes),
    and each container opening/closing brace or non-container scalar emits at least one character. Subtracting
    only those lower bounds keeps the encoded prefix identical to the full dump up to the truncation limit.
    """
    if budget[0] <= 0:
        return None
    kind = type(obj)
    if kind is str:
        need = len(obj) + 2
        if need > budget[0]:
            cut = obj[:budget[0]]
            budget[0] = 0
            return cut
        budget[0] -= need
        return obj
    if kind is dict:
        oid = id(obj)
        if oid in seen:
            raise ValueError("Circular reference detected")
        seen.add(oid)
        budget[0] -= 1
        try:
            out = {}
            for k, v in obj.items():
                if budget[0] <= 0:
                    break
                if type(k) is str:
                    need = len(k) + 2
                    if need > budget[0]:
                        n = budget[0]
                        nk = k[:n]
                        while nk in out:
                            n += 1
                            nk = k[:n]
                        out[nk] = None
                        budget[0] = 0
                        return out
                    budget[0] -= need
                    nk = k
                else:
                    budget[0] -= 1
                    nk = k
                out[nk] = _clip_for_dump(v, budget, seen)
            budget[0] -= 1
            return out
        finally:
            seen.remove(oid)
    if kind is list or kind is tuple:
        oid = id(obj)
        if oid in seen:
            raise ValueError("Circular reference detected")
        seen.add(oid)
        budget[0] -= 1
        try:
            out = []
            for item in obj:
                if budget[0] <= 0:
                    break
                out.append(_clip_for_dump(item, budget, seen))
            budget[0] -= 1
            return out
        finally:
            seen.remove(oid)
    budget[0] -= 1
    return obj


def _dump_bounded(obj, limit: int | None = None, *, indent: int | None = 2) -> tuple[str, bool]:
    """Serialize `obj` to JSON, stopping once `limit + 1` characters are collected."""
    if limit is None:
        limit = CHARS
    cap = limit + 1
    view = _clip_for_dump(obj, [cap], set())
    chunks: list[str] = []
    size = 0
    for chunk in json.JSONEncoder(ensure_ascii=False, indent=indent).iterencode(view):
        chunks.append(chunk)
        size += len(chunk)
        if size >= cap:
            break
    raw = "".join(chunks)
    return raw[:limit], len(raw) > limit


_SUMMARY_SKIP = frozenset(("input", "output", "reasoning", "response", "tools", "tool_calls"))


class _TextBuf:
    """Bounded chunk buffer for one streamed text field."""

    __slots__ = ("chunks", "length")

    def __init__(self, text: str = "") -> None:
        self.chunks: list[str] = [text] if text else []
        self.length: int = len(text)

    def append(self, value: str) -> bool:
        rem = CHARS - self.length
        if rem <= 0:
            return True
        n = len(value)
        if n > rem:
            self.chunks.append(value[:rem])
            self.length = CHARS
            return True
        self.chunks.append(value)
        self.length += n
        return False

    def reset(self, value: str) -> tuple[str, bool]:
        text, cut = _truncate(value)
        self.chunks = [text] if text else []
        self.length = len(text)
        return text, cut

    def text(self) -> str:
        if not self.chunks:
            return ""
        if len(self.chunks) == 1:
            return self.chunks[0]
        joined = "".join(self.chunks)
        self.chunks = [joined]
        return joined


def _line(value, limit: int = TOOL_TEXT) -> str:
    """A description cut to one bounded line."""
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _schema_type(spec) -> str:
    if not isinstance(spec, dict):
        return ""
    kind = spec.get("type")
    if isinstance(kind, list):
        kind = " | ".join(str(k) for k in kind)
    if not kind:
        options = spec.get("anyOf") or spec.get("oneOf")
        if isinstance(options, list):
            kind = " | ".join(t for t in (_schema_type(o) for o in options) if t)
        elif "enum" in spec:
            kind = "enum"
    if kind == "array" and isinstance(spec.get("items"), dict) and spec["items"].get("type"):
        kind = f"array of {_schema_type(spec['items'])}"
    return str(kind or "")


def _offered(tools) -> list:
    """The request's tools as [{name, description, params: [{name, type, required, description}]}], bounded."""
    out = []
    for tool in tools[:TOOLS] if isinstance(tools, list) else []:
        if not isinstance(tool, dict):
            continue
        fn = tool["function"] if isinstance(tool.get("function"), dict) else tool      # chat nests it, the others do not
        name = fn.get("name") or tool.get("type")
        if not name:
            continue
        schema = fn.get("parameters") or fn.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        needed = schema.get("required") if isinstance(schema, dict) else None
        needed = needed if isinstance(needed, list) else []
        params = []
        for pname, spec in list((props if isinstance(props, dict) else {}).items())[:TOOL_PARAMS]:
            spec = spec if isinstance(spec, dict) else {}
            params.append({"name": str(pname), "type": _schema_type(spec), "required": pname in needed,
                           "description": _line(spec.get("description"))})
        out.append({"name": str(name), "description": _line(fn.get("description")), "params": params})
    return out


def _argument_text(value) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return repr(value)


class Monitor:
    """The last RECORDS requests of one model, kept in memory until the server restarts."""

    def __init__(self, svc):
        self.svc = svc
        self.records = deque(maxlen=RECORDS)
        self.trace = threading.local()                  # .record: this request's record (thread per connection)
        self.lock = svc.status_lock

    # ------------------------------------------------------------------ lifecycle
    def begin(self, path: str, req: dict):
        # the caller waits here: the request's text is written once it is answered (finish), or for a reader before that
        text = cut = view = None
        try:
            view = _clip_for_dump(req, [CHARS + 1], set())
        except ValueError:
            text, cut = _truncate(repr(req))
        fmt = req.get("response_format")
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") or self.svc.model,
                  "started_at": time.time(), "finished_at": None, "state": "queued",
                  "stream": bool(req.get("stream")),
                  "response_format": fmt.get("type") if isinstance(fmt, dict) else None,
                  "input": text, "input_truncated": cut, "_view": view,
                  "output": "", "output_truncated": False,
                  "reasoning": "", "reasoning_truncated": False,
                  "response": "", "response_truncated": False,
                  "tools": _offered(req.get("tools")),
                  "tool_calls": [], "tool_calls_truncated": False, "_slots": {},
                  "error": None, "http_status": None, "usage": {}, "timings": {},
                  "wallclock_s": None, "first_token_s": None,
                  "_thread": threading.get_ident(), "_clock": time.perf_counter(), "_cleared": False,
                  "_bufs": {"output": _TextBuf(), "reasoning": _TextBuf(), "calls": []}}
        with self.lock:
            self.records.append(record)
        self.trace.record = record
        return record

    def clear(self) -> int:
        """Forget the finished requests; those still running stay until they finish. Returns how many remain."""
        with self.lock:
            running = [r for r in self.records if r["finished_at"] is None]
            for record in running:
                record["_cleared"] = True               # finish() drops it
            self.records.clear()
            self.records.extend(running)
            return len(running)

    @staticmethod
    def _bufs(record: dict) -> dict:
        bufs = record.get("_bufs")
        if bufs is None:
            bufs = {
                "output": _TextBuf(record["output"]),
                "reasoning": _TextBuf(record["reasoning"]),
                "calls": [_TextBuf(call["arguments"]) for call in record["tool_calls"]],
            }
            record["_bufs"] = bufs
        return bufs

    @staticmethod
    def _flush(record: dict, final: bool = False) -> None:
        """Materialize buffered stream chunks into `record`; lock held."""
        bufs = record.get("_bufs")
        if bufs is not None:
            record["output"] = bufs["output"].text()
            record["reasoning"] = bufs["reasoning"].text()
            for call, buf in zip(record["tool_calls"], bufs["calls"]):
                call["arguments"] = buf.text()
            if final:
                record["_bufs"] = None
                record["_slots"].clear()

    def watch_tool(self, turn, read):
        """Keep a reader for this turn only. The preview never becomes a captured API event."""
        record = getattr(self.trace, "record", None)
        if record is None:
            return

        def stop():
            with self.lock:
                record.pop("_pending_tool", None)

        with self.lock:
            record["_pending_tool"] = read
        turn.callback(stop)

    def note_timings(self, timings):
        """Remember this request's figures for replies that do not include timings."""
        record = getattr(self.trace, "record", None)
        if record is not None and timings:
            with self.lock:
                if not record["timings"]:
                    record["timings"] = dict(timings)

    def finish(self):
        """Close this request's record; safe to call more than once."""
        record = getattr(self.trace, "record", None)
        if record is None:
            return
        self._write_input(record)
        with self.lock:
            record.pop("_pending_tool", None)
            self._flush(record, final=True)
            if record.get("_cleared") and record in self.records:
                self.records.remove(record)
            if record["finished_at"] is None:
                record["finished_at"] = time.time()
                record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                if record["http_status"] is None and record["state"] != "error":
                    record["http_status"] = 200          # a stream that did not fail never goes through _json
                if record["state"] != "error":
                    record["state"] = "completed"
        self.trace.record = None

    # ------------------------------------------------------------------ capture
    def capture(self, items, api: str):
        """Yield the API's chunks unchanged while recording them; `api` is "openai", "anthropic" or "responses"."""
        record = getattr(self.trace, "record", None)
        if record is None:
            yield from items
            return
        try:
            for item in items:
                if item is not None:
                    self._eat(record, api, item)
                yield item
        finally:
            try:
                close = getattr(items, "close", None)
                if close is not None:
                    close()
            finally:
                with self.lock:
                    self._flush(record)

    def _call(self, record: dict, slot, call_id=None, name=None, arguments: str = "", whole: bool = False) -> None:
        """Fold one tool-call fragment into the record's call for `slot` (the API's index or item id); lock held."""
        calls = record["tool_calls"]
        entry = record["_slots"].get(slot)
        if entry is None:
            if len(calls) >= TOOL_CALLS:
                return
            bufs = record.get("_bufs") or self._bufs(record)
            call = {"id": "", "name": "", "arguments": ""}
            buf = _TextBuf()
            calls.append(call)
            bufs["calls"].append(buf)
            record["_slots"][slot] = (call, buf)
        else:
            call, buf = entry
        if call_id:
            call["id"] = call_id
        if name:
            call["name"] = name
        if arguments:
            if whole:
                call["arguments"], cut = buf.reset(arguments)
            else:
                cut = buf.append(arguments)
            if cut:
                record["tool_calls_truncated"] = True

    def _eat(self, record: dict, api: str, item) -> None:
        content = reasoning = ""
        usage = timings = None
        calls = []                                      # (slot, id, name, arguments fragment, whole)
        try:
            if api == "openai" and isinstance(item, dict):
                choice = (item.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                content, reasoning = delta.get("content") or "", delta.get("reasoning_content") or ""
                usage, timings = item.get("usage"), item.get("timings")
                for part in delta.get("tool_calls") or []:
                    fn = part.get("function") or {}
                    calls.append((part.get("index", 0), part.get("id"), fn.get("name"), fn.get("arguments") or "", False))
            elif api == "anthropic" and isinstance(item, tuple) and len(item) == 2:
                name, data = item
                data = data if isinstance(data, dict) else {}
                delta = data.get("delta") or {}
                kind = delta.get("type")
                if kind == "text_delta":
                    content = delta.get("text") or ""
                elif kind == "thinking_delta":
                    reasoning = delta.get("thinking") or ""
                elif kind == "input_json_delta":
                    calls.append((data.get("index", 0), None, None, delta.get("partial_json") or "", False))
                block = data.get("content_block") or {}
                if name == "content_block_start" and block.get("type") == "tool_use":
                    calls.append((data.get("index", 0), block.get("id"), block.get("name"), "", False))
                if name == "message_delta":
                    usage = data.get("usage")
            elif api == "responses" and isinstance(item, dict):
                kind = item.get("type")
                if kind == "response.output_text.delta":
                    content = item.get("delta") or ""
                elif kind in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
                    reasoning = item.get("delta") or ""
                elif kind == "response.output_item.added" and (item.get("item") or {}).get("type") == "function_call":
                    it = item["item"]
                    calls.append((item.get("output_index", it.get("id")), it.get("call_id") or it.get("id"), it.get("name"), "", False))
                elif kind == "response.function_call_arguments.delta":
                    calls.append((item.get("output_index", item.get("item_id")), None, None, item.get("delta") or "", False))
                elif kind == "response.output_item.done" and (item.get("item") or {}).get("type") == "function_call":
                    it = item["item"]
                    calls.append((item.get("output_index", it.get("id")), it.get("call_id") or it.get("id"), it.get("name"),
                                  it.get("arguments") or "", True))
                elif kind in ("response.completed", "response.incomplete"):
                    usage = (item.get("response") or {}).get("usage")
                    timings = item.get("timings")
        except (AttributeError, IndexError, TypeError, KeyError):
            return
        if not (content or reasoning or usage or timings or calls):
            return
        with self.lock:
            if calls:
                for slot, call_id, name, arguments, whole in calls:
                    self._call(record, slot, call_id, name, arguments, whole)
            if content or reasoning:
                bufs = record.get("_bufs") or self._bufs(record)
                if content and bufs["output"].append(content):
                    record["output_truncated"] = True
                if reasoning and bufs["reasoning"].append(reasoning):
                    record["reasoning_truncated"] = True
            if usage:
                record["usage"] = dict(usage) if isinstance(usage, dict) else usage
            if timings:
                record["timings"] = dict(timings) if isinstance(timings, dict) else timings
            if record["first_token_s"] is None and (content or reasoning or calls):
                record["first_token_s"] = round(time.perf_counter() - record["_clock"], 3)
                record["state"] = "generating"

    def json(self, code: int, obj, encoded: str | None = None) -> None:
        """The handler's JSON reply for the request in flight, if any: raw body, status, usage and errors."""
        record = getattr(self.trace, "record", None)
        if record is None:
            return
        if encoded is not None:
            body, cut = _truncate(encoded)
        else:
            try:
                body, cut = _dump_bounded(obj, indent=None)
            except (TypeError, ValueError):
                body, cut = _truncate(repr(obj))
        error = None
        if code >= 400 and isinstance(obj, dict):
            detail = obj.get("error")
            if isinstance(detail, dict):
                error = {"message": detail.get("message") or detail.get("type") or "error"}
            elif detail:
                error = {"message": str(detail)}
        with self.lock:
            record["http_status"], record["response"], record["response_truncated"] = code, body, cut
            if error:
                record["error"] = error
                record["state"] = "error"
            if isinstance(obj, dict):
                if not record["tool_calls"]:
                    for n, (call_id, name, arguments) in enumerate(self._replied_calls(obj)):
                        self._call(record, n, call_id, name or "tool", arguments, whole=True)
                if isinstance(obj.get("usage"), dict):
                    record["usage"] = dict(obj["usage"])
                if isinstance(obj.get("timings"), dict):
                    record["timings"] = dict(obj["timings"])

    @staticmethod
    def _replied_calls(obj: dict):
        """(id, name, arguments) of the tool calls in a finished reply of any of the three APIs."""
        try:
            for choice in obj.get("choices") or []:
                for call in (choice.get("message") or {}).get("tool_calls") or []:
                    fn = call.get("function") or {}
                    yield call.get("id"), fn.get("name"), _argument_text(fn.get("arguments"))
            for block in obj.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    yield block.get("id"), block.get("name"), _argument_text(block.get("input"))
            for part in obj.get("output") or []:
                if isinstance(part, dict) and part.get("type") == "function_call":
                    yield part.get("call_id") or part.get("id"), part.get("name"), _argument_text(part.get("arguments"))
        except (AttributeError, TypeError):
            return

    # ------------------------------------------------------------------ read side
    @staticmethod
    def _summary(record: dict) -> dict:
        out = {key: value for key, value in record.items()
               if key not in _SUMMARY_SKIP and not key.startswith("_")}
        for key in ("usage", "timings", "error"):
            if isinstance(out.get(key), dict):
                out[key] = dict(out[key])
        return out

    @staticmethod
    def _write_input(record: dict) -> None:
        view = record["_view"]
        if view is not None:
            try:
                text = _dump_bounded(view, indent=2)
            except (TypeError, ValueError):
                text = _truncate(repr(view))
            record["input"], record["input_truncated"] = text
            record["_view"] = None                      # last: another thread writes the same text or finds it there

    @staticmethod
    def _detail(record: dict) -> dict:
        Monitor._write_input(record)
        out = {key: value for key, value in record.items() if not key.startswith("_")}
        read = record.get("_pending_tool")
        if read and record["finished_at"] is None and not record["error"]:
            pending = read(TOOL_PREVIEW)
            if pending:
                out["pending_tool_call"] = {**pending, "name": pending["name"][:TOOL_TEXT]}
        bufs = record.get("_bufs")
        if bufs is not None:
            out["output"] = bufs["output"].text()
            out["reasoning"] = bufs["reasoning"].text()
            out["tool_calls"] = [
                {"id": call["id"], "name": call["name"], "arguments": buf.text()}
                for call, buf in zip(record["tool_calls"], bufs["calls"])
            ]
        else:
            out["tool_calls"] = [
                {"id": call["id"], "name": call["name"], "arguments": call["arguments"]}
                for call in record["tool_calls"]
            ]
        if isinstance(out.get("usage"), dict):
            out["usage"] = dict(out["usage"])
        if isinstance(out.get("error"), dict):
            out["error"] = dict(out["error"])
        timings = out.get("timings") or {}
        if isinstance(timings, dict):
            timings = dict(timings)
            if "predicted_per_second" not in timings:
                generated, decode_ms = timings.get("generated"), timings.get("decode_ms")
                if isinstance(generated, (int, float)) and isinstance(decode_ms, (int, float)) and decode_ms:
                    timings["predicted_per_second"] = round(generated / (decode_ms / 1000), 1)
        out["timings"] = timings
        return out

    def summary(self, record: dict) -> dict:
        with self.lock:
            return self._summary(record)

    def detail(self, record: dict) -> dict:
        with self.lock:
            return self._detail(record)

    def snapshot(self, request_id: str | None = None):
        """This model's records, newest first; with an id, that one record in full, or None."""
        with self.lock:
            running = [st for st, _ in (getattr(self.svc, "live_reqs", {}) or {}).values()]
            status = getattr(self.svc, "status", None) or {}
            if not running and status.get("busy"):
                running = [status]                      # one stream: the request is in the status itself
            by_thread = {st["thread"]: st for st in running if "thread" in st}

            def snapshot_row(record):
                row = self._detail(record) if request_id else self._summary(record)
                row["tool_call_count"] = len(record["tool_calls"])
                # Connections reuse their thread. Never attach a later turn to a finished record.
                st = by_thread.get(record["_thread"]) if record["finished_at"] is None else None
                if st is not None:
                    row["slot"] = st.get("slot")
                    usage = row["usage"]
                    for key, other, field in (("prompt_tokens", "input_tokens", "prompt_tokens"),
                                              ("completion_tokens", "output_tokens", "generated")):
                        if key not in usage and other not in usage and st.get(field) is not None:
                            usage[key] = st[field]
                return row

            if request_id:
                for record in reversed(self.records):
                    if record["id"] == request_id:
                        return snapshot_row(record)
                return None
            return {"requests": [snapshot_row(r) for r in reversed(self.records)], "in_flight": len(running)}


def clear(services) -> dict:
    """Clear every configured model's finished requests; the count left are those still in flight."""
    return {"remaining": sum(svc.monitor.clear() for svc in services)}


def gather(services, request_id: str | None = None):
    """The monitor's answer over every configured model: one list, newest first, each record naming its model."""
    if request_id:
        for svc in services:
            found = svc.monitor.snapshot(request_id)
            if found is not None:
                return found
        return None
    parts = [svc.monitor.snapshot() for svc in services]
    requests = sorted((r for part in parts for r in part["requests"]), key=lambda r: r["started_at"], reverse=True)
    return {"requests": requests,
            "in_flight": sum(part["in_flight"] for part in parts), "capacity": RECORDS * len(services)}
