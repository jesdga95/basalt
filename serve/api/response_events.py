"""Assemble Responses API output items, streaming events and the final response."""

from __future__ import annotations

import base64
import json
import time
import uuid

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY
from serve.frontend import Event

ENCRYPTED_PREFIX = "basalt.r1:"                   # our own reasoning replay strings; others' are ignored
SUMMARY_LEVELS = ("auto", "concise", "detailed")  # reasoning.summary values that put the thinking on the summary channel


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _search_arguments(raw) -> dict:
    """A tool_search call's arguments as the JSON object the client's router deserializes."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {"query": raw}
        return value if isinstance(value, dict) else {"query": raw}
    return {"query": str(raw)} if raw is not None else {}


CALL_ITEMS = ("function_call", "custom_tool_call", "tool_search_call")


def _copy_part(part: dict) -> dict:
    out = part.copy()
    if "annotations" in out:
        out["annotations"] = out["annotations"].copy()
    if "logprobs" in out:
        out["logprobs"] = out["logprobs"].copy()
    return out


def _copy_item(item: dict) -> dict:
    out = item.copy()
    if "content" in out:
        out["content"] = [_copy_part(p) for p in out["content"]]
    if "summary" in out:
        out["summary"] = [_copy_part(p) for p in out["summary"]]
    if "logprobs" in out:
        out["logprobs"] = out["logprobs"].copy()
    return out


class Assembler:
    """Builds one response's output items and typed events from Service.run's events."""

    def __init__(self, req: dict, model: str, prompt_tokens: int, names: dict, encrypted: bool, rid: str | None = None):
        self.names, self.encrypted = names, encrypted
        self.prompt_tokens = prompt_tokens
        self.seq = 0
        self.item = None                             # the open output item
        self._chunks: list[str] = []                 # buffered text deltas for the open item
        self._call_idx: int | None = None            # index of the open call item in self.calls
        self.lps: list[dict] = []                    # the answer tokens' logprobs not yet in a delta
        # Basalt's: a reasoning item's and each call item's tokens, on the item as `logprobs`
        self.want_lp = req.get(LOGPROBS_KEY) is not None
        self.lps_reasoning: list[dict] = []
        self.lps_tools: dict[int, list[dict]] = {}
        self.calls: list[dict] = []                  # the call items, in order: tool call i is calls[i]
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        # The thinking rides one channel: the summary when the request asks for one (the raw thinking, not a
        # compression of it: a local model has no summarizer), else reasoning_text.
        self.summary_channel = reasoning.get("summary") in SUMMARY_LEVELS
        self.response = {
            "id": rid or new_id("resp"), "object": "response", "created_at": int(time.time()), "status": "in_progress",
            "background": False, "error": None, "incomplete_details": None,
            "instructions": req.get("instructions"), "max_output_tokens": req.get("max_output_tokens"),
            "model": model, "output": [], "parallel_tool_calls": req.get("parallel_tool_calls", True),
            "previous_response_id": req.get("previous_response_id") if req.get("_response_store") is not None else None,
            "reasoning": {"effort": reasoning.get("effort"), "summary": reasoning.get("summary")},
            "store": req.get("_response_store", False), "temperature": req.get("temperature"),
            "text": req.get("text") if isinstance(req.get("text"), dict) else {"format": {"type": "text"}},
            "tool_choice": req.get("tool_choice", "auto"), "tools": req.get("tools") or [],
            "top_p": req.get("top_p"), "top_logprobs": req.get("top_logprobs"), "truncation": "disabled", "usage": None, "user": None,
            "metadata": req.get("metadata") or {}}

        if req.get("_response_conversation"):
            self.response["conversation"] = {"id": req["_response_conversation"]}

    # --- events
    def event(self, kind, **data) -> dict:
        e = {"type": kind, "sequence_number": self.seq, **data}
        self.seq += 1
        return e

    def _flush_text(self) -> None:
        """Materialize buffered deltas into the open item before reading or closing it."""
        if not self._chunks or self.item is None:
            return
        chunk = "".join(self._chunks)
        self._chunks.clear()
        kind = self.item["type"]
        if kind in ("message", "reasoning"):
            part = self._thought(self.item) if kind == "reasoning" else self.item["content"][0]
            part["text"] = part["text"] + chunk if part["text"] else chunk
        elif kind == "function_call":
            self.item["arguments"] = self.item["arguments"] + chunk if self.item["arguments"] else chunk

    def _thought(self, item) -> dict:
        """The part of a reasoning item that carries its thinking: the summary part or the reasoning_text part."""
        return item["summary"][0] if self.summary_channel else item["content"][0]

    def _reasoning_delta(self, item_id, delta, **extra) -> dict:
        if self.summary_channel:
            return self.event("response.reasoning_summary_text.delta", item_id=item_id, output_index=self.index,
                              summary_index=0, delta=delta, **extra)
        return self.event("response.reasoning_text.delta", item_id=item_id, output_index=self.index,
                          content_index=0, delta=delta, **extra)

    def snapshot(self) -> dict:
        self._flush_text()
        out = self.response.copy()
        out["output"] = [_copy_item(item) for item in self.response["output"]]
        return out

    def start(self) -> list[dict]:
        return [self.event("response.created", response=self.snapshot()),
                self.event("response.in_progress", response=self.snapshot())]

    def in_progress(self) -> dict:
        """A keep-alive event; SSE comments would not reset a client's idle timer."""
        return self.event("response.in_progress", response=self.snapshot())

    def _open(self, item) -> list[dict]:
        self.response["output"].append(item)
        self.item = item
        self._chunks.clear()
        self._call_idx = None
        if self.want_lp and item["type"] in ("reasoning", *CALL_ITEMS):
            item["logprobs"] = []
            if item["type"] != "reasoning":
                self._call_idx = len(self.calls)
                self.calls.append(item)
        out = [self.event("response.output_item.added", output_index=self.index, item=_copy_item(item))]
        if item["type"] == "message":
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
            item["content"].append(part)
            out.append(self.event("response.content_part.added", item_id=item["id"], output_index=self.index,
                                  content_index=0, part=_copy_part(part)))
        return out

    @property
    def index(self) -> int:
        return len(self.response["output"]) - 1

    def close(self, status=None) -> list[dict]:
        if self.item is None:
            return []
        if status is None:      # a call replaced before its "tool_call" event was cut off
            status = "incomplete" if self.item["type"] in CALL_ITEMS else "completed"
        self._flush_text()
        item, call_idx = self.item, self._call_idx
        self.item, self._call_idx = None, None
        at, out = self.index, []
        item["status"] = status
        if call_idx is not None:
            item["logprobs"] += self.lps_tools.pop(call_idx, [])
        if item["type"] == "message":
            part = item["content"][0]
            if self.lps:
                part["logprobs"] += self.lps
                out.append(self.event("response.output_text.delta", item_id=item["id"], output_index=at,
                                      content_index=0, delta="", logprobs=self.lps))
                self.lps = []
            out += [self.event("response.output_text.done", item_id=item["id"], output_index=at, content_index=0,
                               text=part["text"], logprobs=part["logprobs"].copy()),
                    self.event("response.content_part.done", item_id=item["id"], output_index=at, content_index=0,
                               part=_copy_part(part))]
        elif item["type"] == "reasoning":
            if self.want_lp and self.lps_reasoning:
                item["logprobs"] += self.lps_reasoning
                out.append(self._reasoning_delta(item["id"], "", logprobs=self.lps_reasoning))
                self.lps_reasoning = []
            text = self._thought(item)["text"]
            if self.summary_channel:
                out += [self.event("response.reasoning_summary_text.done", item_id=item["id"], output_index=at,
                                   summary_index=0, text=text),
                        self.event("response.reasoning_summary_part.done", item_id=item["id"], output_index=at,
                                   summary_index=0, part=_copy_part(item["summary"][0]))]
            else:
                out.append(self.event("response.reasoning_text.done", item_id=item["id"], output_index=at,
                                      content_index=0, text=text))
            if self.encrypted:
                item["encrypted_content"] = ENCRYPTED_PREFIX + base64.b64encode(
                    json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")).decode("ascii")
        elif item["type"] == "function_call":
            out.append(self.event("response.function_call_arguments.done", item_id=item["id"], output_index=at,
                                  name=item["name"], arguments=item["arguments"]))
        elif item["type"] == "custom_tool_call":
            out.append(self.event("response.custom_tool_call_input.done", item_id=item["id"], output_index=at,
                                  input=item["input"]))
        out.append(self.event("response.output_item.done", output_index=at, item=_copy_item(item)))
        return out

    def logprob(self, channel: str, entry: dict, index: int | None = None) -> None:
        """A generated token's logprobs (Service.run's "logprobs" event): the answer's and the thinking's ride their next
        text delta, a call's go on its item when it closes."""
        if channel == "content":
            self.lps.append(entry)
        elif channel == "reasoning":
            self.lps_reasoning.append(entry)
        else:
            self.lps_tools.setdefault(index, []).append(entry)

    def feed(self, ev: Event) -> list[dict]:
        out = []
        kind = ev.kind
        if kind == "reasoning":
            if not ev.text:
                return out
            if self.item is None or self.item["type"] != "reasoning":
                out += self.close()
                item = {"id": new_id("rs"), "type": "reasoning", "status": "in_progress", "summary": []}
                if self.summary_channel:
                    item["summary"].append({"type": "summary_text", "text": ""})
                else:
                    item["content"] = [{"type": "reasoning_text", "text": ""}]
                out += self._open(item)
                if self.summary_channel:
                    out.append(self.event("response.reasoning_summary_part.added", item_id=self.item["id"],
                                          output_index=self.index, summary_index=0,
                                          part=_copy_part(self.item["summary"][0])))
            self._chunks.append(ev.text)
            extra = {}
            if self.want_lp:
                if self.lps_reasoning:
                    self.item["logprobs"] += self.lps_reasoning
                extra, self.lps_reasoning = {"logprobs": self.lps_reasoning}, []
            out.append(self._reasoning_delta(self.item["id"], ev.text, **extra))
        elif kind == "content":
            if not ev.text:
                return out
            if self.item is None or self.item["type"] != "message":
                out += self.close()
                out += self._open({"id": new_id("msg"), "type": "message", "status": "in_progress",
                                   "role": "assistant", "content": []})
            self._chunks.append(ev.text)
            if self.lps:
                self.item["content"][0]["logprobs"] += self.lps
                lps, self.lps = self.lps, []
            else:
                lps = []
            out.append(self.event("response.output_text.delta", item_id=self.item["id"], output_index=self.index,
                                  content_index=0, delta=ev.text, logprobs=lps))
        elif kind == "tool_start":
            out += self.close()
            out += self._open(self._call_item(ev))
        elif kind == "tool_args":
            item = self.item
            if item is None or item.get("call_id") != ev.call.id:
                return out
            if item["type"] == "function_call":         # a custom tool's input is sent whole, at its end
                if ev.text:
                    self._chunks.append(ev.text)
                extra = {}
                if self._call_idx is not None:          # the call's tokens so far ride its delta
                    got = self.lps_tools.pop(self._call_idx, [])
                    if got:
                        item["logprobs"] += got
                    extra = {"logprobs": got}
                out.append(self.event("response.function_call_arguments.delta", item_id=item["id"],
                                      output_index=self.index, delta=ev.text, **extra))
        elif kind == "tool_call":
            item = self.item
            if item is None or item.get("call_id") != ev.call.id:     # a call that was not announced while written
                out += self.close()
                out += self._open(self._call_item(ev))
                item = self.item
                if item["type"] == "function_call":
                    item["arguments"] = json.dumps(ev.call.arguments, ensure_ascii=False)
                    out.append(self.event("response.function_call_arguments.delta", item_id=item["id"],
                                          output_index=self.index, delta=item["arguments"]))
            if item["type"] == "tool_search_call":                  # the arguments travel whole, as an object
                item["arguments"] = _search_arguments(ev.call.arguments)
            if item["type"] == "custom_tool_call":
                value = ev.call.arguments.get("input") if isinstance(ev.call.arguments, dict) else None
                item["input"] = value if isinstance(value, str) else json.dumps(ev.call.arguments, ensure_ascii=False)
                out.append(self.event("response.custom_tool_call_input.delta", item_id=item["id"],
                                      output_index=self.index, delta=item["input"]))
            out += self.close("completed")
        return out

    def _call_item(self, ev: Event) -> dict:
        namespace, name, kind = self.names.get(ev.call.name, (None, ev.call.name, "function"))
        if kind == "custom":
            item = {"id": new_id("ctc"), "type": "custom_tool_call", "status": "in_progress", "call_id": ev.call.id,
                    "name": name, "input": ""}
        elif kind == "tool_search":
            # the hosted envelope the client parses: no name field; arguments travel as a JSON object
            item = {"id": new_id("tsc"), "type": "tool_search_call", "status": "in_progress",
                    "call_id": ev.call.id, "execution": "client", "arguments": {}}
        else:
            item = {"id": new_id("fc"), "type": "function_call", "status": "in_progress", "call_id": ev.call.id,
                    "name": name, "arguments": ""}
        if namespace:
            item["namespace"] = namespace
        return item

    def finish(self, done: dict) -> list[dict]:
        """Close open items, then complete the response or mark a cut-off reply incomplete."""
        length = done.get("finish") == "length"
        # an open call was cut off: incomplete whatever the finish
        unfinished = self.item is not None and self.item["type"] in CALL_ITEMS
        out = self.close("incomplete" if length or unfinished else "completed")
        if self.lps:                                         # held-back answer tokens after the message item closed
            msg = next((o for o in reversed(self.response["output"]) if o["type"] == "message"), None)
            if msg is not None:
                msg["content"][0]["logprobs"] += self.lps
            self.lps = []
        if self.lps_reasoning:                               # held-back reasoning tokens after the reasoning item closed
            if self.want_lp:
                rs = next((o for o in reversed(self.response["output"]) if o["type"] == "reasoning"), None)
                if rs is not None:
                    rs["logprobs"] += self.lps_reasoning
            self.lps_reasoning = []
        for k, entries in sorted(self.lps_tools.items()):    # a call's closing markup, after its item closed
            if k < len(self.calls):
                self.calls[k]["logprobs"] += entries
        self.lps_tools.clear()
        n = done.get("completion_tokens", 0)
        prompt = done.get("prompt_tokens", self.prompt_tokens)
        self.response["usage"] = {
            "input_tokens": prompt, "input_tokens_details": {"cached_tokens": min(done.get("reused") or 0, prompt)},
            "output_tokens": n, "output_tokens_details": {"reasoning_tokens": done.get("reasoning_tokens", 0)},
            "total_tokens": prompt + n}
        if done.get("reasoning_wrap_up"):
            self.response["usage"]["output_tokens_details"]["reasoning_wrap_up"] = done["reasoning_wrap_up"]
        extra = {"timings": done["timings"]} if done.get("timings") else {}
        if length or unfinished:
            self.response["status"] = "incomplete"
            if length:
                self.response["incomplete_details"] = {"reason": "max_output_tokens"}
            return out + [self.event("response.incomplete", response=self.snapshot(), **extra)]
        self.response["status"] = "completed"
        self.response["completed_at"] = int(time.time())
        return out + [self.event("response.completed", response=self.snapshot(), **extra)]

    def failed(self, message: str, code: str = "server_error") -> dict:
        """response.failed: an error after the stream started (the HTTP status is already sent)."""
        if self.item is not None:
            self._flush_text()
            self.item["status"] = "incomplete"
            self.item = None
            self._call_idx = None
        self.response["status"] = "failed"
        self.response["error"] = {"code": code, "message": message}
        return self.event("response.failed", response=self.snapshot())


def collect(events) -> dict | None:
    """The non-streaming answer: the latest response object in `events` (None if none was emitted)."""
    last = None
    for e in events:
        if isinstance(e, dict) and "response" in e:
            last = e["response"]
            if e.get("timings"):
                last = {**last, "timings": e["timings"]}
    return last
