"""Text-only layer between API clients and the engine (no model, no GPU).

  * Normalizes OpenAI and Anthropic requests into the chat template's message form.
  * Renders the model's Jinja chat template as Hugging Face does.
  * Parses streamed output into reasoning, content and `<tool_call><function=NAME><parameter=P>...` tool calls,
    never emitting a partial tag.
"""
from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from itertools import groupby
from pathlib import Path

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.api.documents import expand_documents, has_document
from serve.literal_tags import (CONTROL_MARK0, LITERAL_TAGS, THINK_MARKS, THINK_TAGS, TOOL_LITERAL_TAGS,  # noqa: F401
                                VISION_TAGS, _has_tag, _mark, _mark_deep, literal_tags, mark_think_literals,
                                unmark_think_literals)
from serve.output_parser import CodeTracker, JsonPrefix, OutputParser, ends_in_a_quote  # noqa: F401
from serve.tool_calls import (CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START,  # noqa: F401
                              THINK_END, THINK_QUOTE_WINDOW, Event, ToolCall, _APOSTROPHE, _DQUOTE, _QUOTE_OPENERS,
                              _QUOTED_OPEN, _closes_again, _decode_param, _deref, _full_close_end, _hold_prefixes,
                              _is_string_choice_union, _param_end_info, _starts_json_object, _string_object_union, _tail, _text_kinds,
                              _tool_properties, _union_variants, call_end, forced_call, hold_back, param_end, parse_tool_call,
                              tool_choice_of)


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the messages; a ValueError so the client gets a 400 with its message."""


class _Generation(Extension):
    """transformers' `{% generation %}` block (it marks the assistant's tokens for training masks): its body renders as
    it is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


class _Sandbox(ImmutableSandboxedEnvironment):
    """The sandbox, quick enough to run over a whole conversation at each call: a message's field is read straight from
    its dict, where the sandbox would try an attribute first, and the verdict on an attribute is kept by type and name,
    all it depends on. Names a dict has itself (`items`, `update`) go the sandbox's way."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._safe: dict[tuple[type, str], bool] = {}

    def getattr(self, obj, attribute):
        if type(obj) is dict and not hasattr(dict, attribute):
            return obj[attribute] if attribute in obj else self.undefined(obj=obj, name=attribute)
        return super().getattr(obj, attribute)

    def is_safe_attribute(self, obj, attr, value):
        safe = self._safe.get((type(obj), attr))
        if safe is None:
            safe = super().is_safe_attribute(obj, attr, value)
            if len(self._safe) < 1024:           # a template can build names from what a client sent
                self._safe[type(obj), attr] = safe
        return safe


class ChatTemplate:
    """The model's chat template, rendered with the Jinja settings of transformers' apply_chat_template."""

    @classmethod
    def from_file(cls, path: str | Path) -> "ChatTemplate":
        return cls(Path(path).read_text(encoding="utf-8"))

    def __init__(self, source: str):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = _Sandbox(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", _Generation])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self.template = env.from_string(self.source)

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)


# ------------------------------------------------------------------------------------------------ requests
class TextParts(str):
    """Message text joined from several text parts, as every template reads it; `parts` keeps them for an encoder that
    tokenizes each part on its own (Qwen4's)."""
    parts: tuple[str, ...] = ()

    def __new__(cls, parts: list[str]):
        text = super().__new__(cls, "".join(parts))
        text.parts = tuple(parts)
        return text


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    elif not isinstance(content, list):
        raise ValueError("content must be a string, list, or object")
    out = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in ("text", "input_text", None):
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ValueError("content text must be a string")
            out.append(text or "")
    return TextParts(out) if len(out) > 1 else "".join(out)


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")
VIDEO_SAMPLING = ("fps", "max_frames")
VIDEO_OPTIONS = (*VIDEO_SAMPLING, "timestamp_offset")

# client spellings of a thinking level -> minimal, low, medium, high, max or none; a dialect says what its template takes
# for each (minimal is thinking off for a template with no such level: Service.thinking_kwargs)
EFFORT = {"none": None, "off": None, "minimal": "minimal", "disabled": None, "false": None, "no_think": None,
          "low": "low", "medium": "medium", "high": "high", "xhigh": "max", "max": "max", "maximum": "max",
          "extreme": "max"}
EFFORT_TIERS = ("max", "xhigh", "high", "medium", "low", "minimal")   # the tiers a client names, highest first


def effort_kwargs(value) -> dict:
    """A client's reasoning effort as template kwargs; unknown values are a 400."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key.isdigit() and 1 <= int(key) <= 100:   # the dialect takes a number or refuses it
        return {"reasoning_effort": int(key)}
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or max")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """A thinking budget in tokens (Anthropic's budget_tokens, llama.cpp's reasoning_budget) -> a level: up to 2048
    low, up to 8192 medium, else high."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n <= 2048 else "medium" if n <= 8192 else "high"}


def llama_budget(value) -> dict:
    """llama.cpp's reasoning_budget as template kwargs: 0 is thinking off, -1 (any negative) is unbounded, which
    asks for the model's highest effort, N > 0 is a token budget, and names a level as Anthropic's budget does.
    The token cap itself is the service's (Service.reasoning_budget)."""
    if value is None:
        return {}
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not {value!r}")
    if value == 0:
        return {"enable_thinking": False}
    return {"reasoning_effort": "max"} if value < 0 else budget_effort(value)


def preserve_kwargs(value) -> dict:
    """llama.cpp's chat_template_kwargs.preserve_reasoning: keep earlier turns' thinking in the prompt."""
    if value is None:
        return {}
    if not isinstance(value, bool):
        raise ValueError(f"preserve_reasoning: expected true or false, not {value!r}")
    return {"preserve_reasoning": value}


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS
                                             for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as a data: URL, http(s) URL or local path (OpenAI, Responses and Anthropic shapes)."""
    if part.get("type") == "image":
        src = part.get("source") if isinstance(part.get("source"), dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as a data: URL, http(s) URL or local path: OpenAI's video_url (a string or {"url"}),
    llama.cpp's input_video ({"url"} or {"data", "format"}), the Responses API's input_video with a video_url string,
    and the Anthropic-style video block (a "source" of type base64 or url, as an image block's)."""
    if part.get("type") == "video" and part.get("source") is not None:
        src = part.get("source")
        if isinstance(src, str):
            return src
        src = src if isinstance(src, dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if url is None and isinstance(part.get("input_video"), dict):
        iv = part["input_video"]
        if iv.get("data"):
            return f"data:video/{iv.get('format') or 'mp4'};base64,{iv['data']}"
        url = iv.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    return url if isinstance(url, str) else ""


def _video_item(part: dict) -> dict:
    """The template's video item: its source, sampling and time offset (on the part or in the URL object)."""
    item = {"type": "video", "source": _video_source(part)}
    holders = [part] + [part[k] for k in ("video_url", "input_video") if isinstance(part.get(k), dict)]
    for key in VIDEO_OPTIONS:
        for h in holders:
            if h.get(key) is not None:
                item[key] = h[key]
                break
    return item


class _ToolDefinitions(dict):
    """An internally expanded JSON block, distinct from user-supplied text."""


def _parts_of(content):
    """The one form of message and tool result content in every API: a string without images or videos, else its list
    of text, image and video items. Documents become their text and page images first."""
    if isinstance(content, dict):
        content = [content]
    elif content is not None and not isinstance(content, (str, list)):
        raise ValueError("content must be a string, list, or object")
    original = None
    if has_document(content):
        # The document reader emits distinct captions, page text and delimiters.
        original = {id(part) for part in content}
        content = expand_documents(content)
    if not _has_image(content):
        return _text_of(content)
    items, pending = [], []

    def flush():
        if pending:
            items.append({"type": "text", "text": "".join(pending)})
            pending.clear()

    for part in content:
        if not isinstance(part, dict):
            continue
        if isinstance(part, _ToolDefinitions):
            flush()
            items.append(dict(part))
        elif part.get("type") in IMAGE_PARTS:
            flush()
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            flush()
            items.append(_video_item(part))
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ValueError("content text must be a string")
            if original is not None and id(part) not in original:
                flush()
                items.append({"type": "text", "text": text or ""})
            else:
                pending.append(text or "")
    flush()
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the conversation in prompt order."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages) -> list[dict]:
    """The image and video items of the conversation in prompt order, each with the role of its message."""
    return [dict(item, role=m.get("role")) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video")]


class LateSystemMessage(dict):
    """A system turn rendered as user for the template, never a user task for adapter routing."""


def place_late_system(messages: list[dict], keep: bool) -> list[dict]:
    """System messages after the first keep their role where the model's template takes a system turn anywhere (`keep`,
    Dialect.late_system). Else, and for one that holds pictures, they become user messages in place: merging them into
    the first would change the prompt start and lose the cache."""
    return [LateSystemMessage(m, role="user") if m.get("role") == "system" and i > 0 and not (keep and isinstance(m.get("content"), str))
            else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """A list of objects from `value` (a double-encoded JSON string is decoded); None is empty, anything else a
    ValueError naming `name`."""
    if value is None:
        return []
    if isinstance(value, str):
        from serve.handler_body import JSON_MAX_DEPTH, _json_depth
        # imported here, not at the top: handler_body -> engine.process -> api.grammar -> this module
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):    # a string nested deep enough overflows the decoder itself
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
        if _json_depth(value) > JSON_MAX_DEPTH:
            raise ValueError(f"{name} must be a list of objects (it nests more than {JSON_MAX_DEPTH} levels deep)")
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[tuple, None]" = OrderedDict()   # orders of tool names seen, least recently used first
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """Put `tools` in the order their names were first seen, so a client that lists the same tools in another order
    keeps the prompt prefix (the template renders tools before the system prompt, so one swap re-reads the whole
    conversation). The closest remembered order that shares at least half the names decides: its tools keep its
    order and tools it lacks follow in the order sent, which moves the prefix back the least. A tool set with no such
    relative, a single tool, or duplicate names is left as sent. Based on Strata 1a62f6d."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    have = set(names)
    if len(have) != len(names):
        return tools
    with _TOOL_ORDERS_LOCK:
        best, shared = None, 0
        for order in reversed(_TOOL_ORDERS):         # most recent first, so ties go to the newest
            n = len(have.intersection(order))
            if n > shared:
                best, shared = order, n
        if best is None or shared * 2 < len(names):
            result = tuple(names)
        else:
            known = set(best)
            result = tuple([n for n in best if n in have] + [n for n in names if n not in known])
        _TOOL_ORDERS.pop(result, None)
        _TOOL_ORDERS[result] = None
        while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
            _TOOL_ORDERS.popitem(last=False)
    if list(result) == names:
        return tools
    pos = {n: k for k, n in enumerate(result)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """A request's tools as named objects, in the OpenAI shape (`wrapper` "function") or Anthropic's (None);
    anything else is a ValueError, no value is no tools. A tool's schema ("parameters" / "input_schema") is an object
    when it is there: a string or a list would otherwise fail on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools").copy()
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        # MCP tools/list entries can arrive alongside native function definitions.
        # Normalize before validation so the template and the grammar see the same schema.
        if "inputSchema" in fn and key not in fn:
            normalized = fn.copy()
            normalized[key] = normalized.pop("inputSchema")
            tools[i] = normalized if fn is t else {**t, wrapper: normalized}
            fn = normalized
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
        if isinstance(schema, dict) and schema.get("properties") is not None and not isinstance(schema["properties"], dict):
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}.properties" must be an object, '
                             f'not {type(schema["properties"]).__name__}')
    return tools


def _order_chat_tool_results(messages: list[dict]) -> None:
    """Restore a complete, unambiguous run of tool results to its assistant's call order."""
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = [c.get("_call_id") for c in prev.get("tool_calls") or []] if prev.get("role") == "assistant" else []
        results = [m.get("_call_id") for m in messages[i:j]]
        if len(calls) == len(results) and all(isinstance(cid, str) and cid for cid in calls + results):
            if len(set(calls)) == len(calls) and len(set(results)) == len(results) and set(calls) == set(results):
                rank = {cid: n for n, cid in enumerate(calls)}
                messages[i:j] = sorted(messages[i:j], key=lambda m: rank[m["_call_id"]])
        i = j
    for message in messages:
        message.pop("_call_id", None)
        for call in message.get("tool_calls") or []:
            call.pop("_call_id", None)


def _checked_tool_call(call: dict, label: str = "each tool call") -> dict:
    """Validate a tool call's function name and normalize non-dict arguments for Jinja templates."""
    fn = call["function"]
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label} must have a string name")
    args = fn.get("arguments")
    if args is None:
        args = {}
    elif not isinstance(args, dict):
        args = {"arguments": args}
    return {**call, "function": {"name": name, "arguments": args}}


# A tool call id that names the response which issued it: "call_<16 hex>_<n>" (DeepseekParser).
_STEP_ID = re.compile(r"call_([0-9a-f]{16})_\d+\Z")


def _split_tool_steps(messages: list[dict]) -> list[dict]:
    """Restore the prompt prefix when a client merges several tool steps into one assistant message.
    Group adjacent calls by response ID and keep each group's results in arrival order. Leave ambiguous
    histories unchanged. Reasoning goes with the last step. Text goes with the first step during the turn
    and becomes a closing assistant message once the conversation moves on."""
    out, i = [], 0
    while i < len(messages):
        m = messages[i]
        i += 1
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if not isinstance(calls, list) or len(calls) < 2 or \
                not all(isinstance(c, dict) and isinstance(c.get("id"), str) for c in calls):
            out.append(m)                               # one call, or an id that is no string: nothing to split
            continue
        steps: list[tuple[str, list[dict]]] = []        # (response mark, its calls in order)
        marked = True
        for c in calls:
            found = _STEP_ID.match(c["id"])
            if not found:
                marked = False
                break
            if steps and steps[-1][0] == found.group(1):
                steps[-1][1].append(c)
            else:
                steps.append((found.group(1), [c]))
        j = i
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        owner = {c["id"]: n for n, (_, cs) in enumerate(steps) for c in cs}
        answered = [r.get("tool_call_id") for r in messages[i:j]]
        # exactly one result for every call: a missing, repeated or unknown one leaves the history as it was sent
        if not marked or len(steps) < 2 or len({mark for mark, _ in steps}) != len(steps) or len(owner) != len(calls) \
                or len(answered) != len(calls) or any(not isinstance(a, str) for a in answered) or set(answered) != set(owner):
            out.append(m)
            continue
        went_on = j < len(messages)
        results: list[list[dict]] = [[] for _ in steps]     # each step's results, in the order they were sent
        for r in messages[i:j]:
            results[owner[r["tool_call_id"]]].append(r)
        for n, (_, cs) in enumerate(steps):
            step = {"role": "assistant", "content": m.get("content") if n == 0 and not went_on else None,
                    "tool_calls": cs}
            if n == len(steps) - 1:                     # thinking arrives under either name
                step.update({k: m[k] for k in ("reasoning_content", "reasoning") if k in m})
            out.append(step)
            out.extend(results[n])
        if went_on and m.get("content"):
            out.append({"role": "assistant", "content": m["content"]})
        i = j
    return out


def openai_to_messages(req: dict, late_system: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs). `late_system`: the template takes
    a system turn after the first message (place_late_system)."""
    messages = []
    for m in _split_tool_steps(_object_list(req.get("messages"), "messages")):
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("each message must have a string role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content"))}
        if role == "tool":
            out["_call_id"] = m.get("tool_call_id")
        # an earlier turn's thinking: clients and gateways send it under either name
        name = "reasoning" if m.get("reasoning_content") is None else "reasoning_content"
        rc = m.get(name)
        if rc is not None:
            if not isinstance(rc, str):
                raise ValueError(f"{name} must be a string")
            if rc:
                out["reasoning_content"] = rc
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                args = fn.get("arguments")
                if isinstance(args, str):               # the template needs a mapping
                    from serve.handler_body import JSON_MAX_DEPTH, _json_depth
                    # imported here, not at the top: handler_body -> engine.process -> api.grammar -> this module
                    # a call the model left unparsable (cut off, unescaped) or one that decodes but nests past the
                    # depth bound (the template's tojson walker would recurse to death on the parsed value) is
                    # history like any other: it goes to the template as written, beside the client's error
                    # result, so the model sees what it sent
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except (json.JSONDecodeError, RecursionError):
                        pass
                    if _json_depth(args) > JSON_MAX_DEPTH:
                        args = fn["arguments"]          # the string goes to the template as it was sent
                calls.append(_checked_tool_call(
                    {"function": {"name": fn.get("name"), "arguments": args}, "_call_id": c.get("id")},
                    "each tool call"))
            out["tool_calls"] = calls
        messages.append(out)
    _order_chat_tool_results(messages)
    functions = []
    for t in _tool_list(req.get("tools"), "function"):
        fn = t.get("function", t) if t.get("type") == "function" else t
        if fn is not t and t.get("strict") is True and "strict" not in fn:
            fn = {**fn, "strict": True}
        functions.append(fn)
    tools = stable_tool_order(functions, lambda t: t["name"]) or None
    # Thinking, strongest first: off from any field (enable_thinking false, an effort of none, reasoning_budget 0,
    # a "reasoning": {"enabled": false}), then chat_template_kwargs.reasoning_effort, "reasoning_effort" or
    # Responses-style "reasoning": {"effort": ...}, and last the level a reasoning_budget implies
    # (-1: the highest, N: as Anthropic's budget_tokens)
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    template_kw = req.get("chat_template_kwargs")
    if template_kw is None:
        template_kw = {}
    elif not isinstance(template_kw, dict):
        raise ValueError("chat_template_kwargs must be an object")
    kwargs = {**llama_budget(req.get("reasoning_budget")),
              **effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort"))}
    if reasoning.get("enabled") is False:                 # the generic off switch; true is the route's default
        kwargs["enable_thinking"] = False
    if req.get("enable_thinking") is False:               # the top-level switch (vLLM, DashScope); true is the default
        kwargs["enable_thinking"] = False
    if "reasoning_effort" in template_kw:
        kwargs.update(effort_kwargs(template_kw["reasoning_effort"]))
    # chat_template_kwargs.thinking is Qwen4's own name for enable_thinking and wins over it
    if "enable_thinking" in template_kw and "thinking" not in template_kw and not template_kw["enable_thinking"]:
        kwargs["enable_thinking"] = False
    elif "thinking" in template_kw and not template_kw["thinking"]:
        kwargs["enable_thinking"] = False
    if kwargs.get("enable_thinking") is False:
        kwargs = {"enable_thinking": False}
    kwargs.update(preserve_kwargs(template_kw.get("preserve_reasoning")))
    if "terse" in template_kw:                       # Qwen4: the Sharp terse block (opt-in)
        if not isinstance(template_kw["terse"], bool):
            raise ValueError(f"chat_template_kwargs.terse: expected true or false, not {template_kw['terse']!r}")
        kwargs["terse"] = template_kw["terse"]
    return place_late_system(messages, late_system), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Pin Claude Code's per-request billing stamp to f's. The header at the start of its system prompt carries a
    `cch=` value that changes on every request and a `cc_version` 4th part that changes on every session; left alone
    they change the prompt ahead of the cached prefix. Only a header at the very start of the system text is
    touched, and only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


MAX_TOOL_REFERENCE_BYTES = 64 << 20   # all definitions expanded from tool references in one request


class ToolsWithDeferred(list):
    """The grammar and reply parser take every tool. Only the eager ones go in the template's tool list."""

    def __init__(self, eager, deferred):
        super().__init__(eager)
        self.extend(deferred)
        self.eager = eager or None
        self._by_name = {t["name"]: t for t in deferred}
        self._remaining = MAX_TOOL_REFERENCE_BYTES

    def result(self, content):
        """Replace adjacent tool references with the definitions the search found, in result order."""
        if isinstance(content, dict):
            content = [content]
        if not isinstance(content, list):
            return _parts_of(content)
        out = []
        for refs, group in groupby(content, lambda p: isinstance(p, dict) and p.get("type") == "tool_reference"):
            if not refs:
                out.extend(group)
                continue
            found = []
            for part in group:
                name = part.get("tool_name")
                if not isinstance(name, str) or name not in self._by_name:
                    continue
                # A short request can name the same large schema many times. Bound it before joining the result.
                text = json.dumps(self._by_name[name], ensure_ascii=False)
                self._remaining -= len(text.encode("utf-8")) + 2   # brackets or separator
                if self._remaining < 0:
                    raise ValueError("tool_reference blocks expand to too much text")
                found.append(text)
            if found:
                out.append(_ToolDefinitions(type="text", text="[" + ", ".join(found) + "]"))
        return _parts_of(out)


def anthropic_to_messages(req: dict, think_unasked: bool = True,
                          late_system: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, tools, kwargs). `think_unasked`: a request that asks nothing about
    thinking gets the template default; False renders it without thinking. `late_system`: as in openai_to_messages."""
    eager, deferred = [], []
    for t in _tool_list(req.get("tools"), None):
        target = deferred if t.get("defer_loading") is True else eager
        tool = {"name": t["name"], "description": t.get("description") or "",
                "parameters": t.get("input_schema") or {}}
        if t.get("strict") is True:
            tool["strict"] = True
        target.append(tool)
    # A search can add many tools at once. Only the names in the prompt prefix decide its stable order.
    eager = stable_tool_order(eager, lambda t: t["name"])
    tools = ToolsWithDeferred(eager, deferred) if deferred else eager or None
    tool_result = tools.result if deferred else _parts_of
    messages = []
    system = req.get("system")
    if system:
        system = _parts_of(system)
        messages.append({"role": "system", "content": pin_billing_stamp(system) if isinstance(system, str) else system})
    for m in _object_list(req.get("messages"), "messages"):
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("each message must have a string role")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if content is None:
            content = []
        elif isinstance(content, dict):
            content = [content]
        elif not isinstance(content, list):
            raise ValueError("message content must be a string, list, or object")
        parts, reasoning, calls = [], [], []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError("message content blocks must be objects")
            kind = block.get("type")
            if kind in ("text", "input_text", None) or kind in IMAGE_PARTS or kind in VIDEO_PARTS \
                    or kind in ("document", "search_result"):
                parts.append(block)
            elif kind == "thinking":
                thought = block.get("thinking")
                if thought is not None and not isinstance(thought, str):
                    raise ValueError("thinking block must have a string thinking field")
                reasoning.append(thought or "")
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name"), "arguments": block.get("input") or {}},
                              "_call_id": block.get("id")})
            elif kind == "tool_result":
                failed = block.get("is_error", False)
                if not isinstance(failed, bool):
                    raise ValueError("tool_result is_error must be a boolean")
                result = tool_result(block.get("content"))
                if failed:
                    # The templates see the result content, not the Messages API flag.
                    marker = "[tool error]\n" if result else "[tool error]"
                    if isinstance(result, list):
                        result.insert(0, {"type": "text", "text": marker})
                    elif isinstance(result, TextParts):
                        result = TextParts([marker, *result.parts])
                    else:
                        result = marker + result
                messages.append({"role": "tool", "content": result, "_call_id": block.get("tool_use_id")})
        if parts or calls or reasoning:
            out = {"role": role, "content": _parts_of(parts)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = [_checked_tool_call(c, "tool_use block") for c in calls]
            messages.append(out)
    kwargs = {}
    # "thinking": {"type": "disabled" | "enabled", "budget_tokens"} and "output_config": {"effort"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not (req.get("reasoning_budget_tokens") or req.get("thinking_budget_tokens")) and not think_unasked:
        # opt-in thinking: short helper calls that ask for none would otherwise spend their tokens thinking
        kwargs["enable_thinking"] = False
    _order_chat_tool_results(messages)
    return place_late_system(messages, late_system), tools, kwargs
