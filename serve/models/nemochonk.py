"""Mistral's Tekken v15 chat protocol for NemoChonk Nano."""
from __future__ import annotations

import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect


THINK, END_THINK = "[THINK]", "[/THINK]"
CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"
IMAGE, IMAGE_END = "[IMG]", "[IMG_END]"
# Only these ids change the reply's structure. The same bytes generated as BPE tokens are literal text.
MARK = {tag: chr(0xF2600 + i) for i, tag in enumerate((THINK, END_THINK, CALL, ARGS))}
TAG = {mark: tag for tag, mark in MARK.items()}
SPLIT = re.compile("([" + "".join(TAG) + "])")


def _json(value):
    return json.dumps(value, ensure_ascii=False)


def _tool(tool):
    fn = tool.get("function", tool)
    return {"type": "function", "function": {"name": fn["name"], "description": fn.get("description") or "",
                                             "parameters": fn.get("parameters") or {}}}


def _messages(messages):
    """Adjacent plain user or assistant messages share one turn. Tool results stay in call order."""
    turns = []
    for msg in messages:
        content = msg.get("content") or ""
        if isinstance(content, list):
            if any(part.get("type") not in ("text", "input_text", "output_text", "image") for part in content):
                raise frontend.TemplateRequestError("this decoder only accepts text and images")
            # The frontend has already extracted the sources. None marks a real picture
            # here, distinct from any literal token spelling supplied in the prompt.
            content = [None if p["type"] == "image" else p.get("text", "") for p in content]
        role = msg["role"]
        if (turns and role in ("assistant", "user") and turns[-1]["role"] == role
                and not (msg.get("tool_calls") or turns[-1].get("tool_calls") or msg.get("reasoning_content"))):
            previous = turns[-1]["content"]
            if isinstance(previous, list) or isinstance(content, list):
                def chunks(v):
                    return v if isinstance(v, list) else [v]
                turns[-1]["content"] = chunks(previous) + chunks(content)
            else:
                turns[-1]["content"] += "\n\n" + content
        else:
            turns.append(dict(msg, content=content))
    return turns


class TekkenTemplate:
    source = "Tekken v15 chat encoder (serve/models/nemochonk.py)"

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=True,
                     reasoning_effort=None, preserve_thinking=True, **_):
        """Only protocol literals are special. Every message body and JSON field is encoded separately."""
        parts, plain, cuts = [], [], []

        def append(text, *, data=False):
            if text:
                pos = cuts[-1] if cuts else 0
                parts.append(text)
                cuts.append(pos + len(text))
                if data:
                    plain.append((pos, cuts[-1]))

        def body(content):
            if isinstance(content, str):
                append(content, data=True)
                return
            pending = []
            for part in content:
                if part is None:
                    append("".join(pending), data=True)
                    pending.clear()
                    # The engine expands the pad into the row-major image, including the
                    # inter-row [IMG_BREAK] embeddings. [IMG_END] separates adjacent runs.
                    append(IMAGE + IMAGE_END)
                else:
                    pending.append(part)
            append("".join(pending), data=True)

        def field(start, text, end):
            append(start)
            body(text)
            append(end)

        effort = (reasoning_effort or "high") if enable_thinking else "low"
        if effort not in ("low", "high", "max"):
            raise frontend.TemplateRequestError("Tekken reasoning effort must be low, high or max")
        append("<s>")
        first_user = True
        turns = _messages(messages)
        last_user = max((i for i, m in enumerate(turns) if m["role"] == "user"), default=-1)
        for i, msg in enumerate(turns):
            role, content = msg["role"], msg["content"]
            if role == "system":
                field("[SYSTEM_PROMPT]", content, "[/SYSTEM_PROMPT]")
            elif role == "user":
                if first_user:
                    if tools:
                        field("[AVAILABLE_TOOLS]", _json([_tool(t) for t in tools]), "[/AVAILABLE_TOOLS]")
                    field("[MODEL_SETTINGS]", _json({"reasoning_effort": effort}), "[/MODEL_SETTINGS]")
                    first_user = False
                # The v15 encoder moves a single trailing image before the user's text.
                if isinstance(content, list) and content and content[-1] is None and None not in content[:-1]:
                    content = [None, *content[:-1]]
                field("[INST]", content, "[/INST]")
            elif role == "assistant":
                thought = msg.get("reasoning_content")
                if thought and (preserve_thinking or i > last_user):
                    field(THINK, thought, END_THINK)
                body(content)
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function", call)
                    field(CALL, fn["name"], ARGS)
                    append(_json(fn.get("arguments") or {}), data=True)
                append("</s>")
            elif role == "tool":
                field("[TOOL_RESULTS]", content, "[/TOOL_RESULTS]")
            else:
                raise frontend.TemplateRequestError(f"unsupported chat role {role!r}")
        # v15 has no "none" effort. Basalt's thinking-off switch prefills an empty block.
        if add_generation_prompt and not enable_thinking:
            append(THINK + END_THINK)
        return "".join(parts), plain, cuts[:-1]


class TekkenParser:
    """A reply may open its own reasoning block, then write text and any number of JSON tool calls."""

    def __init__(self, thinking, tools, stream_tools):
        self.state = "between" if thinking else "content"
        self.buf = ""
        self.tools = {t["name"] for t in tools or []}
        self.stream_tools = stream_tools
        self.call = None

    def _arguments(self, text, out):
        self.prefix.feed(text)
        self.buf += text
        n = self.prefix.safe - self.sent
        if n:
            part, self.buf = self.buf[:n], self.buf[n:]
            self.sent += n
            self.parts.append(part)
            if self.stream_tools:
                out.append(Event("tool_args", part, self.call))
        if self.prefix.state == "end":
            try:
                args = json.loads("".join(self.parts))
            except ValueError:
                args = None
            if isinstance(args, dict):
                out.append(Event("tool_call", call=ToolCall(self.call.name, args, self.call.id)))
            self.call, self.state = None, "content"
            if self.buf:
                out.append(Event("content", self.buf))
                self.buf = ""

    def feed(self, delta):
        out = []
        for part in SPLIT.split(delta):
            if not part:
                continue
            tag = TAG.get(part)
            if self.state == "call":
                self._arguments(tag or part, out)
            elif self.state == "name":
                if tag == ARGS:
                    if self.buf in self.tools:
                        self.call = ToolCall(self.buf, {})
                        self.prefix, self.sent, self.parts = frontend.JsonPrefix(), 0, []
                        self.state = "call"
                        if self.stream_tools:
                            out.append(Event("tool_start", call=self.call))
                    else:
                        out.append(Event("content", CALL + self.buf + ARGS))
                        self.state = "content"
                    self.buf = ""
                else:
                    self.buf += tag or part
            elif tag == THINK:
                self.state = "reasoning"
            elif tag == END_THINK:
                self.state = "content"
            elif tag == CALL and self.tools and self.state != "reasoning":
                self.state = "name"
            else:
                if self.state == "between":
                    self.state = "content"
                out.append(Event(self.state, tag or part))
        return out

    def finish(self):
        # A truncated call never becomes a tool_call event.
        out = [Event("content", CALL + self.buf)] if self.state == "name" else []
        self.buf = ""
        return out


class NemoChonk(Dialect):
    name = "nemochonk"
    uses_template_source = False
    multiple_system = True
    in_engine_vision = True
    image_start = ""
    image_pad = IMAGE
    stop_texts = ("</s>",)
    reasoning_close = END_THINK
    reasoning_ban = THINK
    marked_controls = tuple(MARK)
    control_marks = MARK
    grammar_bans_thinking = True
    call_newlines = 0
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template(self, source):
        return TekkenTemplate()

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, high or max")
        return {"medium": "high", "xhigh": "max"}.get(level, level)

    def parser(self, thinking, tools, stream_tools=True):
        return TekkenParser(thinking, tools, stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + (name + ARGS if name else "")
