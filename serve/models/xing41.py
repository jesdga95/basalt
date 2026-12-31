"""The Xing4.1-Flash dialect: <think> reasoning and XML-style tool calls:

    <_bot>
    <think>REASONING</think>
    ANSWER
    <tool_call>NAME<param_key>PARAM</param_key><param_value>VALUE</param_value></tool_call>
    <_end>

Turn/stop markers follow the Xing4.1-Flash vocabulary (`<_end>`, `<_user>`, `<_observation>`).
"""
from __future__ import annotations

import json
from json.encoder import encode_basestring as _encode_str

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

CALL, CALL_END = "<tool_call>", "</tool_call>"
KEY, KEY_END = "<param_key>", "</param_key>"
VALUE, VALUE_END = "<param_value>", "</param_value>"
THINK, THINK_END = "<think>", "</think>"
RESPONSE, RESPONSE_END = "<tool_response>", "</tool_response>"
HOLD = (
    CALL, CALL_END, KEY, KEY_END, VALUE, VALUE_END, THINK, THINK_END,
    "<_end>", "<_user>", "<_observation>",
)
_CALL_END_HOLD = (CALL_END,)
_VALUE_HOLD = (VALUE_END,)
_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode


class Xing41Parser:
    """Incremental parser for Xing4.1-Flash replies.

    `state` is "reasoning", "content", or "call". Trailing partial markers are held back so tags split across
    streaming deltas never leak into answer text or corrupt parameter boundaries.
    """

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.props = {t.get("name"): frontend._tool_properties(t) for t in tools or []}
        self.forced_name = ""
        self.call: ToolCall | None = None
        self.args: dict = {}
        self.key, self.schema = "", None
        self._raw_parts: list[str] = []
        self.first = True
        self.lead = True
        self.calls_seen = False

    @property
    def raw(self) -> str:
        return "".join(self._raw_parts)

    def _text(self, out: list, kind: str, upto: int) -> None:
        if upto > 0:
            out.append(Event(kind, self.buf[:upto]))
            self.buf = self.buf[upto:]

    def _emit(self, out: list, upto: int) -> None:
        if upto > 0 and self.state == "content":
            self.lead = False
        self._text(out, self.state, upto)

    def set_forced_opening(self, opening: str) -> None:
        self.forced_name = opening.removeprefix(CALL).removesuffix(KEY)

    def _allowed(self) -> bool:
        return self.call is not None and (not self.forced_name or self.call.name == self.forced_name)

    def _start(self, out: list) -> None:
        if self.stream_tools and self._allowed():
            out.append(Event("tool_start", call=self.call))

    def _frag(self, out: list, name: str, value) -> None:
        if not self.stream_tools:
            return
        piece = _encode_str(name) + ": " + _JSON_ENCODE(value)
        out.append(Event("tool_args", ("{" if self.first else ", ") + piece, call=self.call))
        self.first = False

    def _commit(self, out: list) -> None:
        if self._allowed():
            text = "".join(self._raw_parts)
            value = frontend._decode_param(text, self.schema) if isinstance(self.schema, dict) and self.schema else text
            self.args[self.key] = value
            self._frag(out, self.key, value)
        self.key, self.schema, self._raw_parts = "", None, []

    def _end_call(self, out: list) -> None:
        if self._allowed():
            if self.stream_tools:
                out.append(Event("tool_args", "}" if not self.first else "{}", call=self.call))
            out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id)))
        self.call, self.args, self.first = None, {}, True

    def _drop_open(self) -> None:
        if self.buf.startswith(THINK):
            self.buf = self.buf[len(THINK):]

    def _reasoning(self, out: list) -> bool:
        buf = self.buf
        if not buf:
            return False
        if "<" not in buf:
            out.append(Event("reasoning", buf))
            self.buf = ""
            return False
        self._drop_open()
        end = self.buf.find(THINK_END)
        if end >= 0:
            self._emit(out, end)
            self.buf = self.buf[len(THINK_END):]
            self.state = "content"
            return True
        keep = frontend.hold_back(self.buf, HOLD)
        self._emit(out, len(self.buf) - keep)
        return False

    def _content(self, out: list) -> bool:
        if self.lead:
            head = self.buf.lstrip("\n")
            self.buf = head
            if not self.buf:
                return False
        buf = self.buf
        if not buf:
            return False
        if "<" not in buf:
            if not buf.endswith("\n"):
                self.lead = False
                out.append(Event("content", buf))
                self.buf = ""
                return False
            upto = len(buf.rstrip("\n"))
            if upto > 0:
                self.lead = False
                out.append(Event("content", buf[:upto]))
                self.buf = buf[upto:]
            return False
        call = buf.find(CALL) if self.props else -1
        think = buf.find(THINK)
        if think >= 0 and (call < 0 or think < call):
            self._emit(out, think)
            self.buf = self.buf[len(THINK):]
            self.state = "reasoning"
            return True
        if call >= 0:
            head = buf[:call].rstrip("\n")
            if head:
                self.lead = False
            out.append(Event("content", head))
            self.buf, self.state, self.calls_seen = buf[call + len(CALL):], "call", True
            return True
        keep = frontend.hold_back(buf, HOLD)
        self._emit(out, len(buf[:len(buf) - keep].rstrip("\n")))
        return False

    def _call(self, out: list) -> bool:
        buf = self.buf
        if self.key:
            if "<" not in buf:
                if buf:
                    self._raw_parts.append(buf)
                    self.buf = ""
                return False
            end = buf.find(VALUE_END)
            if end < 0:
                keep = frontend.hold_back(buf, _VALUE_HOLD)
                cut = len(buf) - keep
                if cut:
                    self._raw_parts.append(buf[:cut])
                    self.buf = buf[cut:]
                return False
            if end:
                self._raw_parts.append(buf[:end])
            self.buf = buf[end + len(VALUE_END):]
            self._commit(out)
            return True
        key_at, call_end_at = buf.find(KEY), buf.find(CALL_END)
        if call_end_at < 0 and key_at >= 0 and key_at >= len(buf) - frontend.hold_back(buf, _CALL_END_HOLD):
            return False
        if self.call is None:
            if key_at < 0 and call_end_at < 0:
                return False
            if call_end_at >= 0 and (key_at < 0 or call_end_at < key_at):
                self.call = ToolCall(buf[:call_end_at].strip(), {})
                self.buf = buf[call_end_at + len(CALL_END):]
                self._start(out)
                self._end_call(out)
                self.state = "content"
                return True
            self.call = ToolCall(buf[:key_at].strip(), {})
            self._start(out)
            self.buf = buf[key_at:]
            return True
        if call_end_at >= 0 and (key_at < 0 or call_end_at < key_at):
            self.buf = buf[call_end_at + len(CALL_END):]
            self._end_call(out)
            self.state = "content"
            return True
        if key_at < 0:
            return False
        limit = call_end_at if call_end_at >= 0 else len(buf)
        end = buf.find(KEY_END, key_at + len(KEY), limit)
        if end < 0:
            if call_end_at >= 0:
                self.buf = buf[call_end_at + len(CALL_END):]
                self._end_call(out)
                self.state = "content"
                return True
            return False
        name = buf[key_at + len(KEY):end].strip()
        next_key = buf.find(KEY, end + len(KEY_END), limit)
        at = buf.find(VALUE, end + len(KEY_END), next_key if next_key >= 0 else limit)
        if at < 0:
            if next_key >= 0:
                self.buf = buf[next_key:]
                return True
            if call_end_at >= 0:
                self.buf = buf[call_end_at + len(CALL_END):]
                self._end_call(out)
                self.state = "content"
                return True
            return False
        self.key = name
        self.schema = (self.props.get(self.call.name) or {}).get(self.key)
        self.buf = buf[at + len(VALUE):]
        return True

    def feed(self, delta: str) -> list:
        if not self.buf and delta and "<" not in delta:
            if self.state == "call":
                if self.key:
                    self._raw_parts.append(delta)
                    return []
            elif self.state == "reasoning":
                return [Event("reasoning", delta)]
            elif not self.lead and not delta.endswith("\n"):
                return [Event("content", delta)]
        self.buf += delta
        out: list = []
        while True:
            if self.state == "reasoning":
                moved = self._reasoning(out)
            elif self.state == "content":
                moved = self._content(out)
            else:
                moved = self._call(out)
            if not moved:
                return out

    def finish(self) -> list:
        out: list = []
        while self.state == "call" and self._call(out):
            pass
        if self.state == "call":
            self.call, self.args, self.key, self.schema, self._raw_parts, self.first = None, {}, "", None, [], True
            self.buf = ""
            self.state = "content"
        if self.buf:
            self._emit(out, len(self.buf))
        return out


class _Renderer:
    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        text = self.inner.render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        off = add_generation_prompt and kwargs.get("enable_thinking") is False
        return text + THINK_END if off and text.endswith(THINK) else text


class Xing41(Dialect):
    name = "xing41"
    stop_texts = ("<_end>", "<_user>", "<_observation>")
    reasoning_close = "</think>"
    call_newlines = 1
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return Xing41Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + (name or "")

    def unguarded_opening(self, name, tools):
        tool = next(t for t in tools if t.get("name") == name)
        params = tool.get("parameters")
        required = params.get("required") if isinstance(params, dict) else None
        needs_key = isinstance(required, list) and any(isinstance(k, str) and k for k in required)
        return self.forced_opening(name) + (KEY if needs_key else "")
