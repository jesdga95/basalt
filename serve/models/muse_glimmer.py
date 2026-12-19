from __future__ import annotations

import html
import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS = "<|begin_of_text|>"
EOS = "<|end_of_text|>"
START = "<|start|>"
MSG = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
OWN_TOKENS = (BOS, EOS, START, MSG, EOM, EOT, "<|finetune_right_pad|>")
MARK0 = 0xF2600
OWN_MARKS = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS)}
MARK_TEXT = {v: k for k, v in OWN_MARKS.items()}
START_M, MSG_M, EOM_M = OWN_MARKS[START], OWN_MARKS[MSG], OWN_MARKS[EOM]
EOT_M, EOS_M = OWN_MARKS[EOT], OWN_MARKS[EOS]
MARKED = (START, MSG, EOM)

_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.DOTALL)
_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.DOTALL)


def _unmark_text(s: str) -> str:
    if not s or not any(m in s for m in MARK_TEXT):
        return s
    for m, t in MARK_TEXT.items():
        if m in s:
            s = s.replace(m, t)
    return s


def _parse_atem(body: str, tools: dict[str, dict]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for m in _INVOKE_RE.finditer(body):
        name = html.unescape(_unmark_text(m.group(1)))
        inner = m.group(2)
        props = frontend._tool_properties(tools.get(name))
        args: dict = {}
        for pm in _PARAM_RE.finditer(inner):
            k = html.unescape(_unmark_text(pm.group(1)))
            raw = _unmark_text(pm.group(2))
            args[k] = frontend._decode_param(raw, props.get(k))
        calls.append(ToolCall(name=name, arguments=args))
    return calls


class MuseGlimmerParser:
    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True,
                 by_id: bool = True):
        self.state = "header"
        self.buf = ""
        self.recipient = ""
        self.raw_call = ""
        self.stream_tools = stream_tools
        self.s_tok = START_M if by_id else START
        self.m_tok = MSG_M if by_id else MSG
        self.e_tok = EOM_M if by_id else EOM
        self.stops = (EOT_M, EOS_M) if by_id else (EOT, EOS)
        self.delims = (self.e_tok, self.s_tok, *self.stops)
        self.tools: dict[str, dict] = {}
        for t in tools or ():
            if not isinstance(t, dict):
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            if fn.get("name"):
                self.tools[fn["name"]] = fn
        self.has_tools = bool(self.tools)

    def _emit_calls(self, out: list[Event], text: str) -> None:
        calls = _parse_atem(text, self.tools) if self.has_tools else []
        if not calls:
            if text:
                out.append(Event("content", _unmark_text(text)))
            return
        for call in calls:
            if self.stream_tools:
                out.append(Event("tool_start", call=call))
                out.append(Event("tool_args", json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":")), call=call))
            out.append(Event("tool_call", call=call))

    def _step(self, out: list[Event]) -> bool:
        if not self.buf:
            return False
        st, mg, em = self.s_tok, self.m_tok, self.e_tok
        if self.state == "between":
            for tok in (em, *self.stops):
                if self.buf.startswith(tok):
                    self.buf = self.buf[len(tok):]
                    return True
            if self.buf.startswith(st):
                self.buf = self.buf[len(st):]
                self.state = "header"
                return True
            if any(m.startswith(self.buf) for m in self.delims):
                return False
            cut = min((i for m in self.delims if (i := self.buf.find(m)) >= 0), default=-1)
            if cut >= 0:
                if cut:
                    out.append(Event("content", _unmark_text(self.buf[:cut])))
                self.buf = self.buf[cut:]
                return True
            keep = frontend.hold_back(self.buf, self.delims)
            if len(self.buf) > keep:
                out.append(Event("content", _unmark_text(self.buf[:len(self.buf) - keep])))
                self.buf = self.buf[len(self.buf) - keep:]
            return False

        if self.state == "header":
            mi = self.buf.find(mg)
            if mi < 0:
                if len(self.buf) > 256:
                    out.append(Event("content", _unmark_text(self.buf)))
                    self.buf = ""
                    self.state = "content"
                    return True
                return False
            hdr = self.buf[:mi].strip()
            self.buf = self.buf[mi + len(mg):]
            m = re.search(r'\bto=(\S+)', hdr)
            self.recipient = m.group(1) if m else "user"
            if self.recipient == "self":
                self.state = "reasoning"
            elif self.recipient in ("user", "commentary"):
                self.state = "content"
            else:
                self.state = "call" if self.has_tools else "content"
                self.raw_call = ""
            return True

        if self.state in ("reasoning", "content"):
            cut = min((i for m in self.delims if (i := self.buf.find(m)) >= 0), default=-1)
            if cut >= 0:
                if cut:
                    out.append(Event(self.state, _unmark_text(self.buf[:cut])))
                self.buf = self.buf[cut:]
                self.state = "between"
                return True
            keep = frontend.hold_back(self.buf, self.delims)
            if len(self.buf) > keep:
                out.append(Event(self.state, _unmark_text(self.buf[:len(self.buf) - keep])))
                self.buf = self.buf[len(self.buf) - keep:]
            return False

        cut = min((i for m in self.delims if (i := self.buf.find(m)) >= 0), default=-1)
        if cut >= 0:
            self.raw_call += self.buf[:cut]
            self.buf = self.buf[cut:]
            self._emit_calls(out, self.raw_call)
            self.raw_call = ""
            self.state = "between"
            return True
        keep = frontend.hold_back(self.buf, self.delims)
        if len(self.buf) > keep:
            self.raw_call += self.buf[:len(self.buf) - keep]
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while self._step(out):
            pass
        return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        if self.state == "call":
            self._emit_calls(out, self.raw_call + self.buf)
            self.raw_call = ""
        elif self.state in ("reasoning", "content") and self.buf:
            out.append(Event(self.state, _unmark_text(self.buf)))
        elif self.state == "header" and self.buf:
            s = self.buf.lstrip()
            if (s and not any(m in s for m in self.delims)
                    and not (s.startswith("to=") or s.startswith("assistant") or "to=".startswith(s) or "assistant".startswith(s))):
                out.append(Event("content", _unmark_text(self.buf)))
        elif self.state == "between" and self.buf and not any(m.startswith(self.buf) for m in self.delims):
            out.append(Event("content", _unmark_text(self.buf)))
        self.buf = ""
        return out


class _Renderer:
    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out, calls, by_id, n = [], [], {}, 0
        for m in messages:
            if m.get("role") == "tool":
                if not m.get("name"):
                    tcid = m.get("tool_call_id")
                    name = by_id.get(tcid) if tcid else None
                    if not name and n < len(calls):
                        name = (calls[n].get("function") or {}).get("name")
                    if name:
                        m = dict(m, name=name)
                n += 1
            else:
                calls = (m.get("tool_calls") or []) if m.get("role") == "assistant" else []
                by_id = {tc["id"]: (tc.get("function") or {}).get("name")
                         for tc in calls if isinstance(tc, dict) and tc.get("id")}
                n = 0
            out.append(m)
        return self.inner.render(out, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


class MuseGlimmer(Dialect):
    name = "muse_glimmer"
    stop_texts = (EOT, EOS)
    reasoning_close = EOM
    answer_lead = f"{START}assistant to=user{MSG}"
    block_prompt_open = f"{START}assistant"
    call_newlines = 0
    marked_controls = MARKED
    thinks_in_blocks = True
    none_effort = True
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use low, medium, high or xhigh")
        if level == "max":
            return "xhigh"
        if level in ("low", "medium", "high", "xhigh"):
            return level
        return "low"

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        out["bos_token"] = BOS
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"
        out.pop("preserve_reasoning", None)
        return out

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MuseGlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        tags = {**frontend.literal_tags(controls), **OWN_MARKS}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def forced_opening(self, name):
        if name is None:
            return f"{START}assistant to="
        return f"{START}assistant to={name}{MSG}<atem:function_calls>\n<atem:invoke name=\"{name}\">\n"
