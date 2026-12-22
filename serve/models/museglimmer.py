"""The Muse Glimmer dialect: the model's Jinja chat template, and a reply made of messages to recipients.

The prompt ends with `<|start|>assistant`; the model writes each message's header ` to=RECIPIENT<|message|>`, its body,
then `<|eom|>` (more messages follow, each opened with `<|start|>assistant`) or `<|eot|>` (the turn is over). Recipient
`self` is reasoning, `user` the answer, `commentary` text shown while the model goes on working, and any other name a
tool call whose body is

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

a string value written as it is, any other as JSON. The template takes `reasoning_effort` as low, medium, high or xhigh
(a reasoning strength of 8, 32, 256 or 512) and has no switch that turns the reasoning off.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS = "<|begin_of_text|>"
START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
END_TEXT = "<|end_of_text|>"
ROLE = "assistant"
CALLS = "<atem:function_calls>"
CALLS_END = "</atem:function_calls>"
INVOKE_END = "</atem:invoke>"
PARAM_END = "</atem:parameter>"
IMAGE_PAD = "<|patch|>"
VIDEO_PAD = "<|video|>"
IMAGE_START, IMAGE_END = "<|image_start|>", "<|image_end|>"
VID_START, VID_END, VID_SEP = "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>"
OWN_TOKENS = (BOS, END_TEXT, START, MESSAGE, EOM, EOT, IMAGE_PAD, VIDEO_PAD)
MARK0 = 0xF2600                         # the marks of the dialect's own tokens while a message is rendered
FRAMING = (START, MESSAGE, EOM, EOT)    # the reply's framing tokens, which its parser reads by id
MARK = {tag: chr(MARK0 + OWN_TOKENS.index(tag)) for tag in FRAMING}   # each as the Detokenizer writes it
M_START, M_MESSAGE, M_EOM, M_EOT = (MARK[tag] for tag in FRAMING)
EFFORTS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
_INVOKE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)">')
_PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>', re.S)
_INVOKE_HEAD = re.compile(r'^<atem:invoke\b[^>]*?\bname="([^"]+)">')
_PARAM_HEAD = re.compile(r'^<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>')
_INVOKE_START = "<atem:invoke"
_PARAM_START = "<atem:parameter"
_CALL_STARTS = (CALLS, _INVOKE_START, _PARAM_START)
# The model leaves the colon out of a tag now and then (2% of an agent's calls), or writes `<|message|>` for the rest of the
# block's opening tag: read as the tag it is.
_NO_COLON = re.compile(r"(</?atem)(?=function_calls|invoke|parameter)")
_CUT_OPENING = re.compile(rf"<atem{M_MESSAGE}+")
_NO_COLON_TAGS = tuple(f"<{end}atem{tag}" for end in ("", "/") for tag in ("function_calls", "invoke", "parameter"))
_HEADER_STOPS = (MESSAGE, EOM, EOT, START)
_RECIPIENT = r"[A-Za-z_][A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]+)*"
_IDENT = r"[A-Za-z0-9_\-]+"
_CONSTRAIN = " constrain="
_BARE_HEADER_MAX = 512
# A header without `<|eom|><|start|>assistant` before it (Meta's framing makes `<|start|>assistant` optional).
_BARE_HEADER = re.compile(rf"\s?(?<![A-Za-z0-9_])to={_RECIPIENT}(?:{_CONSTRAIN}{_IDENT})?{M_MESSAGE}")
_BARE_START = re.compile(r"\s\Z|\s?(?<![A-Za-z0-9_])t")
_BARE_RECIP = re.compile(rf"\s?to={_RECIPIENT}")
_BARE_IDENT = re.compile(_IDENT)
# A message without an address that is a call opens with the block or with the tool's name as a second header.
_NAME_HEADER = re.compile(rf"({_RECIPIENT}){M_MESSAGE}")
_NAME = re.compile(_RECIPIENT + r"\.?")


def _spelled(text: str) -> str:
    """`text` with each framing token's mark as the token's own characters: inside a parameter's value it is no framing."""
    for tag in FRAMING:
        text = text.replace(MARK[tag], tag)
    return text


def _is_word(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _find_bare_header(buf: str, after: int) -> int:
    """Start index of the earliest bare header at/after `after` whose `to=...<|message|>` core is at most
    `_BARE_HEADER_MAX` characters (matching `_bare_tail`'s incremental lookback contract), or -1."""
    pos = after
    while h := _BARE_HEADER.search(buf, pos):
        # Count the spelled-out marker even though the detokenizer sends it as one character.
        core_len = h.end() - h.start() + len(MESSAGE) - 1 - (1 if buf[h.start()].isspace() else 0)
        if core_len <= _BARE_HEADER_MAX:
            return h.start()
        pos = h.start() + 1
    return -1


def _bare_tail(buf: str, prev_word: bool = False) -> int:
    """How many characters at the end of `buf` may still grow into a bare header of at most `_BARE_HEADER_MAX`
    core characters (held back while they stream; bounded so `self.buf` never grows past `_BARE_HEADER_MAX`)."""
    for m in _BARE_START.finditer(buf, max(0, len(buf) - _BARE_HEADER_MAX)):
        rest = buf[m.start():]
        if m.start() == 0 and prev_word and not rest[0].isspace():
            continue
        if rest.isspace() or "to=".startswith(rest.lstrip()):
            return len(rest)
        r = _BARE_RECIP.match(rest)
        if not r:
            continue
        core = len(rest) - (1 if rest[0].isspace() else 0)
        tail = rest[r.end():]
        if tail == ".":
            need = 1 + len(MESSAGE)
        elif not tail:
            need = len(MESSAGE)
        elif _CONSTRAIN.startswith(tail):
            need = len(_CONSTRAIN) - len(tail) + 1 + len(MESSAGE)
        elif tail.startswith(_CONSTRAIN):
            c = _BARE_IDENT.match(tail, len(_CONSTRAIN))
            if not c or c.end() != len(tail):
                continue
            need = len(MESSAGE)
        else:
            continue
        if core + need <= _BARE_HEADER_MAX:
            return len(rest)
    return 0


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _partial_tag(s: str, tag: str) -> bool:
    return tag.startswith(s) or (s.startswith(tag) and ">" not in s)


def _unattr(s: str) -> str:
    """A name as the template's esc_attr wrote it, back to its text."""
    return (s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&amp;", "&"))


def parse_calls(body: str, tools: dict) -> list[tuple[str, dict]] | None:
    """The calls of a tool message's body: [(name, arguments)], or None when it holds no whole invoke."""
    calls = []
    for m in _INVOKE.finditer(body):
        end = body.find(INVOKE_END, m.end())
        if end < 0:
            break
        name = _unattr(m.group(1))
        props = frontend._tool_properties(tools.get(name))
        args = {}
        for p in _PARAM.finditer(body[m.end():end]):
            key = _unattr(p.group(1))
            args[key] = frontend._decode_param(p.group(2), props.get(key))
        calls.append((name, args))
    return calls or None


class GlimmerParser:
    """The reply's messages. `state` is "header" (a message's header is arriving), "reasoning" or "content" (a text
    message's body), "call" (a tool message's body) or "auto" (the body of a message that names no recipient, before it
    shows which of the two it is). Fed the Detokenizer's marks for the framing tokens (MuseGlimmer.marked_controls): the
    same characters written as ordinary text are text, so a message that quotes a marker keeps it."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "header"
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = {t.get("name"): t for t in tools or [] if isinstance(t, dict) and t.get("name")}
        self.recipient = ""
        self.json_answer = False            # a JSON format: the answer is the value alone, so an update is not part of it
        self._prev_word = False
        self.header_prefix = ""   # the initial prompt already ends in <|start|>assistant
        self.held = ""            # the end of the text so far, which may grow into a tag without its colon
        self.sniff = False        # a text message without an address, which may still open a calls block
        self._reset_call()

    def message_prefix(self) -> str:
        """Finish a truncated header before inserting the required tool recipient."""
        if not self.buf:
            return self.header_prefix
        if ROLE.startswith(self.buf):
            return ROLE[len(self.buf):]
        # A recipient was already started. Close its empty message and open a fresh one for the call.
        return MESSAGE + EOM + START + ROLE

    def _reset_call(self) -> None:
        self.sub = "between"
        self.call = None
        self.args = {}
        self.first = True
        self.key = ""
        self.schema = None
        self.text_value = False
        self.raw = ""
        self.block_called = False
        self.after_calls = False
        self.started = False

    def _args(self, out: list, piece: str) -> None:
        if piece and self.stream_tools and self.call is not None:
            out.append(Event("tool_args", piece, call=self.call))

    def _emit_call_end(self, out: list) -> None:
        if self.call is None:
            return
        if not self.started:
            out.append(Event("tool_start", call=self.call))
            self._args(out, "{")
        self._args(out, "}")
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id)))
        self.call = None
        self.sub = "between"
        self.raw = ""
        self.started = False

    def _close_cut(self, out: list, tail: str) -> None:
        if self.call is None:
            return
        if not self.started:
            self.call = None
            self.sub = "between"
            self.raw = ""
            return
        if self.sub == "value":
            self.raw += tail
            if self.text_value:
                self._args(out, json.dumps(tail, ensure_ascii=False)[1:-1] + '"')
            else:
                self.args[self.key] = frontend._decode_param(self.raw, self.schema)
                self._args(out, _json(self.args[self.key]))
        self._args(out, "}")
        self.call = None
        self.sub = "between"
        self.raw = ""

    def _end_message(self, out: list) -> bool:
        i, n = self._end()
        if i < 0:
            return False
        if self.call is not None:
            self._close_cut(out, "")
        elif not self.block_called and (text := self.buf[:i].replace(M_MESSAGE, "")):
            out.append(Event("content", text))
        self.buf, self.state = self.buf[i + n:], "header"
        self._reset_call()
        self.header_prefix = START + ROLE
        return True

    def _header(self, out: list) -> bool:
        b = self.buf
        if b.startswith(M_START):
            self.header_prefix = ROLE
            self.buf = b[1:]
            return True
        at = b.find(M_MESSAGE)
        if at < 0:
            # a header that cannot be one (an end, or too long): the text is the answer's
            stray = min((i for i in (b.find(M_EOM), b.find(M_EOT)) if i >= 0), default=-1)
            if stray >= 0 or len(b) > 512:
                self.state, self.recipient = "content", "user"
                return True
            return False
        head = b[:at].strip()
        if head.startswith(ROLE):
            head = head[len(ROLE):].strip()
        recipient = head[3:].split(_CONSTRAIN, 1)[0].strip() if head.startswith("to=") else head
        self.buf = b[at + 1:]
        self.recipient = recipient
        self._prev_word = self.sniff = False
        if recipient == "self" or recipient == "commentary" and self.json_answer:
            self.state = "reasoning"
        elif not recipient and self.tools:
            self.state = "auto"
        elif recipient in ("user", "commentary", "") or not self.tools:
            self.state = "content"
        else:
            self.state = "call"
            self._reset_call()
        return True

    def _auto(self) -> bool:
        """A message without an address (one call in five of an agent's): a call when its body opens with the block, or with
        the tool's name and a second `<|message|>`, else the answer's text, which may still lead up to a block."""
        b = self.buf.lstrip()
        name = _NAME_HEADER.match(b)
        if name or b.startswith(_CALL_STARTS):
            self.buf = b[name.end():] if name else b
            self.recipient = name.group(1) if name else ""
            self.state = "call"
            self._reset_call()
            return True
        if not b or any(t.startswith(b) for t in _CALL_STARTS) or len(b) <= 64 and _NAME.fullmatch(b):
            return False
        self.state, self.sniff = "content", True
        return True

    def _end(self) -> tuple[int, int]:
        """Where the current message ends: (index, marker length), or (-1, 0) while it goes on."""
        ends = [(i, len(m)) for m in (M_EOM, M_EOT, M_START) if (i := self.buf.find(m)) >= 0]
        if self.state == "call":
            # A bare header follows the block's end; once that end is consumed (after_calls), the next
            # CALLS_END in buf belongs to a later block, so the search must start at 0.
            after = 0 if self.after_calls else self.buf.find(CALLS_END)
        else:
            after = 1 if (self._prev_word and self.buf and not self.buf[0].isspace()) else 0
        if after >= 0 and (h := _find_bare_header(self.buf, after)) >= 0:
            ends.append((h, -1))       # a bare header: the message ends here, the header stays for _header
        if not ends:
            return -1, 0
        i, n = min(ends)
        return i, (0 if n < 0 or self.buf.startswith(M_START, i) else n)

    def _text(self, out: list) -> bool:
        i, n = self._end()
        kind = self.state
        # the framing token inside an answer is a slip of the model's, not text; the same characters spelled out are
        said = "" if kind == "content" else MESSAGE
        if self.sniff:
            j = min((k for tag in _CALL_STARTS if (k := self.buf.find(tag)) >= 0), default=-1)
            if j >= 0 and (i < 0 or j < i):
                if text := self.buf[:j].replace(M_MESSAGE, "").rstrip():
                    out.append(Event(kind, text))
                self.buf, self.state, self.sniff = self.buf[j:], "call", False
                self._reset_call()
                return True
        if i >= 0:
            if text := self.buf[:i].replace(M_MESSAGE, said):
                out.append(Event(kind, text))
            self.buf, self.state, self._prev_word = self.buf[i + n:], "header", False
            self.header_prefix = START + ROLE
            return True
        keep = _bare_tail(self.buf, self._prev_word)
        if self.sniff:
            keep = max(keep, frontend.hold_back(self.buf, _CALL_STARTS))
        if len(self.buf) > keep:
            chunk = self.buf[:len(self.buf) - keep]
            if text := chunk.replace(M_MESSAGE, said):
                out.append(Event(kind, text))
            self._prev_word = _is_word(chunk[-1])
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _orphan(self, body: str) -> tuple[str, dict] | None:
        """The call of parameters whose `<atem:invoke name=...>` line the model lost: to the tool the message names, else to the
        first declared one that takes exactly these parameters. None when there is no such tool."""
        params = [(_unattr(p.group(1)), p.group(2)) for p in _PARAM.finditer(body)]
        keys = {key for key, _ in params}
        name = self.recipient if self.recipient in self.tools else None
        for tool, t in self.tools.items() if keys and name is None else ():
            schema = t.get("parameters") if isinstance(t.get("parameters"), dict) else {}
            if keys <= set(schema.get("properties") or {}) and set(schema.get("required") or []) <= keys:
                name = tool
                break
        if not keys or name is None:
            return None
        props = frontend._tool_properties(self.tools[name])
        return name, {key: frontend._decode_param(value, props.get(key)) for key, value in params}

    def _emit_calls(self, out: list, marked: str) -> None:
        body = marked.replace(M_MESSAGE, MESSAGE)
        calls = parse_calls(body, self.tools)
        if calls is None and (call := self._orphan(body)):
            calls = [call]
        if calls is None:                   # a message to a tool with no call in it: text
            if text := marked.replace(M_MESSAGE, ""):
                out.append(Event("content", text))
            return
        for name, args in calls:
            call = ToolCall(name=name, arguments=args)
            if self.stream_tools:
                out.append(Event("tool_start", call=call))
                out.append(Event("tool_args", _json(args), call=call))
            out.append(Event("tool_call", call=call))

    def _call(self, out: list) -> bool:
        if not self.stream_tools:
            i, n = self._end()
            if i < 0:
                return False
            self._emit_calls(out, self.buf[:i])
            self.buf, self.state = self.buf[i + n:], "header"
            self._reset_call()
            self.header_prefix = START + ROLE
            return True

        if self.sub == "value":
            end = self.buf.find(PARAM_END)
            if end < 0:
                keep = frontend.hold_back(self.buf, (PARAM_END,))
                text, self.buf = _spelled(self.buf[:len(self.buf) - keep]), self.buf[len(self.buf) - keep:]
                self.raw += text
                if self.text_value:
                    self._args(out, json.dumps(text, ensure_ascii=False)[1:-1])
                return False
            chunk = _spelled(self.buf[:end])
            self.raw += chunk
            self.args[self.key] = frontend._decode_param(self.raw, self.schema)
            if self.text_value:
                self._args(out, json.dumps(chunk, ensure_ascii=False)[1:-1] + '"')
            else:
                self._args(out, _json(self.args[self.key]))
            self.buf = self.buf[end + len(PARAM_END):]
            self.sub = "invoke"
            self.raw = ""
            return True

        if self.after_calls:
            if self._end_message(out):
                return True
            return False
        s = self.buf.lstrip()
        if self.sub == "between":
            if s.startswith(CALLS_END) and self.block_called:
                self.buf = s[len(CALLS_END):]
                self.after_calls = True
                return True
            rest = s
            while True:   # the block's opening tag, which a slip repeats, with or without the tool's name as a header after it
                rest = rest.lstrip(" \n" + M_MESSAGE)
                if rest.startswith(CALLS):
                    rest = rest[len(CALLS):]
                elif not self.block_called and (name := _NAME_HEADER.match(rest)):
                    self.recipient, rest = name.group(1), rest[name.end():]
                else:
                    break
            m = _INVOKE_HEAD.match(rest)
            if not m and not self.block_called and not rest.startswith(_CALL_STARTS):   # what is left of a lost line
                starts = [i for tag in (_PARAM_START, _INVOKE_START) if (i := rest.find(tag)) >= 0]
                ends = [i for tag in (M_EOM, M_EOT, M_START) if (i := rest.find(tag)) >= 0]
                if starts and min(starts) < min(ends, default=len(rest)):
                    left, rest = rest[:min(starts)], rest[min(starts):]
                    self.recipient = next((t for t in self.tools if re.search(rf"\b{re.escape(t)}\b", left)), self.recipient)
                    self.buf = rest
                    return True
            if rest.startswith(_PARAM_START):   # the invoke line is lost: whole, once its parameters are in
                end = min((i for tag in (INVOKE_END, CALLS_END) if (i := rest.find(tag)) >= 0), default=-1)
                if end >= 0 and (call := self._orphan(rest[:end])):
                    self._emit_calls(out, rest[:end])
                    self.block_called = True
                    self.buf = rest[end + len(INVOKE_END):] if rest.startswith(INVOKE_END, end) else rest[end:]
                    return True
            if m:
                self.call = ToolCall(name=_unattr(m.group(1)), arguments={})
                self.args = {}
                self.first = True
                self.sub = "invoke"
                self.block_called = True
                self.buf = rest[m.end():]
                return True
            if self._end_message(out):
                return True
            return False

        if s.startswith(INVOKE_END):
            self.buf = s[len(INVOKE_END):]
            self._emit_call_end(out)
            return True
        if s.startswith(CALLS_END):
            self._close_cut(out, "")
            self.buf = s[len(CALLS_END):]
            self.after_calls = True
            return True
        m = _PARAM_HEAD.match(s)
        if m and self.call is not None:
            self.key = _unattr(m.group(1))
            self.schema = frontend._tool_properties(self.tools.get(self.call.name)).get(self.key)
            text, null = frontend._text_kinds(self.schema)
            self.text_value = text and not null
            self.raw = ""
            if not self.started:
                out.append(Event("tool_start", call=self.call))
                self._args(out, "{")
                self.started = True
            self._args(out, ("" if self.first else ",") + _json(self.key) + ":")
            self.first = False
            if self.text_value:
                self._args(out, '"')
            self.buf = s[m.end():]
            self.sub = "value"
            return True
        if not s or INVOKE_END.startswith(s) or CALLS_END.startswith(s) or _partial_tag(s, _PARAM_START):
            if self._end_message(out):
                return True
            return False
        if self.call is not None and not self.first:
            marks = [(i, tag) for tag in (_PARAM_START, INVOKE_END, CALLS_END, M_EOM, M_EOT, M_START)
                     if (i := self.buf.find(tag)) >= 0]
            if marks:
                i, tag = min(marks, key=lambda mark: mark[0])
                if tag in (M_EOM, M_EOT, M_START):
                    if self._end_message(out):
                        return True
                elif i > 0:
                    self.buf = self.buf[i:]
                    return True
            keep = frontend.hold_back(self.buf, (_PARAM_START, INVOKE_END, CALLS_END, M_EOM, M_EOT, M_START))
            old = self.buf
            self.buf = self.buf[len(self.buf) - keep:] if keep else ""
            return self.buf != old
        self._close_cut(out, "")
        if _INVOKE_HEAD.match(s) or _partial_tag(s, _INVOKE_START):
            self.buf, self.sub = s, "between"
        else:
            self.buf, self.sub = "", "between"
        return True

    def feed(self, delta: str) -> list[Event]:
        text = _CUT_OPENING.sub(CALLS, _NO_COLON.sub(r"\1:", self.held + delta))
        at = text.rfind("<", max(0, len(text) - 24))
        cut = at if at >= 0 and any(t.startswith(text[at:]) for t in _NO_COLON_TAGS) else len(text)
        self.buf += text[:cut]
        self.held = text[cut:]
        return self._parse()

    def _parse(self) -> list[Event]:
        out: list[Event] = []
        while True:
            if self.state == "header":
                more = self._header(out)
            elif self.state == "auto":
                more = self._auto()
            elif self.state == "call":
                more = self._call(out)
            else:
                more = self._text(out)
            if not more:
                return out

    def finish(self) -> list[Event]:
        """End of generation: the message in flight ends here. A tool message whose invoke is whole is still a call; one
        cut before that is dropped, not sent as text."""
        self.buf += self.held
        self.held = ""
        out = self._parse()
        if self.state == "auto":
            self.state = "content"
        if self.state == "call":
            if not self.stream_tools:
                if parse_calls(self.buf.replace(M_MESSAGE, MESSAGE), self.tools):
                    self._emit_calls(out, self.buf)
            elif self.call is not None:
                self._close_cut(out, self.buf)
        elif self.state in ("reasoning", "content"):
            if text := self.buf.replace(M_MESSAGE, "" if self.state == "content" else MESSAGE):
                out.append(Event(self.state, text))
        elif self.buf.strip() and M_MESSAGE not in self.buf:
            text = self.buf
            if text.startswith(M_START):
                text = text[1:]
            if text.strip() and not text.strip().startswith(("to=", ROLE)):
                out.append(Event("content", text))
        self.buf = ""
        return out


def image_ids(tok, pad: int, rows: int) -> list[int]:
    """One picture as MuseGlimmerProcessor writes it in place of the template's <|patch|>: <|image_start|>, a <|patch|>
    per row, <|image_end|>. Two pictures back to back stay two runs."""
    start, end = (tok.encode(t, parse_special=True)[0] for t in (IMAGE_START, IMAGE_END))
    return [start] + [pad] * rows + [end]


def video_text(times: list[float], rows: int) -> str:
    """One video in place of the template's <|video|>: <|vid_start|>, per two-frame group "Time: {t:.1f}s" and a
    <|video|> per row, the groups joined by <|vid_frame_separator|>, then <|vid_end|>. `times`: each group's first
    frame's time in seconds."""
    return VID_START + VID_SEP.join(f"Time: {t:.1f}s" + VIDEO_PAD * rows for t in times) + VID_END


class _Renderer:
    """The pack's template, with the template's own `bos_token`, transformers' `strftime_now` (the template writes the day's
    date with it unless the render names `current_date`), each tool result named after its call (the server
    orders a turn's results by their calls and drops the ids, so the n-th result of a run answers the turn's n-th call),
    and each call's arguments as an object (the template has no JSON parser)."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out, calls, n = [], [], 0
        for m in messages:
            if m.get("role") == "tool":
                if not m.get("name") and n < len(calls):
                    name = (calls[n].get("function") or {}).get("name")
                    if name:
                        m = dict(m, name=name)
                if not m.get("name"):
                    m = dict(m, name="tool")
                n += 1
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                calls, n = [], 0
                for c in m["tool_calls"]:
                    fn = dict(c.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"] or "{}")
                        except ValueError:
                            pass
                    calls.append(dict(c, function=fn))
                m = dict(m, tool_calls=calls)
            else:
                calls, n = [], 0
            out.append(m)
        kwargs.setdefault("strftime_now", lambda fmt: datetime.now().strftime(fmt))
        return self.inner.render(out, tools=tools, add_generation_prompt=add_generation_prompt, bos_token=BOS, **kwargs)


class MuseGlimmer(Dialect):
    name = "museglimmer"
    stop_texts = (EOT, END_TEXT)
    # reasoning that reached its budget ends its message; the next message opens and the model names its recipient
    reasoning_close = EOM + START + ROLE
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer." + EOM + START + ROLE
    closes_message_for_call = True      # a call is a message of its own: the open one (commentary) ends first
    marked_controls = FRAMING
    late_system = True                  # the template writes a system turn wherever the conversation holds one
    answer_lead = ""
    call_newlines = 0
    image_pad = IMAGE_PAD
    image_start = ""
    video_pad = VIDEO_PAD
    video_marker = VIDEO_PAD
    in_engine_vision = True
    vision_layers_key = "museglimmer.vision.block_count"   # the tower is stored with the text tensors (v.*)
    # chat_template.jinja: tools and several calls per turn, four effort levels, system messages, and every assistant
    # message's reasoning_content kept in the prompt
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the template takes it: low, medium and high are its own, max is its xhigh; a number
        is the level of the nearest reasoning strength (8, 32, 256, 512)."""
        if isinstance(level, int):
            return min(EFFORTS, key=lambda k: abs(EFFORTS[k] - level))
        if level in ("max", "xhigh"):
            return "xhigh"
        if level in ("none", "minimal"):
            return "low"
        return level

    def openai_to_messages(self, req):
        messages, tools, kwargs = super().openai_to_messages(req)
        current = (req.get("chat_template_kwargs") or {}).get("current_date")
        if current is not None:
            # This value goes straight into the system message. Accept only a calendar date.
            try:
                if not isinstance(current, str) or date.fromisoformat(current).isoformat() != current:
                    raise ValueError
            except ValueError:
                raise ValueError("chat_template_kwargs.current_date must be a date in YYYY-MM-DD format") from None
            kwargs["current_date"] = current
        return messages, tools, kwargs

    def template_kwargs(self, kwargs):
        """The template has no switch that turns the reasoning off: off is its lowest strength."""
        out = dict(kwargs)
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"
        out.pop("preserve_reasoning", None)    # the template keeps every message's reasoning_content
        return out

    def format_kwargs(self, response_format):
        """A json_schema format goes to the template, which states its schema in the system message."""
        kind = response_format.get("type") if isinstance(response_format, dict) else None
        return {"response_format": response_format} if kind == "json_schema" else {}

    def template(self, source):
        return _Renderer(source)

    def image_ids(self, tok, pad, rows):
        return image_ids(tok, pad, rows)

    def video_text(self, times, rows):
        return video_text(times, rows)

    def control_mark(self, tag):
        return MARK[tag]

    def parser(self, thinking, tools, stream_tools=True):
        return GlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def parser_for_prompt(self, prompt, tokenizer, thinking, tools, stream_tools=True, grammar=None):
        parser = self.parser(thinking, tools, stream_tools=stream_tools)
        parser.json_answer = isinstance(grammar, dict) and grammar.get("kind") in ("json_schema", "json_object")
        return parser

    def literal_tags(self, controls):
        # the template breaks "<|", "<image>" and "<video>" in every text ("< |", "< video>") to keep it from reading as
        # a marker; marked, they are encoded as text anyway, and code and HTML arrive as they were written
        own = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS + ("<|", "<image>", "<video>"))}
        tags = {**frontend.literal_tags(controls), **own}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def forced_opening(self, name):
        """After the prompt's (or a closed reasoning's) `<|start|>assistant`: the header of a message to the tool."""
        if name is None:
            return " to="
        return " to=" + name + MESSAGE + CALLS + '\n<atem:invoke name="' + name + '">\n'

    def answer_lead_for(self, tools) -> str:
        # without tools the only answer recipient is user; with tools the model still chooses user, commentary, or a tool
        return "" if tools else " to=user" + MESSAGE
