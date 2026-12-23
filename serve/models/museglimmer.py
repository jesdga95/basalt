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
_INVOKE_HEAD = re.compile(r'^<atem:invoke\b[^>]*?\bname="([^"]+)">')
_PARAM_HEAD = re.compile(r'^<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>')
_INVOKE_START = "<atem:invoke"
_PARAM_START = "<atem:parameter"
_CALL_STARTS = (CALLS, _INVOKE_START, _PARAM_START)
# The model leaves the colon out of a tag now and then (2% of an agent's calls), or writes `<|message|>` for the rest of the
# block's opening tag: read as the tag it is where a tag stands, never inside a parameter's value (_colon).
_NO_COLON = re.compile(r"(</?atem)(?=function_calls|invoke|parameter)")
_CUT_OPENING = re.compile(rf"<atem{M_MESSAGE}+")
_NO_COLON_STARTS = ("<atemfunction_calls>", "<ateminvoke", "<atemparameter")
_OPENING = re.compile(rf"<atem(?::?(?:function_calls>|invoke|parameter)|{M_MESSAGE})")   # a call's first tag inside a text
_TAG = re.compile(r"<atem:?(?:parameter|invoke)|</atem:?(?:invoke|function_calls)>")     # a call's next tag, in what is none
_TAG_STARTS = tuple(f"<{end}atem{colon}{tag}" for colon in (":", "") for end, tag in
                    (("", "parameter"), ("", "invoke"), ("/", "invoke>"), ("/", "function_calls>")))
_ENDS = (M_EOM, M_EOT, M_START)
# A value's end without its colon counts as one where the call's next tag (or the message's end) follows it: alone it is text.
_LOST_END_TAG = "</atemparameter>"
_LOST_END = re.compile(rf"{_LOST_END_TAG}(?=\s*(?:{_TAG.pattern}|[{''.join(_ENDS)}]))")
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


def _colon(s: str) -> str:
    """`s`, which starts where a tag may stand, with its first tag as it should read."""
    if m := _CUT_OPENING.match(s):
        return CALLS + s[m.end():]
    m = _NO_COLON.match(s)
    return s[:m.end()] + ":" + s[m.end():] if m else s


def _value_end(s: str, at: int = 0) -> tuple[int, int, int]:
    """Where the value that starts at `at` ends: (index, the end tag's length, 0), or (-1, 0, how many characters at the end of `s`
    may still belong to its end tag)."""
    i = s.find(PARAM_END, at)
    lost = _LOST_END.search(s, at, len(s) if i < 0 else i)
    if lost:
        return lost.start(), len(_LOST_END_TAG), 0
    if i >= 0:
        return i, len(PARAM_END), 0
    keep = frontend.hold_back(s[at:], (PARAM_END, _LOST_END_TAG))
    j = s.rfind(_LOST_END_TAG, at)
    if j >= 0:      # it stays open until what follows shows whether it is the end
        rest = s[j + len(_LOST_END_TAG):].lstrip()
        if not rest or any(tag.startswith(rest) for tag in _TAG_STARTS):
            keep = max(keep, len(s) - j)
    return -1, 0, keep


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _partial_tag(s: str) -> bool:
    """Whether `s` may still grow into a call's tag."""
    return any(tag.startswith(s) or s.startswith(tag) and ">" not in s for tag in _TAG_STARTS)


def _unattr(s: str) -> str:
    """A name as the template's esc_attr wrote it, back to its text."""
    return (s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&amp;", "&"))


def _params(s: str) -> tuple[list[tuple[str, str]], str | None]:
    """The parameters from the start of `s` on, [(name, value)], and the text from the first tag that is none ("" without one),
    its colon in place. None for the text: `s` ends inside a parameter."""
    params = []
    while m := _TAG.search(s):
        s = _colon(s[m.start():])
        if not s.startswith(_PARAM_START):
            return params, s
        if not (m := _PARAM_HEAD.match(s)):
            if _partial_tag(s):
                return params, None
            s = s[1:]
            continue
        end, n, _ = _value_end(s, m.end())
        if end < 0:
            return params, None
        params.append((_unattr(m.group(1)), _spelled(s[m.end():end])))
        s = s[end + n:]
    return params, ""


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
        self.sniff = False        # a text message without an address, which may still open a calls block
        self.space = ""           # the white space before what looked like one: the text's, if it was none
        self.whole = []           # without stream_tools: the message's calls, reported at its end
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

    def _start(self, out: list) -> None:
        if not self.started and self.stream_tools:
            out.append(Event("tool_start", call=self.call))
        if not self.started:
            self._args(out, "{")
        self.started = True

    def _emit_call_end(self, out: list) -> None:
        if self.call is None:
            return
        self._start(out)
        self._args(out, "}")
        whole = Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id))
        (out if self.stream_tools else self.whole).append(whole)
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
        if self.call is not None:       # both its end tags are lost: whole when a parameter is in, which are all closed here
            if self.first:
                self._close_cut(out, "")
            else:
                self._emit_call_end(out)
        elif not self.block_called and (text := self.space + self.buf[:i].replace(M_MESSAGE, "")):
            out.append(Event("content", text))
        out += self.whole
        self.buf, self.state, self.space, self.whole = self.buf[i + n:], "header", "", []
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
        i, _ = self._end()
        b = _colon((self.buf if i < 0 else self.buf[:i]).lstrip())
        name = _NAME_HEADER.match(b)
        if name or b.startswith(_CALL_STARTS):
            self.buf = (b[name.end():] if name else b) + ("" if i < 0 else self.buf[i:])
            self.recipient = name.group(1) if name else ""
            self.state = "call"
            self._reset_call()
            return True
        if i < 0 and (not b or any(t.startswith(b) for t in _CALL_STARTS + _NO_COLON_STARTS) or len(b) <= 64 and _NAME.fullmatch(b)):
            return False
        self.state, self.sniff = "content", True
        return True

    def _end(self) -> tuple[int, int]:
        """Where the current message ends: (index, marker length), or (-1, 0) while it goes on."""
        ends = [(i, len(m)) for m in (M_EOM, M_EOT, M_START) if (i := self.buf.find(m)) >= 0]
        if self.state == "call":
            # A bare header follows the block's end; once that end is consumed (after_calls), the next
            # CALLS_END in buf belongs to a later block, so the search must start at 0.
            end = None if self.after_calls else re.search(r"</atem:?function_calls>", self.buf)
            after = 0 if self.after_calls else end.start() if end else -1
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
            opening = _OPENING.search(self.buf)
            j = opening.start() if opening else -1
            if j >= 0 and (i < 0 or j < i):
                text = self.buf[:j].replace(M_MESSAGE, "")
                if said := text.rstrip():
                    out.append(Event(kind, said))
                self.buf, self.state, self.sniff, self.space = self.buf[j:], "call", False, text[len(said):]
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
            keep = max(keep, frontend.hold_back(self.buf, _CALL_STARTS + _NO_COLON_STARTS))
            keep = len(self.buf) - len(self.buf[:len(self.buf) - keep].rstrip(" \t\r\n" + M_MESSAGE))
        if len(self.buf) > keep:
            chunk = self.buf[:len(self.buf) - keep]
            if text := chunk.replace(M_MESSAGE, said):
                out.append(Event(kind, text))
            self._prev_word = _is_word(chunk[-1])
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _orphan(self, params: list[tuple[str, str]]) -> str | None:
        """The tool of parameters whose `<atem:invoke name=...>` line the model lost: the one the message names, else the only
        declared one that takes exactly these. None when there is no such tool, or several."""
        if self.recipient in self.tools:
            return self.recipient
        keys, fits = {key for key, _ in params}, []
        for tool, t in self.tools.items():
            schema = t.get("parameters") if isinstance(t.get("parameters"), dict) else {}
            if keys <= set(schema.get("properties") or {}) and set(schema.get("required") or []) <= keys:
                fits.append(tool)
        return fits[0] if len(fits) == 1 else None

    def _call(self, out: list) -> bool:
        """A tool message's body as it arrives. Its calls are read the same whether they are reported meanwhile or not."""
        if self.sub == "value":
            end, n, keep = _value_end(self.buf)
            if end < 0:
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
            self.buf = self.buf[end + n:]
            self.sub = "invoke"
            self.raw = ""
            return True

        if self.after_calls:
            return self._end_message(out)
        end, _ = self._end()        # outside a value a framing token ends the message
        tail = "" if end < 0 else self.buf[end:]
        s = _colon((self.buf if end < 0 else self.buf[:end]).lstrip())
        return self._between(out, s, tail) if self.sub == "between" else self._invoke(out, s, tail)

    def _between(self, out: list, s: str, tail: str) -> bool:
        """`s`: what a call's message holds outside its invokes, `tail`: the text from the message's end on, once it is there."""
        if s.startswith(CALLS_END) and self.block_called:
            self.buf = s[len(CALLS_END):] + tail
            self.after_calls = True
            return True
        while True:     # the block's opening tag, which a slip repeats, with or without the tool's name as a header after it
            s = _colon(s.lstrip(" \n" + M_MESSAGE))
            if s.startswith(CALLS):
                s = s[len(CALLS):]
            elif not self.block_called and (name := _NAME_HEADER.match(s)):
                self.recipient, s = name.group(1), s[name.end():]
            else:
                break
        if m := _INVOKE_HEAD.match(s):
            self.call = ToolCall(name=_unattr(m.group(1)), arguments={})
            self.args = {}
            self.first = True
            self.sub = "invoke"
            self.block_called = True
            self.buf = s[m.end():] + tail
            return True
        if s.startswith(_PARAM_START):      # the invoke line is lost: a call once its parameters are in
            params, rest = _params(s)
            if params and rest is not None and (rest or tail) and (tool := self._orphan(params)):
                props = frontend._tool_properties(self.tools[tool])
                self.call = ToolCall(name=tool, arguments={})
                self.args = {key: frontend._decode_param(value, props.get(key)) for key, value in params}
                self._start(out)
                self._args(out, _json(self.args)[1:-1])
                self.first, self.sub, self.block_called = False, "invoke", True
                self.buf = rest + tail
                return True
        elif not s.startswith(_CALL_STARTS) and (later := _TAG.search(s, 1)):       # what is left of a lost line
            left = s[:later.start()]
            self.recipient = next((t for t in self.tools if re.search(rf"\b{re.escape(t)}\b", left)), self.recipient)
            if self.block_called or not later.group().startswith("</"):
                self.buf = s[later.start():] + tail
                return True
        return self._end_message(out)

    def _invoke(self, out: list, s: str, tail: str) -> bool:
        """`s`: what an invoke holds outside its parameters' values, `tail` as in _between."""
        if s.startswith(INVOKE_END):
            self.buf = s[len(INVOKE_END):] + tail
            self._emit_call_end(out)
            return True
        if s.startswith(CALLS_END):             # the invoke's own end tag is lost
            self.buf = s[len(CALLS_END):] + tail
            self._emit_call_end(out)
            self.after_calls = True
            return True
        if _INVOKE_HEAD.match(s):               # lost too, or the line came twice
            self.buf = s + tail
            if self.first:
                self._close_cut(out, "")
            else:
                self._emit_call_end(out)
            return True
        if m := _PARAM_HEAD.match(s):
            self.key = _unattr(m.group(1))
            self.schema = frontend._tool_properties(self.tools.get(self.call.name)).get(self.key)
            text, null = frontend._text_kinds(self.schema)
            self.text_value = text and not null
            self.raw = ""
            self._start(out)
            self._args(out, ("" if self.first else ",") + _json(self.key) + ":")
            self.first = False
            if self.text_value:
                self._args(out, '"')
            self.buf = s[m.end():] + tail
            self.sub = "value"
            return True
        if not tail and (not s or _partial_tag(s)):
            return False
        if m := _TAG.search(s, 1):              # text between the parameters is none of the call's
            self.buf = s[m.start():] + tail
            return True
        self.buf = s[len(s) - frontend.hold_back(s, _TAG_STARTS):] + tail if not tail else tail
        return self._end_message(out)

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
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
        out = self._parse()
        if self.state == "auto":
            self.state = "content"
        if self.state == "call":
            self._close_cut(out, self.buf)
            out += self.whole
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
    none_effort = True                  # thinking off renders as low, and the model still opens its reasoning message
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
