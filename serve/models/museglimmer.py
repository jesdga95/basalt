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

import io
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
# The UTF-8 decoder can emit any private-use character. Only the parser sees these lone
# surrogates, one per framing id. Spell out misplaced tokens before returning their text.
MARK = {tag: chr(0xD800 + i) for i, tag in enumerate(FRAMING)}
_UNMARK = {ord(mark): tag for tag, mark in MARK.items()}
M_START, M_MESSAGE, M_EOM, M_EOT = (MARK[tag] for tag in FRAMING)
EFFORTS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
_INVOKE_HEAD = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)">')
_PARAM_HEAD = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>')
_CALL_TAG = re.compile(_INVOKE_HEAD.pattern + "|" + _PARAM_HEAD.pattern + "|" + INVOKE_END)
_INVOKE_START = "<atem:invoke"
_PARAM_START = "<atem:parameter"
_HEADER_STOPS = (MESSAGE, EOM, EOT, START)
_RECIPIENT = r"[A-Za-z_][A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]+)*"
_IDENT = r"[A-Za-z0-9_\-]+"
_CONSTRAIN = " constrain="
_BARE_HEADER_MAX = 512
_UNSAFE_EMPTY_SCHEMA_KEYS = (
    "$ref", "$dynamicRef", "allOf", "anyOf", "oneOf", "not",
    "if", "then", "else", "dependentRequired", "dependentSchemas", "dependencies",
)
_SUPPORTED_EMPTY_SCHEMA_URIS = frozenset({
    "http://json-schema.org/draft-04/schema",
    "https://json-schema.org/draft-04/schema",
    "http://json-schema.org/draft-06/schema",
    "https://json-schema.org/draft-06/schema",
    "http://json-schema.org/draft-07/schema",
    "https://json-schema.org/draft-07/schema",
    "http://json-schema.org/draft/2019-09/schema",
    "https://json-schema.org/draft/2019-09/schema",
    "http://json-schema.org/draft/2020-12/schema",
    "https://json-schema.org/draft/2020-12/schema",
})
_EXPLICIT_TO_HEADER = re.compile(rf"(?:{ROLE}\s+)?to=({_IDENT}(?:\.{_IDENT})*)(?:{_CONSTRAIN}{_IDENT})?")
# A header without `<|eom|><|start|>assistant` before it (Meta's framing makes `<|start|>assistant` optional).
_BARE_HEADER = re.compile(rf"\s?(?<![A-Za-z0-9_])to=({_RECIPIENT})(?:{_CONSTRAIN}{_IDENT})?{M_MESSAGE}")
_BARE_START = re.compile(r"\s\Z|\s?(?<![A-Za-z0-9_])t")
_BARE_RECIP = re.compile(rf"\s?to={_RECIPIENT}")
_BARE_IDENT = re.compile(_IDENT)


def _is_word(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _tool_prefix(buf: str, head: int, end: int) -> int:
    """Include the explicit role and its whitespace if the whole pending header fits the lookback."""
    at = buf.rfind(M_START, max(0, end - _BARE_HEADER_MAX), head)
    if at >= 0:
        prefix = buf[at:head]
        if prefix.rstrip() == M_START + ROLE or (head == end and (M_START + ROLE).startswith(prefix)):
            return at
    return head


def _find_bare_header(buf: str, after: int, tools_only: dict | set[str] | None) -> int:
    """Start index of the earliest bare header at/after `after` whose `to=...<|message|>` core is at most
    `_BARE_HEADER_MAX` characters (matching `_bare_tail`'s incremental lookback contract), or -1."""
    pos = after
    while h := _BARE_HEADER.search(buf, pos):
        # A thought may recap turns in the template's own syntax. Only a known tool can interrupt it.
        if tools_only is not None and (h[1] not in tools_only or h[1] in ("user", "commentary", "self")):
            pos = h.end()
            continue
        # Count the spelled-out marker even though the detokenizer sends it as one character.
        core_len = h.end() - h.start() + len(MESSAGE) - 1 - (1 if buf[h.start()].isspace() else 0)
        if core_len <= _BARE_HEADER_MAX:
            return _tool_prefix(buf, h.start(), h.end() - 1) if tools_only is not None else h.start()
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


def _unmark(s: str) -> str:
    return s if s.isascii() else s.translate(_UNMARK)


def _allows_empty_object(schema) -> bool:
    """Whether `schema` clearly permits `{}` as tool arguments; complex or uncertain schemas return False."""
    if schema is None:
        return True
    if not isinstance(schema, dict):
        return False
    if any(k in schema for k in _UNSAFE_EMPTY_SCHEMA_KEYS):
        return False
    if "$schema" in schema:
        uri = schema["$schema"]
        if not isinstance(uri, str) or uri.rstrip("#") not in _SUPPORTED_EMPTY_SCHEMA_URIS:
            return False
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            return False
        if any(isinstance(v, dict) and v.get("required") is True for v in props.values()):
            return False
    if "type" in schema:
        kind = schema["type"]
        if isinstance(kind, str):
            if kind != "object":
                return False
        elif isinstance(kind, list):
            if "object" not in kind:
                return False
        else:
            return False
    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or len(req) > 0:
            return False
    if "minProperties" in schema:
        min_props = schema["minProperties"]
        if isinstance(min_props, bool) or not isinstance(min_props, int) or min_props > 0:
            return False
    if "maxProperties" in schema:
        max_props = schema["maxProperties"]
        if isinstance(max_props, bool) or not isinstance(max_props, int) or max_props < 0:
            return False
    if "const" in schema:
        if not isinstance(schema["const"], dict) or schema["const"] != {}:
            return False
    if "enum" in schema:
        vals = schema["enum"]
        if not isinstance(vals, list) or not any(isinstance(v, dict) and v == {} for v in vals):
            return False
    return True


def _unattr(s: str) -> str:
    """A name as the template's esc_attr wrote it, back to its text."""
    return (_unmark(s).replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&amp;", "&"))


def parse_calls(body: str, tools: dict) -> list[tuple[str, dict]] | None:
    """The calls of a tool message's body: [(name, arguments)], or None for a body without a call."""
    calls = []
    name, args = None, {}
    at = 0
    while tag := _CALL_TAG.search(body, at):
        invoke, param = tag.groups()
        # After a value only another parameter or the invoke close can follow. Never skip
        # stray text and present a truncated argument as a complete call.
        if args and (invoke is not None or body[at:tag.start()].strip()):
            return calls
        at = tag.end()
        if invoke is not None:
            # A fresh invoke can replace an unfinished header until the first argument starts.
            name = _unattr(invoke)
            props = frontend._tool_properties(tools.get(name))
        elif name is None:
            continue
        elif param is None:
            calls.append((name, args))
            name, args = None, {}
        else:
            # Only the parameter close ends a value. Invoke tags in it are text.
            end = body.find(PARAM_END, at)
            if end < 0:
                break
            key = _unattr(param)
            args[key] = frontend._decode_param(body[at:end], props.get(key))
            at = end + len(PARAM_END)
    return calls if calls or args else None


class GlimmerParser:
    """The reply's messages. `state` is "header" (a message's header is arriving), "reasoning" or "content" (a text
    message's body) or "call" (a tool message's body). Fed the Detokenizer's marks for the framing tokens
    (MuseGlimmer.marked_controls): the same characters written as ordinary text are text, so a message that quotes a
    marker keeps it."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "header"
        self._after_eom: str | None = None
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = {t.get("name"): t for t in tools or [] if isinstance(t, dict) and t.get("name")}
        self.recipient = ""
        self.forced_tool: str | None = None
        self.parallel_tools = True
        self._calls_emitted = 0
        self._explicit_to = False
        self.json_answer = False            # a JSON format: the answer is the value alone, so an update is not part of it
        self._prev_word = False
        self.header_prefix = ""   # the initial prompt already ends in <|start|>assistant
        self._reset_call()

    def message_prefix(self) -> str:
        """Finish a truncated header before inserting the required tool recipient."""
        if not self.buf:
            return self.header_prefix
        if ROLE.startswith(self.buf):
            return ROLE[len(self.buf):]
        # A recipient was already started. Abandon the partial header so its synthetic close cannot trigger a call.
        self.buf = ""
        return MESSAGE + EOM + START + ROLE

    def _reset_call(self) -> None:
        self.sub = "between"
        self.call = None
        self.args = {}
        self.first = True
        self.key = ""
        self.schema = None
        self.text_value = False
        self.raw = io.StringIO()
        self.block_called = False
        self.after_calls = False
        self.started = False

    def _can_emit_call(self) -> bool:
        return self.parallel_tools or self._calls_emitted == 0

    def unmatched_empty_call(self) -> bool:
        """True when sitting in an empty tool message rejected by a named forced choice."""
        return (self.state == "call" and self.forced_tool is not None
                and self.recipient != self.forced_tool and self.call is None
                and not self.block_called and not self.buf.strip())

    def continues_reasoning(self) -> bool:
        """True when held text without a header follows a reasoning message, so ending here would leave no answer."""
        text = self.buf.strip()
        return (self.state == "header" and self._after_eom == "reasoning" and bool(text)
                and not text.startswith(("to=", ROLE)))

    def _bare_call(self, out: list) -> bool:
        """An empty message with an explicit `to=TOOL` header whose schema clearly permits `{}`: emit a `{}` call."""
        if not self._explicit_to or not self._can_emit_call():
            return False
        if self.forced_tool is not None and self.recipient != self.forced_tool:
            return False
        tool = self.tools.get(self.recipient)
        if tool is None or not _allows_empty_object(tool.get("parameters")):
            return False
        call = ToolCall(name=self.recipient, arguments={})
        if self.stream_tools:
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", "{}", call=call))
        out.append(Event("tool_call", call=call))
        self._calls_emitted += 1
        return True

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
        self._calls_emitted += 1
        self.call = None
        self.sub = "between"
        self.raw = io.StringIO()
        self.started = False

    def _drop_call(self) -> None:
        """The open call was cut off: its streamed arguments stay open and no "tool_call" follows."""
        if self.started:
            self._calls_emitted += 1
        self.call, self.sub, self.raw, self.started = None, "between", io.StringIO(), False

    def _end_message(self, out: list) -> bool:
        i, n = self._end()
        if i < 0:
            return False
        if self.call is not None:
            self._drop_call()
        elif not self.block_called:
            body = _unmark(self.buf[:i])
            if body.strip():
                out.append(Event("content", body))
            else:
                self._bare_call(out)
        self.buf, self.state = self.buf[i + n:], "header"
        self._reset_call()
        self.header_prefix = START + ROLE
        return True

    def _header(self, out: list) -> bool:
        b = self.buf
        if b.startswith(M_START):
            self.header_prefix = ROLE
            self._after_eom = None
            self.buf = b[1:]
            return True
        at = b.find(M_MESSAGE, 0, _BARE_HEADER_MAX + 1)
        # A later message's header cannot name the text before an intervening boundary.
        end = at if at >= 0 else len(b)
        if end > _BARE_HEADER_MAX or any(b.find(mark, 0, end) >= 0 for mark in (M_EOM, M_EOT, M_START)):
            if self._after_eom:
                self.state = self._after_eom
            else:
                self.state, self.recipient = "content", "user"
            self._after_eom = None
            return True
        if at < 0:
            return False
        self._after_eom = None
        head = _unmark(b[:at]).strip()
        m_explicit = _EXPLICIT_TO_HEADER.fullmatch(head)
        if head.startswith(ROLE):
            head = head[len(ROLE):].strip()
        recipient = head[3:].split(_CONSTRAIN, 1)[0].strip() if head.startswith("to=") else head
        self.buf = b[at + 1:]
        self.recipient = recipient
        self._explicit_to = bool(m_explicit and m_explicit.group(1) == recipient)
        self._prev_word = False
        if recipient == "self" or recipient == "commentary" and self.json_answer:
            self.state = "reasoning"
        elif recipient in ("user", "commentary", "") or not self.tools:
            self.state = "content"
        else:
            self.state = "call"
            self._reset_call()
        return True

    def _end(self) -> tuple[int, int]:
        """Where the current message ends: (index, marker length), or (-1, 0) while it goes on."""
        markers = (M_EOM, M_EOT) if self.recipient == "self" else (M_EOM, M_EOT, M_START)
        ends = [(i, len(m)) for m in markers if (i := self.buf.find(m)) >= 0]
        if self.state == "call":
            # A bare header follows the block's end; once that end is consumed (after_calls), the next
            # CALLS_END in buf belongs to a later block, so the search must start at 0.
            after = 0 if self.after_calls else self.buf.find(CALLS_END)
        else:
            after = 1 if (self._prev_word and self.buf and not self.buf[0].isspace()) else 0
        tools_only = self.tools if self.recipient == "self" else None
        if tools_only is not None and self.forced_tool is not None:
            tools_only = tools_only.keys() & {self.forced_tool}
        if after >= 0 and (h := _find_bare_header(self.buf, after, tools_only)) >= 0:
            ends.append((h, -1))       # a bare header: the message ends here, the header stays for _header
        if not ends:
            return -1, 0
        i, n = min(ends)
        return i, (0 if n < 0 or self.buf.startswith(M_START, i) else n)

    def _text(self, out: list) -> bool:
        i, n = self._end()
        kind = self.state
        if i >= 0:
            # Headerless text following a message end continues the same text channel.
            self._after_eom = kind if self.buf.startswith(M_EOM, i) else None
            if i:
                out.append(Event(kind, _unmark(self.buf[:i])))
            self.buf, self.state, self._prev_word = self.buf[i + n:], "header", False
            self.header_prefix = START + ROLE
            return True
        keep = _bare_tail(self.buf, self._prev_word)
        if self.recipient == "self" and self.tools:
            # Hold a possible role prefix until we know whether the recipient is a tool.
            keep = len(self.buf) - _tool_prefix(self.buf, len(self.buf) - keep, len(self.buf))
        if len(self.buf) > keep:
            chunk = self.buf[:len(self.buf) - keep]
            out.append(Event(kind, _unmark(chunk)))
            self._prev_word = _is_word(chunk[-1])
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _emit_calls(self, out: list, body: str) -> None:
        calls = parse_calls(body, self.tools)
        if calls is None:                   # a message to a tool with no call in it: bare call or text
            if body.strip():
                out.append(Event("content", body))
            else:
                self._bare_call(out)
            return
        for name, args in calls:
            if not self._can_emit_call():
                break
            call = ToolCall(name=name, arguments=args)
            if self.stream_tools:
                out.append(Event("tool_start", call=call))
                out.append(Event("tool_args", _json(args), call=call))
            out.append(Event("tool_call", call=call))
            self._calls_emitted += 1

    def _call(self, out: list) -> bool:
        if not self.stream_tools or not self._can_emit_call():
            i, n = self._end()
            if i < 0:
                return False
            if not self.block_called:
                self._emit_calls(out, self.buf[:i].replace(M_MESSAGE, MESSAGE))
            self.buf, self.state = self.buf[i + n:], "header"
            self._reset_call()
            self.header_prefix = START + ROLE
            return True

        if self.sub == "value":
            end = self.buf.find(PARAM_END)
            if end < 0:
                keep = frontend.hold_back(self.buf, (PARAM_END,))
                text, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                text = _unmark(text)
                self.raw.write(text)
                if self.text_value:
                    self._args(out, json.dumps(text, ensure_ascii=False)[1:-1])
                return False
            chunk = _unmark(self.buf[:end])
            self.raw.write(chunk)
            self.args[self.key] = frontend._decode_param(self.raw.getvalue(), self.schema)
            if self.text_value:
                self._args(out, json.dumps(chunk, ensure_ascii=False)[1:-1] + '"')
            else:
                self._args(out, _json(self.args[self.key]))
            self.buf = self.buf[end + len(PARAM_END):]
            self.sub = "invoke"
            self.raw = io.StringIO()
            return True

        if self.after_calls:
            if self._end_message(out):
                return True
            return False
        s = self.buf.lstrip()
        if self.sub == "discard":
            # Stay inside the malformed block until its close or a message boundary.
            if self._end_message(out):
                return True
            end = s.find(CALLS_END)
            if end >= 0:
                self.after_calls = True
                self.buf = s[end + len(CALLS_END):]
                return True
            keep = frontend.hold_back(s, (CALLS_END,))
            self.buf = s[-keep:] if keep else ""
            return False
        if self.sub == "between":
            if s.startswith(CALLS_END) and self.block_called:
                self.buf = s[len(CALLS_END):]
                self.after_calls = True
                return True
            rest = s
            m = _INVOKE_HEAD.match(rest)
            if not m and rest.startswith(CALLS):
                rest = rest[len(CALLS):].lstrip()
                m = _INVOKE_HEAD.match(rest)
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
            self._drop_call()
            self.buf = s[len(CALLS_END):]
            self.after_calls = True
            return True
        m = _PARAM_HEAD.match(s)
        if m and self.call is not None:
            self.key = _unattr(m.group(1))
            self.schema = frontend._tool_properties(self.tools.get(self.call.name)).get(self.key)
            text, null = frontend._text_kinds(self.schema)
            self.text_value = text and not null
            self.raw = io.StringIO()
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
            self._drop_call()
            self.sub = "discard"
            return True
        self._drop_call()
        if _INVOKE_HEAD.match(s) or _partial_tag(s, _INVOKE_START):
            self.buf, self.sub = s, "between"
        else:
            self.buf, self.sub = "", "between"
        return True

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "header":
                more = self._header(out)
            elif self.state == "call":
                more = self._call(out)
            else:
                more = self._text(out)
            if not more:
                return out

    def finish(self, capped: bool = False) -> list[Event]:
        """An uncapped empty tool message can be a bare call. An incomplete invoke stays cut off,
        with its streamed arguments left open."""
        out: list[Event] = []
        if self.state == "call":
            if not self.block_called and not self.buf.strip():
                if not capped:
                    self._bare_call(out)
            elif not self.stream_tools:
                body = self.buf.replace(M_MESSAGE, MESSAGE)
                if parse_calls(body, self.tools):
                    self._emit_calls(out, body)
        elif self.state in ("reasoning", "content"):
            if self.buf:
                out.append(Event(self.state, _unmark(self.buf)))
        elif self.buf.strip() and M_MESSAGE not in self.buf:
            text = self.buf
            if text.startswith(M_START):
                text = text[1:]
            if text.strip() and not text.strip().startswith(("to=", ROLE)):
                out.append(Event(self._after_eom or "content", _unmark(text)))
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
    capped_finish = True
    cancel_capped_finish = True
    # chat_template.jinja: tools and several calls per turn, four effort levels, system messages, and every assistant
    # message's reasoning_content kept in the prompt
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def session_date(self):
        return ("current_date", datetime.now().strftime("%Y-%m-%d"))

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

    def configure_tool_calls(self, parser, force: str | None, parallel: bool = True) -> None:
        """Pass named forced-tool and single-call (`parallel=False`) constraints to `parser`."""
        parser.parallel_tools = parallel
        if isinstance(force, str) and force.startswith(" to="):
            at = force.find(MESSAGE)
            if at > 4:
                parser.forced_tool = force[4:at].strip()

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

    def required_opening(self, tools, encode):
        # A recipient can start with a token like "=find". Leave the '=' to the grammar if forcing
        # it separately would change how the model writes any of the offered names.
        head = self.forced_opening(None)
        prefix = encode(head)
        for tool in tools:
            name = tool.get("name")
            if isinstance(name, str) and encode(head + name)[:len(prefix)] != prefix:
                return head[:-1]
        return head

    def answer_lead_for(self, tools) -> str:
        # without tools the only answer recipient is user; with tools the model still chooses user, commentary, or a tool
        return "" if tools else " to=user" + MESSAGE
