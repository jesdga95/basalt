"""Protect quoted control tokens during chat rendering and recover their plain-text spans."""
from __future__ import annotations

import functools
import re


# Literal think and vision tags in message text must stay plain text, but the tokenizer would turn them into
# special tokens. Before rendering they are swapped for these private-use marks and encoded as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# vision markers are special only where the template writes them for an image item
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# The tool-call tags are special tokens the tokenizer matches in any text; a quoted one would hand the model the real
# marker. An assistant message keeps its own, since a client replaying raw call text sends the tokens the model wrote.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10      # control-token marks start here
ESCAPE_MARK0 = 0xF0000       # escape prefixes start here, below every mark the tables use


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text in `controls`, longest first like the tokenizer."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


def _common_prefix(words: list[str]) -> str:
    prefix = words[0]
    for w in words[1:]:
        while prefix and not w.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _trie_regex(words: list[str]) -> re.Pattern[str]:
    """Compile a prefix-factored regex matching any non-empty literal in `words`."""
    trie: dict = {}
    for w in words:
        cur = trie
        for ch in w:
            cur = cur.setdefault(ch, {})
        cur[""] = None

    def emit(node: dict) -> str:
        if "" in node and len(node) == 1:
            return ""
        alts = []
        for ch, sub in node.items():
            if ch == "":
                continue
            s = ch
            while len(sub) == 1 and "" not in sub:
                c2, sub = next(iter(sub.items()))
                s += c2
            alts.append(re.escape(s) + emit(sub))
        if "" in node:
            return "(?:" + "|".join(alts) + ")?"
        return alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"

    return re.compile(emit(trie))


def _can_single_pass(items: tuple[tuple[str, str], ...]) -> bool:
    """True when single-pass regex substitution is guaranteed identical to sequential str.replace for `items`."""
    tags = [t for t, _ in items]
    marks = [m for _, m in items]
    if any(not t for t in tags) or any(not m for m in marks):
        return False
    tag_chars = set("".join(tags))
    if any(ch in tag_chars for m in marks for ch in m):
        return False
    # Check whether any tag is a proper substring of another tag.
    tag_set = set(tags)
    lens = sorted({len(t) for t in tags})
    for t in tags:
        lt = len(t)
        for l in lens:
            if l >= lt:
                break
            for p in range(lt - l + 1):
                if t[p:p + l] in tag_set:
                    return False
    # Check whether a non-empty proper suffix of one tag equals a proper prefix of a different tag.
    prefixes: dict[str, int] = {}
    for idx, t in enumerate(tags):
        for k in range(1, len(t)):
            p = t[:k]
            prefixes[p] = idx if p not in prefixes else -1
    for idx, t in enumerate(tags):
        lt = len(t)
        for k in range(1, lt):
            owner = prefixes.get(t[k:])
            if owner is not None and owner != idx:
                return False
    return True


def _chars_regex(chars: list[str]) -> re.Pattern[str]:
    """Build a compact character-class regex with contiguous codepoint ranges for single-char marks."""
    ords = sorted(ord(c) for c in chars)
    parts: list[str] = []
    i = 0
    n = len(ords)
    while i < n:
        lo = hi = ords[i]
        while i + 1 < n and ords[i + 1] == hi + 1:
            i += 1
            hi = ords[i]
        if hi >= lo + 2:
            parts.append(f"{re.escape(chr(lo))}-{re.escape(chr(hi))}")
        elif hi == lo + 1:
            parts.append(re.escape(chr(lo)) + re.escape(chr(hi)))
        else:
            parts.append(re.escape(chr(lo)))
        i += 1
    return re.compile("[" + "".join(parts) + "]")


@functools.lru_cache(maxsize=64)
def _tag_matcher(items: tuple[tuple[str, str], ...]):
    if not items:
        return None, "", True
    tags = [t for t, _ in items]
    if any(not t for t in tags):
        return re.compile("|".join(re.escape(t) for t in tags)), "", False
    return _trie_regex(tags), _common_prefix(tags), _can_single_pass(items)


@functools.lru_cache(maxsize=64)
def _unmark_matcher(items: tuple[tuple[str, str], ...]):
    marks = {v: k for k, v in items}
    if not marks:
        return marks, None, False
    keys = list(marks)
    if all(len(m) == 1 for m in keys):
        return marks, _chars_regex(keys), all(ord(m) > 127 for m in keys)
    return marks, re.compile("|".join(map(re.escape, keys))), all(not m.isascii() for m in keys)


_LITERAL_MATCHER = _tag_matcher(tuple(LITERAL_TAGS.items()))
_LITERAL_UNMARK = _unmark_matcher(tuple(LITERAL_TAGS.items()))


def _matcher_for(tags: dict[str, str]):
    return _LITERAL_MATCHER if tags is LITERAL_TAGS else _tag_matcher(tuple(tags.items()))


def _mark_with(text: str, tags: dict[str, str], pat, prefix: str, single_pass: bool) -> str:
    if pat is None or (prefix and prefix not in text):
        return text
    if single_pass:
        return pat.sub(lambda m: tags[m.group(0)], text)
    if pat.search(text) is None:
        return text
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    pat, prefix, single_pass = _matcher_for(tags)
    return _mark_with(text, tags, pat, prefix, single_pass)


def _mark_deep_with(v, tags: dict[str, str], pat, prefix: str, single_pass: bool):
    if isinstance(v, str):
        return _mark_with(v, tags, pat, prefix, single_pass)
    if isinstance(v, dict):
        return {k: x if _is_source(v, k) else _mark_deep_with(x, tags, pat, prefix, single_pass) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep_with(x, tags, pat, prefix, single_pass) for x in v]
    return v


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    pat, prefix, single_pass = _matcher_for(tags)
    return _mark_deep_with(v, tags, pat, prefix, single_pass)


def _is_source(item: dict, key: str) -> bool:
    """An image or video item's source (a path, URL or base64 data URL) never reaches the prompt as text, so it is
    neither scanned nor marked."""
    return key == "source" and item.get("type") in ("image", "video")


def _escape_char(tags: dict[str, str]) -> str:
    """A code point outside every mark in `tags`, prefixed to a mark-sized char the client's own text carried, so
    unmarking reads the pair back as that glyph instead of a restored tag."""
    used = set("".join(tags.values()))
    c = ESCAPE_MARK0
    while chr(c) in used:
        c += 1
    return chr(c)


def _escape_deep(v, table: dict[int, str]):
    """Escape each char `table` maps (mark-sized chars, and the escape char) wherever `_mark_deep_with` would mark,
    so a glyph the client's own text carried survives `unmark_think_literals` as itself."""
    if isinstance(v, str):
        return v.translate(table)
    if isinstance(v, dict):
        return {k: x if _is_source(v, k) else _escape_deep(x, table) for k, x in v.items()}
    if isinstance(v, list):
        return [_escape_deep(x, table) for x in v]
    return v


def _has_tag_with(v, pat, prefix: str) -> bool:
    left = [v]
    while left:
        v = left.pop()
        if isinstance(v, str):
            if (not prefix or prefix in v) and pat.search(v) is not None:
                return True
        elif isinstance(v, dict):
            left.extend([x for k, x in v.items() if not _is_source(v, k)] if "source" in v else v.values())
        elif isinstance(v, list):
            left.extend(v)
    return False


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    pat, prefix, _ = _matcher_for(tags)
    if pat is None:
        return False
    return _has_tag_with(v, pat, prefix)


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str], matcher=None):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does) keeps that outer pair as the markers, since the template tells such a turn from a question by
    exactly that pair; only the text inside is marked. None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE
    pat, prefix, single_pass = matcher if matcher is not None else _matcher_for(tags)

    def wrapped(text: str) -> bool:
        body = text.strip()
        return len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark_with(text[:i - len(o)], tags, pat, prefix, single_pass) + o if first else ""
        tail = c + _mark_with(text[j + len(c):], tags, pat, prefix, single_pass) if last else ""
        return head + _mark_with(text[i:j], tags, pat, prefix, single_pass) + tail

    if isinstance(content, str):
        return wrap(content, True, True) if wrapped(content) else None
    if not (isinstance(content, list) and content and all(
            isinstance(x, dict) and (isinstance(x.get("text"), str) or x.get("type") == "image") for x in content)):
        return None
    texts = [x.get("text", "") for x in content]
    if not wrapped("".join(texts)) or not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split inside a part: mark it all
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep_with(x, tags, pat, prefix, single_pass) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """(messages, tools, changed) with literal tags in their text swapped for `tags`' marks; unchanged objects come
    back when there are none. A mark-sized char the client's own text carried is escaped to `_escape_char` + char
    first, so unmarking reads it back as the glyph. An assistant message opening with a whole <think>...</think>
    block keeps it, and its answer keeps the tool tags of a call a client replays; its thinking keeps every tag as
    text."""
    tags_m = _matcher_for(tags)
    pat, prefix, single_pass = tags_m
    if pat is None or (not _has_tag_with(messages, pat, prefix) and not _has_tag_with(tools, pat, prefix)):
        return messages, tools, False
    escape = _escape_char(tags)
    # Escape only the mark chars the tags' own text never uses: a char both share ("1" in "<m1>" for mark "[[M1]]")
    # must stay bare, or escaping would hide the tag from marking.
    table = {ord(c): escape + c
             for c in (set("".join(tags.values())) - set("".join(tags))) | {escape}}
    messages, tools = _escape_deep(messages, table), _escape_deep(tools, table)
    out = []
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
    own_m = None
    for m in messages:
        m = dict(m)
        content = m.get("content")
        assistant = m.get("role") == "assistant"
        if assistant:
            if own_m is None:
                own_m = _matcher_for(own)
            mine, m_pat, m_pref, m_sp = own, *own_m
        else:
            mine, m_pat, m_pref, m_sp = tags, pat, prefix, single_pass
        for k, v in m.items():
            if k == "role":
                continue
            if assistant and k == "reasoning_content":      # its thinking is private text, never markup
                m[k] = _mark_deep_with(v, tags, pat, prefix, single_pass)
            else:
                m[k] = _mark_deep_with(v, mine, m_pat, m_pref, m_sp)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags, tags_m)
            if kept is not None:
                m["content"] = kept
        if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark_with(content[i:j], own, m_pat, m_pref, m_sp) + "</think>" +
                            _mark_with(content[j + len("</think>"):], own, m_pat, m_pref, m_sp))
        out.append(m)
    return out, _mark_deep_with(tools, tags, pat, prefix, single_pass), True


_THINK_MARK_RE = _LITERAL_UNMARK[1]


@functools.lru_cache(maxsize=64)
def _unmark_escape(items: tuple[tuple[str, str], ...]) -> re.Pattern[str]:
    """Regex matching either an escape pair (`_escape_char` + the escaped char) or one of `items`' marks; the escape
    char is outside every mark, so a match's first char tells the two apart."""
    _, mark_re, _ = _unmark_matcher(items)
    pair = re.escape(_escape_char(dict(items))) + "(?s:.)"
    return re.compile(f"(?P<pair>{pair})|(?P<mark>{mark_re.pattern})")


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The prompt with marks restored to tag text, and those tags' (start, end) spans to encode as plain text. An
    escape pair (`_escape_char` + the char) is the client's own glyph: back as itself, with no span."""
    marks, mark_re, all_non_ascii = _LITERAL_UNMARK if tags is LITERAL_TAGS else _unmark_matcher(tuple(tags.items()))
    if mark_re is None or (all_non_ascii and prompt.isascii()):
        return prompt, []
    scan_re = _unmark_escape(tuple(tags.items()))
    out, spans, pos, n = [], [], 0, 0
    for m in scan_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        if m.group("pair") is not None:
            out.append(m.group(0)[1])
            n += 1
        else:
            tag = marks[m.group(0)]
            out.append(tag)
            spans.append((n, n + len(tag)))
            n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans
