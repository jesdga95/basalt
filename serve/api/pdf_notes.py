"""Text typed onto a PDF page in a viewer, and comments. Both are annotations, which the page's own text leaves out. Only its
place tells which blank a text fills in, so each goes into the page's text there. On a page that is read as its image, one with
no words near it is listed with its box."""
from __future__ import annotations

import contextlib
import json
import math
import re
from bisect import bisect_left
from collections import Counter
from typing import NamedTuple

from serve.api.documents import MAX_PAGE_FIELDS, _clean, _entry, _pdf_text, _reading_order

MAX_NOTE_CHARS = 1 << 20        # characters read from the notes of one page
MAX_MARKED = 1 << 12            # numbers read of the places a highlight marks
MAX_PLACE = 1e6                 # points: a note further out stands on no page
MAX_PLACED = 1 << 16            # bytes of a page's text: the notes of a longer one follow it
MAX_COMPARED = 1 << 21          # notes times words compared on one page
LINE = 16.0                     # points: the height taken for the first line of a note's box, unless its letters are larger
GAP = 200                       # thousandths of the font size: a wider gap within a line parts its words
COLUMN = 1.2                    # times the font size: words further apart on a line are in two columns
SMALL = 8.0                     # points: the names at the top of a form's cells are in letters of this size or less
FAR = 40.0                      # points: words further from a note than this say no more about it
DOTS = "_.\u2026\u2025\u00b7"                  # three or more are a blank to fill in
WORD, REST = re.compile(rf"[{DOTS}]{{3,}}|(?:(?![{DOTS}]{{3}})\S)+"), re.compile(rf"(?:(?![{DOTS}]{{3}})\S){{0,64}}")
TICK = re.compile(r"[xXvV\W]{1,2}")            # a cross or a check mark; "7", "F" and "NY" are answers
MARKUP = ("/Highlight", "/Underline", "/Squiggly", "/StrikeOut")     # the note goes after the words they mark


class Note(NamedTuple):
    box: tuple                  # left, bottom, right and top on the page
    marked: list                # the boxes of the words a highlight marks, one or more a line
    line: float                 # the height its first line can have
    text: str                   # as named beside an image
    mark: str                   # as written into the page's text


def added(page) -> list[Note]:
    """The texts added to a page in reading order: what was typed onto it, and what a note, a highlight or a stamp says. Links,
    form fields and hidden ones are left out."""
    annots = _entry(page, "/Annots")
    placed, seen, room = [], set(), MAX_NOTE_CHARS
    for ref in (annots if isinstance(annots, list) else [])[:MAX_PAGE_FIELDS]:
        if room <= 0:
            break
        try:
            note = ref.get_object()
            kind, flags = _entry(note, "/Subtype"), _entry(note, "/F")
            if id(note) in seen or kind in ("/Widget", "/Link", "/Popup") or (isinstance(flags, int) and flags & 0x22):
                continue
            seen.add(id(note))
            text = " ".join(_clean(_pdf_text(_entry(note, "/Contents"))[:room]).split())
            if not text:
                continue
            room -= len(text)
            box = _box([float(v.get_object()) for v in _entry(note, "/Rect")])
            who = " ".join(_clean(_pdf_text(_entry(note, "/T"))[:200]).split())
            mark = f"[typed: {text}]" if kind == "/FreeText" else f"[comment by {who}: {text}]" if who else f"[comment: {text}]"
            size = re.search(r"(\d*\.?\d+)\s+Tf", _pdf_text(_entry(note, "/DA"))[:1000])
            line = max(LINE, 1.35 * float(size[1])) if size else LINE
            placed.append((box[3], box[0], min(box[3] - box[1], line),
                           Note(box, _marked(note) or [box] if kind in MARKUP else [], line, text if kind == "/FreeText" else mark, mark)))
        except Exception:  # noqa: BLE001  a damaged note is left out; the page still reads
            continue
    return _reading_order(placed)


def _box(at: list[float]) -> tuple:
    """Left, bottom, right and top of the points whose x and y take turns in `at`."""
    if len(at) < 4 or not all(abs(v) < MAX_PLACE for v in at):
        raise ValueError("no place on a page")
    return min(at[::2]), min(at[1::2]), max(at[::2]), max(at[1::2])


def _marked(note) -> list[tuple]:
    """The boxes of the words a highlight marks; its own box can reach into the next word. Nothing when they are damaged."""
    try:
        at = [float(v.get_object()) for v in _entry(note, "/QuadPoints")[:MAX_MARKED]]
        return [_box(at[k:k + 8]) for k in range(0, len(at) - 7, 8)]
    except Exception:  # noqa: BLE001
        return []


def _times(m, n) -> tuple:
    """Two of a PDF's matrices, one after the other."""
    return (m[0] * n[0] + m[1] * n[2], m[0] * n[1] + m[1] * n[3], m[2] * n[0] + m[3] * n[2], m[2] * n[1] + m[3] * n[3],
            m[4] * n[0] + m[5] * n[2] + n[4], m[4] * n[1] + m[5] * n[3] + n[5])


class _Drawn:
    """What pypdf's visitors do not tell: where on the page the form stands whose content is read (`at[-1]`), and the matrix of
    the largest picture drawn so far."""

    def __init__(self, page):
        self.at, self.resources = [(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)], [_entry(page, "/Resources", True)]
        self.picture, self.size = None, 1.0

    def before(self, operator, args, cm, tm) -> None:
        if operator != b"Do":
            return
        thing = _entry(_entry(self.resources[-1], "/XObject"), args[0]) if args else None
        own, m = _entry(thing, "/Matrix"), _times(cm, self.at[-1])
        size = abs(m[0] * m[3] - m[1] * m[2])
        if _entry(thing, "/Subtype") == "/Image" and size > self.size:
            self.picture, self.size = m, size
        self.at.append(_times([float(v.get_object()) for v in own], m) if isinstance(own, list) and len(own) == 6 else m)
        self.resources.append(_entry(thing, "/Resources") or self.resources[-1])

    def after(self, operator, args, cm, tm) -> None:
        if operator == b"Do":
            self.at.pop()
            self.resources.pop()


def boxes(page, number: int, notes: list[Note]) -> str:
    """Texts added to a page that is read as its image, one a line, each with its box in thousandths of that image: on the page
    it can have margins, or be turned."""
    drawn, lines = _Drawn(page), []
    left, bottom, right, top = 0.0, 0.0, 612.0, 792.0       # the size most pages have, for one that is damaged
    with contextlib.suppress(Exception):
        left, bottom, right, top = (float(v) for v in page.mediabox)
        page.extract_text(visitor_operand_before=drawn.before, visitor_operand_after=drawn.after)
    a, b, c, d, e, f = drawn.picture or (max(right - left, 1.0), 0.0, 0.0, max(top - bottom, 1.0), left, bottom)
    for note in notes:
        x0, y0, x1, y1 = note.box
        at = [(((x - e) * d - (y - f) * c) / (a * d - b * c), 1 - ((y - f) * a - (x - e) * b) / (a * d - b * c)) for x in (x0, x1) for y in (y0, y1)]
        box = [round(1000 * min(max(v, 0.0), 1.0)) for v in (*map(min, zip(*at)), *map(max, zip(*at)))]
        lines.append(json.dumps({"bbox_2d": box, "text_content": note.text}, ensure_ascii=False))
    return (f"[page {number}: typed onto the page, each text with its box (left, top, right, bottom) in thousandths of the image]\n"
            + "\n".join(lines) + "\n")


def _glyphs(raw: bytes, font) -> list[tuple[bytes, str, float]]:
    """The codes of a string shown in a font of pypdf's, each with its character and its width in thousandths of the size; the
    string as one where the font's encoding does not tell them apart."""
    if isinstance(font.encoding, dict):
        codes, keys = [raw[k:k + 1] for k in range(len(raw))], [chr(code) for code in raw]
        chars = [font.encoding.get(code, chr(code)) for code in raw]
    else:
        keys = chars = list(raw.decode(font.encoding, "replace"))
        codes = [char.encode(font.encoding, "replace") for char in chars]
    if b"".join(codes) != raw:
        return [(raw, "?", font.get_text_width("".join(keys)))]
    return [(code, font.character_map.get(char, char)[:1] or "?", font.get_text_width(key)) for code, key, char in zip(codes, keys, chars)]


def _apart(page, content) -> dict[int, float]:
    """Has a page's content show its text word by word, a blank's dots or underscores as a word of their own: pypdf tells where
    a piece of text starts, starts one where the font is set, and joins the others of a line. Gives how far each word
    reaches, by the id of the array that holds it."""
    from pypdf.generic import ArrayObject, ByteStringObject, FloatObject
    from pypdf.generic._font import Font
    resources, known, reach, ops, saved = _entry(_entry(page, "/Resources", True) or {}, "/Font") or {}, {}, {}, [], []
    room, state = MAX_PLACED, {b"Tf": None, b"Tc": 0.0, b"Tw": 0.0, b"Tz": 100.0}
    x = 0.0                                                 # from the line's start: a text goes on where the last one ended
    for args, operator in content.operations:
        if operator in (b"BT", b"Td", b"TD", b"Tm", b"T*", b"'", b'"'):
            x = 0.0
        if operator == b"q":
            saved.append(dict(state))
        elif operator == b"Q" and saved:
            state = saved.pop()
        elif operator in state and args:
            state[operator] = args if operator == b"Tf" else float(args[0])
        elif operator in (b"Tj", b"TJ", b"'", b'"') and args and state[b"Tf"]:
            if operator == b'"' and len(args) > 2:
                state[b"Tw"], state[b"Tc"] = float(args[0]), float(args[1])
                ops += [([args[0]], b"Tw"), ([args[1]], b"Tc")]
            if operator in (b"'", b'"'):
                ops.append(([], b"T*"))
            name, size, stretch = state[b"Tf"][0], float(state[b"Tf"][1]), state[b"Tz"] / 100
            if name not in known:
                known[name] = Font.from_font_resource(_entry(resources, name))
            codes, chars, starts, moved = [], "", [], 0.0
            for part in args[0] if operator == b"TJ" else args[-1:]:
                if isinstance(part, (int, float)):
                    if part < -GAP:
                        codes.append(b"")
                        chars += " "
                        starts.append(x)
                    x -= part / 1000 * size * stretch
                    continue
                room -= len(part)
                if room < 0:
                    raise ValueError("more text than is placed")
                for code, char, width in _glyphs(part, known[name]):
                    codes.append(code)
                    chars += char
                    starts.append(x)
                    x += (width / 1000 * size + state[b"Tc"] + (state[b"Tw"] if code == b" " else 0.0)) * stretch
            starts.append(x)
            for word in WORD.finditer(chars):
                a, b = word.span()
                shown = ArrayObject([ByteStringObject(b"".join(codes[a:b]))])
                reach[id(shown)] = starts[b] - starts[a]
                ops += [([FloatObject(starts[a] - moved), FloatObject(0)], b"Td"), (state[b"Tf"], b"Tf"), ([shown], b"TJ")]
                moved = starts[a]
            ops.append(([FloatObject(-moved), FloatObject(0)], b"Td"))
            continue
        ops.append((args, operator))
    content.operations = ops
    return reach


def _pieces(page) -> list[tuple]:
    """A page's text in pieces, its words where its own content shows them, each with its matrix on the page, its size and how
    far it reaches (None in a form, whose text comes as its operators show it)."""
    stream = _entry(page, "/Contents")
    if stream is None:
        return []
    from pypdf.generic import ContentStream, NameObject
    content = ContentStream(stream, page.pdf, "bytes")
    reach = _apart(page, content)
    out, last, drawn = [], [None], _Drawn(page)

    def before(operator, args, cm, tm) -> None:
        drawn.before(operator, args, cm, tm)
        if operator in (b"Tj", b"TJ", b"'", b'"'):
            last[0] = reach.get(id(args[0])) if args else None

    whole = page.raw_get("/Contents")
    page[NameObject("/Contents")] = content
    try:
        page.extract_text(visitor_operand_before=before, visitor_operand_after=drawn.after,
                          visitor_text=lambda text, cm, tm, _, size: out.append((text, _times(_times(tm, cm), drawn.at[-1]), size, last[0])))
    finally:
        page[NameObject("/Contents")] = whole
    return out


def _turned(x: float, y: float, turn: int) -> tuple[float, float]:
    """A place on the page as a reader of text turned by `turn` quarters sees it: along the line, and up from it."""
    return ((x, y), (y, -x), (-x, -y), (-y, x))[turn]


def _spots(text: str, pieces: list[tuple]) -> tuple[list[tuple], int]:
    """Where the words of `text` stand, for those that read in the direction most of them do, and that direction in quarters
    of a turn: (the first character's place in the text, the place past the last, the start along the line, the end, the
    middle's height, the size). Nothing when the pieces are not this text."""
    at = [i for i, c in enumerate(text) if c > " " and not c.isspace()]
    out, turns, n = [], Counter(), 0
    for piece, m, size, reach in pieces:
        if size < 0:                                        # turned about twice, by its size and by its matrix
            m, size, reach = (*(-v for v in m[:4]), *m[4:]), -size, None if reach is None else -reach
        words = [c for c in piece if c > " " and not c.isspace()]
        if words and "".join(text[i] for i in at[n:n + len(words)]) != "".join(words):
            return [], 0
        if words:
            turn = round(math.atan2(m[1], m[0]) / (math.pi / 2)) % 4
            turns[turn] += len(words)
            wide = reach if reach is not None else size * sum(1.0 if c >= "\u2e80" else 0.5 for c in piece)     # about so wide
            out.append((turn, at[n], at[n + len(words) - 1] + 1, m, size * math.hypot(m[2], m[3]), wide * math.hypot(m[0], m[1])))
            n += len(words)
    if n < len(at):
        return [], 0
    main, spots = turns.most_common(1)[0][0] if turns else 0, []
    for turn, first, last, m, size, wide in out:
        if turn == main:
            along, up = _turned(m[4], m[5], turn)
            spots.append((first, last, along, along + wide, up + 0.35 * size, size))
    return spots, main


def _column(text: str, spots: list[tuple], near: tuple) -> int:
    """Where in `text` the words `near` end with the others of their column, a row of labels being several, or of their line."""
    start, end = text.rfind("\n", 0, near[0]) + 1, text.find("\n", near[1])
    line = [s for s in spots if start <= s[0] and (end < 0 or s[0] < end)]
    ends = [s[1] for s, t in zip(line, line[1:]) if s[1] >= near[1] and abs(t[2] - s[3]) > COLUMN * s[5]]
    return min(ends, default=end if end >= 0 else len(text))


def _place(note: Note, turn: int) -> tuple:
    """The box that says where a note goes, as a reader of the page's text sees it: the end of the last line a highlight marks."""
    seen = []
    for x0, y0, x1, y1 in note.marked or [note.box]:
        (a, c), (b, d) = _turned(x0, y0, turn), _turned(x1, y1, turn)
        seen.append((min(a, b), min(c, d), max(a, b), max(c, d)))
    if not note.marked:
        return seen[0]
    last = min(seen, key=lambda box: box[1] + box[3])
    _, low, right, top = max((box for box in seen if 2 * box[1] <= last[1] + last[3]), key=lambda box: box[2])
    return right - 3, low, right, top                       # it can reach to the next word, over the space


def read_with(text: str, page, notes: list[Note], pictured: bool = False) -> tuple[str, list[Note]]:
    """A page's text with each note in its place: after the words before it on its line, or by the words it stands under or
    over. A tick goes to the words it covers, or on its nearer side: a box can stand before them. Notes that stand by no words
    follow the text; those of a page read as its image are given back."""
    spots, turn = [], 0
    with contextlib.suppress(Exception):                    # a page only pypdf reads, or one with too much text
        spots, turn = _spots(text, _pieces(page)) if text else ([], 0)
    if len(spots) * len(notes) > MAX_COMPARED:
        spots = []
    # the first words of a column in small letters can be the name of a cell, over what is filled in
    names = [s for r, s in zip([None, *spots], spots)
             if s[5] <= SMALL and (r is None or "\n" in text[r[1]:s[0]] or abs(s[2] - r[3]) > COLUMN * s[5])]
    blanks, puts, loose, apart = [m.span() for m in re.finditer(f"[{DOTS}]{{3,}}", text)], [], [], []
    for note in notes:
        left, low, right, top = _place(note, turn)
        if len(note.text) <= 2:                             # at the left of its box, which can be wide
            right = min(right, left + (0.4 + 0.5 * len(note.text)) * note.line)
        high, tick, mark = min(top - low, note.line), TICK.fullmatch(note.text), " " + note.mark
        middle = top - high / 2
        on_line = [(2 * abs(s[4] - middle), s) for s in spots if abs(s[4] - middle) <= 0.6 * max(high, s[5])]
        before = min(((off + max(left - s[3], 0.0) / 8, s) for off, s in on_line if s[2] <= left + 2), default=None)
        after = min(((off + max(s[2] - right, 0.0) / 8, s) for off, s in on_line if s[2] > left + 2), default=None)
        name = covered = None
        if on_line and (before is None or left - before[1][3] > 3 * before[1][5]):
            name = min(((s[4] - middle, s) for s in names if 0.6 * max(high, s[5]) < s[4] - middle <= 1.5 * LINE and -4 <= left - s[2] <= LINE),
                       default=None)
        if len(note.text) <= 2:
            covered = max(((min(right, s[3]) - max(left, s[2]), s) for _, s in on_line if text[s[0]:s[1]].strip(DOTS)), default=None)
        if name:
            puts.append((_column(text, spots, name[1]), mark))
        elif covered and covered[0] > (0 if tick else (right - left) / 8):
            puts.append((REST.match(text, covered[1][1]).end(), mark))
        elif before and (after is None or not tick or before[0] <= after[0]):
            k = bisect_left(blanks, (before[1][1],)) - 1
            if k >= 0 and before[1][1] <= blanks[k][1]:         # on a blank: before its dots
                at = blanks[k][0]
                puts.append((at, ("" if text[:at][-1:].isspace() else " ") + note.mark + " "))
            else:
                puts.append((REST.match(text, before[1][1]).end(), mark))
        elif after and tick:
            puts.append((_column(text, spots, after[1]), mark))
        elif after:
            at = after[1][0]
            puts.append((at - len(re.search(r"\S*$", text[max(at - 64, 0):at])[0]), note.mark + " "))
        else:
            above, below = (min(((abs(s[4] - middle) + max(s[2] - left, left - s[3], 0.0) / 4, s) for s in spots if (s[4] > middle) == up),
                                default=(math.inf, None)) for up in (True, False))
            if pictured and min(above[0], below[0]) > FAR:
                apart.append(note)
            elif spots:
                loose.append((mark, above, below))
            else:
                puts.append((len(text), "\n" + note.mark))
    # the names of a form's blanks stand above them or below, all alike: where a note is about as near to both, the others tell
    lean = sum(min(above[0], FAR) - min(below[0], FAR) for _, above, below in loose)
    for mark, above, below in loose:
        clear = max(above[0], below[0]) > 1.5 * min(above[0], below[0])
        under = above[0] <= below[0] if clear else lean <= 0
        puts.append((_column(text, spots, (above if under else below)[1]), mark))
    out, at = [], 0
    for where, put in sorted(puts, key=lambda p: p[0]):
        out += [text[at:where], put]
        at = where
    return ("".join(out) + text[at:]).strip("\n"), apart
