"""PDF AcroForm field extraction helpers for serve.api.documents."""
from __future__ import annotations

import re

MAX_PAGE_FIELDS = 4096              # annotations looked at on one page for its form fields


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def _entry(node, key: str, inherited: bool = False):
    """A dictionary's entry, or the nearest parent's when `inherited`; None when there is none or it cannot be read."""
    try:
        value = node.get_inherited(key) if inherited else node[key] if key in node else None
    except Exception:  # noqa: BLE001  a reference that does not resolve, a cycle of parents
        return None
    return None if type(value).__name__ == "NullObject" else value


def _pdf_text(value) -> str:
    """A text string, a name without its slash, or a text stream, as text."""
    data = getattr(value, "get_data", None)
    if callable(data):
        try:
            value = data()
        except Exception:  # noqa: BLE001  a filter pypdf cannot decode
            return ""
    if isinstance(value, bytes):                        # text pypdf did not decode
        code = "utf-16" if value[:2] in (b"\xfe\xff", b"\xff\xfe") else "utf-8-sig" if value[:3] == b"\xef\xbb\xbf" else "latin-1"
        return value.decode(code, "replace")
    if isinstance(value, str):
        return value[1:] if type(value).__name__ == "NameObject" and value.startswith("/") else str(value)
    return str(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else ""


def _field_of(widget):
    """The form field a widget shows: the widget itself, or the parent that names it."""
    node = widget
    for _ in range(32):
        if _entry(node, "/T") is not None:
            return node
        node = _entry(node, "/Parent")
        if not isinstance(node, dict):
            return None
    return None


def _field_name(field) -> str:
    """A field's label: its tooltip, the name a form gives a reader, else its own name under its parents'."""
    label = _pdf_text(_entry(field, "/TU")).strip()
    if label:
        return label
    parts, node = [], field
    for _ in range(32):
        if not isinstance(node, dict):
            break
        part = _pdf_text(_entry(node, "/T"))
        if part:
            parts.append(part)
        node = _entry(node, "/Parent")
    return ".".join(reversed(parts))


def _field_value(field, widget) -> str:
    """A form field's value as a reader of the page sees it; "" for one left empty and for a push button."""
    kind, value = _entry(field, "/FT", True), _entry(field, "/V", True)
    flags = _entry(field, "/Ff", True)
    flags = int(flags) if isinstance(flags, (int, float)) else 0
    if kind == "/Btn":
        state = _pdf_text(value if value is not None else _entry(widget, "/AS"))
        if state in ("", "Off") or flags & 0x10000:     # a push button
            return ""
        if not flags & 0x8000:                          # a check box
            return "checked" if state.lower() in ("yes", "on", "1", "true", "x", "checked") else f"checked ({state})"
        options = _entry(field, "/Opt", True)           # a radio group: the option chosen, which may be a place in this list
        if state.isdigit() and isinstance(options, list) and int(state) < len(options):
            return _pdf_text(options[int(state)].get_object())
        return state
    if kind == "/Sig":
        if not isinstance(value, dict):
            return ""
        signer, when = _pdf_text(_entry(value, "/Name")).strip(), re.match(r"D:(\d{4})(\d\d)(\d\d)", _pdf_text(_entry(value, "/M")))
        return "signed" + (f" by {signer}" if signer else "") + (" on " + "-".join(when.groups()) if when else "")
    if kind == "/Ch":
        shown = {}                                      # an option's export value -> the text the list shows
        options = _entry(field, "/Opt", True)
        for option in options if isinstance(options, list) else []:
            option = option.get_object()
            if isinstance(option, list) and len(option) == 2:
                shown[_pdf_text(option[0].get_object())] = _pdf_text(option[1].get_object())
        chosen = [_pdf_text(v.get_object()) for v in value] if isinstance(value, list) else [_pdf_text(value)]
        return ", ".join(shown.get(c, c) for c in chosen if c)
    text = _clean(_pdf_text(value))
    return "(hidden)" if text and flags & 0x2000 else text   # a password field shows dots


def _place(widget) -> tuple[float, float, float]:
    """Where a widget sits on its page: (its top edge, its left edge, its height); zeros when it does not say."""
    try:
        x0, y0, x1, y1 = (float(v.get_object()) for v in _entry(widget, "/Rect"))
    except (TypeError, ValueError):
        return 0.0, 0.0, 0.0
    return max(y0, y1), min(x0, x1), abs(y1 - y0)


def _reading_order(placed: list) -> list[str]:
    """Lines placed on a page as (top, left, height, line), in the order they are read: rows from the top of the page, a
    row from its left. A line is in a row when its top is within half the height of the row's first."""
    placed.sort(key=lambda p: -p[0])
    out, row = [], []
    for item in placed:
        if row and row[0][0] - item[0] > max(row[0][2], 4.0) / 2:
            out += [p[3] for p in sorted(row, key=lambda p: p[1])]
            row = []
        row.append(item)
    return out + [p[3] for p in sorted(row, key=lambda p: p[1])]


def _filled_fields(page) -> list[str]:
    """The filled form fields of a page, a `name: value` line each in reading order. A viewer draws them over the page, so
    its text layer has none of them. A field shown several times is read once; an empty one, a hidden one and a push
    button are left out."""
    annots = _entry(page, "/Annots")
    placed, seen = [], set()
    for ref in (annots if isinstance(annots, list) else [])[:MAX_PAGE_FIELDS]:
        try:
            widget = ref.get_object()
            if not isinstance(widget, dict) or _entry(widget, "/Subtype") != "/Widget":
                continue
            field, flags = _field_of(widget), _entry(widget, "/F")
            if field is None or id(field) in seen or (isinstance(flags, int) and flags & 0x22):   # hidden, or not on screen
                continue
            value = _field_value(field, widget)
            if value:
                seen.add(id(field))
                placed.append((*_place(widget), f"{_field_name(field)}: {value}"))
        except Exception:  # noqa: BLE001  a damaged field is left out; the page still reads
            continue
    return _reading_order(placed)


