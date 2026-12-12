"""The server's console lines in the compact key=value style: `[server] <label>  <key=value ...>`."""
from __future__ import annotations

import os
import re
import sys

LABEL_WIDTH = 8

LEGEND = ("pp=prompt read  tg=generation  c=cached  acc=drafts accepted  dl=tokens per window  "
          "hit=expert cache  pcie=routed experts over PCIe")

RESET = "\x1b[0m"
ANSI = {"secondary": "\x1b[90m", "value": "\x1b[39m", "accent": "\x1b[1;96m", "ok": "\x1b[1;92m", "warn": "\x1b[1;93m",
        "err": "\x1b[1;91m", "dim": "\x1b[90m", "label": "\x1b[1m"}

# Semantic colors from web/app.css. Keep ordinary values on the terminal's foreground.
TRUECOLOR = {
    "accent": "\x1b[1;38;2;255;122;61m",
    "ok": "\x1b[1;38;2;163;184;75m",
    "warn": "\x1b[1;38;2;233;195;65m",
    "err": "\x1b[1;38;2;217;58;91m",
    "dim": "\x1b[38;2;126;137;147m",
    "secondary": "\x1b[38;2;167;176;184m",
    "value": "\x1b[38;2;233;236;238m",
    "label": "\x1b[1;38;2;233;236;238m",
}


def palette() -> dict[str, str]:
    return TRUECOLOR if os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit") else ANSI


def color_on(stream=None) -> bool:
    """Check the destination at write time so redirected output stays plain."""
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    try:
        return (sys.stdout if stream is None else stream).isatty()
    except (AttributeError, ValueError):
        return False


def paint(text: str, family: str, *, stream=None) -> str:
    return palette()[family] + text + RESET if color_on(stream) else text


def outcome(end: str) -> tuple[str, str]:
    """The completion marker and its reason share the displayed outcome's color."""
    family = {"stop": "ok", "length": "warn", "error": "err"}.get(end, "label")
    return paint("done", family), paint(end, family)


def server_prefix(stream=None) -> str:
    return paint("[server]", "dim", stream=stream) + " "


def field(key: str, value: str, *, stream=None) -> str:
    """Render a known field directly, including keys made of several words."""
    return paint(key + "=", "dim", stream=stream) + value


def tagged(label: str, text: str, *, stream=None) -> str:
    """Keep severity markers plain for ColorStream. Pad outside the color span."""
    if label in ("warning", "error"):
        return f"[server] {label:<{LABEL_WIDTH}} {text}"
    if label in ("legend", "auto", "kv", "weights"):
        text = paint_fields(text, stream=stream)
    family = "ok" if label in ("ready", "loaded") else "label"
    head = server_prefix(stream) + paint(label, family, stream=stream)
    return head + " " * max(1, LABEL_WIDTH + 1 - len(label)) + text


# Restrict styling to generated fields. A setting's value can itself be a slot name.
_KEY = re.compile(r"(?<!\S)[a-zA-Z][\w-]*=")
_REQUEST_FIELD = re.compile(_KEY.pattern + r"|(?<!\S)(?:s(?:\d+|\?)|\d+(?:\.\d+)?t/s)(?!\S)")


def paint_fields(text: str, *, request: bool = False, stream=None) -> str:
    """Dim keys. Only request lines emphasize slot ids and rates."""
    if not color_on(stream):
        return text

    colors = palette()

    def highlight(match: re.Match) -> str:
        return colors["dim" if match[0].endswith("=") else "label"] + match[0] + RESET

    return (_REQUEST_FIELD if request else _KEY).sub(highlight, text)


def render_spans(spans: list[tuple[str, str]], stream=None, width: int = 0) -> str:
    """Clip plain text before adding styles so even a partial field ends with a reset."""
    colors = palette() if stream is not None and color_on(stream) else {}
    remaining = width if width > 0 else None
    parts = []
    for role, text in spans:
        if remaining is not None:
            text = text[:remaining]
            remaining -= len(text)
        if text:
            parts.append(colors[role] + text + RESET if role in colors else text)
        if remaining == 0:
            break
    return "".join(parts)
