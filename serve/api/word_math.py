"""The equations of a Word file (ECMA-376 part 1, 22.1) as text, in the notation of LaTeX: \\frac{a}{b}, x^{2}, \\sqrt{x}. The signs in
them stay as the file has them (π, ∑, ≤)."""
from __future__ import annotations

from collections.abc import Callable

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_ACCENTS = {"\u0300": "grave", "\u0301": "acute", "\u0302": "hat", "\u0303": "tilde", "\u0304": "bar", "\u0305": "overline",
            "\u0306": "breve", "\u0307": "dot", "\u0308": "ddot", "\u030c": "check", "\u20d6": "overleftarrow", "\u20d7": "vec"}
_GONE = tuple("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}" + way for way in ("del", "moveFrom"))
_OFF = ("0", "false", "off")
_BRACES = {"{": "\\{", "}": "\\}"}                                 # bare ones only group


def _setting(node, name: str, default: str) -> str:
    """A property of an equation's part; "" is a value of its own, as for a bracket left open."""
    found = node.find(f"{M}{node.tag.removeprefix(M)}Pr/{M}{name}")
    return default if found is None else found.get(f"{M}val", default)


def _scripts(low: str, high: str) -> str:
    return (f"_{{{low}}}" if low else "") + (f"^{{{high}}}" if high else "")


def _stack(rows: list[str]) -> str:
    return "\\begin{matrix}" + " \\\\ ".join(rows) + "\\end{matrix}"


def written(node, read: Callable) -> str | None:
    """A part of an equation that is more than a row of signs, None for any other node. `read` gives the text below a node."""
    if not node.tag.startswith(M):
        return None
    kind = node.tag.removeprefix(M)

    def part(name: str) -> str:
        found, hide = node.find(M + name), node.find(f"{M}{kind}Pr/{M}{name}Hide")
        hidden = hide is not None and hide.get(f"{M}val", "1") not in _OFF
        return read(found) if found is not None and not hidden else ""

    def sign(default: str, name: str = "chr") -> str:
        return _setting(node, name, default)[:1]           # one sign: a long separator would repeat between all parts

    def all_of(name: str) -> list[str]:
        return [read(child) for child in node.iterfind(M + name)]

    control = node.find(f"{M}{kind}Pr/{M}ctrlPr")
    if control is not None and any(change.tag in _GONE for change in control.iter()):
        return None                                        # a tracked change took this form away: only what is left is read
    match kind:
        case "oMathPara":                                          # each of its equations has a line of its own
            return "\n".join(filter(None, (read([child]).strip("\n") for child in node)))
        case "f":
            bar = _setting(node, "type", "bar") != "noBar"
            return f"\\frac{{{part('num')}}}{{{part('den')}}}" if bar else f"{{{part('num')} \\atop {part('den')}}}"
        case "sSup" | "sSub" | "sSubSup":
            return part("e") + _scripts(part("sub"), part("sup"))
        case "sPre":
            return "{}" + _scripts(part("sub"), part("sup")) + part("e")
        case "limLow" | "limUpp":
            return part("e") + (_scripts(part("lim"), "") if kind == "limLow" else _scripts("", part("lim")))
        case "nary":
            return sign("∫") + _scripts(part("sub"), part("sup")) + " " + part("e")
        case "rad":
            degree = part("deg")
            return "\\sqrt" + (f"[{degree}]" if degree else "") + f"{{{part('e')}}}"
        case "func":
            return f"{part('fName')} {part('e')}"
        case "d":
            opened, closed = (sign(usual, name) for name, usual in (("begChr", "("), ("endChr", ")")))
            inner = sign("|", "sepChr").join(all_of("e"))
            return _BRACES.get(opened, opened) + inner + _BRACES.get(closed, closed)
        case "m":
            return _stack([" & ".join(map(read, row.iterfind(f"{M}e"))) for row in node.iterfind(f"{M}mr")])
        case "eqArr":
            return _stack(all_of("e"))
        case "acc":
            over = sign("\u0302")
            return f"\\{_ACCENTS[over]}{{{part('e')}}}" if over in _ACCENTS else f"\\overset{{{over}}}{{{part('e')}}}"
        case "bar":
            return ("\\overline" if _setting(node, "pos", "bot") == "top" else "\\underline") + f"{{{part('e')}}}"
        case "groupChr":
            return ("\\overset" if _setting(node, "pos", "bot") == "top" else "\\underset") + f"{{{sign('⏟')}}}{{{part('e')}}}"
        case "phant" if _setting(node, "show", "1") in _OFF:
            return ""                                              # it only takes up room on the page
    return None
