"""The text of SmartArt. A slide or a part of Word only links to a diagram; its words are in the diagram's data part. They are put
where the link stands as ordinary paragraphs, which the readers of the two formats then read as any others."""
from __future__ import annotations

from xml.etree import ElementTree

from serve.api.symbol_fonts import signs

_D = "{http://schemas.openxmlformats.org/drawingml/2006/diagram}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_LEVELS = 8                # the deepest level that is shown: a chain of thousands would be quadratic in spaces


def add_diagrams(tree, path: str, part, resolve):
    """`tree`, the XML of the part at `path`, with each diagram's paragraphs where its link stands. A diagram that cannot be read
    is left out. `resolve` makes a path of a link's target."""
    nodes = list(tree.iter(f"{_D}relIds"))
    if not nodes:
        return tree
    folder, _, file = path.rpartition("/")
    try:
        links = {r.get("Id"): r.get("Target", "") for r in part(f"{folder}/_rels/{file}.rels")
                 if (r.get("TargetMode") or "").lower() != "external"}
    except Exception:  # noqa: BLE001  missing, damaged or past a limit
        return tree
    ns = _W if tree.tag.startswith(_W) else _A
    for node in nodes:
        try:
            lines = _lines(part(resolve(f"{folder}/", links[node.get(f"{_R}dm")])))
        except Exception:  # noqa: BLE001
            continue
        for level, text in lines:
            paragraph = ElementTree.SubElement(node, f"{ns}p")
            run = ElementTree.SubElement(paragraph, f"{ns}r")
            for k, piece in enumerate(("  " * min(level, _LEVELS) + text).split("\n")):
                if k:
                    ElementTree.SubElement(run, f"{ns}br")
                ElementTree.SubElement(run, f"{ns}t").text = piece
    return tree


def _lines(data) -> list[tuple[int, str]]:
    """(level, paragraph) of a diagram's data: the points as their parOf connections order them, with the text of a connection's
    line before the point it leads to and that of the step to the next one after it. Text that no connection reaches follows."""
    every = [p for p in data.iterfind(f"{_D}ptLst/{_D}pt") if p.get("type") != "pres"]
    points: dict = {}
    for p in every:
        points.setdefault(p.get("modelId"), p)                   # a second point with an id follows at the end
    children: dict = {}
    for link in data.iterfind(f"{_D}cxnLst/{_D}cxn"):
        if link.get("type", "parOf") == "parOf":
            order = link.get("srcOrd", "")
            children.setdefault(link.get("srcId"), []).append((int(order) if order.isdigit() else 0, link))
    found, seen = [], set()
    pending = [(p.get("modelId"), -1, True) for p in every if p.get("type") == "doc"][::-1]
    while pending:
        key, level, walk = pending.pop()
        point = points.get(key)
        if point is None or point in seen:
            continue
        seen.add(point)
        found += [(max(level, 0), text) for text in _paragraphs(point)]
        if walk:
            below = []
            for _, link in sorted(children.get(key, ()), key=lambda c: c[0]):
                below += [(link.get("parTransId"), level + 1, False), (link.get("destId"), level + 1, True),
                          (link.get("sibTransId"), level + 1, False)]
            pending += below[::-1]
    return found + [(0, text) for p in every if p not in seen for text in _paragraphs(p)]


def _paragraphs(point):
    for paragraph in point.iterfind(f"{_D}t/{_A}p"):
        text = "".join(_pieces(paragraph))
        if text.strip():
            yield text


def _pieces(node):
    """The text of a paragraph, its line breaks, and its signs of symbol fonts as PowerPoint takes them."""
    for child in node:
        if child.tag == f"{_A}br":
            yield "\n"
        elif child.tag in (f"{_A}r", f"{_A}fld"):
            latin, sym = (font.get("typeface") if (font := child.find(f"{_A}rPr/{_A}{kind}")) is not None else None
                          for kind in ("latin", "sym"))
            yield signs(child.findtext(f"{_A}t") or "", latin, latin, sym or latin)
        elif child.tag == f"{_MC}AlternateContent":              # one of the forms: the first that has text
            yield from next((text for form in child if (text := list(_pieces(form)))), ())
        else:
            yield from _pieces(child)
