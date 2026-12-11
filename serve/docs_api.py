"""The docs/ tree as read-only API for the console chat's tools: a section index, a search over it and a page or
section read. The directory is ROOT/docs, where a release archive puts it beside serve/; docs/community, docs/img and
docs/assets are web-only and never listed.

Search is forgiving: filler words are dropped, a word matches its plural and -ing/-ed forms, and a section needs only one
of the words. Sections that match more of the words rank first, then by BM25: a word found in most sections ("basalt")
weighs little, a rare one a lot, a heading or file-name hit counts extra, and changelog history ranks under current pages."""
import math
import re
import threading
from pathlib import Path

from serve import ROOT

DOCS = ROOT / "docs"
SKIP = {"community", "img", "assets"}
TOP = 5                                   # sections a search returns
SNIPPET = 300                             # characters of each
READ_CAP = 16000                          # characters of one read
HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
FENCE = re.compile(r"^[ \t]*(```|~~~)")
STOP = frozenset("a an and are as at be can could do does for from how i in is it me my of on or should the this to "
                 "what whats when where which who why will with you your about tell explain".split())


def query_terms(query: str) -> list[str]:
    """The words of a query, lower-cased and stemmed, filler words dropped (all of them kept if nothing else is left). A
    flag like gpu-mode stays one word."""
    words = [w for w in re.split(r"[^\w-]+", (query or "").lower()) if w.strip("-")]
    kept = [w for w in words if w not in STOP] or words
    return list(dict.fromkeys(_stem(w) for w in kept))


def _stem(w: str) -> str:
    for suf in ("ing", "ies", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


class DocsError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _files(base: Path) -> list[Path]:
    out = []
    for p in sorted(base.rglob("*.md")):
        rel = p.relative_to(base).parts
        if rel[0] in SKIP and len(rel) > 1 or not p.is_file():
            continue
        out.append(p)
    return out


def split_sections(text: str) -> list[dict]:
    """Every heading's section as {level, heading, body, start, end}: the body runs to the next heading of any level, `start`
    to `end` (lines) to the next of the same or a higher one. Text before the first heading is level 0. Headings inside
    fenced code are not headings."""
    lines = text.replace("\r\n", "\n").split("\n")
    marks, fence = [(0, 0, "")], None
    for i, line in enumerate(lines):
        f = FENCE.match(line)
        if f:
            fence = None if fence == f.group(1) else fence or f.group(1)
            continue
        m = None if fence else HEADING.match(line)
        if m:
            marks.append((i, len(m.group(1)), m.group(2).strip()))
    out = []
    for n, (i, level, heading) in enumerate(marks):
        nxt = marks[n + 1][0] if n + 1 < len(marks) else len(lines)
        end = next((j for j, lv, _ in marks[n + 1:] if lv <= level), len(lines)) if level else nxt
        out.append({"level": level, "heading": heading, "body": "\n".join(lines[i + (1 if level else 0):nxt]).strip(),
                    "start": i, "end": end})
    return [s for s in out if s["level"] or s["body"]]


class DocsIndex:
    def __init__(self, base: Path | None = None):
        self.base = DOCS if base is None else base
        self.lock = threading.Lock()
        self.stamp: tuple | None = None
        self.sections: list[dict] = []

    def available(self) -> bool:
        return self.base.is_dir()

    def _load(self) -> list[dict]:
        if not self.available():
            raise DocsError(503, "docs not found")
        files = _files(self.base)
        stamp = tuple((str(p), p.stat().st_mtime_ns) for p in files)
        with self.lock:
            if stamp != self.stamp:
                sections = []
                for p in files:
                    rel = p.relative_to(self.base).as_posix()
                    title = p.stem
                    for s in split_sections(p.read_text("utf-8", errors="replace")):
                        if s["level"] == 1 and title == p.stem:
                            title = s["heading"]
                        heading = s["heading"] or title
                        sections.append({"path": rel, "heading": heading, "body": s["body"],
                                         "hay": heading.lower(), "text": s["body"].lower(), "file": rel.lower(),
                                         "words": len(s["body"].split()) + 1})
                self.sections, self.stamp = sections, stamp
            return self.sections

    def search(self, query: str) -> list[dict]:
        terms = query_terms(query)
        if not terms:
            raise DocsError(400, "q is empty: give words to search for")
        sections = self._load()
        n = len(sections)
        avg = sum(s["words"] for s in sections) / max(n, 1)
        pats = {t: re.compile(r"(?<![\w-])" + re.escape(t)) for t in terms}      # a word matches where a word starts
        idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5))
               for t in terms for df in [sum(bool(pats[t].search(s["hay"]) or pats[t].search(s["text"])
                                                  or pats[t].search(s["file"])) for s in sections)]}
        scored = []
        for s in sections:
            score, hits = 0.0, 0
            for t in terms:
                p = pats[t]
                tf = len(p.findall(s["text"])) + 6 * bool(p.search(s["hay"])) + 3 * bool(p.search(s["file"]))
                if not tf:
                    continue
                hits += 1
                score += idf[t] * tf * 2.2 / (tf + 1.2 * (0.7 + 0.3 * s["words"] / avg))
            if s["path"].startswith("changelog/"):
                score *= 0.5                                                  # history ranks under the current pages
            if hits:
                scored.append((-hits, -score, s["path"], s["heading"], s))
        scored.sort(key=lambda x: x[:4])
        return [{"path": s["path"], "heading": s["heading"], "snippet": _snippet(s["body"], terms)}
                for *_, s in scored[:TOP]]

    def read(self, path: str, section: str | None = None) -> dict:
        if not self.available():
            raise DocsError(503, "docs not found")
        base = self.base.resolve()
        if not path or "\x00" in path or not path.endswith(".md"):
            raise DocsError(400, "path must be a .md file under docs/")
        target = (base / path).resolve()
        if not target.is_relative_to(base) or not target.is_file() or target.relative_to(base).parts[0] in SKIP:
            raise DocsError(400, "path must be a .md file under docs/")
        text = target.read_text("utf-8", errors="replace").replace("\r\n", "\n")
        rel = target.relative_to(base).as_posix()
        if section:
            lines = text.split("\n")
            want = section.strip().lstrip("#").strip().lower()
            heads = [s for s in split_sections(text) if s["level"]]
            hit = next((s for s in heads if s["heading"].lower() == want), None)
            if hit is None:
                names = "; ".join(s["heading"] for s in heads[:40])
                raise DocsError(404, f"no section {section!r} in {rel}; its headings: {names}")
            text = "\n".join(lines[hit["start"]:hit["end"]]).strip()
        truncated = len(text) > READ_CAP
        if truncated:
            text = text[:READ_CAP] + f"\n\n[truncated at {READ_CAP} characters; ask for a section to read the rest]"
        return {"path": rel, "section": section or None, "content": text, "truncated": truncated}


def _snippet(body: str, terms: list[str]) -> str:
    flat = re.sub(r"\s+", " ", body).strip()
    low = flat.lower()
    at = min((i for i in (low.find(t) for t in terms) if i >= 0), default=0)
    start = max(0, at - SNIPPET // 3)
    if start:
        start = flat.rfind(" ", 0, start) + 1
    cut = flat[start:start + SNIPPET]
    return ("..." if start else "") + cut + ("..." if start + SNIPPET < len(flat) else "")


INDEX = DocsIndex()
