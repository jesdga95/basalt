#!/usr/bin/env python3
"""Fails when files that are compiled together (cmake/batches.cmake) could change each other's meaning.

    cmake --preset release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    python3 tools/check_batches.py build

A name of an unnamed namespace, or a static function, belongs to one file. In a batch every later file sees it too. Two
definitions of one name are a compile error; what the compiler does not report is a call that finds a better overload in a
neighbour. So a name that a file keeps to itself must not be defined for itself by another file of its batch, nor be a
name that another file of the batch calls or uses without defining it. Rename it, or move it to a header both include.
"""
import json
import re
import sys
from pathlib import Path

BLANK = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)+\'|^[ \t]*#(?:[^\n\\]|\\.|\\\n)*', re.S | re.M)
KEYWORDS = {"if", "for", "while", "switch", "return", "catch", "sizeof", "alignas", "decltype", "noexcept", "defined",
            "static_assert", "operator", "else", "do", "new", "delete", "throw", "case", "const", "constexpr", "auto"}


def code(path):
    """The file without comments, strings and preprocessor lines, the same length and lines."""
    return BLANK.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), path.read_text(encoding="utf-8"))


def closing(text, at):
    depth = 0
    for i in range(at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return i
    return len(text)


def declared(statement):
    """The name a namespace-scope statement (up to its `{` or `;`) declares; None for a member defined outside its class,
    and for a namespace's alias and a using line, which may be repeated and must then agree."""
    if re.match(r"\s*(?:using\s+)?namespace\b|\s*using\s+[\w:]+\s*$", statement):
        return None
    head = re.sub(r"\btemplate\s*<[^<>]*(?:<[^<>]*>[^<>]*)*>", " ", statement)
    m = re.search(r"\b(?:struct|class|union|enum(?:\s+class)?)\s+(\w+)", head) or re.search(r"\busing\s+(\w+)\s*=", head)
    if m:
        return m.group(1)
    m = re.search(r"(::\s*~?)?\b(\w+)\s*\(", head)
    if m and m.group(2) not in KEYWORDS:
        return None if m.group(1) else m.group(2)
    m = re.search(r"(\w+)\s*(?:\[[^\]]*\]\s*)*$", head.split("=")[0].rstrip(" {"))
    return m.group(1) if m and m.group(1) not in KEYWORDS else None


def statements(text, start, end):
    """The namespace-scope statements of text[start:end], bodies left out."""
    i = begin = start
    while i < end:
        if text[i] == "{":
            head = text[begin:i]
            close = closing(text, i)
            if re.search(r"\bnamespace\b[^;{}]*$", head):
                yield from statements(text, i + 1, close)
            else:
                yield head
            i = begin = close + 1
            continue
        if text[i] == ";":
            yield text[begin:i]
            begin = i + 1
        i += 1


def names(text):
    """(the names the file keeps to itself, every name it declares outside classes and functions)"""
    private, every = set(), {declared(s) for s in statements(text, 0, len(text))}
    for m in re.finditer(r"\bnamespace\s*\{", text):
        private.update(declared(s) for s in statements(text, m.end(), closing(text, m.end() - 1)))
    for s in statements(text, 0, len(text)):
        constant = re.match(r"\s*(?:constexpr|const)\b", s) and "(" not in s.split("=")[0]   # internal as well
        if constant or re.match(r"\s*(?:template\s*<.*>\s*)?static\b", s, re.S):
            private.add(declared(s))
    return private - {None}, every - {None}


def batches(build):
    for entry in json.loads((Path(build) / "compile_commands.json").read_text(encoding="utf-8")):
        unit = Path(entry["file"])
        if "Unity" in unit.parts:
            yield unit, [Path(p) for p in re.findall(r'#include "([^"]+)"', unit.read_text(encoding="utf-8"))]


def used_unqualified(text, name):
    """Whether `name` is used in a way that looks it up in the enclosing namespaces."""
    return re.search(rf"(?<![\w.:~])(?<!->){name}\b(?!\s*:(?!:))", text)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bad = count = 0
    for unit, files in batches(sys.argv[1]):
        count += 1
        texts = {f: code(f) for f in files}
        private, every = {}, {}
        for f, t in texts.items():
            private[f], every[f] = names(t)
        for f in files:
            for name in sorted(private[f]):
                for other in files:
                    if other == f:
                        continue
                    if name in every[other]:
                        if name in private[other] and files.index(other) < files.index(f):
                            continue   # said already, the other way round
                        if all(re.search(rf"\busing\s+{name}\s*=", texts[x]) for x in (f, other)):
                            continue   # the same alias, or an error
                        what = "both define it"
                    elif files.index(other) > files.index(f) and used_unqualified(texts[other], name):
                        what = f"{other.name} uses the name and does not define it"
                    else:
                        continue
                    print(f"{unit.parent.parent.name[:-4]}: `{name}` of {f.name} and {other.name}: {what}", file=sys.stderr)
                    bad += 1
    print(f"batches: {count} checked, {bad} name(s) to change")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
