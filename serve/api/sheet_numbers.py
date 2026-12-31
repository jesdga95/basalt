"""The numbers of an Excel sheet as a reader of the sheet sees them: a sheet stores a date, a time and a percentage as a plain
number, and only the style of its cell tells which it is."""
from __future__ import annotations

import math
import operator
import re
from datetime import date, timedelta

_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

# The number formats a workbook names by an id alone: % shows a percentage, d a date, t a time, e a time that runs past 24 hours, and
# a dot parts of a second. The ids from 27 on are East Asian; those marked dt show a date in one language and a time in another.
_NAMED_FORMATS = {str(i): shows for shows, ids in (
    ("d", (14, 15, 16, 17, 27, 28, 29, 30, 31, 36, 50, 51, 54, 57, 58)), ("t", (18, 19, 20, 21, 32, 33, 45)), ("t.", (47,)),
    ("e", (46,)), ("dt", (22, 34, 35, 52, 53, 55, 56)), ("%", (9, 10))) for i in ids}
_TESTS = {"=": operator.eq, "<>": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _shows(code: str) -> list[tuple]:
    """What a number format's code shows numbers as: for each of its sections a test, the test's limit and letters of _NAMED_FORMATS,
    "" for a number. The first section whose test a number passes shows it. [] where all stay numbers."""
    def letters(section: str) -> str:
        parts = "." * bool(re.search(r"s\]?\.0", section))
        if re.search(r"\[(h+|m+|s+)\]", section):
            return "e" + parts
        section = re.sub(r"\[[^][]*\]", "", section)                   # a colour, a condition, a currency, a language
        if "%" in section:
            return "%"
        clock = bool(re.search(r"[hs]|am/pm", section))                # an m beside a clock's letters is a minute
        return "d" * bool(re.search(r"[yd]|mmm|aaa" if clock else r"[ydm]|aaa", section)) + "t" * clock + parts

    code = re.sub(r'"[^"]*"|[\\_*].', "", code).lower()                # without literal text
    sections = [s for s in code.split(";")[:3] if "@" not in s]        # without the one for text
    own = [re.search(r"\[(<=|>=|<>|[<>=])(-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\]", s) for s in sections]
    last = len(sections) - 1                                           # it takes what the others leave: they are for > 0 and < 0
    usual = [(">=" if last == 1 and not own[1] else ">", 0), ("<", 0)][:last] + [(">=", "-inf")]
    tests = [test.groups() if test else default for test, default in zip(own, usual)]
    found = [(_TESTS[sign], float(limit), letters(s)) for (sign, limit), s in zip(tests, sections)]
    return found if any(shows for *_, shows in found) else []


def _digits(number: str) -> str:
    """A number without what only its storing adds: 0.415 is stored as 0.41499999999999998, 0.001 as 1E-3 and, by some programs, 120
    as 120.0. A whole one keeps all its digits, as it may be an id: 2026123100000001 for 2.026123100000001E15."""
    number = number.removesuffix(".0")
    if not ("E" in number or "e" in number or len(number) > 16 and "." in number) or not re.fullmatch(r"-?\d*\.?\d+([Ee][+-]?\d\d?)?", number):
        return number
    value = float(number)
    return f"{value:.0f}" if value.is_integer() and abs(value) < 1e17 else f"{value:.15G}"


def cell_numbers(workbook, styles):
    """A function of a cell's style and number: a date as 2026-12-31, a time as 14:30, both as 2026-12-31 14:30, a percentage as
    41.5%, any other number by its _digits. A sheet stores all of them as a number, a date as days, and only the cell's style tells
    which it is."""
    formats, shown = {k: [(operator.ge, -math.inf, shows)] for k, shows in _NAMED_FORMATS.items()}, {}
    if styles is not None:
        # not those of a table's or a condition's formats, whose ids are their own
        formats.update((f.get("numFmtId"), _shows(f.get("formatCode") or "")) for f in styles.iterfind(f"{_S}numFmts/{_S}numFmt"))
        cells = styles.find(f"{_S}cellXfs")
        shown = {str(k): formats.get(xf.get("numFmtId")) for k, xf in enumerate(cells if cells is not None else ())}
    settings = workbook.find(f"{_S}workbookPr")
    from_1904 = settings is not None and settings.get("date1904") in ("1", "true")

    def write(style: str, number: str) -> str:
        sections = shown.get(style)
        if not sections:
            return _digits(number)
        try:
            value = float(number)
            shows = next((shows for test, limit, shows in sections if test(value, limit)), "")
            if shows == "%" and math.isfinite(value * 100):
                return f"{value * 100:.15G}%"
            if shows in ("", "%"):
                return _digits(number)
            unit = 1000 if "." in shows else 1
            seconds, rest = divmod(round(value * 86400 * unit), unit)
        except (ValueError, OverflowError):                            # no number after all
            return number
        days, seconds = divmod(seconds, 86400)
        if days < 0:
            return _digits(number)
        hours, minutes = seconds // 3600 + (24 * days if "e" in shows else 0), seconds // 60 % 60
        clock = f"{hours:02}:{minutes:02}" + (f":{seconds % 60:02}" if seconds % 60 or rest else "")
        clock += f".{rest:03}".rstrip("0") if rest else ""
        days += 1462 if from_1904 else 0
        if "d" not in shows or (days == 0 and "t" in shows):
            return clock
        if not 0 < days <= 2958465:                                    # from 1900 to 9999
            return _digits(number)
        day = date(1899, 12, 31) + timedelta(days - (days > 59))       # a sheet counts a 29 February 1900
        return f"{day} {clock}" if "t" in shows and (seconds or rest) else str(day)
    return write
