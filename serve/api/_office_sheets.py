"""Spreadsheet (.xlsx) cell, date and number formatting helpers for serve.api.documents."""

from datetime import date, datetime, timedelta
import math
import operator
import re

_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _column(ref: str | None) -> int:
    """The column a cell reference names, counted from 0 ("C7" is 2); -1 when it names none a sheet has."""
    m = re.match(r"([A-Z]{1,3})[0-9]", ref or "")
    n = 0
    for letter in m.group(1) if m else "":
        n = n * 26 + ord(letter) - 64
    return n - 1 if n <= 16384 else -1


# The number formats a workbook names by an id alone: % shows a percentage, d a date, t a time, e a time that runs past 24 hours, and
# a dot parts of a second. The ids from 27 on are East Asian; those marked dt show a date in one language and a time in another.
_NAMED_FORMATS = {str(i): shows for shows, ids in (
    ("d", (14, 15, 16, 17, 27, 28, 29, 30, 31, 36, 50, 51, 54, 57, 58)), ("t", (18, 19, 20, 21, 32, 33, 45)), ("t.", (47,)),
    ("e", (46,)), ("dt", (22, 34, 35, 52, 53, 55, 56)), ("%", (9, 10))) for i in ids}


_TESTS = {"=": operator.eq, "<>": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _shows(code: str) -> list[tuple]:
    """What a number format's code shows numbers as: for each of its sections a test, the test's limit and letters of _NAMED_FORMATS,
    "" for a number. A comma behind the % is a comma behind the format's digits: the percentage is shown in thousands. The first
    section whose test a number passes shows it. [] where all stay numbers."""
    def letters(section: str) -> str:
        parts = "." * bool(re.search(r"s\]?\.0", section))
        if re.search(r"\[(h+|m+|s+)\]", section):
            return "e" + parts
        section = re.sub(r"\[[^][]*\]", "", section)                   # a colour, a condition, a currency, a language
        if "%" in section:
            behind = re.search(r"[0#?](,+)(?![0#?,])", section)        # 0,% and not #,##0%, whose comma groups the digits
            return "%" + (behind[1] if behind else "")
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


def _days(moment: str, start: datetime, leap_1900: bool) -> float:
    """The number a sheet that counts its days from `start` has for a moment its cell writes out: 2026-12-31T14:30:00, its date or its
    time alone, or PT36H0M0S for a time past 24 hours. `leap_1900`: the sheet has a 29 February 1900, so the days of that year before
    it count one less."""
    length = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?", moment)
    if length:
        hours, minutes, seconds = (float(n or 0) for n in length.groups())
        at = datetime(1899, 12, 30) + timedelta(hours=hours, minutes=minutes, seconds=seconds)      # from this day in every sheet
    else:
        dated = moment[4:5] == "-"                                     # a minus further on is a time's offset: 14:30:00-05:00
        at = datetime.fromisoformat(moment if dated else f"{start.date()}T{moment}").replace(tzinfo=None)
        if leap_1900 and dated and datetime(1900, 1, 1) <= at < datetime(1900, 3, 1):
            at -= timedelta(1)
    return (at - start) / timedelta(days=1)


def _digits(number: str) -> str:
    """A number without what only its storing adds: 0.415 is stored as 0.41499999999999998, 0.001 as 1E-3 and, by some programs, 120
    as 120.0. A whole one keeps all its digits, as it may be an id: 2026123100000001 for 2.026123100000001E15."""
    number = number.removesuffix(".0")
    if not ("E" in number or "e" in number or len(number) > 16 and "." in number) or not re.fullmatch(r"-?\d*\.?\d+([Ee][+-]?\d\d?)?", number):
        return number
    value = float(number)
    return f"{value:.0f}" if value.is_integer() and abs(value) < 1e17 else f"{value:.15G}"


def _numbers(workbook, styles):
    """A function of a cell's style and number: a date as 2026-12-31, a time as 14:30, both as 2026-12-31 14:30, a percentage as
    41.5%, any other number by its _digits. A sheet stores all of them as a number, a date as days, and only the cell's style tells
    which it is. `written` says that the cell has the moment itself."""
    formats, shown = {k: [(operator.ge, -math.inf, shows)] for k, shows in _NAMED_FORMATS.items()}, {}
    if styles is not None:
        # not those of a table's or a condition's formats, whose ids are their own
        formats.update((f.get("numFmtId"), _shows(f.get("formatCode") or "")) for f in styles.iterfind(f"{_S}numFmts/{_S}numFmt"))
        cells = styles.find(f"{_S}cellXfs")
        shown = {str(k): formats.get(xf.get("numFmtId")) for k, xf in enumerate(cells if cells is not None else ())}
    settings = workbook.find(f"{_S}workbookPr")
    settings = settings.attrib if settings is not None else {}
    from_1904, start = settings.get("date1904") in ("1", "true"), datetime(1899, 12, 30)
    if from_1904:
        start = datetime(1904, 1, 1)
    leap_1900 = settings.get("dateCompatibility") not in ("0", "false")

    def write(style: str, number: str, written: bool = False) -> str:
        sections, plain = shown.get(style), number if written else _digits(number)
        if not sections:
            return plain
        try:
            value = _days(number, start, leap_1900) if written else float(number)
            shows = next((shows for test, limit, shows in sections if test(value, limit)), "")
            if shows[:1] == "%" and not written and math.isfinite(value * 100):
                return f"{value * 100 / 1000 ** shows.count(','):.15G}%"
            if shows[:1] in ("", "%"):
                return plain
            unit = 1000 if "." in shows else 1
            seconds, rest = divmod(round(value * 86400 * unit), unit)
        except (ValueError, OverflowError):                            # no number after all
            return number
        days, seconds = divmod(seconds, 86400)
        if days < 0:
            return plain
        hours, minutes = seconds // 3600 + (24 * days if "e" in shows else 0), seconds // 60 % 60
        clock = f"{hours:02}:{minutes:02}" + (f":{seconds % 60:02}" if seconds % 60 or rest else "")
        clock += f".{rest:03}".rstrip("0") if rest else ""
        days += 1462 if from_1904 else 0
        if "d" not in shows or (days == 0 and "t" in shows):
            return clock
        if not 0 < days <= 2958465:                                    # from 1900 to 9999
            return plain
        day = date(1899, 12, 31) + timedelta(days - (days > 59))       # a sheet counts a 29 February 1900
        return f"{day} {clock}" if "t" in shows and (seconds or rest) else str(day)
    return write


def _sheet(root, shared: list[str], numbers, room: list[int], max_office_bytes: int, text_of_node) -> str:
    """A sheet's rows as text, each value in its column: a sheet stores no blank cell, so a value is put where its cell
    says, with empty places before it and none after the row's last one. `numbers` writes a number as its
    cell's style tells. `room[0]` is the characters of cell text still allowed in the whole file: a cell that names a shared
    string is as long as the string, so the size of the file does not bound it."""
    rows = []
    for row in root.iter(f"{_S}row"):
        cells, at = [], -1
        for c in row.iter(f"{_S}c"):
            at = max(at + 1, _column(c.get("r")))
            kind, v = c.get("t"), c.find(f"{_S}v")
            if kind == "s" and v is not None and (v.text or "").isdigit() and int(v.text) < len(shared):
                cell = shared[int(v.text)]
            elif kind == "inlineStr":
                cell = text_of_node(c, f"{_S}t")
            elif kind == "b" and v is not None:
                cell = "TRUE" if v.text == "1" else "FALSE"
            else:
                cell = (v.text or "") if v is not None else ""
                if kind in (None, "n", "d"):
                    cell = numbers(c.get("s", "0"), cell, kind == "d")
            if not cell:
                continue
            blank = at - len(cells)
            room[0] -= len(cell) + 3 * (blank + 1)
            if room[0] < 0:
                raise ValueError(f"the text of an Office file is larger than {max_office_bytes >> 20} MiB")
            cells += [""] * blank + [cell]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)
