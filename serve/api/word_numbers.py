"""The numbers and bullets that Word shows in front of paragraphs ("3.2", "(a)", "Article 5"). A .docx does not hold them as
text. It holds the list and the level of a paragraph, and how each level counts and writes (ECMA-376 part 1, 17.9). Where
Word counts otherwise than the standard says, Word is followed: a "see 3.2" in the text means the number on its pages."""
from __future__ import annotations

import re
import typing
from xml.etree import ElementTree

from serve.api.symbol_fonts import signs
from serve.api.word_math import M as _M

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
# No words of the paragraph: its settings, a text box again for old readers, what a change took away, a pronunciation.
_APART = (f"{_W}pPr", f"{_W}txbxContent", f"{_MC}Fallback", f"{_W}del", f"{_W}moveFrom", f"{_W}rt")
_LONGEST = 100          # characters in a number. Word stops at 31, and a file could repeat a long one in every paragraph
_HIGHEST = 32767        # Word counts no further
_ROOM = 1 << 23         # characters of numbers in a file: an empty paragraph is six bytes, and its number could be a hundred

_LATIN, _RUSSIAN = "abcdefghijklmnopqrstuvwxyz", "абвгдежзиклмнопрстуфхцчшщыэюя"
_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
# Formats with a sign for each number, and how they go on after the last one: with 30 each sign comes twice, then three times
# and so on (z, aa, bb) up to 30 times, with 1 the first sign comes again, and with 0 figures follow.
_SIGNS = {
    "lowerLetter": (_LATIN, 30), "upperLetter": (_LATIN.upper(), 30), "chicago": ("*†‡§", 30),
    "russianLower": (_RUSSIAN, 30), "russianUpper": (_RUSSIAN.upper(), 30),
    "thaiLetters": ("กขคงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ", 30),
    "arabicAlpha": ("أبتثجحخدذرزسشصضطظعغفقكلمنهوي", 14), "arabicAbjad": ("أبجدهوزحطيكلمنسعفصقرشتثخذضظغ", 14),
    "ganada": ("가나다라마바사아자차카타파하", 1), "chosung": ("ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ", 1),
    "aiueo": ("ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜｦﾝ", 1),
    "aiueoFullWidth": ("アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン", 1),
    "iroha": ("ｲﾛﾊﾆﾎﾍﾄﾁﾘﾇﾙｦﾜｶﾖﾀﾚｿﾂﾈﾅﾗﾑｳヰﾉｵｸﾔﾏｹﾌｺｴﾃｱｻｷﾕﾒﾐｼヱﾋﾓｾｽﾝ", 1),
    "irohaFullWidth": ("イロハニホヘトチリヌルヲワカヨタレソツネナラムウヰノオクヤマケフコエテアサキユメミシヱヒモセスン", 1),
    "decimalEnclosedCircle": (_CIRCLED, 0), "decimalEnclosedCircleChinese": (_CIRCLED[:10], 0),
    "decimalEnclosedParen": ("⑴⑵⑶⑷⑸⑹⑺⑻⑼⑽⑾⑿⒀⒁⒂⒃⒄⒅⒆⒇", 0),
    "decimalEnclosedFullstop": ("⒈⒉⒊⒋⒌⒍⒎⒏⒐⒑⒒⒓⒔⒕⒖⒗⒘⒙⒚⒛", 0),
    "ideographEnclosedCircle": ("㈠㈡㈢㈣㈤㈥㈦㈧㈨㈩", 0),
    "ideographTraditional": ("甲乙丙丁戊己庚辛壬癸", 0), "ideographZodiac": ("子丑寅卯辰巳午未申酉戌亥", 0)}
# Formats that write figures in other digits.
_DIGITS = {
    "decimalFullWidth": "０１２３４５６７８９", "decimalFullWidth2": "０１２３４５６７８９",
    "koreanDigital": "영일이삼사오육칠팔구", "koreanDigital2": "零一二三四五六七八九",
    "ideographDigital": "〇一二三四五六七八九", "japaneseDigitalTenThousand": "〇一二三四五六七八九",
    "taiwaneseDigital": "○一二三四五六七八九", "chineseCounting": "○一二三四五六七八九", "taiwaneseCounting": "○一二三四五六七八九",
    "thaiNumbers": "๐๑๒๓๔๕๖๗๘๙", "hindiNumbers": "०१२३४५६७८९"}
# Formats that say the units: the digits from 1, the units from ten, what stands for the zeros between two digits, and the
# highest unit that goes without its 1, at the head of a number and further on.
_COUNTED = {
    "koreanCounting": ("일이삼사오육칠팔구", "십백천만", "", 4, 2),
    "japaneseCounting": ("一二三四五六七八九", "十百千万", "", 3, 2), "japaneseLegal": ("壱弐参四伍六七八九", "拾百阡萬", "", 0, 0),
    "ideographLegalTraditional": ("壹貳參肆伍陸柒捌玖", "拾佰仟萬", "零", 0, 0),
    "chineseLegalSimplified": ("壹贰叁肆伍陆柒捌玖", "拾佰仟萬", "零", 0, 0),
    "chineseCountingThousand": ("一二三四五六七八九", "十百千万", "〇", 1, 0),
    "taiwaneseCountingThousand": ("一二三四五六七八九", "十百千萬", "零", 1, 0)}
_KOREAN_ONES = " 하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉".split(" ")
_KOREAN_TENS = " 열 스물 서른 마흔 쉰 예순 일흔 여든 아흔".split(" ")
_HEBREW = ["", *"אבגדהוזחט"], ["", *"יכלמנסעפצ"], ["", *"קרש"]
_ROMAN = {"m": 1000, "cm": 900, "d": 500, "cd": 400, "c": 100, "xc": 90, "l": 50, "xl": 40, "x": 10, "ix": 9, "v": 5,
          "iv": 4, "i": 1}
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen").split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINALS = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
             "twelve": "twelfth"}
_ENGLISH = ("ordinal", "cardinalText", "ordinalText")       # formats in the language of the text
_SYMBOL_FONTS = ("Symbol", "Webdings", "Wingdings 2", "Wingdings 3")
_WINGDINGS = set("lnoqruv\xa7\xa8\xd8\xe0\xe8\xf0\xfb\xfc\xfd\xfe")   # its letters that lists use
_TICKS = "✗✓☒☑"


def _words(n: int) -> str:
    for size, name in ((1000, "thousand"), (100, "hundred")):
        if n >= size:
            return f"{_words(n // size)} {name}" + (f" {_words(n % size)}" if n % size else "")
    return _ONES[n] if n < 20 else _TENS[n // 10 - 2] + (f"-{_ONES[n % 10]}" if n % 10 else "")


def _counted(n: int, digits: str, units: str, zeros: str, at_head: int, later: int) -> str:
    out, skipped, figures = "", False, str(n)
    for place, figure in zip(range(len(figures) - 1, -1, -1), figures, strict=True):
        if figure != "0":
            out += zeros if skipped else ""
            out += "" if figure == "1" and 0 < place <= (later if out else at_head) else digits[int(figure) - 1]
            out += units[place - 1] if place else ""
        skipped = figure == "0"
    return out


def written(n: int, form: str) -> str:
    """`n` as the number format `form` (ST_NumberFormat) writes it, or in figures if it cannot or is not known here."""
    figures = str(n)
    if form == "none":
        return ""
    if not 0 < n <= _HIGHEST:       # nought has no letter and no Roman numeral
        unsigned = form in ("lowerRoman", "upperRoman", "hebrew1") or _SIGNS.get(form, ("", 0))[1] > 1
        return "" if n == 0 and unsigned else figures
    if form == "decimalZero":
        return figures.zfill(2)
    if form in _SIGNS:
        signs, times = _SIGNS[form]
        over, at = divmod(n - 1, len(signs))
        return signs[at] * (over % times + 1) if times else figures if over else signs[at]
    if form in ("lowerRoman", "upperRoman"):
        out = ""
        for sign, value in _ROMAN.items():
            out += sign * (n // value)
            n %= value
        return out if form == "lowerRoman" else out.upper()
    if form == "koreanLegal":
        return _KOREAN_TENS[n // 10] + _KOREAN_ONES[n % 10] if n < 100 else written(n, "koreanCounting")
    if form in ("chineseCounting", "taiwaneseCounting") and n < 100:
        form = "chineseCountingThousand"
    if form in _COUNTED:
        return _counted(n, *_COUNTED[form])
    if form in _DIGITS:
        return "".join(_DIGITS[form][int(figure)] for figure in figures)
    if form == "ordinal":
        return figures + ("th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))
    if form == "cardinalText":
        return _words(n).capitalize()
    if form == "ordinalText":
        head, last = re.fullmatch(r"(.*[ -]|)(\w+)", _words(n)).groups()
        last = _ORDINALS.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
        return (head + last).capitalize()
    if form == "hebrew1":
        ones, tens, hundreds = _HEBREW
        n = (n - 1) % 392 + 1
        # 10 and 5 would spell a name of God, so 15 is 9 and 6, and 16 is 9 and 7.
        below = {15: "טו", 16: "טז"}.get(n % 100) or tens[n % 100 // 10] + ones[n % 10]
        return hundreds[n // 100] + below
    if form == "hex":
        return f"{n:X}"
    return f"- {n} -" if form == "numberInDash" else figures


def _value(node, tag: str, default: str | None = None) -> str | None:
    """The `w:val` of the child `tag` of `node`, which may be missing itself."""
    child = node.find(_W + tag) if node is not None else None
    return default if child is None else child.get(f"{_W}val", default)


def _whole(value: str | None) -> int | None:
    try:
        return int(value or "")
    except ValueError:
        return None


def _on(node, tag: str) -> bool:
    """Whether a switch is there and not turned off."""
    child = node.find(_W + tag) if node is not None else None
    return child is not None and child.get(f"{_W}val", "1") not in ("0", "false", "off")


class _Level(typing.NamedTuple):
    """How a level of a list counts and writes."""
    start: int
    restart: int | None     # the levels below this number, counted from 0, begin it anew. None: every one above it
    form: str               # the number format
    width: int              # figures at least
    text: str               # %1 to %9 are the numbers of the levels; "" shows nothing
    gap: str                # what parts it from the words
    legal: bool             # numbers in figures, whatever the formats of their levels
    style: str | None       # the paragraph style that the level is for


def _bullet(text: str, font: str) -> str:
    """A bullet as a sign of its own. A symbol font shows other signs than the letters that stand in the file."""
    if not text.strip():
        return ""
    letter = chr(ord(text) - 0xf000) if "\uf000" <= text <= "\uf0ff" and len(text) == 1 else text
    if font == "Wingdings":
        return signs(letter, font, font, font) if letter in _WINGDINGS else "•"
    if letter == text == "o":
        return "◦"
    return "•" if font in _SYMBOL_FONTS or any("\ue000" <= c <= "\uf8ff" for c in text) else text


def _level(node, at: int, start: int, restart: int | None, english: bool) -> _Level:
    form = node.find(f"{_W}numFmt")
    if form is None:                    # a format newer than the standard stands beside a plain one for old readers
        form = node.find(f"{_MC}AlternateContent/{_MC}Choice/{_W}numFmt")
    kind, shape = (form.get(f"{_W}val", "decimal"), form.get(f"{_W}format", "")) if form is not None else ("decimal", "")
    text, look = _value(node, "lvlText", "") or "", node.find(f"{_W}rPr")
    if kind == "bullet":
        fonts = look.find(f"{_W}rFonts") if look is not None else None
        text = _bullet(text, (fonts.get(f"{_W}ascii") or fonts.get(f"{_W}hAnsi") or "") if fonts is not None else "")
    elif any(int(of) > at + 1 for of in re.findall("%([1-9])", text)):
        text = ""                       # Word shows no number that asks for one of a deeper level
    if len(text) > _LONGEST or _on(look, "vanish"):
        text = ""
    padded = re.match("0+1(?=,)", shape) if kind == "custom" else None        # "001, 002, 003, ..."
    if kind in _ENGLISH and not english:
        kind = "decimal"                # the words of other languages are not known here
    gap = "" if _value(node, "suff") == "nothing" else " "
    width = len(padded[0]) if padded else 0
    return _Level(start, restart, kind, width, text, gap, _on(node, "isLgl"), _value(node, "pStyle"))


class _Lists:
    """The lists of a file, and the paragraph styles that put a paragraph into one."""

    def __init__(self, numbering, styles):
        self._abstract = {node.get(f"{_W}abstractNumId"): node for node in numbering.iter(f"{_W}abstractNum")}
        self._named = {_value(node, "styleLink"): node for node in self._abstract.values()}
        self._nums = {_whole(node.get(f"{_W}numId")): node for node in numbering.iter(f"{_W}num")}
        self._definitions: dict[str | None, dict[int, _Level]] = {}
        self._levels: dict[int, tuple] = {}
        self._styles, self._default, self._of_style = {}, None, {}
        for node in styles.iter(f"{_W}style") if styles is not None else ():
            if node.get(f"{_W}type", "paragraph") == "paragraph":
                self._styles[node.get(f"{_W}styleId")] = node
                if node.get(f"{_W}default", "0") not in ("0", "false", "off"):
                    self._default = node.get(f"{_W}styleId")
        for known in (self._abstract, self._nums, self._styles):
            known.pop(None, None)       # one without an id is for nobody
        usual = styles.find(f"{_W}docDefaults/{_W}rPrDefault/{_W}rPr") if styles is not None else None
        self._english = _value(usual, "lang", "en").lower().startswith("en")
        # A level that names no style is for the first one that names it.
        self._owners: dict[tuple, str] = {}
        for name, node in self._styles.items():
            if node.find(f"{_W}pPr/{_W}numPr") is not None:             # the list or the level can be that of its base
                num, at, _ = self._from_style(name)
                if num in self._nums:
                    self._owners.setdefault((_value(self._nums[num], "abstractNumId"), at), name)

    def _shared(self, name: str | None) -> dict[int, _Level]:
        """The levels of the definition `name`, which many lists can be made from."""
        if name not in self._definitions:
            node, found = self._abstract.get(name), {}
            if _value(node, "numStyleLink"):                         # they stand in the definition that made the list style
                node = self._named.get(_value(node, "numStyleLink"))
            for level in node.iter(f"{_W}lvl") if node is not None else ():
                at, restart = _whole(level.get(f"{_W}ilvl")), _whole(_value(level, "lvlRestart"))
                if at is None:                                       # Word takes it for the first level, and as an empty one
                    found.pop(0, None)
                elif 0 <= at < 9:
                    found[at] = _level(level, at, _whole(_value(level, "start")) or 0, restart, self._english)
            self._definitions[name] = found
        return self._definitions[name]

    def levels(self, num: int) -> tuple[str | None, dict[int, _Level], set[int]]:
        """The definition of the list `num`, whose lists all count together, its levels, and those that it starts itself."""
        if num not in self._levels:
            node = self._nums.get(num) if num else None             # 0 takes a paragraph out of its style's list
            shared = _value(node, "abstractNumId")
            found, started = self._shared(shared), set()
            for over in node.iter(f"{_W}lvlOverride") if node is not None else ():
                at, level = _whole(over.get(f"{_W}ilvl")), over.find(f"{_W}lvl")
                start = _whole(_value(over, "startOverride"))
                if at in found or level is not None and at in range(9):
                    found, begin = dict(found), _whole(_value(level, "start"))
                    if level is not None:       # Word reads no lvlRestart here
                        usual, restart = (found[at].start, found[at].restart) if at in found else (0, None)
                        found[at] = _level(level, at, usual if begin is None else begin, restart, self._english)
                    if start is not None:
                        started.add(at)
                        found[at] = found[at]._replace(start=start)
            self._levels[num] = shared, found, started
        return self._levels[num]

    def _from_style(self, name: str | None) -> tuple[int | None, int, dict[str, None]]:
        """The list and the level that a paragraph style gives, and the style with those it is based on."""
        name = name if name in self._styles else self._default
        if name not in self._of_style:
            num, at, chain, base = None, None, {}, name
            while base in self._styles and base not in chain and len(chain) < 50:
                chain[base] = None
                own = self._styles[base].find(f"{_W}pPr/{_W}numPr")
                num = _whole(_value(own, "numId")) if num is None else num
                at = _whole(_value(own, "ilvl")) if at is None else at
                base = _value(self._styles[base], "basedOn")
            self._of_style[name] = num, at or 0, chain
        return self._of_style[name]

    def place(self, settings) -> tuple[int, int] | None:
        """The list and the level of a paragraph with these `w:pPr`, None for one that Word does not number."""
        own = settings.find(f"{_W}numPr") if settings is not None else None
        num, at = _whole(_value(own, "numId")), _whole(_value(own, "ilvl"))
        given, level, chain = self._from_style(_value(settings, "pStyle"))
        at = level if at is None else at        # also for a list that the paragraph names itself
        if num is None:
            num = given
            if num is None:
                return None
            shared, levels, _ = self.levels(num)
            if at in levels:            # through a style, a level numbers the paragraphs of its own style alone
                owner = levels[at].style if levels[at].style in self._styles else self._owners.get((shared, at))
                if owner is not None and owner not in chain:
                    return None
        return (num, at) if at in self.levels(num)[1] else None


class _Count:
    """The numbers of one run of text. Word counts the body for itself, and all text boxes together."""

    def __init__(self, lists: _Lists):
        self._lists, self._reached, self._started = lists, {}, set()

    def label(self, paragraph) -> str:
        """What Word shows in front of the next paragraph, with the space after it; "" for nothing."""
        settings = paragraph.find(f"{_W}pPr")
        place = self._lists.place(settings)
        mark = settings.find(f"{_W}rPr") if settings is not None else None
        if place is None or mark is not None and any(mark.find(_W + gone) is not None for gone in ("del", "moveFrom")):
            return ""                   # no list, or a change took the paragraph away
        if settings is not None and settings.find(f"{_W}sectPr") is not None and _first_words(paragraph) is None:
            return ""                   # only the end of a section
        num, at = place
        shared, levels, starts = self._lists.levels(num)
        reached = self._reached.setdefault(shared, {})
        for level in range(at + 1):
            if level in levels and (level == at or level not in reached):       # a level passed over counts as used once
                begins = level not in reached or level in starts and (num, level) not in self._started
                reached[level] = levels[level].start if begins else reached[level] + 1
                self._started.add((num, level))
        for level in [level for level in reached if level > at]:
            if level not in levels or levels[level].restart is None or at < levels[level].restart:
                del reached[level]
        return self._text(levels, at, reached)

    @staticmethod
    def _text(levels: dict[int, _Level], at: int, reached: dict[int, int]) -> str:
        shown = levels[at]

        def number(of) -> str:
            level = levels[int(of[1]) - 1]
            if level.form == "bullet":
                raise KeyError(of[1])
            legal = shown.legal and level.form != "decimalZero" and (level is not shown or level.form != "none")
            return written(reached[int(of[1]) - 1], "decimal" if legal else level.form).zfill(level.width)

        try:
            text = shown.text if shown.form == "bullet" else re.sub("%([1-9])", number, shown.text)
        except KeyError:                # it asks for the number of a level that has none
            return ""
        return (text.rstrip() + " " if shown.gap else text) if text.strip() and len(text) <= _LONGEST else ""


def _first_words(node) -> tuple | None:
    """(element, index) of the first words of a paragraph, which may come after a text box anchored in front of them."""
    for at, child in enumerate(node):
        if child.tag in (f"{_W}tab", f"{_W}noBreakHyphen", f"{_W}sym") or child.tag in (f"{_W}t", f"{_M}t") and child.text:
            return node, at
        found = _first_words(child) if child.tag not in _APART else None
        if found is not None:
            return (node, at) if child.tag in (f"{_M}oMathPara", f"{_M}oMath") else found     # in front of an equation, not in it
    return None


def _covered(cell) -> bool:
    """Whether a merged cell above or beside it lies over this table cell. Word neither shows nor counts what is in it."""
    settings = cell.find(f"{_W}tcPr")
    merged = [settings.find(_W + way) for way in ("vMerge", "hMerge")] if settings is not None else []
    return any(way is not None and way.get(f"{_W}val", "continue") == "continue" for way in merged)


def write_numbers(root, numbering, styles=None) -> None:
    """Puts the numbers that Word shows into the text of a document, each in front of the first words of its paragraph."""
    if numbering.find(f"{_W}num") is None:
        return
    lists, found, room = _Lists(numbering, styles), [], _ROOM
    in_boxes, boxes = _Count(lists), next(root.iter(f"{_W}txbxContent"), None) is not None

    def numbered(node, count: _Count):
        head = None                     # of paragraphs that a change joined: the number of the last one is in front of the first
        for child in node:
            if child.tag == f"{_W}p":
                label = count.label(child)
                if label:
                    yield child if head is None else head, label
                if child.find(f"{_W}pPr/{_W}rPr/{_W}del") is None:
                    head = None
                elif head is None and _first_words(child) is not None:
                    head = child
                if boxes:
                    yield from numbered(child, count)
            elif child.tag == f"{_W}txbxContent":
                yield from numbered(child, in_boxes)
            elif child.tag not in _APART and not (child.tag == f"{_W}tc" and _covered(child)):
                yield from numbered(child, count)
                head = None if child.tag == f"{_W}tbl" else head

    for paragraph, label in numbered(root, _Count(lists)):
        found.append((paragraph, label))
        room -= len(label)
        if room < 0:
            return
    for paragraph, label in found:
        # A number or a tick can be all that a paragraph shows, as in a column of a table. Another bullet alone says nothing.
        words = _first_words(paragraph)
        if words is not None or any(c.isalnum() or c in _TICKS for c in label):
            number = ElementTree.Element(f"{_W}r")                     # a run of its own, without the font of the words
            ElementTree.SubElement(number, f"{_W}t").text = label if words is not None else label.rstrip()
            parent, at = words or (paragraph, len(paragraph))
            parent.insert(at, number)
