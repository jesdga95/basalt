"""The numbers and bullets of a Word file's lists, which the file has as rules and not as text."""
from __future__ import annotations

import io
import unittest
import zipfile
from unittest import mock

from serve.api import documents, word_numbers
from serve.tests.test_documents import PR, W, anthropic_doc, office

KIND = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
MC = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'


def listed(num: int, level: int | None = 0) -> str:
    at = f'<w:ilvl w:val="{level}"/>' if level is not None else ""
    return f'<w:numPr>{at}<w:numId w:val="{num}"/></w:numPr>'


def p(text: str = "", num: int | None = None, level: int | None = 0, style: str = "", more: str = "", mark: str = "") -> str:
    """A paragraph in the list `num`, or in the one of its style."""
    settings = (f'<w:pStyle w:val="{style}"/>' if style else "") + (listed(num, level) if num is not None else "") + more
    words = text if text.startswith("<") else f"<w:r><w:t>{text}</w:t></w:r>" if text else ""
    return f"<w:p><w:pPr>{settings}{f'<w:rPr>{mark}</w:rPr>' if mark else ''}</w:pPr>{words}</w:p>"


def lvl(at: int, text: str, form: str = "decimal", more: str = "", start: int | None = 1) -> str:
    begin = f'<w:start w:val="{start}"/>' if start is not None else ""
    return f'<w:lvl w:ilvl="{at}">{begin}<w:numFmt w:val="{form}"/>{more}<w:lvlText w:val="{text}"/></w:lvl>'


def numbering(*lists: str, nums: str = "") -> str:
    """Lists 1, 2 and so on with these levels, and further `nums`."""
    made = "".join(f'<w:abstractNum w:abstractNumId="{k}">{levels}</w:abstractNum>' for k, levels in enumerate(lists, 1))
    used = "".join(f'<w:num w:numId="{k}"><w:abstractNumId w:val="{k}"/></w:num>' for k in range(1, len(lists) + 1))
    return f"<w:numbering {W} {MC}>{made}{used}{nums}</w:numbering>"


def word(body: str, lists: str | None, styles: str | None = None, notes: str | None = None) -> bytes:
    beside = {"numbering": lists, "footnotes": notes, "styles": f"<w:styles {W}>{styles}</w:styles>" if styles is not None else None}
    beside = {name: part for name, part in beside.items() if part is not None}
    links = "".join(f'<Relationship Id="{name}" Type="{KIND}/{name}" Target="{name}.xml"/>' for name in beside)
    return office({"word/document.xml": f"<w:document {W} {MC}><w:body>{body}</w:body></w:document>",
                   "word/_rels/document.xml.rels": f"<Relationships {PR}>{links}</Relationships>",
                   **{f"word/{name}.xml": part for name, part in beside.items()}})


def style(name: str, settings: str = "", base: str = "", more: str = "") -> str:
    based = f'<w:basedOn w:val="{base}"/>' if base else ""
    return f'<w:style w:type="paragraph" w:styleId="{name}"{more}>{based}<w:pPr>{settings}</w:pPr></w:style>'


class WordNumbers(unittest.TestCase):
    def read(self, data: bytes) -> str:
        text = documents.expand_documents([anthropic_doc(data, "a.docx", "")])[0]["text"]
        return text.removeprefix('<document name="a.docx">\n').removesuffix("\n</document>")

    def test_clauses_are_numbered_as_on_the_page(self):
        levels = lvl(0, "%1.") + lvl(1, "%1.%2") + lvl(2, "(%3)", "lowerLetter") + lvl(3, "(%4)", "lowerRoman")
        body = (p("Term", 1) + p("This starts today.", 1, 1) + p("It ends as 3.2 says.", 1, 1) + p("by notice", 1, 2)
                + p("by breach", 1, 2) + p("of payment", 1, 3) + p("Not numbered.") + p("Price", 1) + p("Ten a month.", 1, 1)
                + p("paid late", 1, 2))
        self.assertEqual(self.read(word(body, numbering(levels))),
                         "1. Term\n1.1 This starts today.\n1.2 It ends as 3.2 says.\n(a) by notice\n(b) by breach\n"
                         "(i) of payment\nNot numbered.\n2. Price\n2.1 Ten a month.\n(a) paid late")

    def test_how_levels_count(self):
        walk, two = (0, 1, 2, 2, 1, 2, 0, 2), lvl(0, "%1.") + lvl(1, "%1.%2.")
        never, by_first = (lvl(2, "%1.%2.%3.", more=f'<w:lvlRestart w:val="{k}"/>') for k in (0, 1))
        legal = (lvl(0, "%1.", "upperRoman") + lvl(1, "%1.%2", "decimalZero", "<w:isLgl/>")
                 + lvl(2, "%1.%2.%3", "lowerLetter", "<w:isLgl/>"))
        nameless = lvl(1, "%2)").replace(' w:ilvl="1"', "")
        for name, at, levels, want in (
                ("a deeper level begins anew", walk, two + lvl(2, "%1.%2.%3."),
                 "1. 1.1. 1.1.1. 1.1.2. 1.2. 1.2.1. 2. 2.1.1."),
                ("one that never does", walk, two + never, "1. 1.1. 1.1.1. 1.1.2. 1.2. 1.2.3. 2. 2.1.4."),
                ("one that the first level restarts", walk, two + by_first, "1. 1.1. 1.1.1. 1.1.2. 1.2. 1.2.3. 2. 2.1.1."),
                ("a level passed over counts as used", (1, 0, 1), two, "1.1. 2. 2.1."),
                ("a level without a start begins at nought", (1, 1, 0, 1),
                 lvl(0, "%1.", start=None) + lvl(1, "%1.%2.", start=None), "0.0. 0.1. 1. 1.0."),
                ("legal numbers are figures, but for 01", (0, 1, 2), legal, "I. 1.01 1.01.1"),
                ("text that hugs its number", (0, 0), lvl(0, "제%1조", more='<w:suff w:val="nothing"/>'), "제1조x 제2조x"),
                ("a level without its place is an empty first one", (0, 1),
                 lvl(0, "%1.") + lvl(1, "%2)") + nameless, "x 1)"),
                ("the last of two for one place", (0, 1), nameless + two, "1. 1.1."),
                ("a number under a bullet has none to show", (0, 1), lvl(0, "§", "bullet") + lvl(1, "%1.%2."), "§ x")):
            with self.subTest(name):
                got = self.read(word("".join(p("x", 1, level) for level in at), numbering(levels)))
                self.assertEqual(" ".join(line.removesuffix(" x") for line in got.split("\n")), want)

    def test_lists_made_from_one(self):
        over = '<w:num w:numId="2"><w:abstractNumId w:val="1"/>{}</w:num>'
        begin = '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="{}"/>{}</w:lvlOverride>'
        other = '<w:lvlOverride w:ilvl="0">' + lvl(0, "(%1)", start=None) + "</w:lvlOverride>"
        for name, more, want in (
                ("count together", "", "1. 2. 3. 4. 5."),
                ("one begins for itself, once", begin.format(1, ""), "1. 2. 1. 2. 3."),
                ("at a number of its own", begin.format(8, ""), "1. 2. 8. 9. 10."),
                ("one looks otherwise", other, "1. 2. (3) (4) 5.")):
            with self.subTest(name):
                body = "".join(p("x", num) for num in (1, 1, 2, 2, 1))
                got = self.read(word(body, numbering(lvl(0, "%1."), nums=over.format(more))))
                self.assertEqual(got.replace(" x", "").replace("\n", " "), want)

        own = f'<w:num w:numId="2"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="1">{lvl(1, "%1.%2")}</w:lvlOverride></w:num>'
        levels = numbering(lvl(0, "%1."), nums=own)
        self.assertEqual(self.read(word(p("a", 2) + p("b", 2, 1) + p("c", 1, 1), levels)), "1. a\n1.1 b\nc")      # a level of its own
        nobody = levels.replace(' w:abstractNumId="1"', "").replace(' w:numId="1"', "")
        self.assertEqual(self.read(word(p("a", 0) + p("b", 1) + p("c"), nobody, style("Normal"))), "a\nb\nc")

    def test_number_formats(self):
        for form, want in (
                ("upperLetter", {1: "A", 26: "Z", 27: "AA", 28: "BB", 781: "A"}), ("lowerRoman", {4: "iv", 1994: "mcmxciv"}),
                ("ordinal", {1: "1st", 12: "12th", 22: "22nd"}), ("decimalZero", {7: "07", 12: "12"}),
                ("ordinalText", {3: "Third", 20: "Twentieth", 121: "One hundred twenty-first"}),
                ("cardinalText", {15: "Fifteen", 100: "One hundred", 1342: "One thousand three hundred forty-two"}),
                ("koreanDigital", {10: "일영"}), ("koreanCounting", {10: "십", 21: "이십일", 110: "백십"}),
                ("koreanLegal", {3: "셋", 21: "스물하나"}), ("ganada", {1: "가", 14: "하", 15: "가"}), ("chosung", {3: "ㄷ"}),
                ("decimalEnclosedCircle", {3: "③", 20: "⑳", 21: "21"}), ("japaneseCounting", {10: "十", 101: "百一"}),
                ("aiueoFullWidth", {2: "イ", 47: "ア"}), ("chineseCounting", {20: "二十", 101: "一○一"}),
                ("chineseCountingThousand", {105: "一百〇五", 110: "一百一十"}), ("chineseLegalSimplified", {12: "壹拾贰"}),
                ("hebrew1", {15: "טו", 21: "כא"}), ("russianLower", {10: "к"}), ("thaiNumbers", {12: "๑๒"}),
                ("numberInDash", {2: "- 2 -"}), ("bahtText", {7: "7"}), ("upperRoman", {40000: "40000"})):
            with self.subTest(form):
                self.assertEqual({n: word_numbers.written(n, form) for n in want}, want)

    def test_what_is_shown_in_front(self):
        newer = ('<w:lvl w:ilvl="0"><w:start w:val="7"/><mc:AlternateContent><mc:Choice Requires="w14">'
                 '<w:numFmt w:val="custom" w:format="001, 002, 003, ..."/></mc:Choice><mc:Fallback>'
                 '<w:numFmt w:val="decimal"/></mc:Fallback></mc:AlternateContent><w:lvlText w:val="REQ-%1"/></w:lvl>')
        sign = ('<w:lvl w:ilvl="0"><w:numFmt w:val="bullet"/><w:lvlText w:val="{}"/>'
                '<w:rPr><w:rFonts w:ascii="{}"/></w:rPr></w:lvl>')
        for name, levels, want in (
                ("a bullet of a symbol font", sign.format("\uf0b7", "Symbol"), "• x"),
                ("the second one of Word", sign.format("o", "Courier New"), "◦ x"),
                ("a tick", sign.format("\uf0fc", "Wingdings"), "✓ x"),
                ("a sign of its own", sign.format("※", "Batang"), "※ x"),
                ("a word as a bullet", sign.format("Note:", "Arial"), "Note: x"),
                ("a bullet without a sign", sign.format(" ", "Symbol"), "x"),
                ("no number at all", lvl(0, "", "none"), "x"), ("text without a number", lvl(0, "Annex", "none"), "Annex x"),
                ("one that is hidden", lvl(0, "%1.").replace("</w:lvl>", "<w:rPr><w:vanish/></w:rPr></w:lvl>"), "x"),
                ("a number of a deeper level", lvl(0, "%1.%2"), "x"), ("a level that is not there", lvl(1, "%2."), "x"),
                ("nothing between", lvl(0, "%1", more='<w:suff w:val="nothing"/>'), "1x"),
                ("nothing but the space it ends in", lvl(0, "%1. ", more='<w:suff w:val="nothing"/>'), "1. x"),
                ("figures filled up", newer, "REQ-007 x"), ("a number without an end", lvl(0, "%1" + "." * 200), "x")):
            with self.subTest(name):
                self.assertEqual(self.read(word(p("x", 1), numbering(levels))), want)

    def test_lists_that_come_from_styles(self):
        styles = (style("Normal", more=' w:default="1"') + style("H1", listed(1, 0))
                  + style("Sub", '<w:numPr><w:ilvl w:val="1"/></w:numPr>', "H1") + style("H2", listed(1, 1))
                  + style("Based", base="H1") + style("Plain", listed(0, None), "H1") + style("Other", listed(1, 0))
                  + style("Bare", listed(1, None)) + style("Late", listed(1, 1)))
        unlinked = lvl(0, "%1") + lvl(1, "%1.%2")
        linked = lvl(0, "%1", more='<w:pStyle w:val="H1"/>') + lvl(1, "%1.%2", more='<w:pStyle w:val="H2"/>')
        a, c, d = p("A", style="H1"), p("C", style="H1"), p("D", style="H2")
        for name, body, levels, want in (
                ("headings", a + d + d + c, linked, "1 A|1.1 D|1.2 D|2 C"),
                ("a style based on one", a + p("B", style="Based") + c, linked, "1 A|2 B|3 C"),
                ("and one that takes the number back", a + p("B", style="Plain") + c, linked, "1 A|B|2 C"),
                ("switched off in the paragraph", a + p("B", 0, style="H1") + c, linked, "1 A|B|2 C"),
                ("a level is for its own style", a + p("B", style="Other") + c, linked, "1 A|B|2 C"),
                ("or for the first style with it", a + p("B", style="Other") + c, unlinked, "1 A|B|2 C"),
                ("the paragraph's own list goes first", p("A", 1, 1, style="Other"), linked, "1.1 A"),
                ("which keeps the style's level", d + p("A", 1, None, style="H2"), linked, "1.1 D|1.2 A"),
                ("a style without a level", a + p("B", style="Bare") + c, linked, "1 A|B|2 C"),
                ("a style with the list of its base", a + p("B", style="Sub") + p("C", style="Late"), unlinked, "1 A|1.1 B|C"),
                ("no style of that name", p("A", style="Gone"), linked, "A")):
            with self.subTest(name):
                self.assertEqual(self.read(word(body, numbering(levels), styles)), want.replace("|", "\n"))
        every = style("Normal", listed(1, None), more=' w:default="1"')
        self.assertEqual(self.read(word("<w:p><w:r><w:t>A</w:t></w:r></w:p>" * 2, numbering(unlinked), every)), "1 A\n2 A")
        # A list style: the list names the style, and its levels stand in the list that made the style.
        named = numbering('<w:numStyleLink w:val="S"/>', '<w:styleLink w:val="S"/>' + lvl(0, "%1)"))
        self.assertEqual(self.read(word(p("A", 1) + p("B", 1), named)), "1) A\n2) B")

    def test_places_of_paragraphs(self):
        def table(*rows: tuple) -> str:
            cells = ["".join(f"<w:tc><w:tcPr>{more}</w:tcPr>{block}</w:tc>" for block, more in row) for row in rows]
            return "<w:tbl>" + "".join(f"<w:tr>{row}</w:tr>" for row in cells) + "</w:tbl>"
        count, down, on = p("", 1), '<w:vMerge w:val="restart"/>', "<w:vMerge/>"
        box = f"<w:r><w:pict><w:txbxContent>{p('in the box', 1)}</w:txbxContent></w:pict></w:r>"
        twice = (f"<w:r><mc:AlternateContent><mc:Choice>{box}</mc:Choice><mc:Fallback>{box}</mc:Fallback>"
                 "</mc:AlternateContent></w:r>")
        gone = p("<w:del><w:r><w:delText>b</w:delText></w:r></w:del>", 1, mark="<w:del/>")
        new = p("<w:ins><w:r><w:t>c</w:t></w:r></w:ins>", 1, mark="<w:ins/>")
        before = f"<w:pPrChange><w:pPr>{listed(1)}</w:pPr></w:pPrChange>"
        for name, body, want in (
                ("a table's first column", table(((count, ""), (p("a"), "")), ((count, ""), (p("b"), ""))),
                 "1. | a\n2. | b"),
                ("a cell that runs down", table(((count, down), (p("a"), "")), ((count, on), (p("b"), "")),
                                                ((count, ""), (p("c"), ""))), "1. | a\n | b\n2. | c"),
                ("text boxes count together", p("before", 1) + p(box) * 2 + p("after", 1),
                 "1. before\n1. in the box\n\n2. in the box\n\n2. after"),
                ("and not with the text", p("before", 1) + p(f"{box}<w:r><w:t>after</w:t></w:r>", 1) + p("last", 1),
                 "1. before\n1. in the box\n2. after\n3. last"),
                ("and is read once", p(f"<w:r><w:t>words</w:t></w:r>{twice}", 1), "1. words\n1. in the box"),
                ("an empty paragraph", p("a", 1) + count + p("b", 1), "1. a\n2.\n3. b"),
                ("the end of a section", p("a", 1) + p("", 1, more="<w:sectPr/>") + p("b", 1), "1. a\n\n2. b"),
                ("a content control", f"<w:sdt><w:sdtContent>{p('a', 1)}</w:sdtContent></w:sdt>{p('b', 1)}", "1. a\n2. b"),
                ("taken away and put in by a change", p("a", 1) + gone + new, "1. a\n\n2. c"),
                ("two that a change joined", p("a", 1) + p("b ", 1, mark="<w:del/>") + gone + p("c", 1) + p("d", 1),
                 "1. a\n2. b\n\nc\n3. d"),
                ("none across a table", p("a", mark="<w:del/>") + table(((p("b"), ""),)) + p("c", 1), "a\nb\n1. c"),
                ("not what a change replaced", p("a", more=before), "a"),
                ("after a page break", p("z") + p('<w:r><w:br w:type="page"/><w:t>a</w:t></w:r>', 1), "z\n\n1. a")):
            with self.subTest(name):
                self.assertEqual(self.read(word(body, numbering(lvl(0, "%1.")))), want)

    def test_a_tick_alone_in_a_cell(self):
        def sign(at, letter):
            return lvl(at, letter, "bullet").replace("</w:lvl>", '<w:rPr><w:rFonts w:ascii="Wingdings"/></w:rPr></w:lvl>')
        rows = "".join(f"<w:tr><w:tc>{p(name)}</w:tc><w:tc>{p('', 1, level)}</w:tc></w:tr>"
                       for name, level in (("Phone", 0), ("Mail", 1), ("Visits", 2)))
        lists = numbering(sign(0, "\uf0fc") + sign(1, "\uf0fb") + sign(2, "\uf0a7"))
        self.assertEqual(self.read(word(f"<w:tbl>{rows}</w:tbl>", lists)), "Phone | ✓\nMail | ✗\nVisits |")

    def test_lists_that_are_too_large_cost_no_note(self):
        notes = f"<w:footnotes {W}><w:footnote w:id='2'>{p('Except May.')}</w:footnote></w:footnotes>"
        data = word(p("<w:r><w:t>Paid</w:t><w:footnoteReference w:id='2'/></w:r>", 1), numbering(lvl(0, "%1.")), notes=notes)
        self.assertEqual(self.read(data), "1. Paid [footnote 1: Except May.]")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            size = sum(part.file_size for part in z.infolist() if part.filename.startswith("word/"))
        with mock.patch.object(documents, "MAX_OFFICE_BYTES", size - 1):
            self.assertEqual(self.read(data), "Paid [footnote 1: Except May.]")

    def test_text_is_read_when_its_lists_cannot_be(self):
        body = p("a", 1) + p("b", 5) + p("c", style="S")
        odd = numbering(lvl(0, "%1.").replace('"0"', '"x"'), nums='<w:num/><w:num w:numId="5"/>')
        for name, lists, styles in (
                ("no lists", None, None), ("a damaged part", "<w:numbering", None), ("another part", "<x/>", None),
                ("odd values", odd, ""), ("a circle of styles", numbering(""), style("S", base="S"))):
            with self.subTest(name):
                self.assertEqual(self.read(word(body, lists, styles)), "a\nb\nc")
        with mock.patch.object(word_numbers, "_ROOM", 5):       # "1. " and "2. " are six characters
            self.assertEqual(self.read(word(p("a", 1) + p("b", 1), numbering(lvl(0, "%1.")))), "a\nb")


if __name__ == "__main__":
    unittest.main()
