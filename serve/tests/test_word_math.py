"""Equations in Word documents: their text stands where the page shows them, and keeps what is over, under and raised."""
import unittest

from serve.api import documents
from serve.tests.test_documents import PR, W, anthropic_doc
from serve.tests.test_office_files import office

M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def r(text: str) -> str:
    return f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr><w:rPr/><m:t xml:space="preserve">{text}</m:t></m:r>'


def form(name: str, settings: str = "", **parts) -> str:
    """An equation's part; each of `parts` is its text, its markup or a list of them."""
    inner = "".join(f"<m:{key}>{one if one.startswith('<') else r(one) if one else ''}</m:{key}>"
                    for key, value in parts.items() for one in ([value] if isinstance(value, str) else value))
    return f"<m:{name}><m:{name}Pr>{settings}<m:ctrlPr><w:rPr/></m:ctrlPr></m:{name}Pr>{inner}</m:{name}>"


def words(text: str) -> str:
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


class WordEquations(unittest.TestCase):
    def read(self, body: str, parts: dict | None = None) -> str:
        data = office({"word/document.xml": f"<w:document {W} {M}><w:body>{body}</w:body></w:document>", **(parts or {})})
        text = documents.expand_documents([anthropic_doc(data, "f", "")])[0]["text"]
        return text.removeprefix('<document name="f">\n').removesuffix("\n</document>")

    def test_an_equation_stands_in_its_sentence(self):
        area = f"<m:oMath>{r('A=π')}{form('sSup', e='r', sup='2')}</m:oMath>"
        root = form("rad", '<m:degHide m:val="1"/>', deg="", e="2")
        half = f"<m:oMathPara><m:oMathParaPr/><m:oMath>{form('f', num=root, den='2')}</m:oMath></m:oMathPara>"
        body = (f"<w:p>{words('The area is ')}{area}{words(' here.')}</w:p><w:p>{half}</w:p>"
                f"<w:tbl><w:tr><w:tc><w:p>{words('area')}</w:p></w:tc><w:tc><w:p>{area}</w:p></w:tc></w:tr></w:tbl>")
        self.assertEqual(self.read(body), "The area is A=πr^{2} here.\n\\frac{\\sqrt{2}}{2}\narea | A=πr^{2}")

    def test_every_form_keeps_its_parts_apart(self):
        rows = "".join(f"<m:mr><m:e>{r(a)}</m:e><m:e>{r(b)}</m:e></m:mr>" for a, b in ("ab", "cd"))
        for shown, equation in {
            "x": r("x"),
            "x_{1}": form("sSub", e="x", sub="1"),
            "x_{1}^{2}": form("sSubSup", e="x", sub="1", sup="2"),
            "{}_{6}^{14}C": form("sPre", sub="6", sup="14", e="C"),
            "{n \\atop k}": form("f", '<m:type m:val="noBar"/>', num="n", den="k"),
            "\\sqrt[3]{x}": form("rad", deg="3", e="x"),
            "∫_{0}^{1} x": form("nary", sub="0", sup="1", e="x"),
            "∑_{i} x": form("nary", '<m:chr m:val="∑"/><m:supHide m:val="1"/>', sub="i", sup="", e="x"),
            "sin x": form("func", fName="sin", e="x"),
            "lim_{x→0}": form("limLow", e="lim", lim="x→0"),
            "x^{n}": form("limUpp", e="x", lim="n"),
            "(a|b)": form("d", e=["a", "b"]),
            "[a,b)": form("d", '<m:begChr m:val="["/><m:sepChr m:val=","/>', e=["a", "b"]),
            "\\{\\begin{matrix}a \\\\ b\\end{matrix}":
                form("d", '<m:begChr m:val="{"/><m:endChr m:val=""/>', e=form("eqArr", e=["a", "b"])),
            "\\begin{matrix}a & b \\\\ c & d\\end{matrix}": f"<m:m>{rows}</m:m>",
            "\\hat{x}": form("acc", e="x"),
            "\\vec{x}": form("acc", '<m:chr m:val="\u20d7"/>', e="x"),
            "\\overset{⁀}{x}": form("acc", '<m:chr m:val="⁀"/>', e="x"),
            "\\underline{x}": form("bar", e="x"),
            "\\overline{x}": form("bar", '<m:pos m:val="top"/>', e="x"),
            "\\underset{⏟}{x}": form("groupChr", e="x"),
            "\\overset{⏞}{x}": form("groupChr", '<m:chr m:val="⏞"/><m:pos m:val="top"/>', e="x"),
            "ab": r("a") + form("phant", '<m:show m:val="0"/>', e="hidden") + form("box", e="b"),
        }.items():
            with self.subTest(shown):
                self.assertEqual(self.read(f"<w:p><m:oMath>{equation}</m:oMath></w:p>"), shown)

    def test_what_the_file_hides_is_not_read(self):
        for shown, name, settings, parts in (
                ("\\sqrt{x}", "rad", '<m:degHide m:val="1"/>', {"deg": "3"}),
                ("\\sqrt{x}", "rad", "<m:degHide/>", {"deg": "3"}),
                ("\\sqrt[3]{x}", "rad", '<m:degHide m:val="0"/>', {"deg": "3"}),
                ("∫_{i} x", "nary", '<m:supHide m:val="on"/>', {"sub": "i", "sup": "n"}),
                ("∫^{n} x", "nary", '<m:subHide m:val="true"/>', {"sub": "i", "sup": "n"})):
            with self.subTest(settings):
                self.assertEqual(self.read(f"<w:p><m:oMath>{form(name, settings, **parts, e='x')}</m:oMath></w:p>"), shown)

    def test_a_look_that_has_a_meaning_is_kept(self):
        def styled(text: str, look: str) -> str:
            return f"<m:r><m:rPr>{look}</m:rPr><m:t>{text}</m:t></m:r>"

        bold, double = '<m:sty m:val="b"/>', '<m:scr m:val="double-struck"/>'
        for shown, equation in {
            "x∈\\mathbb{R}": r("x∈") + styled("R", double + '<m:sty m:val="p"/>'),
            "\\mathcal{L}": styled("L", '<m:scr m:val="script"/>'),
            "\\mathfrak{g}": styled("g", '<m:scr m:val="fraktur"/>'),
            "\\mathbf{v}+\\mathbf{w}": styled("v", bold) + styled("+", bold) + styled("w", '<m:sty m:val="bi"/>'),
            "\\mathbb{\\mathbf{R}}": styled("R", double + bold),
            "\\cancel{x}y": form("borderBox", "<m:strikeBLTR/>", e="x") + form("borderBox", '<m:strikeH m:val="0"/>', e="y"),
        }.items():
            with self.subTest(shown):
                self.assertEqual(self.read(f"<w:p><m:oMath>{equation}</m:oMath></w:p>"), shown)

    def test_a_look_takes_digits_and_wraps_once_on_one_line(self):
        def bold(inner: str) -> str:
            return f'<m:r><m:rPr><m:sty m:val="b"/></m:rPr>{inner}</m:r>'

        for shown, equation in {
            "\\mathbb{1}": '<m:r><m:rPr><m:scr m:val="double-struck"/></m:rPr><m:t>1</m:t></m:r>',
            "\\mathbf{0}": bold("<m:t>0</m:t>"),
            "\\mathsf{T}": '<m:r><m:rPr><m:scr m:val="sans-serif"/></m:rPr><m:t>T</m:t></m:r>',
            "\\mathbf{a}\nb": bold("<m:t>a</m:t><w:br/>") + r("b"),
            "\\mathbf{x}": bold(bold("<m:t>x</m:t>")),
        }.items():
            with self.subTest(shown):
                self.assertEqual(self.read(f"<w:p><m:oMath>{equation}</m:oMath></w:p>"), shown)

    def test_a_tracked_change_in_an_equation_counts_as_accepted(self):
        change = f"<w:del>{r('2')}</w:del><w:ins>{r('3')}</w:ins>"
        self.assertEqual(self.read(f"<w:p><m:oMath>{form('sSup', e='x', sup=change)}</m:oMath></w:p>"), "x^{3}")

    def test_a_form_that_a_tracked_change_took_away_leaves_nothing(self):
        gone = '<m:ctrlPr><w:del w:id="1" w:author="a"><w:rPr/></w:del></m:ctrlPr>'
        empty = f'<w:del w:id="2" w:author="a">{r("1")}</w:del>'
        equation = f"<m:f><m:fPr>{gone}</m:fPr><m:num>{empty}</m:num><m:den>{empty}</m:den></m:f>{r('x')}"
        self.assertEqual(self.read(f"<w:p><m:oMath>{equation}</m:oMath></w:p>"), "x")
        again = equation.replace("<w:del ", '<w:ins w:id="3" w:author="a"><w:del ', 1).replace("</w:del>", "</w:del></w:ins>", 1)
        self.assertEqual(self.read(f"<w:p><m:oMath>{again}</m:oMath></w:p>"), "x")       # inserted, then deleted

    def test_a_bracket_or_separator_is_one_sign(self):
        equation = form("d", '<m:sepChr m:val="abc"/>', e=["x", "y"])
        self.assertEqual(self.read(f"<w:p><m:oMath>{equation}</m:oMath></w:p>"), "(xay)")

    def test_equations_below_each_other_have_their_own_lines(self):
        lines = f"<m:oMath>{r('a=1')}<m:r><w:br/></m:r></m:oMath><m:oMath>{r('b=2')}</m:oMath><m:oMath>{r('c=3')}</m:oMath>"
        self.assertEqual(self.read(f"<w:p><m:oMathPara>{lines}</m:oMathPara></w:p>"), "a=1\nb=2\nc=3")
        between = f"<w:p>{words('first')}</w:p><m:oMathPara>{lines}</m:oMathPara><w:p>{words('last')}</w:p>"
        self.assertEqual(self.read(between), "first\na=1\nb=2\nc=3\nlast")
        for left in ("", "<w:r><w:br/></w:r>"):
            deleted = f"<m:oMathPara><m:oMath><w:del>{r('a')}</w:del></m:oMath>{left}</m:oMathPara>"
            self.assertEqual(self.read(f"<w:p>{words('first')}</w:p>{deleted}<w:p>{words('last')}</w:p>"), "first\nlast")

    def test_an_equation_is_read_beside_a_symbol_font(self):
        half = f"<m:oMath>{form('f', num='x', den='2')}</m:oMath>"
        shown = f"<m:oMathPara>{half}</m:oMathPara>"
        for font, sign in {"Calibri": "a", "Symbol": "α", "Wingdings": "♋"}.items():
            run = f'<w:r><w:rPr><w:rFonts w:ascii="{font}"/></w:rPr><w:t>a</w:t></w:r>'
            plain = f"<m:oMath>{run.replace('w:r>', 'm:r>').replace('w:t>', 'm:t>').replace('<w:rPr>', '<m:rPr><m:nor/></m:rPr><w:rPr>')}</m:oMath>"
            for place, body, text in (("in the line", f"<w:p>{run}{half}</w:p>", f"{sign}\\frac{{x}}{{2}}"),
                                      ("on its own line", f"<w:p>{run}</w:p><w:p>{shown}</w:p>", f"{sign}\n\\frac{{x}}{{2}}"),
                                      ("after words", f"<w:p>{run}{shown}</w:p>", f"{sign}\\frac{{x}}{{2}}"),
                                      ("between paragraphs", f"<w:p>{run}</w:p>{shown}", f"{sign}\n\\frac{{x}}{{2}}"),
                                      ("with the sign inside", f"<w:p><m:oMathPara><m:oMath>{run}{r('=x')}</m:oMath></m:oMathPara></w:p>", f"{sign}=x"),
                                      ("as plain text of an equation", f"<w:p>{plain}</w:p>", sign)):
                with self.subTest(font=font, place=place):
                    self.assertEqual(self.read(body), text)

    def test_the_number_of_an_exercise_comes_before_its_equation(self):
        numbered = '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>'
        listed = f"<w:pPr>{numbered}</w:pPr>"
        level = '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl>'
        half = form("f", num="1", den="2")
        body = f"<w:p>{listed}<m:oMath>{half}</m:oMath></w:p><w:p>{listed}<m:oMathPara><m:oMath>{half}</m:oMath></m:oMathPara></w:p>"
        # an exercise that a tracked change took away, joined to the one after it
        body += (f"<w:p><w:pPr>{numbered}<w:rPr><w:del/></w:rPr></w:pPr><m:oMath><w:del>{r('gone')}</w:del></m:oMath></w:p>"
                 f"<w:p>{listed}{words('next')}</w:p>")
        text = self.read(body, {
            "word/_rels/document.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" Type="x/numbering" Target="numbering.xml"/>'
                                            "</Relationships>",
            "word/numbering.xml": f'<w:numbering {W}><w:abstractNum w:abstractNumId="0">{level}</w:abstractNum>'
                                  '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>'})
        self.assertEqual(text, "1. \\frac{1}{2}\n2. \\frac{1}{2}\n\n3. next")


if __name__ == "__main__":
    unittest.main()
