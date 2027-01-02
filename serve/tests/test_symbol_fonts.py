"""The signs that Word, Excel and PowerPoint take from the symbol fonts."""
import io
import unittest
import zipfile

from serve.api.documents import _read_office
from serve.api.symbol_fonts import named, signs

MAIN = "http://schemas.openxmlformats.org/"
W = f'xmlns:w="{MAIN}wordprocessingml/2006/main"'
S = f'xmlns="{MAIN}spreadsheetml/2006/main" xmlns:r="{MAIN}officeDocument/2006/relationships"'
P = (f'xmlns:a="{MAIN}drawingml/2006/main" xmlns:p="{MAIN}presentationml/2006/main" '
     f'xmlns:r="{MAIN}officeDocument/2006/relationships"')


def office(kind: str, main: str, links: str = "", **parts: str) -> str:
    """The text of a file whose first slide or sheet has the relationship id r1."""
    folder = main.split("/")[0]
    with zipfile.ZipFile(data := io.BytesIO(), "w") as z:
        target = {"xlsx": "sheet.xml", "pptx": "slide.xml"}.get(kind)
        z.writestr(f"{folder}/_rels/{main.split('/')[1]}.rels", f'<Relationships xmlns="{MAIN}package/2006/relationships">'
                   + (f'<Relationship Id="r1" Target="{target}"/>' if target else links) + "</Relationships>")
        for name, xml in parts.items():
            z.writestr(f"{folder}/{name}.xml", xml)
    return _read_office(data.getvalue(), "file", kind, main)[0]


def word(runs: str) -> str:
    return office("docx", "word/document.xml", document=f"<w:document {W}><w:body><w:p>{runs}</w:p></w:body></w:document>")


def run(inner: str, **fonts: str) -> str:
    look = "".join(f' w:{k}="{v}"' for k, v in fonts.items())
    return f'<w:r><w:rPr><w:rFonts{look}/></w:rPr>{inner}</w:r>'


def text(words: str) -> str:
    return f'<w:t xml:space="preserve">{words}</w:t>'


class SymbolFonts(unittest.TestCase):
    def test_a_sign_that_word_inserts_is_read(self):
        for shown, font, code in (("50 μg", "Symbol", "F06D"), ("50 ±g", "Symbol", "F0B1"), ("50 →g", "Wingdings", "F0E0"),
                                  ("50 ☑g", "Wingdings 2", "F052"), ("50 μg", "symbol", "006D"), ("50 ✓g", "Arial", "2713"),
                                  ("50 g", "Symbol", ""), ("50 g", "Symbol", "D800"), ("50 g", "Symbol", "0xF06D"), ("50 g", "Symbol", "F_6D")):
            with self.subTest(font=font, code=code):
                sign = f'<w:r><w:sym w:font="{font}" w:char="{code}"/></w:r>'
                self.assertEqual(word(f"<w:r>{text('50 ')}</w:r>{sign}<w:r>{text('g')}</w:r>"), shown)

    def test_a_letter_in_a_symbol_font_is_the_sign_word_shows(self):
        letters = text("m é \uf06d")                                # what Word draws for each was looked at in Word
        for shown, fonts in (("μ ⎡ μ", {"ascii": "Symbol", "hAnsi": "Symbol"}), ("μ é \uf06d", {"ascii": "Symbol"}),
                             ("m ⎡ μ", {"hAnsi": "Symbol"}), ("m é \uf06d", {"ascii": "Arial", "hAnsi": "Arial"})):
            with self.subTest(fonts):
                self.assertEqual(word(run(letters, **fonts)), shown)

    def test_a_font_that_word_does_not_use_changes_nothing(self):
        named_fonts = 'w:ascii="Symbol" w:hAnsi="Symbol" w:cs="Arial"'
        for shown, fonts, marks in (("m é", ' w:asciiTheme="minorHAnsi" w:hAnsiTheme="minorHAnsi"', ""), ("μ é", ' w:hint="eastAsia"', ""),
                                    ("μ ⎡", ' w:hint="default"', ""), ("m é", "", "<w:cs/>"), ("m é", "", '<w:rtl w:val="1"/>'),
                                    ("μ ⎡", "", '<w:rtl w:val="0"/>')):
            with self.subTest(fonts=fonts, marks=marks):
                look = f"<w:rPr><w:rFonts {named_fonts}{fonts}/>{marks}</w:rPr>"
                self.assertEqual(word(f"<w:r>{look}{text('m é')}</w:r>"), shown)
        script = '<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Symbol"{}/><w:rtl/></w:rPr>' + text("m é") + "</w:r>"
        self.assertEqual(word(script.format("")), "μ ⎡")
        self.assertEqual(word(script.format(' w:cstheme="minorBidi"')), "m é")

    def test_only_the_letters_of_the_run_change(self):
        box = f"<w:txbxContent><w:p><w:r>{text('mm')}</w:r></w:p></w:txbxContent>"
        self.assertEqual(word(run(text("m") + box, ascii="Symbol", hAnsi="Symbol") + f"<w:r>{text('m')}</w:r>"), "μ\nmm\nm")
        self.assertEqual(word(run(text("a 中 1"), ascii="Symbol", hAnsi="Symbol")), "α 中 1")

    def test_a_rich_cell_of_excel(self):
        def cell(font: str) -> str:
            strings = (f'<sst {S}><si><r><t xml:space="preserve">50 </t></r><r><rPr><rFont val="{font}"/></rPr><t>m</t></r>'
                       "<r><t>m</t></r></si></sst>")
            return office("xlsx", "xl/workbook.xml", sharedStrings=strings,
                          workbook=f'<workbook {S}><sheets><sheet name="A" r:id="r1"/></sheets></workbook>',
                          sheet=f'<worksheet {S}><sheetData><row><c t="s"><v>0</v></c></row></sheetData></worksheet>')

        self.assertEqual(cell("Symbol"), "[sheet A]\n50 μm")
        self.assertEqual(cell("Arial"), "[sheet A]\n50 mm")

    def test_powerpoint_takes_letters_from_latin_and_private_characters_from_sym(self):
        def slide(fonts: str) -> str:
            runs = f"<a:r><a:rPr>{fonts}</a:rPr><a:t>m é \uf0e0</a:t></a:r><a:br/><a:r><a:t>m</a:t></a:r>"
            return office("pptx", "ppt/presentation.xml", slide=f"<p:sld {P}><a:p>{runs}</a:p></p:sld>", presentation=(
                f'<p:presentation {P}><p:sldIdLst><p:sldId r:id="r1"/></p:sldIdLst></p:presentation>'))

        latin, sym = '<a:latin typeface="Symbol"/>', '<a:sym typeface="Wingdings"/>'
        for shown, fonts in (("μ ⎡ ◊", latin), ("m é →", sym), ("μ ⎡ →", latin + sym), ("m é \uf0e0", "")):
            with self.subTest(fonts):
                self.assertEqual(slide(fonts), f"[slide 1]\n{shown}\nm")

    def test_the_number_of_a_list_keeps_its_letters(self):
        paragraph = '<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr>{}</w:p>'
        numbering = (f'<w:numbering {W}><w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:start w:val="1"/>'
                     '<w:numFmt w:val="lowerLetter"/><w:lvlText w:val="%1)"/></w:lvl></w:abstractNum>'
                     '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>')
        links = f'<Relationship Id="n" Type="{MAIN}officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
        body = (paragraph.format(run(text("a"), ascii="Symbol", hAnsi="Symbol"))
                + paragraph.format('<w:r><w:sym w:font="Symbol" w:char="F062"/></w:r>'))
        document = f"<w:document {W}><w:body>{body}</w:body></w:document>"
        self.assertEqual(office("docx", "word/document.xml", links, document=document, numbering=numbering),
                         "a) α\nb) β")

    def test_a_long_font_name_is_not_read_again_for_every_text(self):
        class Name(str):
            def lower(self):
                raise AssertionError("copied")

        self.assertEqual(signs("m", Name("x" * 12), None, None), "m")

    def test_every_font_has_its_signs_in_place(self):
        for font, signs in {"Symbol": {"41": "Α", "7E": "∼", "A3": "≤", "D6": "√", "F2": "∫", "FE": "⎭"},
                            "Wingdings": {"4A": "☺", "81": "①", "F5": "⬁", "AB": "★", "FC": "✓", "FE": "☑"},
                            "Wingdings 2": {"50": "✓", "52": "☑", "A3": "⬜", "F9": "⁂"},
                            "Wingdings 3": {"21": "←", "70": "▲", "82": "▼"},
                            "Webdings": {"34": "⏵", "61": "✔", "FF": "🕊"}}.items():
            for code, sign in signs.items():
                with self.subTest(font=font, code=code):
                    self.assertEqual(named(f"F0{code}", font), sign)


if __name__ == "__main__":
    unittest.main()
