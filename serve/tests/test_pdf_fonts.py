"""PDFs whose East Asian fonts name a character map older than Unicode: the page holds the codes of that map."""
from __future__ import annotations

import io
import unittest
from types import SimpleNamespace
from unittest import mock

from serve.api import documents, pdf_fonts
from serve.tests.test_documents import anthropic_doc, make_pdf, pdf_object

KOREAN, JAPANESE = "제3조 월세는 800,000원이다.", "花子さんの英語。第3条の敷金は80,000円。"
SIMPLIFIED, TRADITIONAL = "第3条 租金为8,000元。", "第3條 租金為8,000元。"
MAPS = (("KSCms-UHC", "cp949", KOREAN), ("KSCms-UHC-HW", "cp949", KOREAN), ("KSC-EUC", "euc_kr", KOREAN),
        ("90ms-RKSJ", "cp932", JAPANESE), ("90msp-RKSJ", "cp932", JAPANESE), ("EUC", "euc_jp", JAPANESE),
        ("GBK-EUC", "gbk", SIMPLIFIED), ("GBKp-EUC", "gbk", SIMPLIFIED), ("ETen-B5", "big5", TRADITIONAL),
        ("B5pc", "big5", TRADITIONAL), ("HKscs-B5", "big5hkscs", TRADITIONAL))


def stream(content: bytes):
    from pypdf.generic import DecodedStreamObject
    out = DecodedStreamObject()
    out.set_data(content)
    return out


def read(cmap: str, codes: bytes, table: dict[bytes, str] | None = None) -> str:
    """The page that arrives when its text is `codes` in a font that names the character map `cmap` and has this table."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf(["Rent"]))))
    page = writer.pages[0]
    page[NameObject("/Contents")] = writer._add_object(stream(b"BT /F1 12 Tf 72 720 Td <" + codes.hex().encode() + b"> Tj ET"))
    glyphs = {"/Type": "/Font", "/Subtype": "/CIDFontType2", "/BaseFont": "/Face", "/DW": 1000,
              "/CIDSystemInfo": {"/Registry": "Adobe", "/Ordering": "Any", "/Supplement": 1}}
    font = {"/Type": "/Font", "/Subtype": "/Type0", "/BaseFont": f"/Face-{cmap}", "/Encoding": f"/{cmap}",
            "/DescendantFonts": [glyphs]}
    if table:
        lines = [f"<{code.hex()}> <{text.encode('utf-16-be').hex()}>".encode() for code, text in table.items()]
        font["/ToUnicode"] = writer._add_object(stream(b"%d beginbfchar\n%s\nendbfchar" % (len(lines), b"\n".join(lines))))
    page["/Resources"]["/Font"][NameObject("/F1")] = pdf_object(font)
    out = io.BytesIO()
    writer.write(out)
    documents._cache.clear()
    items = documents.expand_documents([anthropic_doc(out.getvalue(), "lease.pdf")])
    return "".join(i["text"] for i in items).removeprefix('<document name="lease.pdf" pages="1">\n[page 1]\n').removesuffix("\n</document>")


class OlderCharacterMaps(unittest.TestCase):
    def test_a_page_is_read_in_the_codes_its_font_names(self):
        for cmap, codec, text in (*MAPS, ("UniKS-UCS2", "utf-16-be", KOREAN)):
            for way in "HV":
                with self.subTest(cmap=f"{cmap}-{way}"):
                    self.assertEqual(read(f"{cmap}-{way}", text.encode(codec)), text)

    def test_a_table_of_the_characters_goes_by_their_codes(self):
        for cmap, codec, text in MAPS:
            with self.subTest(cmap=cmap):
                self.assertEqual(read(f"{cmap}-H", text.encode(codec), {c.encode(codec): c for c in text}), text)

    def test_a_code_that_the_codec_does_not_have_changes_no_other(self):
        self.assertEqual(read("ETen-B5-H", b"TAX", {b"\xc8\x41": "\u041c"}), "TAX")          # the second byte is an A

    def test_the_table_comes_before_the_map(self):
        price = b"\\80,000"                  # a Japanese font draws this code as a yen sign, and a table says so
        self.assertEqual(read("90msp-RKSJ-H", price), "\\80,000")
        self.assertEqual(read("90msp-RKSJ-H", price, {b"\\": "¥"}), "¥80,000")
        self.assertEqual(read("90msp-RKSJ-H", "高".encode("cp932"), {"高".encode("cp932"): "髙"}), "髙")


class FontsReadOnce(unittest.TestCase):
    def read(self, pages: list[tuple[str, int]], direct: bool = False) -> tuple[list[str], int]:
        """The texts that arrive of pages, each with a text and the number of its font, and how many tables pypdf read for them.
        A font's table has 65,536 characters, as that of Tesseract's font, and moves the letters by the font's number."""
        from pypdf import PdfReader, PdfWriter, _cmap
        from pypdf.generic import NameObject
        writer, fonts = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf(["Rent"] * len(pages))))), {}
        for page, (text, n) in zip(writer.pages, pages):
            if n not in fonts:
                table = b"1 begincodespacerange <0000> <ffff> endcodespacerange 1 beginbfrange <0000> <ffff> <%04x> endbfrange" % n
                glyphs = {"/Type": "/Font", "/Subtype": "/CIDFontType2", "/BaseFont": "/Face", "/DW": 500,
                          "/CIDSystemInfo": {"/Registry": "Adobe", "/Ordering": "Identity", "/Supplement": 0}}
                fonts[n] = pdf_object({"/Type": "/Font", "/Subtype": "/Type0", "/BaseFont": "/Face", "/Encoding": "/Identity-H",
                                       "/DescendantFonts": [glyphs], "/ToUnicode": writer._add_object(stream(table))})
                fonts[n] = fonts[n] if direct else writer._add_object(fonts[n])
            codes = "".join(f"{ord(c) - n:04x}" for c in text)
            page[NameObject("/Contents")] = writer._add_object(stream(f"BT /F1 12 Tf 72 720 Td <{codes}> Tj ET".encode()))
            page["/Resources"][NameObject("/Font")] = pdf_object({"/F1": fonts[n]})
        out = io.BytesIO()
        writer.write(out)
        documents._cache.clear()
        with mock.patch.object(_cmap, "_parse_to_unicode", wraps=_cmap._parse_to_unicode) as tables:
            item, = documents.expand_documents([anthropic_doc(out.getvalue(), "scan.pdf")])
        return [part.split("\n")[1] for part in item["text"].split("[page ")[1:]], tables.call_count

    def test_one_that_every_page_uses(self):
        self.assertEqual(self.read([("first", 0), ("second", 0), ("third", 0)]), (["first", "second", "third"], 1))

    def test_others_of_the_same_name_are_told_apart(self):
        self.assertEqual(self.read([("first", 0), ("second", 1), ("third", 0), ("fourth", 1)]),
                         (["first", "second", "third", "fourth"], 2))
        self.assertEqual(self.read([("first", 0), ("second", 1)], direct=True), (["first", "second"], 2))

    def test_a_file_keeps_no_more_than_so_many_characters(self):
        pages = [(f"page {k}", k) for k in (0, 1, 2, 2, 0, 0)]
        with mock.patch.object(pdf_fonts, "MAX_KEPT", 3 * 65536):       # the encoding's name counts, too
            self.assertEqual(self.read(pages), ([text for text, _ in pages], 4))      # the third makes the first two go
        # a font with codes of one byte has its 256 characters in the encoding, and often no other table
        file, read = SimpleNamespace(), mock.Mock(side_effect=lambda font: (dict.fromkeys(range(256), "a"), {}))
        for k in range(3000):
            pdf_fonts._once(read, SimpleNamespace(indirect_reference=SimpleNamespace(pdf=file, idnum=k, generation=0)))
        self.assertEqual(read.call_count, 3000)
        self.assertLessEqual(256 * (len(file.font_tables) - 1), pdf_fonts.MAX_KEPT)


if __name__ == "__main__":
    unittest.main()
