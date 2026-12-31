"""PDFs whose East Asian fonts name a character map older than Unicode: the page holds the codes of that map."""
from __future__ import annotations

import io
import unittest

from serve.api import documents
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


if __name__ == "__main__":
    unittest.main()
