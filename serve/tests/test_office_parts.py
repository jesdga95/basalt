"""Office files that are not laid out as Word, PowerPoint and Excel usually do it: saved as Strict Open XML, or with other names for
their parts."""
from __future__ import annotations

import html
import io
import re
import unittest
import zipfile

from serve.api import documents
from serve.tests.test_documents import DOCX, PPTX, PR, R, S, W, XLSX, anthropic_doc, office

DOCUMENT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"


def parts(data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {name: z.read(name).decode() for name in z.namelist()}


def strict(files: dict) -> bytes:
    """The file as the Office programs save it as Strict Open XML, which leaves the names of a package's own lists as they are."""
    return office({name: re.sub(r"http://schemas\.openxmlformats\.org/((?!package)\w+)/2006/", r"http://purl.oclc.org/ooxml/\1/", text)
                   for name, text in files.items()})


def names(target: str, kind: str = DOCUMENT) -> dict:
    """The list in which a file names its main part."""
    return {"_rels/.rels": f'<Relationships {PR}><Relationship Id="rId2" Type="{kind}" Target="{target}"/></Relationships>'}


class OfficeParts(unittest.TestCase):
    def read(self, data: bytes, media: str = "") -> str:
        return documents.expand_documents([anthropic_doc(data, "f", media)])[0]["text"]

    def test_strict_files_read_like_the_usual_ones(self):
        for kind, data in (("Word", DOCX), ("PowerPoint", PPTX), ("Excel", XLSX)):
            with self.subTest(kind):
                usual = self.read(data)
                self.assertGreater(len(usual), 60)
                self.assertEqual(self.read(strict(parts(data))), usual)
        told = 'It starts with &lt;w:document xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/main"&gt;'        # a text about the format
        for write in (office, strict):
            text = self.read(write({"word/document.xml": f"<w:document {W}><w:body><w:p><w:r><w:t>{told}</w:t></w:r></w:p></w:body></w:document>"}))
            self.assertIn(told, html.escape(text, quote=False))

    def test_cdata_keeps_a_quoted_namespace(self):
        told = 'Example:\n<w:document xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/main">'
        xml = f"<w:document {W}><w:body><w:p><w:r><w:t><![CDATA[{told}]]></w:t></w:r></w:p></w:body></w:document>"
        for write in (office, strict):
            with self.subTest(format=write.__name__):
                self.assertIn(told, self.read(write({"word/document.xml": xml})))

    def test_dates_that_are_written_out(self):
        def read(form: int, moment: str, settings: str = 'dateCompatibility="0"', write=strict) -> str:
            text = self.read(write({
                "xl/workbook.xml": f'<workbook {S} {R}><workbookPr {settings}/><sheets><sheet name="S" r:id="rId1"/></sheets></workbook>',
                "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
                "xl/styles.xml": f'<styleSheet {S}><cellXfs><xf numFmtId="0"/><xf numFmtId="{form}"/></cellXfs></styleSheet>',
                "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row><c s="1" t="d"><v>{moment}</v></c></row></sheetData></worksheet>'}))
            return text.split("[sheet S]\n")[1].removesuffix("\n</document>")

        for form, moment, want in (
                (14, "2026-12-31", "2026-12-31"), (22, "2026-12-31T14:30:00.00000293366611125", "2026-12-31 14:30"), (22, "2026-12-31T06:00:00Z",
                 "2026-12-31 06:00"), (20, "14:29:59.9999999999968050", "14:30"), (47, "00:01:23.40019200", "00:01:23.4"),
                (20, "14:30:00+05:00", "14:30"), (20, "14:30:00-05:00", "14:30"), (22, "2026-12-31T14:30:00-05:00", "2026-12-31 14:30"),
                (20, "1899-12-30", "00:00"), (46, "PT36H0M0.000S", "36:00"), (46, "PT78H15M30.000S", "78:15:30"), (46, "PT90M0.000S", "01:30"),
                (46, "PT5400.000S", "01:30"), (14, "1899-12-31", "1900-01-01"), (14, "1900-02-27", "1900-02-28"), (14, "1900-03-01", "1900-03-01"),
                # what the cell has where its style shows no date, and what is no date
                (0, "2026-12-31", "2026-12-31"), (14, "soon", "soon"), (14, "PT9999999999999H0M0S", "PT9999999999999H0M0S")):
            with self.subTest(form=form, moment=moment):
                self.assertEqual(read(form, moment), want)
        for form, moment, want in ((14, "2031-01-01", "2031-01-01"), (22, "2031-01-01T06:00:00.000", "2031-01-01 06:00"), (20, "14:30:00", "14:30"),
                                   (20, "1904-01-01", "00:00"), (46, "PT35124H0M0.000S", "36:00")):
            with self.subTest("from 1904", form=form, moment=moment):
                self.assertEqual(read(form, moment, 'date1904="1" dateCompatibility="0"'), want)
        for form, moment, want in ((14, "1900-01-01", "1900-01-01"), (14, "1900-02-28", "1900-02-28"), (14, "1900-03-01", "1900-03-01"),
                                   (14, "2026-12-31", "2026-12-31"), (20, "1899-12-30T14:30:00", "14:30"), (20, "1899-12-30", "00:00"),
                                   (20, "14:30:00+05:00", "14:30"), (20, "14:30:00-05:00", "14:30")):
            with self.subTest("a usual workbook of a program that writes dates out", form=form, moment=moment):
                self.assertEqual(read(form, moment, "", office), want)

    def test_parts_with_other_names(self):
        def other(data: bytes, **renamed) -> dict:
            files = parts(data)
            for old, new in renamed.items():
                files = {name.replace(f"{old}.xml", f"{new}.xml"): text for name, text in files.items()}
            return files

        def deeper(data: bytes, top: str, main: str) -> dict:
            """The file with its parts one folder further down, and an older copy of them in the usual place."""
            files = parts(data)
            return names(f"{top}/sub/{main}") | {name: re.sub("<(a:)?t>", r"\g<0>Old ", text) for name, text in files.items()} | {
                name.replace(f"{top}/", f"{top}/sub/", 1): text for name, text in files.items()}

        word, slides = other(DOCX, document="document2"), other(PPTX, presentation="presentation2")
        for kind, usual, files in (
                ("Word for the web", DOCX, names("word/document2.xml") | word),
                ("a target from the root", DOCX, names("/word/document2.xml") | word),
                ("a strict file", DOCX, names("word/document2.xml", "http://purl.oclc.org/ooxml/officeDocument/relationships/officeDocument") | word),
                ("PowerPoint", PPTX, names("ppt/presentation2.xml") | slides),
                ("beside an old one", DOCX, names("word/document2.xml") | word | {"word/document.xml": f"<w:document {W}/>"}),
                ("Excel", XLSX, names("xl/workbook3.xml") | other(XLSX, workbook="workbook3")),
                ("PowerPoint in a folder below", PPTX, deeper(PPTX, "ppt", "presentation.xml")),
                ("Excel in a folder below", XLSX, deeper(XLSX, "xl", "workbook.xml")),
                ("a capital letter", XLSX, names("xl/workbook.xml") | other(XLSX, sharedStrings="SharedStrings")),
                ("other capital letters", XLSX, names("XL/Workbook.xml") | other(XLSX, sheet1="Sheet1", workbook="WorkBook"))):
            with self.subTest(kind):
                self.assertEqual(self.read(office(files)), self.read(usual))

    def test_a_workbook_names_its_words_and_styles(self):
        kind = DOCUMENT.rpartition("/")[0]
        text = self.read(office({
            "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="S" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" Type="{kind}/worksheet" Target="worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId2" Type="{kind}/sharedStrings" Target="/xl/Words.xml"/><Relationship Id="rId3" Type="{kind}/styles" '
            'Target="styles2.xml"/></Relationships>',
            "xl/words.xml": f"<sst {S}><si><t>Kim</t></si></sst>", "xl/sharedStrings.xml": f"<sst {S}><si><t>of an older copy</t></si></sst>",
            "xl/styles2.xml": f'<styleSheet {S}><cellXfs><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>',
            "xl/styles.xml": f"<styleSheet {S}/>",
            "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row><c t="s"><v>0</v></c><c s="1"><v>46387</v></c></row>'
            '</sheetData></worksheet>'}))
        self.assertIn("\nKim | 2026-12-31\n", text)

    def test_the_usual_name_is_read_where_the_file_names_no_other(self):
        for kind, start in (("damaged", {"_rels/.rels": "<Relationships"}), ("a part that is not there", names("word/document9.xml")),
                            ("no target", names("")), ("other parts only", names("docProps/app.xml", "extended-properties")),
                            ("a list as large as a bomb", {"_rels/.rels": names("word/document2.xml")["_rels/.rels"] + " " * (2 << 20)})):
            with self.subTest(kind):
                self.assertEqual(self.read(office({"word/document2.xml": f"<w:document {W}/>"} | start | parts(DOCX))), self.read(DOCX))
        with self.assertRaisesRegex(ValueError, "is not a Excel"):                                   # a binary workbook
            self.read(office(names("xl/workbook.bin") | {"xl/workbook.bin": "x"}),
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


if __name__ == "__main__":
    unittest.main()
