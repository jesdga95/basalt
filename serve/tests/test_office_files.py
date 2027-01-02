"""Office (.docx, .pptx, .xlsx) document expansion tests (split from test_documents.py)."""
import io
import struct
import unittest
import zipfile
from unittest import mock

from serve.api import documents
from serve.api.responses import input_messages
from serve.tests.test_documents import A, PR, R, S, W, anthropic_doc, b64


def office(parts: dict) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, text in parts.items():
            z.writestr(path, text)
    return out.getvalue()


DOCX = office({"word/document.xml": f'<w:document {W}><w:body>'
               '<w:p><w:r><w:t>Spec</w:t></w:r></w:p>'
               '<w:p><w:r><w:t xml:space="preserve">Port </w:t></w:r><w:r><w:t>9473</w:t><w:tab/><w:t>fixed</w:t></w:r></w:p>'
               '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>key</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>value</w:t></w:r></w:p>'
               '</w:tc></w:tr><w:tr><w:tc><w:p><w:r><w:t>workers</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>6</w:t>'
               '</w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'})
PPTX = office({"ppt/presentation.xml": f'<p:presentation xmlns:p="x" {R}><p:sldIdLst><p:sldId r:id="rId3"/>'
               '<p:sldId r:id="rId2"/></p:sldIdLst></p:presentation>',
               "ppt/_rels/presentation.xml.rels": f'<Relationships {PR}><Relationship Id="rId2" Target="slides/slide1.xml"/>'
               '<Relationship Id="rId3" Target="slides/slide2.xml"/></Relationships>',
               "ppt/slides/slide1.xml": f'<p:sld xmlns:p="x" {A}><a:p><a:r><a:t>Second in order</a:t></a:r></a:p></p:sld>',
               "ppt/slides/slide2.xml": f'<p:sld xmlns:p="x" {A}><a:p><a:r><a:t>Roadmap</a:t></a:r></a:p>'
               '<a:p><a:r><a:t>Ship </a:t></a:r><a:r><a:t>documents</a:t></a:r></a:p></p:sld>'})
XLSX = office({"xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="Sales" r:id="rId1"/></sheets></workbook>',
               "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
               'Target="worksheets/sheet1.xml"/></Relationships>',
               "xl/sharedStrings.xml": f'<sst {S}><si><t>Region</t></si><si><t>Units</t></si><si><t>South</t></si></sst>',
               "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>'
               '<row><c t="s"><v>2</v></c><c><v>52</v></c><c t="b"><v>1</v></c><c t="inlineStr"><is><t>top</t></is></c>'
               '</row></sheetData></worksheet>'})


class OfficeFiles(unittest.TestCase):
    def read(self, data: bytes, media: str = "", name: str = "f") -> str:
        return documents.expand_documents([anthropic_doc(data, name, media)])[0]["text"]

    def test_word(self):
        self.assertEqual(self.read(DOCX, name="spec.docx"),
                         '<document name="spec.docx">\nSpec\nPort 9473\tfixed\nkey | value\nworkers | 6\n</document>')

    def test_resent_office_file_reuses_only_the_text_and_count(self):
        documents._cache.clear()
        self.addCleanup(documents._cache.clear)
        media = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        with mock.patch.object(documents, "_read_office", wraps=documents._read_office) as parse:
            first = self.read(PPTX, name="first.pptx")
            block = anthropic_doc(PPTX, "second.pptx", media)
            block["context"] = "Read slide two"
            second = documents.expand_documents([block])[0]["text"]
            header = '<document name="second.pptx" slides="2">\n<context>Read slide two</context>\n'
            self.assertEqual(second, header + first.split("\n", 1)[1])
            with self.assertRaisesRegex(ValueError, "pages"):
                documents.expand_documents([{**block, "pages": "1"}])
            with self.assertRaisesRegex(ValueError, "media type"):
                self.read(PPTX, "application/other")
            self.assertEqual(parse.call_count, 1)

    def test_large_or_unreadable_office_files_are_not_cached(self):
        documents._cache.clear()
        self.addCleanup(documents._cache.clear)
        broken = office({"word/document.xml": "<broken"})
        with mock.patch.object(documents, "_OFFICE_CACHE_CHARS", 8):
            for _ in range(2):
                self.assertIn("workers", self.read(DOCX))
                with self.assertRaisesRegex(ValueError, "could not be read"):
                    self.read(broken)
            self.assertFalse(documents._cache)

    def test_unsupported_source_type_names_url(self):
        part = {"type": "document", "source": {"type": "ftp"}}
        with self.assertRaisesRegex(ValueError, r"base64, text, content and url are"):
            documents.expand_documents([part])

    def test_word_non_breaking_hyphen(self):
        body = ("<w:p><w:r><w:t>read</w:t><w:noBreakHyphen/><w:t>only</w:t></w:r></w:p>"
                "<w:p><w:r><w:t>2026</w:t><w:noBreakHyphen/><w:t>12</w:t><w:noBreakHyphen/><w:t>30</w:t></w:r></w:p>")
        data = office({"word/document.xml": f'<w:document {W}><w:body>{body}</w:body></w:document>'})
        self.assertEqual(self.read(data, name="spec.docx"),
                         '<document name="spec.docx">\nread-only\n2026-12-30\n</document>')

    def test_word_keeps_the_word_without_the_reading_above_it(self):
        def run(text):
            return f"<w:r><w:t>{text}</w:t></w:r>"

        def ruby(reading, base):
            return (f"<w:r><w:ruby><w:rubyPr/><w:rt>{reading}</w:rt>"
                    f"<w:rubyBase>{base}</w:rubyBase></w:ruby></w:r>")

        name = ruby(run("た") + run("なか"), run("田") + run("中"))
        cell = ruby(run("カメラ"), run("カメラ"))
        body = (f'<w:p>{run("担当：")}{name}{run("さん")}</w:p>'
                f'<w:tbl><w:tr><w:tc><w:p>{cell}</w:p></w:tc><w:tc><w:p>{run("たなか")}</w:p></w:tc></w:tr></w:tbl>')
        data = office({"word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>"})
        self.assertEqual(self.read(data, name="names.docx"),
                         '<document name="names.docx">\n担当：田中さん\nカメラ | たなか\n</document>')

    def test_word_text_arrives_once_and_in_place(self):
        def p(text: str) -> str:
            return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"

        def control(inner: str) -> str:
            return f"<w:sdt><w:sdtPr/><w:sdtContent>{inner}</w:sdtContent></w:sdt>"

        def table(*rows) -> str:
            return "<w:tbl>" + "".join(r if r.startswith("<w:sdt>") else f"<w:tr>{r}</w:tr>" for r in rows) + "</w:tbl>"

        def tc(inner: str) -> str:
            return f"<w:tc>{inner}</w:tc>"

        def box(inner: str) -> str:            # a text box as Word writes it: the drawing, and again for old readers
            return (f"<w:r><mc:AlternateContent><mc:Choice><w:drawing><w:txbxContent>{inner}</w:txbxContent></w:drawing></mc:Choice>"
                    f"<mc:Fallback><w:pict><w:txbxContent>{inner}</w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r>")
        run = "<w:r><w:t>Revenue fell.</w:t></w:r>"
        for name, body, want in (
                ("a control", p("a") + control(p("in")) + p("b"), "a\nin\nb"),
                ("a control in a control, around a table", control(control(table(tc(p("k")) + tc(p("v"))))), "k | v"),
                ("a control around a row and a cell", table(tc(p("k")) + tc(p("v")), control(f"<w:tr>{control(tc(p('x')))}{tc(p('y'))}</w:tr>")),
                 "k | v\nx | y"),
                ("a text box before the paragraph's text", "<w:p>" + box(p("one") + p("two")) + run + "</w:p>", "one\ntwo\nRevenue fell."),
                ("a text box in a cell", table(tc("<w:p>" + run + box(p("note")) + "</w:p>") + tc(p("z"))), "Revenue fell.\nnote | z"),
                ("a table in a cell", table(tc(p("outer") + table(tc(p("q1")) + tc(p("10")), tc(p("q2")) + tc(p("20")))) + tc(p("done"))),
                 "outer q1 10; q2 20 | done"),
                ("tracked changes", "<w:p><w:del><w:r><w:delText>old</w:delText><w:br/></w:r>" + box(p("gone")) + "</w:del><w:ins><w:r><w:t>new"
                 "</w:t></w:r></w:ins></w:p><w:p><w:moveFrom><w:r><w:t>moved</w:t></w:r></w:moveFrom></w:p>" + p("b")
                 + "<w:p><w:moveTo><w:r><w:t>moved</w:t></w:r></w:moveTo></w:p>", "new\n\nb\nmoved")):
            with self.subTest(name):
                data = office({"word/document.xml": f'<w:document {W} xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
                                                    f"<w:body>{body}</w:body></w:document>"})
                self.assertEqual(self.read(data, name="d.docx"), f'<document name="d.docx">\n{want}\n</document>')

    def test_powerpoint_in_presentation_order(self):
        self.assertEqual(self.read(PPTX, name="deck.pptx"), '<document name="deck.pptx" slides="2">\n[slide 1]\n'
                         'Roadmap\nShip documents\n\n[slide 2]\nSecond in order\n</document>')

    def test_powerpoint_soft_line_breaks(self):
        # Shift+Enter within a PowerPoint paragraph is an a:br, not another a:p.
        data = office({"ppt/presentation.xml": f'<p:presentation xmlns:p="x" {R}><p:sldIdLst><p:sldId r:id="rId1"/></p:sldIdLst></p:presentation>',
                       "ppt/_rels/presentation.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" Target="slides/slide1.xml"/></Relationships>',
                       "ppt/slides/slide1.xml": f'<p:sld xmlns:p="x" {A}><a:p><a:r><a:t>Memory: </a:t></a:r>'
                       '<a:r><a:t>8 GB</a:t></a:r><a:br/><a:r><a:t>System RAM: 32 GB</a:t></a:r></a:p>'
                       '<a:p><a:r><a:t>Next paragraph</a:t></a:r></a:p></p:sld>'})
        self.assertEqual(self.read(data, name="spec.pptx"), '<document name="spec.pptx" slides="1">\n[slide 1]\n'
                         'Memory: 8 GB\nSystem RAM: 32 GB\nNext paragraph\n</document>')

    def test_excel(self):
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        self.assertEqual(self.read(XLSX, media, "q3.xlsx"), '<document name="q3.xlsx" sheets="1">\n[sheet Sales]\n'
                         'Region | Units\nSouth | 52 | TRUE | top\n</document>')

    def test_excel_counts_the_workbook_once_against_both_limits(self):
        with zipfile.ZipFile(io.BytesIO(XLSX)) as z:
            parts = len(z.infolist())
            size = sum(p.file_size for p in z.infolist())
        for limit, total, reason in (("MAX_OFFICE_PARTS", parts, "more than"), ("MAX_OFFICE_BYTES", size, "larger than")):
            with self.subTest(limit), mock.patch.object(documents, limit, total):
                self.assertIn("[sheet Sales]\nRegion | Units\nSouth | 52 | TRUE | top\n", self.read(XLSX, name="q3.xlsx"))
            with self.subTest(limit), mock.patch.object(documents, limit, total - 1):
                with self.assertRaisesRegex(ValueError, reason):
                    self.read(XLSX, name="q3.xlsx")

    def test_reading_a_sheet_twice_still_counts_twice(self):
        data = office({"xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="A" r:id="r1"/>'
                       '<sheet name="B" r:id="r1"/></sheets></workbook>',
                       "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="r1" '
                       'Target="worksheets/sheet1.xml"/></Relationships>',
                       "xl/worksheets/sheet1.xml": f"<worksheet {S}><sheetData><row><c><v>42</v></c></row></sheetData></worksheet>"})
        with mock.patch.object(documents, "MAX_OFFICE_PARTS", 4):
            self.assertIn("[sheet A]\n42\n\n[sheet B]\n42", self.read(data, name="both.xlsx"))
        with mock.patch.object(documents, "MAX_OFFICE_PARTS", 3):
            with self.assertRaisesRegex(ValueError, "more than 3 XML parts"):
                self.read(data, name="both.xlsx")

    def test_excel_blank_cells_keep_their_columns(self):
        # As Excel writes a sheet: every cell names its place and a blank cell is not stored. Kim has no Feb, Lee only Mar.
        def sheet(rows: str) -> bytes:
            return office({"xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="Sales" r:id="rId1"/></sheets></workbook>',
                           "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
                           'Target="worksheets/sheet1.xml"/></Relationships>',
                           "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData>{rows}</sheetData></worksheet>'})

        def cell(ref: str, text) -> str:
            return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>' if isinstance(text, str) else f'<c r="{ref}"><v>{text}</v></c>'
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        rows = ('<row r="1">' + "".join(cell(f"{c}1", t) for c, t in zip("ABCD", ("Name", "Jan", "Feb", "Mar"))) + '</row>'
                '<row r="2">' + cell("A2", "Kim") + cell("B2", 120) + cell("D2", 95) + '</row>'
                '<row r="3">' + cell("A3", "Lee") + cell("D3", 210) + '</row>'
                '<row r="5">' + cell("C5", 80) + '<c r="D5" s="1"/></row>')
        self.assertEqual(self.read(sheet(rows), media, "sales.xlsx"), '<document name="sales.xlsx" sheets="1">\n[sheet Sales]\n'
                         'Name | Jan | Feb | Mar\nKim | 120 |  | 95\nLee |  |  | 210\n |  | 80\n</document>')
        # columns past Z, and a cell that names no column of a sheet follows the one before it
        far = '<row r="1">' + cell("A1", "a") + cell("AB1", "b") + '<c><v>1</v></c>' + cell("XFE1", "c") + cell("B1", "d") + '</row>'
        self.assertIn("a" + " | " * 27 + "b | 1 | c | d\n", self.read(sheet(far), media))
        # a fill or a border stores cells without text: they hold their place between values and add nothing after them
        styled = '<row r="1">' + cell("A1", "a") + '<c r="B1" s="1"/><c s="1"/>' + cell("D1", "d") + '<c r="XFD1" s="1"/></row>'
        styled += "".join(f'<row r="{k}"><c r="XFD{k}" s="1"/></row>' for k in range(2, 60))
        with mock.patch.object(documents, "MAX_OFFICE_BYTES", 20000):
            self.assertIn("[sheet Sales]\na |  |  | d\n</document>", self.read(sheet(styled), media))
        # the blank cells count against the text cap: the last column of every row is a megabyte of separators
        wide = "".join(f'<row r="{k}">' + cell(f"XFD{k}", 1) + '</row>' for k in range(1, 30))
        with mock.patch.object(documents, "MAX_OFFICE_BYTES", 1 << 20):
            with self.assertRaises(ValueError) as e:
                self.read(sheet(wide), media)
        self.assertIn("text of an Office file is larger", str(e.exception))

    def test_every_api_reads_them(self):
        data_url = "data:application/vnd.openxmlformats-officedocument.wordprocessingml.document;base64," + b64(DOCX)
        responses = input_messages({"input": [{"role": "user", "content": [
            {"type": "input_file", "filename": "spec.docx", "file_data": data_url}]}]})
        self.assertEqual(responses[0]["content"], self.read(DOCX, name="spec.docx"))

    def test_refusals(self):
        word = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        for data, media, words in ((b"PK\x03\x04 not a zip", word, "is not a Word (.docx) file"),
                                   (office({"other.xml": "<x/>"}), word, "is not a Word (.docx) file"),
                                   (office({"word/document.xml": "<broken"}), "", "could not be read as a docx file")):
            with self.assertRaises(ValueError) as e:
                self.read(data, media)
            self.assertIn(words, str(e.exception))
        with mock.patch.object(documents, "MAX_PART_BYTES", 100):
            with self.assertRaises(ValueError) as e:
                self.read(office({"word/document.xml": f"<w:document {W}>" + " " * 200 + "</w:document>"}))
            self.assertIn("larger than", str(e.exception))

    def test_relative_ooxml_targets_and_external_links_ignored(self):
        rel_pptx = office({
            "ppt/presentation.xml": f'<p:presentation xmlns:p="x" {R}><p:sldIdLst>'
            '<p:sldId r:id="rId1"/><p:sldId r:id="rId2"/><p:sldId r:id="rIdExt"/>'
            '<p:sldId r:id="rIdEsc"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": f'<Relationships {PR}>'
            '<Relationship Id="rId1" Target="./slides/slide1.xml"/>'
            '<Relationship Id="rId2" Target="../ppt/slides/slide2.xml"/>'
            '<Relationship Id="rIdExt" Target="https://example.com/x.xml" TargetMode="External"/>'
            '<Relationship Id="rIdEsc" Target="../../outside.xml"/></Relationships>',
            "ppt/slides/slide1.xml": f'<p:sld xmlns:p="x" {A}><a:p><a:r><a:t>One</a:t></a:r></a:p></p:sld>',
            "ppt/slides/slide2.xml": f'<p:sld xmlns:p="x" {A}><a:p><a:r><a:t>Two</a:t></a:r></a:p></p:sld>',
        })
        self.assertEqual(self.read(rel_pptx, name="rel.pptx"),
                         '<document name="rel.pptx" slides="2">\n[slide 1]\nOne\n\n[slide 2]\nTwo\n</document>')

    def test_zip_bomb_cumulative_bytes_parts_and_entries_caps(self):
        # Cumulative unpacked bytes across multiple slides (each < MAX_PART_BYTES) exceeds MAX_OFFICE_BYTES
        slide_xml = f'<p:sld xmlns:p="x" {A}><a:p><a:r><a:t>' + ("A" * 200) + '</a:t></a:r></a:p></p:sld>'
        multi_slide = office({
            "ppt/presentation.xml": f'<p:presentation xmlns:p="x" {R}><p:sldIdLst>'
            + "".join(f'<p:sldId r:id="rId{k}"/>' for k in range(1, 5)) + '</p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": f'<Relationships {PR}>'
            + "".join(f'<Relationship Id="rId{k}" Target="slides/slide{k}.xml"/>' for k in range(1, 5))
            + '</Relationships>',
            **{f"ppt/slides/slide{k}.xml": slide_xml for k in range(1, 5)},
        })
        with mock.patch.object(documents, "MAX_OFFICE_BYTES", 800):
            with self.assertRaises(ValueError) as e:
                self.read(multi_slide, name="bomb.pptx")
            self.assertIn("larger than", str(e.exception))
        # Repeated references to the same slide hit MAX_OFFICE_PARTS
        with mock.patch.object(documents, "MAX_OFFICE_PARTS", 4):
            with self.assertRaises(ValueError) as e:
                self.read(multi_slide, name="many.pptx")
            self.assertIn("more than", str(e.exception))
        # Archive entry count cap
        with mock.patch.object(documents, "MAX_OFFICE_ENTRIES", 3):
            with self.assertRaises(ValueError) as e:
                self.read(multi_slide, name="entries.pptx")
            self.assertIn("too many entries", str(e.exception))

    def test_the_entry_cap_holds_before_the_central_directory_is_read(self):
        # A central directory of 12000 records whose end record claims one: the cap is on what is in the
        # directory, and no entry object is made for an archive that is over it.
        records = b"".join(struct.pack("<I6H3I5H2I", 0x02014B50, 20, 20, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0) + b"x"
                           for _ in range(12000))
        end = struct.pack("<I4H2IH", 0x06054B50, 0, 0, 1, 1, len(records), 0, 0)
        bomb = b"PK\x03\x04" + records + end
        self.assertEqual(len(zipfile.ZipFile(io.BytesIO(bomb)).infolist()), 12000)
        with mock.patch.object(documents.zipfile, "ZipFile", side_effect=AssertionError("the directory was read")):
            with self.assertRaises(ValueError) as e:
                self.read(bomb, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "bomb.xlsx")
        self.assertIn("too many entries", str(e.exception))

    def test_repeated_shared_strings_cannot_outgrow_the_text_cap(self):
        # One 1000-character shared string named by every cell: the file stays a few KB while its text is 100 KB,
        # and the cap on the text holds for the whole workbook, not for each sheet of it.
        def book(sheets: int, cells: int) -> bytes:
            names = "".join(f'<sheet name="S{k}" r:id="rId1"/>' for k in range(sheets))
            return office({
                "xl/workbook.xml": f'<workbook {S} {R}><sheets>{names}</sheets></workbook>',
                "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
                'Target="worksheets/sheet1.xml"/></Relationships>',
                "xl/sharedStrings.xml": f'<sst {S}><si><t>{"A" * 1000}</t></si></sst>',
                "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row>' + '<c t="s"><v>0</v></c>' * cells
                + '</row></sheetData></worksheet>'})
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        with mock.patch.object(documents, "MAX_OFFICE_BYTES", 20000):
            self.assertIn("A" * 1000, self.read(book(1, 15), media))
            for sheets, cells in ((1, 100), (3, 15)):
                with self.subTest(sheets=sheets, cells=cells):
                    with self.assertRaises(ValueError) as e:
                        self.read(book(sheets, cells), media)
                    self.assertIn("text of an Office file is larger", str(e.exception))
