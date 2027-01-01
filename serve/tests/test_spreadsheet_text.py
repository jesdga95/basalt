"""The text of an Excel file's cells, without what the file keeps beside it."""
from __future__ import annotations

import unittest

from serve.api import documents
from serve.tests.test_documents import PR, R, S, anthropic_doc, office


class SpreadsheetText(unittest.TestCase):
    def read(self, strings: str, rows: str) -> str:
        """The rows of a sheet as the model gets them; `strings` are the workbook's shared strings."""
        data = office({"xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="Names" r:id="rId1"/></sheets></workbook>',
                       "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
                       'Target="worksheets/sheet1.xml"/></Relationships>',
                       "xl/sharedStrings.xml": f"<sst {S}>{strings}</sst>",
                       "xl/worksheets/sheet1.xml": f"<worksheet {S}><sheetData>{rows}</sheetData></worksheet>"})
        text = documents.expand_documents([anthropic_doc(data, "names.xlsx", "")])[0]["text"]
        return text.split("[sheet Names]\n")[1].removesuffix("\n</document>")

    def test_escaped_text_in_shared_and_inline_strings(self):
        for stored, want in (
                ("<t>Line 1_x000D_&#10;Line 2</t>", "Line 1\r\nLine 2"),
                ("<t>literal _x005F_x0041_ and _x005F_x000D_</t>", "literal _x0041_ and _x000D_"),
                ("<t>_x0001__x00e9_ 日本語 😀</t>", "\x01é 日本語 😀"),
                ("<t>_xD83D__xDE00_ _xD83D_</t>", "😀 �"),
                ("<r><t>_x00</t></r><r><t>41_</t></r>", "_x0041_"),
                ("<t>_x0Z01_</t>", "_x0Z01_")):
            with self.subTest(stored):
                row = (f'<row><c t="s"><v>0</v></c><c t="inlineStr"><is>{stored}</is></c>'
                       '<c t="str"><f>A1</f><v>literal _x0041_</v></c></row>')
                text = self.read(f"<si>{stored}</si>", row)
                self.assertEqual(text, f"{want} | {want} | literal _x0041_")
                text.encode("utf-8")

    def test_a_reading_is_not_part_of_the_text(self):
        # As Excel writes it: the kana typed for a Japanese word stand in an rPh, after the text or the runs it is split into
        def reading(kana: str, start: int, end: int) -> str:
            return f'<rPh sb="{start}" eb="{end}"><t>{kana}</t></rPh>'
        font = '<phoneticPr fontId="1"/>'
        for name, string, want in (
                ("one word", f"<t>氏名</t>{reading('シメイ', 0, 2)}{font}", "氏名"),
                ("two words in two runs", '<r><t>田中</t></r><r><rPr><b/></rPr><t xml:space="preserve"> 太郎</t></r>'
                 f"{reading('タナカ', 0, 2)}{reading('タロウ', 3, 5)}{font}", "田中 太郎"),
                ("the text is the same kana", f"<t>カメラ</t>{reading('カメラ', 0, 3)}{font}", "カメラ"),
                ("spaces around the text", f'<t xml:space="preserve"> 東京 </t>{reading("トウキョウ", 1, 3)}{font}', " 東京 "),
                ("a reading before the text", f"{reading('シメイ', 0, 2)}<t>氏名</t>", "氏名"),
                ("a reading and no text", f"<t/>{reading('カナ', 0, 2)}{font}", ""),
                ("no reading", f"<t>大阪</t>{font}", "大阪")):
            with self.subTest(name):
                # shared, in the cell itself, and last a formula that asks for a reading: there it is what the sheet shows
                row = (f'<row><c t="s"><v>0</v></c><c t="inlineStr"><is>{string}</is></c>'
                       '<c t="str"><f>PHONETIC(A1)</f><v>ヨミ</v></c></row>')
                self.assertEqual(self.read(f"<si>{string}</si>", row), f"{want} | {want} | ヨミ")


if __name__ == "__main__":
    unittest.main()
