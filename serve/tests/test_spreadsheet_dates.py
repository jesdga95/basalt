"""Dates and times in an Excel file: a cell holds a number, and the number format of its style tells it from any other."""
from __future__ import annotations

import unittest
from xml.sax.saxutils import quoteattr

from serve.api import documents
from serve.tests.test_documents import PR, R, S, anthropic_doc, office


class SpreadsheetDates(unittest.TestCase):
    def test_excel_dates_and_times(self):
        # A sheet stores a date as a number of days and a time as a part of a day; only the number format of the cell's style tells
        # them from other numbers. A format is an id of its own or a code the workbook gives an id.
        def read(form, cell: str, settings: str = "") -> str:
            code = f'<numFmts><numFmt numFmtId="176" formatCode={quoteattr(form)}/></numFmts>' if isinstance(form, str) else ""
            data = office({"xl/workbook.xml": f'<workbook {S} {R}>{settings}<sheets><sheet name="S" r:id="rId1"/></sheets></workbook>',
                           "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" '
                           'Target="worksheets/sheet1.xml"/></Relationships>',
                           "xl/styles.xml": f'<styleSheet {S}>{code}<cellStyleXfs count="1"><xf numFmtId="14"/></cellStyleXfs>'
                           f'<cellXfs><xf numFmtId="0"/><xf numFmtId="{176 if code else form}"/></cellXfs></styleSheet>',
                           "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row>{cell}</row></sheetData></worksheet>'})
            text = documents.expand_documents([anthropic_doc(data, "b.xlsx", "")])[0]["text"]
            return text.split("[sheet S]\n")[1].removesuffix("\n</document>")
        for form, value, want in (
                # an id alone: a date, a time, both, a time past 24 hours, parts of a second, and the East Asian ids
                (14, "46387", "2026-12-31"), (17, "46357", "2026-12-01"), (20, "0.604166666666667", "14:30"), (21, "0.604172", "14:30"),
                (22, "46387.6041666667", "2026-12-31 14:30"), (22, "46387", "2026-12-31"), (46, "1.5", "36:00"), (47, "0.00096528", "00:01:23.4"),
                (31, "46387", "2026-12-31"), (32, "0.25", "06:00"), (55, "46387", "2026-12-31"), (55, "0.75", "18:00"),
                # a code
                (r"yyyy\-mm\-dd;@", "46387", "2026-12-31"), ('yyyy"\ub144" m"\uc6d4" d"\uc77c";@', "46387", "2026-12-31"),
                (r"[$-F800]dddd\,\ mmmm\ dd\,\ yyyy", "46387", "2026-12-31"), ("DD/MM/YYYY", "46387", "2026-12-31"), ("mmmm", "46387", "2026-12-31"),
                ("aaa", "46387", "2026-12-31"), (r"[$-409]h:mm\ AM/PM;@", "0.604166666666667", "14:30"), ("mm:ss", "0.0009722222", "00:01:24"),
                ("m/d h:mm", "46387.25", "2026-12-31 06:00"), ("h:mm", "1.25", "06:00"), ("[h]:mm:ss", "1.0104282407", "24:15:01"),
                ("[mm]:ss.00", "0.0104276", "00:15:00.945"),
                # any other number: literal text, a currency, a colour, an exponent
                (0, "46387", "46387"), (4, "46387.5", "46387.5"), ('0.0"d"', "1.5", "1.5"), (r"0\h", "8", "8"), ('#,##0\\ "days"', "12", "12"),
                ("0.00E+00", "1200", "1200"), (r"[Red]#,##0;[Blue]\-#,##0", "7", "7"), (r"[$SAR]\ #,##0", "7", "7"), ("_-* #,##0_d", "7", "7"),
                # a section for some of the numbers: with a condition, or by the sign
                ('[=0]"";yyyy-mm-dd', "46387", "2026-12-31"), ('[=0]"-";yyyy-mm-dd', "0", "0"), ('[>0]yyyy-mm-dd;"-"', "46387", "2026-12-31"),
                ("[<1]h:mm;[h]:mm", "0.5", "12:00"), ("[<1]h:mm;[h]:mm", "1.5", "36:00"), ("[>50000]0;yyyy-mm-dd", "46387", "2026-12-31"),
                ('[=0]"-";0;yyyy-mm-dd', "46387", "2026-12-31"), ('[=0]"-";yyyy-mm-dd;0', "46387", "46387"), ("[<=0.5]h:mm", "1", "1"),
                ("0;[=0]h:mm;yyyy-mm-dd", "46387", "46387"), ("0;[=0]h:mm;yyyy-mm-dd", "0", "00:00"), ('h:mm;-h:mm;"-"', "0", "0"),
                ("h:mm;-h:mm", "0", "00:00"),
                # what no sheet shows as a day; the ends of the calendar, with the 29 February 1900 a sheet counts
                (14, "-1", "-1"), (14, "0", "0"), (14, "2958466", "2958466"), (14, "n/a", "n/a"), (14, "1e999", "1e999"),
                (14, "1", "1900-01-01"), (14, "59", "1900-02-28"), (14, "61", "1900-03-01"), (14, "2958465", "9999-12-31"),
                # rounded to the second, over midnight too
                (22, "46386.9999999", "2026-12-31"), (20, "0", "00:00"), (22, "0.5", "12:00")):
            with self.subTest(form=form, value=value):
                self.assertEqual(read(form, f'<c s="1"><v>{value}</v></c>'), want)
        # a workbook that counts its days from 1904
        for setting, want in (('date1904="1"', "2026-12-31"), ('date1904="true"', "2026-12-31"), ('date1904="0"', "2022-12-30")):
            self.assertEqual(read(14, '<c s="1"><v>44925</v></c>', f"<workbookPr {setting}/>"), want)
        self.assertEqual(read(22, '<c s="1"><v>0</v></c><c s="1"><v>0.5</v></c>', '<workbookPr date1904="1"/>'), "1904-01-01 | 1904-01-01 12:00")
        # text, a formula's text, an error, a cell without a style and one whose style the workbook lacks
        self.assertEqual(read(14, '<c s="1" t="inlineStr"><is><t>7</t></is></c><c s="1" t="str"><v>8</v></c><c s="1" t="e"><v>#N/A</v></c>'
                              '<c><v>9</v></c><c s="5"><v>10</v></c><c s="1" t="n"><v>46387</v></c>'), "7 | 8 | #N/A | 9 | 10 | 2026-12-31")


if __name__ == "__main__":
    unittest.main()
