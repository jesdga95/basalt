"""Percentages and calculated numbers in an Excel file: read as the sheet has them, not as the file stores them."""
from __future__ import annotations

import unittest
from xml.sax.saxutils import quoteattr

from serve.api import documents
from serve.tests.test_documents import PR, R, S, anthropic_doc, office


def read(form, cell: str, changes: str = "") -> str:
    """The text of a row of cells, where style 1 has the number format `form`: an id, or a code the workbook gives an id. `changes` are
    the formats that a table or a condition puts over a cell's own."""
    code = f'<numFmts><numFmt numFmtId="176" formatCode={quoteattr(form)}/></numFmts>' if isinstance(form, str) else ""
    data = office({"xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="S" r:id="rId1"/></sheets></workbook>',
                   "xl/_rels/workbook.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
                   "xl/styles.xml": f'<styleSheet {S}>{code}<cellXfs><xf numFmtId="0"/><xf numFmtId="{176 if code else form}"/></cellXfs>'
                   f'{changes}</styleSheet>',
                   "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData><row>{cell}</row></sheetData></worksheet>'})
    return documents.expand_documents([anthropic_doc(data, "b.xlsx", "")])[0]["text"].split("[sheet S]\n")[1].removesuffix("\n</document>")


class SpreadsheetNumbers(unittest.TestCase):
    def test_a_percentage_has_its_sign(self):
        for form, value, want in (
                (9, "0.5", "50%"), (10, "0.41499999999999998", "41.5%"), (10, "7.0000000000000007E-2", "7%"), (9, "-0.05", "-5%"),
                (9, "0", "0%"), (9, "12", "1200%"), (9, "0.123456", "12.3456%"), ("0.0%", "0.33333333333333331", "33.3333333333333%"),
                ("#,##0%_);(#,##0%)", "-2", "-200%"), ("[Red][<0.1]0.0%;0%", "0.05", "5%"), ('0%;-0%;"-"', "0", "0"),
                ('0%;-0%;"-"', "0.2", "20%"), ('[=1]"all";0%', "0.2", "20%"),
                # a comma behind the digits shows thousands, one between them groups them
                ("0,%", "500", "50%"), ("#,##0%", "500", "50000%"), ("#,##0.0,%", "12", "1.2%"), ("0,.0%", "12", "1.2%"),
                ("0,,%", "500000", "50%"), ('0," "%', "500", "50%"), ("0%;-0,%", "-500", "-50%"), ("0%;-0,%", "5", "500%"),
                # a sign that is only text beside the number, and no number that has a share
                ('0.0" %"', "41.5", "41.5"), (r"0\%", "41", "41"), (9, "1E+308", "1E+308"), (9, "n/a", "n/a")):
            with self.subTest(form=form, value=value):
                self.assertEqual(read(form, f'<c s="1"><v>{value}</v></c>'), want)

    def test_a_table_does_not_change_what_a_format_id_means(self):
        # Excel gives the formats of a table's columns ids that mean others in a cell's style: 14 a percentage, 9 an amount of money.
        changes = ('<dxfs><dxf><numFmt numFmtId="14" formatCode="0.00%"/></dxf>'
                   '<dxf><numFmt numFmtId="9" formatCode="&quot;$&quot;#,##0_);\\(&quot;$&quot;#,##0\\)"/></dxf></dxfs>')
        for form, value, want in ((14, "46384", "2026-12-28"), (9, "0.75", "75%"), (10, "0.41499999999999998", "41.5%"), (0, "46384", "46384")):
            with self.subTest(form=form):
                self.assertEqual(read(form, f'<c s="1"><v>{value}</v></c>', changes), want)

    def test_a_number_has_the_digits_a_sheet_shows(self):
        for value, want in (
                ("0.41499999999999998", "0.415"), ("3.3000000000000003", "3.3"), ("-1234567.8900000001", "-1234567.89"),
                ("0.33333333333333331", "0.333333333333333"), ("2.9999999999999999", "3"), ("1E-3", "0.001"), ("3.85E-2", "0.0385"),
                ("1.0000000000000001E-5", "1E-05"), ("6.0221407599999999E+23", "6.02214076E+23"),
                # an id keeps the digits it has
                ("2.026123100000001E15", "2026123100000001"), ("1.2345678901234568E+16", "12345678901234568"),
                ("9111111111111111.0", "9111111111111111"), ("12345678901234567890", "12345678901234567890"),
                # as Java and Python programs write them
                ("120.0", "120"), ("1.2345678E7", "12345678"), ("1e-05", "1E-05"), ("1e+16", "10000000000000000"),
                # nothing to round, and no number
                ("0.1", "0.1"), ("1234567.12345678", "1234567.12345678"), ("0.12345678901234.5678", "0.12345678901234.5678"), ("1E+999", "1E+999")):
            with self.subTest(value=value):
                self.assertEqual(read(0, f"<c><v>{value}</v></c>"), want)
        self.assertEqual(read(22, '<c s="1"><v>46387.604166666664</v></c><c t="str"><v>0.41499999999999998</v></c>'),
                         "2026-12-31 14:30 | 0.41499999999999998")       # a date, and text


if __name__ == "__main__":
    unittest.main()
