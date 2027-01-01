"""The tables of a PowerPoint slide, and what a slide keeps in two forms: rows stay rows, and each text is read once."""
from __future__ import annotations

import unittest

from serve.api import documents
from serve.tests.test_documents import A, PR, R, anthropic_doc, office


class SlideTables(unittest.TestCase):
    def test_powerpoint_tables_keep_their_rows(self):
        def p(*runs: str) -> str:
            return "<a:p>" + "".join(r if r.startswith("<") else f"<a:r><a:t>{r}</a:t></a:r>" for r in runs) + "</a:p>"

        def tc(*paragraphs: str, merge: str = "") -> str:
            return f"<a:tc{merge}><a:txBody><a:bodyPr/>{''.join(paragraphs) or '<a:p><a:endParaRPr/></a:p>'}</a:txBody><a:tcPr/></a:tc>"

        def table(*rows: str) -> str:
            return ('<p:graphicFrame><a:graphic><a:graphicData uri="table"><a:tbl><a:tblGrid/>' + "".join(f'<a:tr h="1">{r}</a:tr>' for r in rows)
                    + "</a:tbl></a:graphicData></a:graphic></p:graphicFrame>")

        def shape(*paragraphs: str) -> str:
            return f"<p:sp><p:txBody><a:bodyPr/>{''.join(paragraphs)}</p:txBody></p:sp>"

        def either(choice: str, copy: str) -> str:
            return f"<mc:AlternateContent><mc:Choice>{choice}</mc:Choice><mc:Fallback>{copy}</mc:Fallback></mc:AlternateContent>"
        small = table(tc(p("k")) + tc(p("v")), tc(p("workers")) + tc(p("6")))
        equation = '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"><m:r><m:t>x=42</m:t></m:r></m:oMath>'
        team = "<a:r><a:t>Team</a:t></a:r>"
        for name, body, want in (
                ("between text, with a blank cell", shape(p("Sales")) + table(tc(p("Region")) + tc(p("Q1")) + tc(p("Q2")), tc(p("South")) + tc() + tc(p("5", "2")))
                 + shape(p("Source: ", "ERP")), "Sales\nRegion | Q1 | Q2\nSouth |  | 52\nSource: ERP"),
                ("merged across and down", table(tc(p("Region"), merge=' rowSpan="2"') + tc(p("2026"), merge=' gridSpan="2"') + tc(merge=' hMerge="1"'),
                                                 tc(merge=' vMerge="1"') + tc(p("H1")) + tc(p("H2"))), "Region | 2026 |\n | H1 | H2"),
                ("lines in a cell", table(tc(p("Kim"), p("Lead")) + tc(p("8 GB", "<a:br/>", "of RAM"))), "Kim Lead | 8 GB of RAM"),
                ("in a group", f"<p:grpSp>{shape(p('a'))}<p:grpSp>{small}</p:grpSp></p:grpSp>", "a\nk | v\nworkers | 6"),
                ("deep groups", "<p:grpSp>" * 1200 + shape(p("deep")) + "</p:grpSp>" * 1200, "deep"),
                ("table separators alone are not text", "<mc:AlternateContent><mc:Choice>" + table(tc('<a:p><m:t xmlns:m="m">x=42</m:t></a:p>') + tc())
                 + "</mc:Choice><mc:Fallback>" + table(tc(p("x=42")) + tc()) + "</mc:Fallback></mc:AlternateContent>", "x=42 |"),
                ("a literal bar is text", "<mc:AlternateContent><mc:Choice>" + table(tc(p("|")) + tc())
                 + "</mc:Choice><mc:Fallback>" + shape(p("fallback")) + "</mc:Fallback></mc:AlternateContent>", "| |"),
                ("an alternative inside a cell", table(tc(p("<mc:AlternateContent><mc:Choice><a:r><a:t>a</a:t></a:r></mc:Choice>"
                 "<mc:Fallback><a:r><a:t>a</a:t></a:r></mc:Fallback></mc:AlternateContent>")) + tc(p("b"))), "a | b"),
                ("again for old readers", f"<mc:AlternateContent><mc:Choice>{small}</mc:Choice><mc:Fallback>{small}</mc:Fallback></mc:AlternateContent>",
                 "k | v\nworkers | 6"),
                ("text in the copy for old readers alone", shape(p("Sum")) + "<mc:AlternateContent><mc:Choice>" + shape('<a:p><m:t xmlns:m="m">x=42</m:t></a:p>')
                 + f"</mc:Choice><mc:Fallback>{shape(p('x=42'))}</mc:Fallback></mc:AlternateContent>", "Sum\nx=42"),
                ("an equation the copy spells out", either(shape(p("Target: ", equation)), shape(p("Target: ", "x=42"))), "Target: x=42"),
                ("in a cell", either(table(tc(p("k")) + tc(p("just ", equation))), table(tc(p("k")) + tc(p("just ", "x=42")))), "k | just x=42"),
                ("PowerPoint's copy has a picture there", either(table(tc(p("k")) + tc(p("just ", equation))), table(tc(p("k")) + tc())), "k | just"),
                ("the copy has the value alone", either(shape(p("Target: ", equation)), shape(p("x=42"))), "Target: \nx=42"),
                ("one inside another", either(table(tc(p(either(team, team))) + tc(p("Kim")), tc(p("k")) + tc(p("Score:", equation))),
                                              table(tc(p("Team")) + tc(p("Kim")), tc(p("k")) + tc(p("Score:")))), "Team | Kim\nk | Score:")):
            with self.subTest(name):
                data = office({"ppt/presentation.xml": f'<p:presentation xmlns:p="x" {R}><p:sldIdLst><p:sldId r:id="rId1"/></p:sldIdLst></p:presentation>',
                               "ppt/_rels/presentation.xml.rels": f'<Relationships {PR}><Relationship Id="rId1" Target="slides/slide1.xml"/></Relationships>',
                               "ppt/slides/slide1.xml": '<p:sld xmlns:p="x" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
                                                        f"{A}><p:cSld><p:spTree>{body}</p:spTree></p:cSld></p:sld>"})
                text = documents.expand_documents([anthropic_doc(data, "t.pptx", "")])[0]["text"]
                self.assertEqual(text, f'<document name="t.pptx" slides="1">\n[slide 1]\n{want}\n</document>')


if __name__ == "__main__":
    unittest.main()
