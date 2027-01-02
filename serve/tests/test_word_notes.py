"""Word files whose text is not all in the body: notes, comments, and the headers and footers of the pages."""
from __future__ import annotations

import io
import unittest
import zipfile
from unittest import mock

from serve.api import documents
from serve.tests.test_documents import PR, R, W, anthropic_doc, office

TYPED = 'w:customMarkFollows="1"'
PARTS = ("footnotes", "endnotes", "comments", "settings", "header1", "header2", "header3", "footer1", "footer2")


def para(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def mark(kind: str, key: int, more: str = "") -> str:
    return f'<w:r><w:{kind}Reference {more} w:id="{key}"/></w:r>'


def note(kind: str, key: int, *texts: str, more: str = "") -> str:
    return f'<w:{kind} {more} w:id="{key}">{"".join(map(para, texts))}</w:{kind}>'


def read(body: str, main: str = "word/document.xml", **parts: str) -> str:
    """What the model is given for a Word file with this body, in the part `main`, and these parts beside it. An older body can be
    left at the usual place."""
    folder, _, file = main.rpartition("/")
    links = "".join(f'<Relationship Id="{name}" Type="http://x/relationships/{name.rstrip("123")}" Target="{name}.xml"/>' for name in PARTS)
    files = {f"{folder}/{name}.xml": text if text.startswith("<broken") else f"<w:{name} {W}>{text}</w:{name}>" for name, text in parts.items()}
    files[f"{folder}/_rels/{file}.rels"] = f"<Relationships {PR}>{links}</Relationships>"
    files["word/document.xml"] = f"<w:document {W}><w:body>{para('Old')}</w:body></w:document>"
    files[main] = f"<w:document {W} {R}><w:body>{body}</w:body></w:document>"
    files["_rels/.rels"] = f'<Relationships {PR}><Relationship Type="http://x/officeDocument" Target="{main}"/></Relationships>'
    documents._cache.clear()
    item, = documents.expand_documents([anthropic_doc(office(files), "a.docx", "")])
    return item["text"].removeprefix('<document name="a.docx">\n').removesuffix("\n</document>")


def section(*refs: tuple[str, str, str], more: str = "") -> str:
    marks = "".join(f'<w:{kind}Reference w:type="{pages}" r:id="{name}"/>' for kind, pages, name in refs)
    return f"<w:sectPr>{marks}{more}</w:sectPr>"


class BesideTheBody(unittest.TestCase):
    def test_notes_and_comments_stand_where_their_marks_do(self):
        text = read(f'<w:p><w:r><w:t>Deposit: two months</w:t></w:r>{mark("footnote", 7)}<w:r><w:t>.</w:t></w:r></w:p>'
                    f'<w:p><w:r><w:t>Notice: one month</w:t></w:r>{mark("comment", 0)}{mark("endnote", 1)}</w:p>'
                    f'<w:tbl><w:tr><w:tc>{para("4b")}</w:tc><w:tc><w:p><w:r><w:t>800</w:t></w:r>{mark("footnote", 2)}</w:p></w:tc>'
                    "</w:tr></w:tbl>",
                    footnotes=note("footnote", 0, "a line", more='w:type="separator"') + note("footnote", 2, "Without heating.")
                    + note("footnote", 7, "Three if furnished.", "Paid at once."),
                    endnotes=note("endnote", 1, "Of 600 asked."), comments=note("comment", 0, "Three!", more='w:author="Kim"'))
        self.assertEqual(text, "Deposit: two months [footnote 1: Three if furnished. Paid at once.].\n"
                               "Notice: one month [comment by Kim: Three!] [endnote 1: Of 600 asked.]\n"
                               "4b | 800 [footnote 2: Without heating.]")

    def test_a_typed_sign_has_no_number_and_a_deleted_mark_no_note(self):
        text = read(f'<w:p><w:r><w:t>Kim</w:t></w:r>{mark("footnote", 1, TYPED)}'
                    f'<w:del>{mark("footnote", 2)}</w:del><w:r><w:t>, Oslo</w:t></w:r>{mark("footnote", 3)}</w:p>',
                    footnotes=note("footnote", 1, "* Bergen") + note("footnote", 2, "gone") + note("footnote", 3, "until May"))
        self.assertEqual(text, "Kim [footnote: * Bergen], Oslo [footnote 1: until May]")

    def test_notes_whose_numbers_start_again_have_none(self):
        body = f'<w:p><w:pPr>{{}}</w:pPr>{mark("footnote", 1)}</w:p><w:p>{mark("footnote", 2)}</w:p>'
        notes = note("footnote", 1, "Oslo") + note("footnote", 2, "Bergen")
        for own, number in (("numRestart", "eachSect"), ("numRestart", "eachPage"), ("numStart", "5")):
            own = f'<w:footnotePr><w:{own} w:val="{number}"/></w:footnotePr>'
            for where in ({"body": body.format(section(more=own))}, {"body": body.format(""), "settings": own}):
                with self.subTest(own=own, where=list(where)):
                    self.assertEqual(read(**where, footnotes=notes), "[footnote: Oslo]\n [footnote: Bergen]")
        usual = '<w:footnotePr><w:numRestart w:val="continuous"/><w:numStart w:val="1"/></w:footnotePr>'
        self.assertEqual(read(body.format(section(more=usual)), footnotes=notes), "[footnote 1: Oslo]\n [footnote 2: Bergen]")

    def test_the_columns_of_a_header_stay_apart(self):
        columns = '<w:p><w:r><w:t>Office</w:t></w:r><w:r><w:ptab/></w:r><w:r><w:t>Report</w:t></w:r></w:p>'
        self.assertEqual(read(para("Text") + section(("header", "default", "header1")), header1=columns), "[header: Office\tReport]\nText")

    def test_headers_and_footers_are_read_once(self):
        first = section(("header", "default", "header1"), ("footer", "default", "footer1"))
        text = read(f"<w:p><w:pPr>{first}</w:pPr><w:r><w:t>One</w:t></w:r></w:p>{para('Two')}"
                    + section(("header", "default", "header2"), ("header", "default", "header3"), ("footer", "default", "footer2")),
                    header1=para("Harbour Office") + para("Pier 4"), header2=para("Harbour Office") + para("Pier 4"),
                    header3=para("Annex 2026"), footer1=para("- 1 -"), footer2=para("Page 2 of 3"))
        self.assertEqual(text, "[header: Harbour Office; Pier 4]\n[header: Annex 2026]\nOne\nTwo\n[footer: Page 2 of 3]")
        self.assertEqual(read(first, header1=para("Pier 4"), footer1=para("Bergen")), "[header: Pier 4]\n[footer: Bergen]")

    def test_a_header_that_no_page_shows_is_left_out(self):
        refs = section(("header", "first", "header1"), ("header", "even", "header2"), more="{}")
        parts = {"header1": para("Cover"), "header2": para("Even")}
        for cover, even, want in (("", "", ""), ('<w:titlePg w:val="0"/>', '<w:evenAndOddHeaders w:val="false"/>', ""),
                                  ("<w:titlePg/>", "", "[header: Cover]\n"), ("", "<w:evenAndOddHeaders/>", "[header: Even]\n")):
            with self.subTest(cover=cover, even=even):
                self.assertEqual(read(para("Text") + refs.format(cover), settings=even, **parts), want + "Text")

    def test_each_section_shows_its_own_headers(self):
        """Two sections: the first one's header of first pages, and the second one's."""
        cover, old = section(("header", "first", "header1"), more="{}"), section(("header", "first", "header2"), more="{}")
        was = "<w:sectPrChange><w:sectPr><w:titlePg/></w:sectPr></w:sectPrChange>"             # before a tracked change
        for first, second, more, want in ((cover, old, ("<w:titlePg/>", ""), ["Cover"]), (cover, old, ("", "<w:titlePg/>"), ["Old"]),
                                          (cover, section(more="{}"), ("", "<w:titlePg/>"), ["Cover"]),
                                          (cover, old, ("<w:titlePg/>",) * 2, ["Cover", "Old"]), (cover, old, (was, was), [])):
            with self.subTest(want=want, more=more):
                body = f"<w:p><w:pPr>{first.format(more[0])}</w:pPr></w:p>{para('Text')}{second.format(more[1])}"
                text = read(body, header1=para("Cover"), header2=para("Old"))
                self.assertEqual(text, "".join(f"[header: {name}]\n" for name in want) + "Text")

    def test_the_parts_are_found_beside_a_body_with_another_name(self):
        body = f'<w:p><w:r><w:t>Text</w:t></w:r>{mark("footnote", 1)}</w:p>' + section(("header", "default", "header1"))
        for main in ("word/document2.xml", "word/sub/document2.xml"):
            with self.subTest(main=main):
                self.assertEqual(read(body, main, footnotes=note("footnote", 1, "Oslo"), header1=para("Draft")),
                                 "[header: Draft]\nText [footnote 1: Oslo]")

    def test_a_missing_or_damaged_part_leaves_the_body(self):
        body = f'<w:p><w:r><w:t>Text</w:t></w:r>{mark("footnote", 1)}{mark("comment", 1)}</w:p>' + section(("header", "default", "header1"))
        self.assertEqual(read(body), "Text")
        self.assertEqual(read(body, footnotes="<broken", comments="<broken", header1="<broken", settings="<broken"), "Text")

    def test_a_mark_in_a_note_leads_to_a_comment_alone(self):
        notes = "".join(f'<w:footnote w:id="{k}"><w:p><w:r><w:t>see</w:t></w:r>{mark("footnote", k)}{mark("footnote", k + 1)}'
                        f'{mark("comment", k)}</w:p></w:footnote>' for k in range(500))
        text = read(f'<w:p><w:r><w:t>Text</w:t></w:r>{mark("footnote", 0)}</w:p>', footnotes=notes, comments=note("comment", 0, "Which?"))
        self.assertEqual(text, "Text [footnote 1: see [comment: Which?]]")

    def test_a_part_is_unpacked_once_and_counted_when_it_is_damaged(self):
        body = section(("header", "default", "header1")) * 40 + para("Text")
        with mock.patch.object(documents, "_xml", wraps=documents._xml) as unpacked:
            self.assertEqual(read(body, header1="<broken"), "Text")
        self.assertEqual([call.args[1] for call in unpacked.call_args_list].count("word/header1.xml"), 1)
        stored, state = io.BytesIO(), [0, 0]
        with zipfile.ZipFile(stored, "w") as z:
            z.writestr("a.xml", "<a>the text</a>")
        with zipfile.ZipFile(io.BytesIO(stored.getvalue().replace(b"the text", b"another."))) as z, self.assertRaises(zipfile.BadZipFile):
            documents._xml(z, "a.xml", state)
        self.assertEqual(state, [15, 1])


if __name__ == "__main__":
    unittest.main()
