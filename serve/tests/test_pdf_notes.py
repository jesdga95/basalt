"""Text typed onto a PDF page, and comments: each is read where it stands on the page."""
from __future__ import annotations

import io
import json
import re
import unittest
from unittest import mock

from serve.api import documents
from serve.tests.test_documents import FormPdf, anthropic_doc, jpeg, make_pdf, pdf_object

NAMES = "BT /F1 12 Tf 72 700 Td (Given name:) Tj 230 0 Td (Surname:) Tj -230 -20 Td (Street:) Tj 230 0 Td (Town:) Tj ET"


class Noted(FormPdf):
    """A one-page PDF of the given operators, where /F1 is Helvetica, with notes on it."""

    def __init__(self, content: str, page=""):
        from pypdf.generic import DecodedStreamObject, NameObject
        super().__init__(page)
        stream = DecodedStreamObject()
        stream.set_data(content.encode("latin-1"))
        self.writer.pages[0][NameObject("/Contents")] = self.writer._add_object(stream)

    def note(self, left: float, top: float, text: str, kind: str = "/FreeText", wide: float = 60, high: float = 16, **entries):
        self.add({"/Type": "/Annot", "/Subtype": kind, "/Rect": [left, top - high, left + wide, top], "/Contents": text, **entries})
        return self

    def body(self) -> str:
        return self.read().split("[page 1]\n", 1)[1].removesuffix("\n</document>")


class InTheText(unittest.TestCase):
    def test_a_typed_text_follows_the_words_before_it_on_its_line(self):
        pdf = Noted(NAMES).note(380, 711, "Okonkwo").note(110, 692, "Elm Road 4").note(145, 713, "Marta")
        self.assertEqual(pdf.body(), "Given name: [typed: Marta] Surname: [typed: Okonkwo]\nStreet: [typed: Elm Road 4] Town:")

    def test_so_it_does_within_one_operator(self):
        pdf = Noted("BT /F1 12 Tf 20 TL 72 700 Td [(Given) -300 (name:) -13500 (Surname:)] TJ (Street:                Town:) ' ET")
        pdf.note(145, 711, "Marta").note(118, 691, "Elm Road 4")
        self.assertEqual(pdf.body(), "Given name: [typed: Marta] Surname:\nStreet: [typed: Elm Road 4]                Town:")

    def test_a_line_shown_by_several_operators(self):
        # a paragraph in two fonts: each text goes on where the last one ended
        line = "/F1 10 Tf (Name:) Tj /F1 11 Tf ( __________ ) Tj /F1 10 Tf (Born on:) Tj ( ) Tj [(_____) (_____)] TJ"
        pdf = Noted(f"BT 72 700 Td {line} 0 -20 Td {line} ET").note(110, 711, "Marta", wide=50).note(212, 711, "3 May", wide=40)
        self.assertEqual(pdf.note(212, 691, "4 May", wide=40).body(), "Name: [typed: Marta] __________ Born on: [typed: 3 May] __________\n"
                         "Name: __________ Born on: [typed: 4 May] __________")

    def test_a_font_of_negative_size(self):
        pdf = Noted("BT /F1 -12 Tf -1 0 0 -1 72 700 Tm (Given name:) Tj -230 0 Td (Surname:) Tj ET")      # turned about twice
        self.assertEqual(pdf.note(145, 711, "Marta").body(), "Given name: [typed: Marta]\nSurname:")

    def test_a_text_on_a_blank_stands_before_its_dots(self):
        # Word prints such a line with one operator; the third blank stays blank
        line = "Name: ____________________ Born on: ____________________ in: ____________________"
        pdf = Noted(f"BT /F1 10 Tf 1 Tc 72 700 Td ({line}) Tj 0 -20 Td (Phone ..............................) Tj ET")
        pdf.note(112, 711, "Marta").note(300, 709, "3 May 1990", wide=80).note(160, 690, "555 0199")
        self.assertEqual(pdf.body(), "Name: [typed: Marta] ____________________ Born on: [typed: 3 May 1990] ____________________ "
                         "in: ____________________\nPhone [typed: 555 0199] ..............................")

    def test_no_word_is_cut(self):
        # a browser prints a word in pieces, and a blank with one operator for each underscore
        pdf = Noted("BT /F1 12 Tf 72 700 Td (T) Tj 6 0 Td (own) Tj 26 0 Td (_) Tj 7 0 Td (_) Tj 7 0 Td (_) Tj 7 0 Td (_) Tj ET")
        self.assertEqual(pdf.note(114, 711, "Oslo").body(), "Town [typed: Oslo] ____")
        self.assertEqual(Noted("BT /F1 12 Tf 72 700 Td (T) Tj 6 0 Td (own) Tj ET").note(76, 711, "Oslo").body(), "Town [typed: Oslo]")
        # small capitals: one word in letters of two sizes
        pdf = Noted("BT /F1 12 Tf 200 700 Td (N) Tj /F1 9 Tf 8.67 0 Td (AME) Tj ET").note(130, 710, "Basel", wide=74)
        self.assertEqual(pdf.body(), "[typed: Basel] NAME")

    def test_a_tick_goes_to_the_nearer_words(self):
        boxes = "BT /F1 12 Tf 92 700 Td (Vegan) Tj 80 0 Td (No nuts) Tj 80 0 Td (No milk) Tj ET"
        self.assertEqual(Noted(boxes).note(152, 711, "X", wide=12).body(), "Vegan No nuts [typed: X] No milk")
        self.assertEqual(Noted(boxes).note(130, 711, "X", wide=12).body(), "Vegan [typed: X] No nuts No milk")
        self.assertEqual(Noted(boxes).note(152, 711, "Xavier", wide=12).body(), "Vegan [typed: Xavier] No nuts No milk")
        pdf = Noted("BT /F1 12 Tf 72 700 Td (\\( \\) Yes  \\( \\) No) Tj ET").note(113, 711, "X", wide=9)
        self.assertEqual(pdf.body(), "( ) Yes  ( [typed: X] ) No")
        choice = "BT /F1 12 Tf 72 700 Td (o) Tj 12 0 Td (Yes) Tj 60 0 Td (o) Tj 12 0 Td (No) Tj ET"
        self.assertEqual(Noted(choice).note(69, 711, "X", wide=13).body(), "o [typed: X] Yes o No")

    def test_a_short_answer_is_no_tick(self):
        for wide in (16, 24, 90):                           # its box can reach over the next words
            self.assertEqual(Noted(NAMES).note(280, 692, "NY", wide=wide).body(), "Given name: Surname:\nStreet: [typed: NY] Town:")
        self.assertEqual(Noted("BT /F1 12 Tf 72 700 Td ([ ] adults  [ ] children) Tj ET").note(119, 712, "12", wide=20).body(),
                         "[ ] adults  [ [typed: 12] ] children")

    def test_large_letters_stay_on_their_line(self):
        lines = "BT /F1 12 Tf 72 700 Td (Name:) Tj 0 -18 Td (Signature:) Tj 0 -18 Td (Date:) Tj ET"
        pdf = Noted(lines).note(140, 708, "Marta", high=34, **{"/DA": "0 g /Helv 24 Tf"})
        self.assertEqual(pdf.body(), "Name:\nSignature: [typed: Marta]\nDate:")

    def test_a_cell_that_has_its_name_in_small_letters(self):
        # the right column's rows stand higher than the left one's: the name of a cell comes before words far off on the line
        names = "BT /F1 6 Tf 72 712 Td (Town) Tj 150 0 Td (Phone) Tj -150 -36 Td (Country) Tj 150 9 Td (Email) Tj ET"
        pdf = Noted(names).note(75, 706, "Oslo").note(225, 706, "555 0199").note(75, 670, "Norway").note(225, 679, "a@b.no")
        self.assertEqual(pdf.body(), "Town [typed: Oslo] Phone [typed: 555 0199]\nCountry [typed: Norway]\nEmail [typed: a@b.no]")

    def test_a_text_away_from_every_line_goes_by_the_nearest_words(self):
        lines = "BT /F1 12 Tf 72 700 Td (Remarks) Tj 0 -90 Td (Date and signature) Tj ET"
        self.assertEqual(Noted(lines).note(80, 690, "Two bags").body(), "Remarks [typed: Two bags]\nDate and signature")
        self.assertEqual(Noted(lines).note(80, 638, "3 May, M. O.").body(), "Remarks\nDate and signature [typed: 3 May, M. O.]")

    def test_labels_above_or_below_their_blanks(self):
        # where a text is about as near to the row above as to the one below, the page's other texts tell which are its labels
        rows = "BT /F1 9 Tf 72 700 Td (Town) Tj 150 0 Td (Phone) Tj -150 -36 Td (Email) Tj 150 0 Td (Language) Tj ET"
        for tops, body in (((694, 658), "Town [typed: a] Phone [typed: b]\nEmail Language [typed: c]"),
                           ((730, 694), "Town [typed: a] Phone [typed: b]\nEmail Language [typed: c]")):
            pdf = Noted(rows).note(75, tops[0], "a", wide=9).note(225, tops[0], "b", wide=9).note(225, tops[1], "c", wide=9)
            with self.subTest(tops=tops):
                self.assertEqual(pdf.body(), body)

    def test_a_turned_page_reads_the_same(self):
        # the page is stored on its side: its text runs upward, and so do the boxes of what was typed
        pdf = Noted("BT /F1 12 Tf 0 1 -1 0 100 72 Tm (Given name:) Tj 230 0 Td (Surname:) Tj -230 -20 Td (Street:) Tj ET")
        for left, bottom, text in ((90, 145, "Marta"), (90, 360, "Okonkwo"), (110, 118, "Elm Road 4")):
            pdf.note(left, bottom + 60, text, wide=16, high=60)
        self.assertEqual(pdf.body(), "Given name: [typed: Marta] Surname: [typed: Okonkwo]\nStreet: [typed: Elm Road 4]")

    def test_words_inside_a_form_stand_where_the_form_does(self):
        from pypdf.generic import DecodedStreamObject, NameObject
        pdf = Noted("BT /F1 12 Tf 72 400 Td (Total:) Tj ET q 1 0 0 1 0 300 cm /Fm1 Do Q")
        form = DecodedStreamObject()
        form.set_data(b"BT /F1 12 Tf 72 400 Td (Street:) Tj ET")
        page = pdf.writer.pages[0]
        form.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Form"),
                     NameObject("/Resources"): page["/Resources"]})
        page["/Resources"][NameObject("/XObject")] = pdf_object({"/Fm1": pdf.writer._add_object(form)})
        self.assertEqual(pdf.note(118, 711, "Elm Road 4").note(112, 411, "12.50").body(), "Total: [typed: 12.50]\nStreet: [typed: Elm Road 4]")
        form[NameObject("/Matrix")] = pdf_object([0.5, 0, 0, 0.5, 0, 100])               # the form's own: half as large
        documents._cache.clear()
        self.assertIn("Street: [typed: here]", pdf.note(60, 606, "here").body())

    def test_a_comment_names_who_wrote_it(self):
        pdf = Noted("BT /F1 12 Tf 72 700 Td (Payment within 30 days.) Tj 0 -20 Td (No refunds.) Tj ET")
        pdf.note(215, 712, "Make it\r60 days", kind="/Text", wide=18, high=18, **{"/T": "An\x00n"}).note(72, 692, "Really?", kind="/Highlight", high=14)
        self.assertEqual(pdf.body(), "Payment within 30 days. [comment by Ann: Make it 60 days]\nNo refunds. [comment: Really?]")

    def test_a_comment_follows_the_words_it_marks(self):
        # the box of a highlight reaches into the next word, the places it marks do not; they can be in any order
        lines = "BT /F1 12 Tf 72 700 Td (within 30 days of the invoice date) Tj 0 -16 Td (or of delivery) Tj ET"
        days = [108, 711, 148, 711, 108, 697, 148, 697]
        space, flat = [108, 711, 151, 711, 108, 697, 151, 697], [108, 700, 148, 700, 108, 700, 148, 700]
        both = [72, 695, 96, 695, 72, 681, 96, 681, 171, 711, 256, 711, 171, 697, 256, 697]
        for left, wide, high, marked, body in ((105, 46, 15, days, "within 30 days [comment: 60] of the invoice date\nor of delivery"),
                                               (108, 40, 15, [1, "x"], "within 30 days [comment: 60] of the invoice date\nor of delivery"),
                                               (108, 43, 15, space, "within 30 days [comment: 60] of the invoice date\nor of delivery"),
                                               (108, 40, 15, flat, "within 30 days [comment: 60] of the invoice date\nor of delivery"),
                                               (69, 190, 32, both, "within 30 days of the invoice date\nor of [comment: 60] delivery")):
            with self.subTest(marked=marked):
                pdf = Noted(lines).note(left, 712, "60", kind="/Highlight", wide=wide, high=high, **{"/QuadPoints": marked})
                self.assertEqual(pdf.body(), body)

    def test_a_page_without_words_of_its_own_reads_what_was_typed(self):
        self.assertEqual(Noted("0 0 m 100 100 l S").note(300, 500, "second").note(80, 700, "first").body(), "[typed: first]\n[typed: second]")

    def test_what_a_reader_does_not_see_is_left_out(self):
        pdf = Noted(NAMES)
        for kind, text, flags in (("/FreeText", "hidden", 2), ("/FreeText", "not on screen", 32), ("/Link", "a link", 4),
                                  ("/Popup", "a window", 4), ("/FreeText", "  ", 4), ("/Square", "", 4)):
            pdf.note(145, 711, text, kind=kind, **{"/F": flags})
        pdf.add({"/Type": "/Annot", "/Subtype": "/FreeText", "/Contents": "nowhere", "/Rect": [1, 2]})
        pdf.add({"/Type": "/Annot", "/Subtype": "/FreeText", "/Contents": "nowhere"})
        self.assertEqual(pdf.body(), "Given name: Surname:\nStreet: Town:")


class TheText(unittest.TestCase):
    """The page's own words stay as they are read without notes."""

    def test_a_page_whose_words_are_put_in_order_lists_its_notes(self):
        # pypdf turns a Hebrew line around, so its pieces are not the text; Helvetica stands in for a font with a map
        with mock.patch("serve.api.pdf_notes._spots", return_value=([], 0)):
            self.assertEqual(Noted(NAMES).note(145, 711, "Marta").note(110, 691, "Elm Road 4").body(),
                             "Given name: Surname:\nStreet: Town:\n[typed: Marta]\n[typed: Elm Road 4]")

    def test_so_does_one_with_too_many_to_place(self):
        with mock.patch("serve.api.pdf_notes.MAX_COMPARED", 7):
            self.assertEqual(Noted(NAMES).note(145, 711, "Marta").note(110, 691, "Elm Road 4").body(),
                             "Given name: Surname:\nStreet: Town:\n[typed: Marta]\n[typed: Elm Road 4]")

    def test_notes_change_no_word(self):
        import random
        for content in (NAMES, "", "BT /F1 9 Tf 1 0 .2 1 72 700 Tm (Slanted) ' 14 TL (words) ' (and more) ' ET",
                        "q BT /F1 12 Tf 72 700 Td [(AB) -2000 (CD) 3000 -1600 -1600 (EF)] TJ ET Q BT 72 600 Td (no font) Tj ET",
                        "BT /F1 12 Tf 1 0 0 -1 72 700 Tm (Upside) Tj 1 0 0 1 72 680 Tm (down, all of it) Tj ET"):
            plain, r = Noted(content).read(), random.Random(5)
            pdf = Noted(content)
            for k in range(12):
                pdf.note(r.uniform(0, 600), r.uniform(0, 790), f"note{k}.")
            text = pdf.read()
            with self.subTest(content=content[:30]):
                self.assertEqual(sorted(re.findall(r"\[typed: (note\d+)\.\]", text)), sorted(f"note{k}" for k in range(12)))
                rest = re.sub(r"\[typed: note\d+\.\]", "", text).replace("[page 1: no text]", "[page 1]")
                self.assertEqual("".join(rest.split()), "".join(plain.replace("[page 1: no text]", "[page 1]").split()))


class OnAPicture(unittest.TestCase):
    """A page read as its image: the boxes are in thousandths of that image, whatever its place on the page."""

    def test_each_text_is_named_with_its_box(self):
        from pypdf import PdfReader, PdfWriter
        pdf = FormPdf()
        pdf.writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf([jpeg()]))))
        pdf.add({"/Type": "/Annot", "/Subtype": "/FreeText", "/Rect": [306, 396, 459, 415.8], "/Contents": "Märta Okonkwo"})
        pdf.add({"/Type": "/Annot", "/Subtype": "/Text", "/Rect": [0, 780, 20, 800], "/Contents": "sign here", "/T": "Ann"})
        out = io.BytesIO()
        pdf.read()
        pdf.writer.write(out)
        documents._cache.clear()
        first, image, last = documents.expand_documents([anthropic_doc(out.getvalue(), "scan.pdf")])
        self.assertTrue(first["text"].endswith("[page 1: scanned, as an image]\n"))
        self.assertEqual(image["type"], "image_url")
        head, *lines, end = last["text"].split("\n")
        self.assertEqual(head, "[page 1: typed onto the page, each text with its box (left, top, right, bottom) in thousandths of the image]")
        self.assertEqual([json.loads(line) for line in lines], [
            {"bbox_2d": [0, 0, 0, 0], "text_content": "[comment by Ann: sign here]"},
            {"bbox_2d": [500, 474, 827, 507], "text_content": "Märta Okonkwo"}])
        self.assertIn("Märta", last["text"])
        self.assertEqual(end, "</document>")

    def test_a_picture_can_lie_on_its_side(self):
        pdf = Noted("q 0 400 -500 0 550 100 cm /Im1 Do Q", jpeg()).note(150, 300, "Marta", wide=50, high=100)
        self.assertIn('{"bbox_2d": [250, 200, 500, 300], "text_content": "Marta"}', pdf.read())

    def test_a_short_page_with_a_picture_keeps_its_notes_in_its_text(self):
        # a letterhead's logo or a slide's photo: the words the notes are about are in the page's text
        pdf = Noted("q 200 0 0 50 72 730 cm /Im1 Do Q " + NAMES, ("", jpeg(1200, 300))).note(145, 713, "Marta").note(300, 300, "far off")
        self.assertIn("[page 1, with its image]\nGiven name: [typed: Marta] Surname:\nStreet: Town:\n", pdf.read())
        self.assertEqual(pdf.read().count("Marta"), 1)
        self.assertIn('"text_content": "far off"}', pdf.read())


if __name__ == "__main__":
    unittest.main()
