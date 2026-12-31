"""Documents in message content: PDFs and text through Anthropic document blocks, Chat Completions file parts and
Responses input_file parts, as their text and their scanned pages' images."""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock
from xml.sax.saxutils import quoteattr

from serve.api import documents
from serve.api.responses import input_messages
from serve.engine.image_source import ImageSources
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list) -> bytes:
    """A PDF with one page per item: a str is lines of Helvetica text, bytes is a JPEG drawn over the page, a
    (str, bytes) pair is both."""
    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>", 3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"}
    kids, n = [], 4
    for page in pages:
        page_id, content_id, image_id = n, n + 1, n + 2
        n += 3
        kids.append(page_id)
        words, picture = (page, None) if isinstance(page, str) else (None, page) if isinstance(page, bytes) else page
        stream, resources = b"", []
        if picture is not None:
            from PIL import Image
            w, h = Image.open(io.BytesIO(picture)).size
            stream += b"q 468 0 0 600 72 100 cm /Im1 Do Q "
            resources.append(f"/XObject << /Im1 {image_id} 0 R >>")
            objects[image_id] = (f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
                                 f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(picture)} >>\nstream\n").encode() \
                + picture + b"\nendstream"
        else:
            objects[image_id] = b"<< >>"
        if words is not None:
            ops = ["BT /F1 12 Tf 72 720 Td"]
            for k, line in enumerate(words.split("\n")):
                ops.append(("0 -14 Td " if k else "") + f"({_escape(line)}) Tj")
            stream += (" ".join(ops) + " ET").encode("latin-1")
            resources.append("/Font << /F1 3 0 R >>")
        resources = f"<< {' '.join(resources)} >>".encode()
        objects[content_id] = f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        objects[page_id] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
                            "/Resources ").encode() + resources + b" >>"
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    out, offsets = io.BytesIO(), {}
    out.write(b"%PDF-1.4\n")
    for k in sorted(objects):
        offsets[k] = out.tell()
        out.write(f"{k} 0 obj\n".encode() + objects[k] + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {n}\n0000000000 65535 f \n".encode())
    for k in range(1, n):
        out.write(f"{offsets[k]:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def make_scans(pages: list, xobjects: dict | None = None) -> bytes:
    """A PDF of scans. Each page is its content stream (bytes), and every page names the one resource dictionary that
    holds `xobjects`, name -> a whole XObject (its dictionary and stream), as writers that keep one dictionary for the
    file do."""
    objects = {1: b"<< /Type /Catalog /Pages 2 0 R >>"}
    names = sorted(xobjects or {})
    for k, name in enumerate(names):
        objects[4 + k] = xobjects[name]
    objects[3] = ("<< /XObject << " + " ".join(f"/{name} {4 + k} 0 R" for k, name in enumerate(names)) + " >> >>").encode()
    n, kids = 4 + len(names), []
    for stream in pages:
        objects[n] = f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        objects[n + 1] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {n} 0 R /Resources 3 0 R >>").encode()
        kids.append(n + 1)
        n += 2
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    out, offsets = io.BytesIO(), {}
    out.write(b"%PDF-1.4\n")
    for k in sorted(objects):
        offsets[k] = out.tell()
        out.write(f"{k} 0 obj\n".encode() + objects[k] + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {n}\n0000000000 65535 f \n".encode())
    for k in range(1, n):
        out.write(f"{offsets[k]:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def jpeg_xobject(picture: bytes) -> bytes:
    from PIL import Image
    w, h = Image.open(io.BytesIO(picture)).size
    return (f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 "
            f"/Filter /DCTDecode /Length {len(picture)} >>\nstream\n").encode() + picture + b"\nendstream"


def jpeg(w: int = 160, h: int = 120) -> bytes:
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 30)).save(out, format="JPEG")
    return out.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


PAPER = make_pdf(["Mixture of experts\nRouting picks 8 of 256 experts.", "Results\nDecode reached 120 tokens/s."])


def anthropic_doc(data: bytes, title: str | None = "paper.pdf", media: str = "application/pdf") -> dict:
    block = {"type": "document", "source": {"type": "base64", "media_type": media, "data": b64(data)}}
    if title:
        block["title"] = title
    return block


class PdfText(unittest.TestCase):
    def setUp(self):
        documents._cache.clear()

    def test_pages_in_order_inside_one_frame(self):
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            anthropic_doc(PAPER), {"type": "text", "text": "What does page 2 say?"}]}]})
        text = messages[0]["content"]
        self.assertIsInstance(text, str)
        self.assertTrue(text.startswith('<document name="paper.pdf" pages="2">\n[page 1]\nMixture of experts'), text)
        self.assertIn("[page 2]\nResults\nDecode reached 120 tokens/s.\n</document>\n\nWhat does page 2 say?", text)
        self.assertLess(text.index("Routing picks"), text.index("[page 2]"))

    def test_claude_code_read_tool_result(self):
        """Claude Code's Read of a .pdf: a caption line, then the PDF as a document block in the tool result."""
        messages, _, _ = anthropic_to_messages({"messages": [
            {"role": "user", "content": "Summarize paper.pdf"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read",
                                               "input": {"file_path": "/w/paper.pdf"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "text", "text": "PDF file read: /w/paper.pdf (1.2KB)"},
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                "data": b64(PAPER)}}]}]}]})
        tool = [m for m in messages if m["role"] == "tool"][0]["content"]
        self.assertTrue(tool.startswith("PDF file read: /w/paper.pdf (1.2KB)\n\n<document name=\"document\" "
                                        "pages=\"2\">"), tool)
        self.assertIn("Routing picks 8 of 256 experts.", tool)

    def test_every_api_renders_the_same_prompt(self):
        data_url = "data:application/pdf;base64," + b64(PAPER)
        anthropic, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [anthropic_doc(PAPER)]}]})
        chat, _, _ = openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "file", "file": {"filename": "paper.pdf", "file_data": data_url}}]}]})
        responses = input_messages({"input": [{"role": "user", "content": [
            {"type": "input_file", "filename": "paper.pdf", "file_data": data_url}]}]})
        self.assertEqual(anthropic[0]["content"], chat[0]["content"])
        self.assertEqual(anthropic[0]["content"], responses[0]["content"])

    def test_line_wrapped_base64_is_read(self):
        """base64 in lines, as MIME encoders and `base64 FILE` write it, is the same document as on one line."""
        one_line, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [anthropic_doc(PAPER)]}]})
        lf = base64.encodebytes(PAPER).decode()                         # 76 columns, a newline after each line
        self.assertGreater(lf.count("\n"), 3)
        crlf = " " + lf.replace("\n", "\r\n") + "\t"
        for data in (lf, crlf):
            with self.subTest(data=data[:8] + ("CRLF" if "\r" in data else "LF")):
                block = {"type": "document", "title": "paper.pdf",
                         "source": {"type": "base64", "media_type": "application/pdf", "data": data}}
                anthropic, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [block]}]})
                self.assertEqual(anthropic, one_line)
                for file_data in ("data:application/pdf;base64," + data, data):   # a data: URL, and bare base64
                    chat, _, _ = openai_to_messages({"messages": [{"role": "user", "content": [
                        {"type": "file", "file": {"filename": "paper.pdf", "file_data": file_data}}]}]})
                    responses = input_messages({"input": [{"role": "user", "content": [
                        {"type": "input_file", "filename": "paper.pdf", "file_data": file_data}]}]})
                    self.assertEqual(chat[0]["content"], one_line[0]["content"])
                    self.assertEqual(responses[0]["content"], one_line[0]["content"])

    def test_the_size_limit_counts_base64_not_its_line_breaks(self):
        data = b"notes " * 40                                           # 240 bytes: 320 base64 characters, 5 lines
        with mock.patch.object(documents, "MAX_DOCUMENT_BYTES", len(data)):
            block = {"type": "document", "title": "n.txt", "source": {"type": "base64", "media_type": "text/plain",
                                                                    "data": base64.encodebytes(data).decode()}}
            messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [block]}]})
            self.assertIn("notes notes", messages[0]["content"])
            block["source"]["data"] = base64.encodebytes(data + b"more notes").decode()
            with self.assertRaises(ValueError) as e:
                anthropic_to_messages({"messages": [{"role": "user", "content": [block]}]})
            self.assertIn("limited to", str(e.exception))

    def test_context_and_untitled(self):
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            {**anthropic_doc(PAPER, title=None), "context": "from the design review"}]}]})
        self.assertTrue(messages[0]["content"].startswith(
            '<document name="document" pages="2">\n<context>from the design review</context>\n[page 1]'))

    def test_a_resent_document_is_parsed_once(self):
        import pypdf
        with mock.patch.object(pypdf, "PdfReader", wraps=pypdf.PdfReader) as reader:
            first = documents.expand_documents([anthropic_doc(PAPER)])
            again = documents.expand_documents([anthropic_doc(PAPER, title="other.pdf")])
        self.assertEqual(reader.call_count, 1)
        self.assertEqual(first[0]["text"].replace('"paper.pdf"', '"other.pdf"'), again[0]["text"])


class Pages(unittest.TestCase):
    """A Basalt extension: "pages" on a document names the PDF pages to read."""
    BOOK = make_pdf(["Preface", "Chapter one\nThe router.", "Chapter two\nThe experts.", "Index"])

    def setUp(self):
        documents._cache.clear()

    def read(self, pages) -> str:
        return documents.expand_documents([{**anthropic_doc(self.BOOK, "book.pdf"), "pages": pages}])[0]["text"]

    def test_named_pages_only_with_their_numbers(self):
        self.assertEqual(self.read("2-3"), '<document name="book.pdf" pages="4" read="2-3">\n[page 2]\nChapter one\n'
                                           'The router.\n\n[page 3]\nChapter two\nThe experts.\n</document>')
        self.assertIn('read="1,3-4"', self.read(" 4, 1 ,3 "))
        self.assertIn('read="3"', self.read(3))
        self.assertNotIn("Preface", self.read("2"))

    def test_every_api_takes_pages(self):
        data_url = "data:application/pdf;base64," + b64(self.BOOK)
        chat, _, _ = openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "file", "file": {"filename": "book.pdf", "file_data": data_url, "pages": "2"}}]}]})
        responses = input_messages({"input": [{"role": "user", "content": [
            {"type": "input_file", "filename": "book.pdf", "file_data": data_url, "pages": "2"}]}]})
        self.assertEqual(chat[0]["content"], self.read("2"))
        self.assertEqual(responses[0]["content"], self.read("2"))

    def test_pages_lift_the_page_cap(self):
        with mock.patch.object(documents, "MAX_PAGES", 2):
            self.assertIn('read="1-2"', self.read("1-2"))
            with self.assertRaises(ValueError) as e:
                self.read(None)
            self.assertIn("name the ones to read", str(e.exception))

    def test_bad_pages(self):
        for pages, words in (("5", "page 5 is past its end (4 pages)"), ("0", "such as"), ("3-2", "such as"),
                             ("a", "such as"), ("", "such as"), (True, "such as"), ([1], "such as")):
            with self.assertRaises(ValueError) as e:
                self.read(pages)
            self.assertIn(words, str(e.exception))
        with self.assertRaises(ValueError) as e:
            documents.expand_documents([{**anthropic_doc(b"plain", "a.txt", "text/plain"), "pages": "1"}])
        self.assertIn("pages are named in PDF documents only", str(e.exception))


class Names(unittest.TestCase):
    def test_names_from_urls_and_paths(self):
        for source, name in (("C:\\docs\\a.pdf", "a.pdf"), ("https://x/y/b%20c.pdf?q=1", "b c.pdf"), ("/tmp/z.pdf", "z.pdf"),
                             ("file:///tmp/d.pdf", "d.pdf"), ("https://x/", "document")):
            self.assertEqual(documents._url_name(source), name)

    def test_a_name_stays_on_its_line(self):
        text = documents.expand_documents([{"type": "document", "title": 'a\n"b"', "source": {
            "type": "text", "data": "x"}}])[0]["text"]
        self.assertEqual(text, "<document name=\"a 'b'\">\nx\n</document>")
        text = documents.expand_documents([{"type": "document", "title": 7, "source": {"type": "text", "data": "x"}}])[0]
        self.assertTrue(text["text"].startswith('<document name="document">'))


class Scans(unittest.TestCase):
    def setUp(self):
        documents._cache.clear()

    def test_a_scanned_page_is_its_own_image(self):
        scan = jpeg()
        pdf = make_pdf(["Cover text", scan, "Last page"])
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            anthropic_doc(pdf, "scan.pdf"), {"type": "text", "text": "Read it."}]}]})
        items = messages[0]["content"]
        self.assertEqual([i["type"] for i in items], ["text", "image", "text", "text"])
        self.assertTrue(items[0]["text"].endswith("[page 2: scanned, as an image]\n"), items[0]["text"])
        self.assertEqual(items[1]["source"], "data:image/jpeg;base64," + b64(scan))   # the scan's own bytes
        self.assertEqual(items[2]["text"], "[page 3]\nLast page\n</document>\n\n")
        self.assertEqual(items[3]["text"], "Read it.")

    def test_a_page_with_little_text_keeps_its_picture(self):
        """A slide or a stamped scan: its few words, then its main image; a small picture stays out."""
        picture = jpeg(640, 480)
        pdf = make_pdf([("Quarterly results", picture), ("Logo page", jpeg(200, 100)), ("words " * 60, picture)])
        items = documents.expand_documents([anthropic_doc(pdf, "deck.pdf")])
        self.assertEqual([i["type"] for i in items], ["text", "image_url", "text"])
        self.assertTrue(items[0]["text"].endswith("[page 1, with its image]\nQuarterly results\n"), items[0]["text"])
        self.assertEqual(items[1]["image_url"], "data:image/jpeg;base64," + b64(picture))
        self.assertTrue(items[2]["text"].startswith("[page 2]\nLogo page\n\n[page 3]\nwords words"), items[2]["text"])

    def test_a_tiny_image_is_not_a_scan(self):
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            anthropic_doc(make_pdf([jpeg(16, 16)]))]}]})
        self.assertEqual(messages[0]["content"], '<document name="paper.pdf" pages="1">\n[page 1: no text]\n</document>')

    def pictures(self, pdf: bytes) -> list[str]:
        return [i["image_url"] for i in documents.expand_documents([anthropic_doc(pdf, "scan.pdf")]) if i["type"] == "image_url"]

    def test_a_page_is_read_from_the_pictures_it_draws(self):
        """A file whose pages share one resource dictionary: each page's scan is its own, not the file's largest."""
        scans = [jpeg(200, 150), jpeg(640, 480), jpeg(320, 240)]
        pdf = make_scans([f"q 612 0 0 792 0 0 cm /Im{k} Do Q".encode() for k in range(3)],
                         {f"Im{k}": jpeg_xobject(scan) for k, scan in enumerate(scans)})
        self.assertEqual(self.pictures(pdf), ["data:image/jpeg;base64," + b64(scan) for scan in scans])
        # the page that draws none of them has no scan, and one that draws two has the larger
        pdf = make_scans([b"", b"q 300 0 0 300 0 0 cm /Im0 Do Q q 300 0 0 300 300 0 cm /Im2 Do Q"],
                         {f"Im{k}": jpeg_xobject(scan) for k, scan in enumerate(scans)})
        items = documents.expand_documents([anthropic_doc(pdf, "scan.pdf")])
        self.assertTrue(items[0]["text"].endswith("[page 1: no text]\n\n[page 2: scanned, as an image]\n"), items[0]["text"])
        self.assertEqual(self.pictures(pdf), ["data:image/jpeg;base64," + b64(scans[2])])

    def test_a_picture_inside_a_form_or_written_into_the_page_is_found(self):
        scans = {"Im0": jpeg_xobject(jpeg(320, 240)), "Im1": jpeg_xobject(jpeg(640, 480))}
        form = lambda content: (f"<< /Type /XObject /Subtype /Form /BBox [0 0 400 300] /Resources 3 0 R /Length {len(content)} >>\n"  # noqa: E731
                                "stream\n").encode() + content + b"\nendstream"
        # Fm0 draws Fm1, which draws Im0 and itself; nothing draws Im1
        pdf = make_scans([b"q 1 0 0 1 72 100 cm /Fm0 Do Q"], {**scans, "Fm0": form(b"/Fm1 Do"), "Fm1": form(b"q 400 0 0 300 0 0 cm /Im0 Do Q /Fm1 Do")})
        self.assertEqual(self.pictures(pdf), ["data:image/jpeg;base64," + b64(jpeg(320, 240))])
        grey = bytes(range(256)) * 16                                        # 64 x 64, one byte a pixel
        inline = b"q 400 0 0 400 100 200 cm BI /W 64 /H 64 /CS /G /BPC 8 ID " + grey + b" EI Q"
        from PIL import Image
        got = self.pictures(make_scans([inline], scans))
        self.assertEqual(len(got), 1)
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(got[0].split(",", 1)[1]))).size, (64, 64))


def pdf_object(value):
    """A Python value as a PDF object: a dict, a list, a number, a name (a str that starts with /) or a text string; a
    PDF object, such as a reference, stays as it is."""
    from pypdf.generic import ArrayObject, DictionaryObject, FloatObject, NameObject, NumberObject, PdfObject, TextStringObject
    if isinstance(value, PdfObject):
        return value
    if isinstance(value, dict):
        return DictionaryObject({NameObject(k): pdf_object(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return ArrayObject(pdf_object(v) for v in value)
    if isinstance(value, int):
        return NumberObject(value)
    if isinstance(value, float):
        return FloatObject(value)
    return NameObject(value) if value.startswith("/") else TextStringObject(value)


class FormPdf:
    """A one-page PDF with form fields: `add` stores a widget (or, with on_page false, a field that widgets name as their
    parent) and returns its reference."""

    def __init__(self, page="Application\nName:\nMember:"):
        from pypdf import PdfReader, PdfWriter
        self.writer, self.annots = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf([page])))), []

    def add(self, entries: dict, on_page: bool = True):
        ref = self.writer._add_object(pdf_object(entries))
        if on_page:
            self.annots.append(ref)
        return ref

    def widget(self, top: float, left: float = 200, **entries):
        """A form field's widget, 20 high and 100 wide, its top edge `top` above the page's foot."""
        return self.add({"/Type": "/Annot", "/Subtype": "/Widget", "/Rect": [left, top - 20, left + 100, top], **entries})

    def read(self) -> str:
        from pypdf.generic import ArrayObject, NameObject
        self.writer.pages[0][NameObject("/Annots")] = ArrayObject(self.annots)
        out = io.BytesIO()
        self.writer.write(out)
        documents._cache.clear()
        items = documents.expand_documents([anthropic_doc(out.getvalue(), "form.pdf")])
        return "".join(i["text"] for i in items if i["type"] == "text")


class FormFields(unittest.TestCase):
    """A filled form: the values a viewer draws in its fields are no part of the page's text."""
    HEAD = '<document name="form.pdf" pages="1">\n[page 1]\nApplication\nName:\nMember:\n'

    def test_a_filled_form_reads_as_filled(self):
        pdf = FormPdf()
        pdf.widget(700, **{"/FT": "/Tx", "/T": "name", "/TU": "Full name", "/V": "Marta Okonkwo"})
        pdf.widget(660, **{"/FT": "/Tx", "/T": "member", "/V": "QX-48213"})
        pdf.widget(620, **{"/FT": "/Tx", "/T": "phone", "/TU": "Telephone"})
        pdf.widget(580, **{"/FT": "/Btn", "/T": "owner", "/TU": "Owns the house", "/V": "/Yes", "/AS": "/Yes"})
        pdf.widget(540, **{"/FT": "/Btn", "/T": "tenant", "/V": "/Off", "/AS": "/Off"})
        pdf.widget(500, **{"/FT": "/Ch", "/T": "pay", "/TU": "Payment", "/Ff": 1 << 17, "/V": "bank",
                           "/Opt": [["cheque", "By cheque"], ["bank", "By bank transfer"]]})
        pdf.widget(460, **{"/FT": "/Ch", "/T": "days", "/V": ["Mon", "Thu"], "/Opt": ["Mon", "Tue", "Thu"]})
        self.assertEqual(pdf.read(), self.HEAD + "[page 1: filled form fields]\nFull name: Marta Okonkwo\nmember: QX-48213\n"
                         "Owns the house: checked\nPayment: By bank transfer\ndays: Mon, Thu\n</document>")

    def test_a_blank_form_reads_as_its_page_alone(self):
        pdf = FormPdf()
        pdf.widget(700, **{"/FT": "/Tx", "/T": "name"})
        pdf.widget(660, **{"/FT": "/Tx", "/T": "member", "/V": ""})
        pdf.widget(620, **{"/FT": "/Btn", "/T": "owner", "/V": "/Off", "/AS": "/Off"})
        pdf.widget(580, **{"/FT": "/Btn", "/Ff": 1 << 15, "/T": "shift", "/V": "/Off", "/AS": "/Off"})
        pdf.widget(540, **{"/FT": "/Ch", "/T": "days", "/V": [], "/Opt": ["Mon", "Tue"]})
        pdf.widget(500, **{"/FT": "/Sig", "/T": "signature"})
        self.assertEqual(pdf.read(), self.HEAD + "</document>")

    def test_a_radio_group_is_one_field_with_the_option_chosen(self):
        for value, options, want in (("/evening", None, "evening"), ("/1", None, "1"),
                                     ("/1", ["Morning shift", "Evening shift"], "Evening shift")):
            with self.subTest(value=value, options=options):
                pdf = FormPdf()
                group = pdf.add({"/FT": "/Btn", "/Ff": 1 << 15, "/T": "shift", "/TU": "Shift",
                                 "/V": value, **({"/Opt": options} if options else {})}, on_page=False)
                for k in range(2):
                    pdf.widget(700, 200 + 120 * k, **{"/Parent": group, "/AS": "/Off"})
                self.assertEqual(pdf.read(), self.HEAD + f"[page 1: filled form fields]\nShift: {want}\n</document>")

    def test_a_check_box_that_names_its_choice(self):
        pdf = FormPdf()
        pdf.widget(700, **{"/FT": "/Btn", "/T": "status", "/V": "/Married", "/AS": "/Married"})
        pdf.widget(660, **{"/FT": "/Btn", "/T": "ticked", "/AS": "/On"})      # no /V: the widget's own state
        self.assertIn("status: checked (Married)\nticked: checked\n", pdf.read())

    def test_names_and_values_come_from_the_parents(self):
        pdf = FormPdf()
        address = pdf.add({"/T": "address", "/FT": "/Tx"}, on_page=False)
        city = pdf.add({"/T": "city", "/Parent": address, "/V": "Oslo"}, on_page=False)
        pdf.widget(700, **{"/Parent": city})
        pdf.widget(700, 320, **{"/Parent": city})             # the same field shown twice on the page
        pdf.widget(660, **{"/T": "street", "/Parent": address, "/V": "Storgata 4"})
        self.assertEqual(pdf.read(), self.HEAD + "[page 1: filled form fields]\naddress.city: Oslo\naddress.street: Storgata 4\n"
                         "</document>")

    def test_fields_are_read_in_the_order_of_the_page(self):
        pdf = FormPdf()                                  # stored out of order, and two rows of two
        for name, top, left in (("d", 660, 320), ("a", 700, 200), ("c", 662, 200), ("b", 698, 320), ("e", 500, 200)):
            pdf.widget(top, left, **{"/FT": "/Tx", "/T": name, "/V": name.upper()})
        self.assertIn("[page 1: filled form fields]\na: A\nb: B\nc: C\nd: D\ne: E\n", pdf.read())

    def test_what_a_reader_does_not_see_is_left_out(self):
        pdf = FormPdf()
        pdf.widget(700, **{"/FT": "/Btn", "/Ff": 1 << 16, "/T": "send"})                       # a push button
        pdf.widget(660, **{"/FT": "/Tx", "/T": "internal", "/V": "X-0091", "/F": 2})           # hidden
        pdf.widget(620, **{"/FT": "/Tx", "/T": "pin", "/Ff": 1 << 13, "/V": "4471"})           # a password field
        self.assertEqual(pdf.read(), self.HEAD + "[page 1: filled form fields]\npin: (hidden)\n</document>")

    def test_a_signed_field_says_by_whom_and_when(self):
        pdf = FormPdf()
        pdf.widget(700, **{"/FT": "/Sig", "/T": "sig", "/TU": "Signature",
                           "/V": {"/Type": "/Sig", "/Name": "I. Solheim", "/M": "D:20261130101500+01'00'"}})
        pdf.widget(660, **{"/FT": "/Sig", "/T": "witness", "/V": {"/Type": "/Sig"}})
        self.assertIn("Signature: signed by I. Solheim on 2026-11-30\nwitness: signed\n", pdf.read())

    def test_a_long_value_stored_as_a_stream(self):
        from pypdf.generic import DecodedStreamObject
        stream = DecodedStreamObject()
        stream.set_data("line one\r\nline two".encode("utf-16"))
        pdf = FormPdf()
        pdf.widget(700, **{"/FT": "/Tx", "/T": "notes", "/V": pdf.writer._add_object(stream)})
        self.assertIn("notes: line one\nline two\n", pdf.read())

    def test_a_damaged_annotation_is_left_out_and_the_page_reads(self):
        from pypdf.generic import NameObject
        pdf = FormPdf()
        pdf.add(7)                                            # not an annotation at all
        loop = pdf.widget(700, **{"/FT": "/Tx"})              # no name anywhere: its parent is itself
        loop.get_object()[NameObject("/Parent")] = loop
        pdf.widget(660, **{"/FT": "/Tx", "/T": "ok", "/V": "fine", "/Rect": ["/x"]})
        self.assertEqual(pdf.read(), self.HEAD + "[page 1: filled form fields]\nok: fine\n</document>")

    def test_a_scanned_form_gives_its_fields_after_its_picture(self):
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import ArrayObject, NameObject
        writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf([jpeg(), "Last page"]))))
        ref = writer._add_object(pdf_object({"/Type": "/Annot", "/Subtype": "/Widget", "/Rect": [200, 680, 300, 700],
                                            "/FT": "/Tx", "/T": "name", "/V": "Marta"}))
        writer.pages[0][NameObject("/Annots")] = ArrayObject([ref])
        out = io.BytesIO()
        writer.write(out)
        documents._cache.clear()
        items = documents.expand_documents([anthropic_doc(out.getvalue(), "scan.pdf")])
        self.assertEqual([i["type"] for i in items], ["text", "image_url", "text"])
        self.assertTrue(items[0]["text"].endswith("[page 1: scanned, as an image]\n"), items[0]["text"])
        self.assertEqual(items[2]["text"], "[page 1: filled form fields]\nname: Marta\n\n[page 2]\nLast page\n</document>")


class TextDocuments(unittest.TestCase):
    def test_text_source_and_base64_text(self):
        plain, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            {"type": "document", "title": "notes.md", "source": {"type": "text", "media_type": "text/plain",
                                                                "data": "line one\r\nline two\n\n\n\nend"}}]}]})
        self.assertEqual(plain[0]["content"], '<document name="notes.md">\nline one\nline two\n\nend\n</document>')
        coded, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            anthropic_doc(b"line one\r\nline two\n\n\n\nend", "notes.md", "text/plain")]}]})
        self.assertEqual(coded, plain)

    def test_content_source_keeps_its_blocks(self):
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            {"type": "document", "title": "deck", "source": {"type": "content", "content": [
                {"type": "text", "text": "slide one"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]}}]}]})
        self.assertEqual(messages[0]["content"], [
            {"type": "text", "text": '<document name="deck">\n'},
            {"type": "text", "text": "slide one"},
            {"type": "image", "source": "data:image/png;base64,AA=="},
            {"type": "text", "text": "\n</document>"}])


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
PR = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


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
            return self.read(data, name="b.xlsx").split("[sheet S]\n")[1].removesuffix("\n</document>")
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


class Refusals(unittest.TestCase):
    def refused(self, block: dict, words: str):
        with self.assertRaises(ValueError) as e:
            anthropic_to_messages({"messages": [{"role": "user", "content": [block]}]})
        self.assertIn(words, str(e.exception))

    def test_password_protected(self):
        from pypdf import PdfReader, PdfWriter
        writer = PdfWriter(clone_from=PdfReader(io.BytesIO(PAPER)))
        writer.encrypt(user_password="secret", owner_password="owner", algorithm="RC4-128")
        out = io.BytesIO()
        writer.write(out)
        self.refused(anthropic_doc(out.getvalue()), "password-protected")

    def test_owner_only_encryption_is_read(self):
        from pypdf import PdfReader, PdfWriter
        writer = PdfWriter(clone_from=PdfReader(io.BytesIO(PAPER)))
        writer.encrypt(user_password="", owner_password="owner", algorithm="RC4-128")
        out = io.BytesIO()
        writer.write(out)
        documents._cache.clear()
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            anthropic_doc(out.getvalue())]}]})
        self.assertIn("Routing picks 8 of 256 experts.", messages[0]["content"])

    def test_damaged_and_mislabelled(self):
        self.refused(anthropic_doc(b"%PDF-1.4\n garbage"), "could not be read as a PDF")
        self.refused(anthropic_doc(b"plain words"), "is not a PDF")
        self.refused(anthropic_doc(b"\x89PNG....", media="image/png"), "media type 'image/png' is not read")
        self.refused({"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                     "data": "@@@"}}, "not valid base64")

    def test_files_are_named(self):
        self.refused({"type": "document", "source": {"type": "file", "file_id": "file_1"}}, "keeps no files")
        with self.assertRaises(ValueError) as e:
            openai_to_messages({"messages": [{"role": "user", "content": [
                {"type": "file", "file": {"file_id": "file-1"}}]}]})
        self.assertIn("keeps no files", str(e.exception))

    def test_too_many_pages(self):
        with mock.patch.object(documents, "MAX_PAGES", 1):
            documents._cache.clear()
            self.refused(anthropic_doc(PAPER), "2 pages; at most 1 are read")

    def test_malformed_types_context_nul_and_case_insensitive_data_url(self):
        # non-str media_type raises ValueError, not AttributeError
        self.refused({"type": "document", "source": {"type": "base64", "media_type": 123, "data": b64(b"hi")}},
                     "media_type must be a string")
        # non-str text inside content document raises ValueError
        self.refused({"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": 99}]}},
                     "string text")
        # NUL inside context does not crash content document framing
        msgs, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            {"type": "document", "title": "deck", "context": "a\0b",
             "source": {"type": "content", "content": [{"type": "text", "text": "slide 1"}]}}]}]})
        self.assertIn("<context>a\0b</context>", msgs[0]["content"])
        self.assertIn("slide 1", msgs[0]["content"])
        # case-insensitive data: URL scheme and ;BASE64 parameter
        upper_url = "DATA:TEXT/PLAIN;charset=utf-8;BASE64," + b64(b"hello case")
        chat, _, _ = openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "file", "file": {"filename": "a.txt", "file_data": upper_url}}]}]})
        self.assertEqual(chat[0]["content"], '<document name="a.txt">\nhello case\n</document>')
        plain_url = "Data:text/plain,hello%20world"
        chat2, _, _ = openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "file", "file": {"filename": "b.txt", "file_data": plain_url}}]}]})
        self.assertEqual(chat2[0]["content"], '<document name="b.txt">\nhello world\n</document>')


class ByUrlOrPath(unittest.TestCase):
    """A document named by URL or path is read under the request's image-source policy."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "paper.pdf")
        with open(self.path, "wb") as f:
            f.write(PAPER)

    def tearDown(self):
        self.dir.cleanup()

    def convert(self, block: dict, allowed=None):
        if allowed is None:
            return anthropic_to_messages({"messages": [{"role": "user", "content": [block]}]})[0]
        with documents.sources(allowed):
            return anthropic_to_messages({"messages": [{"role": "user", "content": [block]}]})[0]

    def test_a_local_client_names_a_file(self):
        local = ImageSources(local=True, why="")
        for url in (self.path, "file://" + self.path):
            text = self.convert({"type": "document", "source": {"type": "url", "url": url}}, local)[0]["content"]
            self.assertTrue(text.startswith('<document name="paper.pdf" pages="2">'), text)
        responses = None
        with documents.sources(local):
            responses = input_messages({"input": [{"role": "user", "content": [
                {"type": "input_file", "file_url": "file://" + self.path}]}]})
        self.assertEqual(responses[0]["content"], text)

    def test_a_remote_client_needs_the_image_dir(self):
        block = {"type": "document", "title": "p.pdf", "source": {"type": "url", "url": self.path}}
        with self.assertRaises(ValueError) as e:
            self.convert(block, ImageSources(why="peer"))
        self.assertIn("document 'p.pdf': image source refused by server policy", str(e.exception))
        allowed = ImageSources(dirs=(os.path.realpath(self.dir.name),), why="peer")
        self.assertIn("Routing picks", self.convert(block, allowed)[0]["content"])

    def test_no_policy_reads_nothing(self):
        with self.assertRaises(ValueError) as e:
            self.convert({"type": "document", "source": {"type": "url", "url": self.path}})
        self.assertIn("refused by server policy", str(e.exception))

    def test_a_text_file_by_path(self):
        notes = os.path.join(self.dir.name, "notes.txt")
        with open(notes, "w") as f:
            f.write("port 9473")
        text = self.convert({"type": "document", "source": {"type": "url", "url": notes}},
                            ImageSources(local=True, why=""))[0]["content"]
        self.assertEqual(text, '<document name="notes.txt">\nport 9473\n</document>')


class OverHttp(unittest.TestCase):
    def post(self, path: str, body: dict):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=16384)
        service = Service(engine, tok, TEMPLATE)
        httpd = serve(service, port=0)
        connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        try:
            connection.request("POST", path, json.dumps({"model": service.model, **body}),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read()), tok.decode(engine.last_prompt)
        finally:
            connection.close()
            httpd.shutdown()
            httpd.server_close()

    def test_messages_and_count_tokens(self):
        body = {"max_tokens": 16, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": [
            anthropic_doc(PAPER), {"type": "text", "text": "Summarize."}]}]}
        status, reply, prompt = self.post("/v1/messages", body)
        self.assertEqual(status, 200, reply)
        self.assertIn("Decode reached 120 tokens/s.", prompt)
        status, counted, _ = self.post("/v1/messages/count_tokens", body)
        self.assertEqual(status, 200, counted)
        self.assertGreater(counted["input_tokens"], len("Decode reached 120 tokens/s."))

    def test_this_machine_names_a_path(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "paper.pdf")
            with open(path, "wb") as f:
                f.write(PAPER)
            status, reply, prompt = self.post("/v1/messages", {"max_tokens": 16, "messages": [{"role": "user", "content": [
                {"type": "document", "source": {"type": "url", "url": path}}]}]})
        self.assertEqual(status, 200, reply)
        self.assertIn("Routing picks 8 of 256 experts.", prompt)

    def test_a_bad_document_is_a_400(self):
        status, reply, _ = self.post("/v1/chat/completions", {"max_tokens": 16, "messages": [{"role": "user", "content": [
            {"type": "file", "file": {"filename": "x.pdf", "file_data": "data:application/pdf;base64," + b64(b"%PDF-1.4 x")}}]}]})
        self.assertEqual(status, 400, reply)
        self.assertIn("could not be read as a PDF", reply["error"]["message"])


if __name__ == "__main__":
    unittest.main()
