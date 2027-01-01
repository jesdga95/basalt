"""Documents in message content: Anthropic `document` blocks, Chat Completions `file` parts and Responses `input_file`
parts become the text and image items every API's content is made of. A PDF gives its text layer page by page; a page
with little or no text gives its main embedded image (a scan, a slide's picture) to the vision encoder too, what a form's
fields are filled in with follows their page, and text typed onto a page is in its text. Plain-text documents give their
text, and so do Anthropic `search_result` blocks. Reading the same bytes again is a cache hit, so a document resent on
every turn of a conversation renders the same prompt and costs no second parse."""
from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import io
import logging
import math
import operator
import posixpath
import re
import threading
import time
import urllib.parse
import zipfile
from collections import OrderedDict
from datetime import date, datetime, timedelta
from xml.etree import ElementTree

from serve.api.pdf_fonts import add_character_maps
from serve.api.pdf_png import stored_png
from serve.engine.image_source import _WS, IMAGE_MAX_BYTES, ImageRefused, ImageSources, load_image
from serve.engine.vision import IMAGE_MAX_PIXELS

DOCUMENT_PARTS = ("document", "file", "input_file", "search_result")
MAX_DOCUMENT_BYTES = 64 << 20       # one document's bytes after base64
MAX_PAGES = 600                     # pages read from one PDF
MIN_SCAN_PIXELS = 64 * 64           # a smaller image on a page without text is decoration, not the page
SPARSE_TEXT = 200                   # a page with less text is read with its main image too (a stamped scan, a slide)
MIN_PICTURE_PIXELS = 512 * 512      # the main image of a page that has some text must be this large
MAX_PAGE_FIELDS = 4096              # annotations looked at on one page for its form fields
_CACHE_ENTRIES = 32

_cache: OrderedDict[str, tuple] = OrderedDict()
_cache_lock = threading.Lock()
_request = threading.local()                # the image-source policy of the request this thread serves
_parses = threading.Semaphore(2)            # PDFs are parsed outside the request turn: this bounds the CPU and memory
_OFFICE_TYPES = {"application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word (.docx)",
                 "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint (.pptx)",
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel (.xlsx)"}
MAX_PART_BYTES = 64 << 20           # one XML part of an Office file, unpacked
MAX_OFFICE_BYTES = 64 << 20         # all XML parts read from one Office file together, unpacked
MAX_OFFICE_ENTRIES = 10000          # archive entries allowed in one Office zip file
MAX_OFFICE_PARTS = 1000             # XML parts read from one Office file (guards repeated refs)
_TEXT_TYPES = ("application/json", "application/xml", "application/x-yaml", "application/yaml", "application/csv",
               "application/javascript", "application/x-sh")


def is_document(part) -> bool:
    return isinstance(part, dict) and part.get("type") in DOCUMENT_PARTS


def has_document(content) -> bool:
    return isinstance(content, list) and any(is_document(p) for p in content)


def expand_documents(content: list) -> list:
    """`content` with each document part replaced by its text and image items, in place. A document beside other
    parts is set off from them by blank lines, so a tool result's caption and the document text stay apart."""
    out = []
    for k, part in enumerate(content):
        if not is_document(part):
            out.append(part)
            continue
        items = [dict(i) for i in _document_items(part)]
        if items and items[0]["type"] == "text" and k > 0:
            items[0]["text"] = "\n\n" + items[0]["text"]
        if items and items[-1]["type"] == "text" and k < len(content) - 1:
            items[-1]["text"] += "\n\n"
        out.extend(items)
    return out


@contextlib.contextmanager
def sources(allowed: ImageSources):
    """While a request is turned into messages: a document named by URL or path is read under `allowed`, the policy
    its images get. Outside one, every such document is refused."""
    _request.allowed = allowed
    try:
        yield
    finally:
        _request.allowed = None


def _fetch(source: str, name: str) -> bytes:
    try:
        return load_image(source, getattr(_request, "allowed", None) or ImageSources())
    except ImageRefused as e:
        print(f"[server] error: document {_quoted(name)}: {e.log_line}", flush=True)
        raise ValueError(f"document {name!r}: {e}") from None
    except ValueError as e:
        raise ValueError(f"document {name!r}: {e}") from None


def _given(value) -> str:
    return value if isinstance(value, str) else ""


def _url_name(source: str) -> str:
    """The file name a URL or a path ends in (either separator)."""
    path = source
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]+://", source):
        try:
            parts = urllib.parse.urlsplit(source)
            path = urllib.parse.unquote(parts.path or (parts.netloc if parts.scheme.lower() == "file" else ""))
        except ValueError:
            path = ""
    return re.split(r"[\\/]", path.rstrip("\\/"))[-1] or "document"


# ------------------------------------------------------------------------------------------------ the part shapes
def _document_items(part: dict) -> tuple:
    kind = part["type"]
    if kind == "document":                                   # Anthropic Messages
        return _anthropic(part)
    if kind == "search_result":                              # Anthropic Messages: a client's own search
        return _search_result(part)
    spec = part.get("file") if kind == "file" else part      # Chat Completions nests the fields under "file"
    if not isinstance(spec, dict):
        raise ValueError(f"a {kind} part needs a \"file\" object with file_data")
    name = _given(spec.get("filename")) or "document"
    if spec.get("file_data"):
        media, data = _data_url(spec["file_data"], kind)
        return _read(data, media, name, None, spec.get("pages"))
    if spec.get("file_id"):
        raise ValueError(f"{kind}: this server keeps no files, so a file_id cannot be read; send the file's bytes "
                         "as file_data (a data: URL)")
    if isinstance(spec.get("file_url"), str) and spec["file_url"]:
        name = _given(spec.get("filename")) or _url_name(spec["file_url"])
        return _read(_fetch(spec["file_url"], name), "", name, None, spec.get("pages"))
    raise ValueError(f"a {kind} part needs file_data (a data: URL with the file's bytes) or file_url")


def _anthropic(part: dict) -> tuple:
    src = part.get("source")
    if not isinstance(src, dict):
        raise ValueError("a document block needs a source object")
    name = _given(part.get("title")) or "document"
    context = part.get("context") if isinstance(part.get("context"), str) else None
    kind = src.get("type")
    if kind == "base64":
        media = src.get("media_type")
        if media is not None and not isinstance(media, str):
            raise ValueError("a document's source.media_type must be a string")
        return _read(_b64(src.get("data"), "document source.data"), media or "", name, context,
                     part.get("pages"))
    if kind == "text":
        if not isinstance(src.get("data"), str):
            raise ValueError("a text document's source.data must be a string")
        return (_text_item(_wrap(name, None, context, _clean(src["data"]))),)
    if kind == "content":                                   # the client's own text and image blocks
        body = src.get("content")
        if isinstance(body, str):
            return (_text_item(_wrap(name, None, context, body)),)
        if not isinstance(body, list):
            raise ValueError("a content document's source.content must be a string or a list of blocks")
        head, tail = _header(name, None, context), "\n</document>"
        items = [_text_item(head)]
        for block in body:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if text is not None and not isinstance(text, str):
                    raise ValueError("a content document's text block must have a string text")
                items.append(_text_item(text or ""))
            elif isinstance(block, dict) and block.get("type") == "image":
                items.append(block)
            else:
                raise ValueError("a content document holds text and image blocks only")
        items.append(_text_item(tail))
        return tuple(items)
    if kind == "file":
        raise ValueError("document: this server keeps no files, so a file_id cannot be read; send the file's bytes "
                         "as a base64 source")
    if kind == "url":
        if not isinstance(src.get("url"), str) or not src["url"]:
            raise ValueError("a url document needs source.url")
        name = _given(part.get("title")) or _url_name(src["url"])
        return _read(_fetch(src["url"], name), "", name, context, part.get("pages"))
    raise ValueError(f"document source type {kind!r} is not supported (base64, text, content and url are)")


def _search_result(part: dict) -> tuple:
    """A search result's text blocks, one per line, under its source and title."""
    for key in ("source", "title"):
        if not isinstance(part.get(key), str):
            raise ValueError(f"a search_result block needs a string {key}")
    body = part.get("content")
    if not isinstance(body, list):
        raise ValueError("a search_result block needs a content list of text blocks")
    if not all(isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str) for b in body):
        raise ValueError("a search_result block's content holds text blocks only, each with a string text")
    text = "\n".join(b["text"] for b in body)
    return (_text_item(f"<search_result source={_quoted(part['source'])} title={_quoted(part['title'])}>\n"
                       f"{text}\n</search_result>"),)


def _data_url(value, kind: str) -> tuple[str, bytes]:
    """file_data as (media type, bytes): a data: URL, or bare base64 as some clients send it."""
    if not isinstance(value, str):
        raise ValueError(f"{kind}: file_data must be a string")
    m = re.match(r"data:([^;,]*)(;[^,]*)?,", value, re.IGNORECASE)
    if not m:
        return "", _b64(value, f"{kind} file_data")
    body = value[m.end():]
    params = [p.strip().lower() for p in (m.group(2) or "").split(";") if p.strip()]
    if "base64" not in params:
        from urllib.parse import unquote_to_bytes
        raw = unquote_to_bytes(body)
        if len(raw) > MAX_DOCUMENT_BYTES:
            raise ValueError(f"{kind} file_data: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
        return m.group(1), raw
    return m.group(1), _b64(body, f"{kind} file_data")


def _b64(value, what: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a base64 string")
    value = value.translate(_WS)                        # line-wrapped base64, as an image's data: URL is read
    if len(value) > MAX_DOCUMENT_BYTES * 4 // 3 + 4:
        raise ValueError(f"{what}: a document is limited to {MAX_DOCUMENT_BYTES >> 20} MiB")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"{what} is not valid base64") from None


# ------------------------------------------------------------------------------------------------ reading
def _read(data: bytes, media: str, name: str, context: str | None, want=None) -> tuple:
    """A document's items; `want` (a Basalt extension: "1-5,8") names the PDF pages to read, None all of them."""
    if not isinstance(media, str):
        raise ValueError(f"document {name!r}: media_type must be a string")
    media = media.split(";")[0].strip().lower()
    pdf = data[:1024].lstrip().startswith(b"%PDF-")
    if media == "application/pdf" or (pdf and media in ("", "application/octet-stream")):
        if not pdf:
            raise ValueError(f"document {name!r} is not a PDF (it does not start with %PDF-)")
        key = f"pdf:{hashlib.sha256(data).hexdigest()}:{want!r}"
        with _cache_lock:
            hit = _cache.get(key)
            if hit is not None:
                _cache.move_to_end(key)
        if hit is None:
            with _parses:
                hit = _read_pdf(data, name, want)
            with _cache_lock:
                _cache[key] = hit
                while len(_cache) > _CACHE_ENTRIES:
                    _cache.popitem(last=False)
        pages, read, items = hit
        return _framed(name, pages, read, context, items)
    if want is not None:
        raise ValueError(f"document {name!r}: pages are named in PDF documents only")
    office = _office_kind(data) if media in _OFFICE_TYPES or media in ("", "application/octet-stream") else None
    if office:
        body, count = _read_office(data, name, *office)
        return (_text_item(_wrap(name, None, context, body, count)),)
    if media in _OFFICE_TYPES:
        raise ValueError(f"document {name!r} is not a {_OFFICE_TYPES[media]} file")
    if media.startswith("text/") or media in _TEXT_TYPES or (media in ("", "application/octet-stream") and not pdf):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(f"document {name!r} is not UTF-8 text") from None
        return (_text_item(_wrap(name, None, context, _clean(text))),)
    raise ValueError(f"document {name!r}: media type {media!r} is not read (PDF, Word, PowerPoint, Excel and text "
                     "documents are)")


def _read_pdf(data: bytes, name: str, want) -> tuple[int, str | None, tuple]:
    """(pages, the pages read as named or None for all, items) for a PDF: a text item per run of text pages and an
    image item per page read as its image. Items carry page text only; _framed adds the frame."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValueError("this server cannot read PDF documents: pypdf is missing (`uv sync` in the Basalt folder)") \
            from None
    from serve.api import pdf_notes
    logging.getLogger("pypdf").setLevel(logging.ERROR)     # damaged-but-readable files warn on every object
    add_character_maps()
    t0 = time.monotonic()
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"document {name!r} is a password-protected PDF")
        n = len(reader.pages)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001  pypdf raises many kinds on a damaged file
        raise ValueError(f"document {name!r} could not be read as a PDF: {e}") from None
    chosen, read = _page_list(want, n, name)
    if len(chosen) > MAX_PAGES:
        raise ValueError(f"document {name!r}: {len(chosen)} pages; at most {MAX_PAGES} are read per document "
                         "(name the ones to read with \"pages\")")
    items, text, scans, chars, filled, noted = [], [], 0, 0, 0, 0
    for k in chosen:
        try:
            page = reader.pages[k]
            body = _clean(page.extract_text() or "")
            notes = pdf_notes.added(page)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"document {name!r}: page {k + 1} could not be read: {e}") from None
        chars += len(body)
        noted += len(notes)
        fields = _filled_fields(page)
        filled += len(fields)
        form = f"[page {k + 1}: filled form fields]\n" + "\n".join(fields) + "\n" if fields else ""
        image = None if len(body) >= SPARSE_TEXT else _scan_of(page, MIN_PICTURE_PIXELS if body else MIN_SCAN_PIXELS)
        if image is None:
            body = pdf_notes.read_with(body, page, notes)[0] if notes else body
            text.append((f"[page {k + 1}]\n{body}\n" if body else f"[page {k + 1}: no text]\n") + form)
            continue
        scans += 1
        if notes:
            body, notes = pdf_notes.read_with(body, page, notes, pictured=True)
        text.append(f"[page {k + 1}, with its image]\n{body}\n" if body else f"[page {k + 1}: scanned, as an image]\n")
        items.append(_text_item("\n".join(text)))
        items.append({"type": "image_url", "image_url": image})
        text = [pdf_notes.boxes(page, k + 1, notes)] if notes else []
        text += [form] if form else []
    if text:
        items.append(_text_item("\n".join(text)))
    print(f"[server] document: {_quoted(name)} {n} pages" + (f", read {read}" if read else "") +
          f", {scans} as images, {chars} chars of text" + (f", {filled} filled form fields" if filled else "") +
          (f", {noted} notes" if noted else "") + f", {time.monotonic() - t0:.2f}s", flush=True)
    return n, read, tuple(items)


# ------------------------------------------------------------------------------------------------ the fields of a PDF form
def _entry(node, key: str, inherited: bool = False):
    """A dictionary's entry, or the nearest parent's when `inherited`; None when there is none or it cannot be read."""
    try:
        value = node.get_inherited(key) if inherited else node[key] if key in node else None
    except Exception:  # noqa: BLE001  a reference that does not resolve, a cycle of parents
        return None
    return None if type(value).__name__ == "NullObject" else value


def _pdf_text(value) -> str:
    """A text string, a name without its slash, or a text stream, as text."""
    data = getattr(value, "get_data", None)
    if callable(data):
        try:
            value = data()
        except Exception:  # noqa: BLE001  a filter pypdf cannot decode
            return ""
    if isinstance(value, bytes):                        # text pypdf did not decode
        code = "utf-16" if value[:2] in (b"\xfe\xff", b"\xff\xfe") else "utf-8-sig" if value[:3] == b"\xef\xbb\xbf" else "latin-1"
        return value.decode(code, "replace")
    if isinstance(value, str):
        return value[1:] if type(value).__name__ == "NameObject" and value.startswith("/") else str(value)
    return str(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else ""


def _field_of(widget):
    """The form field a widget shows: the widget itself, or the parent that names it."""
    node = widget
    for _ in range(32):
        if _entry(node, "/T") is not None:
            return node
        node = _entry(node, "/Parent")
        if not isinstance(node, dict):
            return None
    return None


def _field_name(field) -> str:
    """A field's label: its tooltip, the name a form gives a reader, else its own name under its parents'."""
    label = _pdf_text(_entry(field, "/TU")).strip()
    if label:
        return label
    parts, node = [], field
    for _ in range(32):
        if not isinstance(node, dict):
            break
        part = _pdf_text(_entry(node, "/T"))
        if part:
            parts.append(part)
        node = _entry(node, "/Parent")
    return ".".join(reversed(parts))


def _field_value(field, widget) -> str:
    """A form field's value as a reader of the page sees it; "" for one left empty and for a push button."""
    kind, value = _entry(field, "/FT", True), _entry(field, "/V", True)
    flags = _entry(field, "/Ff", True)
    flags = int(flags) if isinstance(flags, (int, float)) else 0
    if kind == "/Btn":
        state = _pdf_text(value if value is not None else _entry(widget, "/AS"))
        if state in ("", "Off") or flags & 0x10000:     # a push button
            return ""
        if not flags & 0x8000:                          # a check box
            return "checked" if state.lower() in ("yes", "on", "1", "true", "x", "checked") else f"checked ({state})"
        options = _entry(field, "/Opt", True)           # a radio group: the option chosen, which may be a place in this list
        if state.isdigit() and isinstance(options, list) and int(state) < len(options):
            return _pdf_text(options[int(state)].get_object())
        return state
    if kind == "/Sig":
        if not isinstance(value, dict):
            return ""
        signer, when = _pdf_text(_entry(value, "/Name")).strip(), re.match(r"D:(\d{4})(\d\d)(\d\d)", _pdf_text(_entry(value, "/M")))
        return "signed" + (f" by {signer}" if signer else "") + (" on " + "-".join(when.groups()) if when else "")
    if kind == "/Ch":
        shown = {}                                      # an option's export value -> the text the list shows
        options = _entry(field, "/Opt", True)
        for option in options if isinstance(options, list) else []:
            option = option.get_object()
            if isinstance(option, list) and len(option) == 2:
                shown[_pdf_text(option[0].get_object())] = _pdf_text(option[1].get_object())
        chosen = [_pdf_text(v.get_object()) for v in value] if isinstance(value, list) else [_pdf_text(value)]
        return ", ".join(shown.get(c, c) for c in chosen if c)
    text = _clean(_pdf_text(value))
    return "(hidden)" if text and flags & 0x2000 else text   # a password field shows dots


def _place(widget) -> tuple[float, float, float]:
    """Where a widget sits on its page: (its top edge, its left edge, its height); zeros when it does not say."""
    try:
        x0, y0, x1, y1 = (float(v.get_object()) for v in _entry(widget, "/Rect"))
    except (TypeError, ValueError):
        return 0.0, 0.0, 0.0
    return max(y0, y1), min(x0, x1), abs(y1 - y0)


def _reading_order(placed: list) -> list[str]:
    """Lines placed on a page as (top, left, height, line), in the order they are read: rows from the top of the page, a
    row from its left. A line is in a row when its top is within half the height of the row's first."""
    placed.sort(key=lambda p: -p[0])
    out, row = [], []
    for item in placed:
        if row and row[0][0] - item[0] > max(row[0][2], 4.0) / 2:
            out += [p[3] for p in sorted(row, key=lambda p: p[1])]
            row = []
        row.append(item)
    return out + [p[3] for p in sorted(row, key=lambda p: p[1])]


def _filled_fields(page) -> list[str]:
    """The filled form fields of a page, a `name: value` line each in reading order. A viewer draws them over the page, so
    its text layer has none of them. A field shown several times is read once; an empty one, a hidden one and a push
    button are left out."""
    annots = _entry(page, "/Annots")
    placed, seen = [], set()
    for ref in (annots if isinstance(annots, list) else [])[:MAX_PAGE_FIELDS]:
        try:
            widget = ref.get_object()
            if not isinstance(widget, dict) or _entry(widget, "/Subtype") != "/Widget":
                continue
            field, flags = _field_of(widget), _entry(widget, "/F")
            if field is None or id(field) in seen or (isinstance(flags, int) and flags & 0x22):   # hidden, or not on screen
                continue
            value = _field_value(field, widget)
            if value:
                seen.add(id(field))
                placed.append((*_place(widget), f"{_field_name(field)}: {value}"))
        except Exception:  # noqa: BLE001  a damaged field is left out; the page still reads
            continue
    return _reading_order(placed)


def _page_list(want, n: int, name: str) -> tuple[list[int], str | None]:
    """The 0-based pages `want` names ("3", "1-5", "1-5,8", or a number), in order without repeats, and the 1-based
    ranges as text; None names every page."""
    if want is None:
        return list(range(n)), None
    if isinstance(want, int) and not isinstance(want, bool):
        want = str(want)
    usage = f"document {name!r}: pages must name pages and ranges such as \"1-5,8\", not {want!r}"
    if not isinstance(want, str) or not want.strip():
        raise ValueError(usage)
    chosen = set()
    for piece in want.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", piece)
        if not m:
            raise ValueError(usage)
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        if first < 1 or last < first:
            raise ValueError(usage)
        if last > n:
            raise ValueError(f"document {name!r}: page {last} is past its end ({n} pages)")
        chosen.update(range(first - 1, last))
    pages = sorted(chosen)
    runs, start = [], pages[0]
    for a, b in zip(pages, pages[1:] + [None]):
        if b != a + 1:
            runs.append(f"{start + 1}" if start == a else f"{start + 1}-{a + 1}")
            start = b
    return pages, ",".join(runs)


def _drawn_images(page) -> dict:
    """The images a page draws, each one's dictionary under the key pypdf gives it: those in its content, inside a form it
    draws and written into the content itself (an empty dictionary). The page's resources may name more: jsPDF and FPDF
    keep one dictionary for the whole file."""
    from pypdf.generic import ContentStream
    images, forms = {k: {} for k in page.images.keys() if k[0] == "~"}, set()

    def walk(holder, content, path: tuple) -> None:
        resources = holder["/Resources"] if "/Resources" in holder else {}
        named = resources["/XObject"] if "/XObject" in resources else {}
        if not named:                                  # nothing to draw by name: the content need not be parsed
            return
        for name in dict.fromkeys(str(args[0]) for args, operator in content.operations if operator == b"Do" and args):
            drawn = named[name] if name in named else {}
            kind = drawn["/Subtype"] if "/Subtype" in drawn else None
            if kind == "/Image":
                images[(*path, name)] = drawn
            elif kind == "/Form" and id(drawn) not in forms:   # once: a form may draw itself
                forms.add(id(drawn))
                walk(drawn, ContentStream(drawn, page.pdf), (*path, name))

    content = page.get_contents()
    if content is not None:
        walk(page, content, ())
    return images


def _plain_jpeg(stored: dict) -> bool:
    """Whether an image is a JPEG without a soft mask. The other kinds, and a soft mask, take pypdf far more time and
    memory for a pixel."""
    kind = _entry(stored, "/Filter")
    return (kind[-1] if isinstance(kind, list) and kind else kind) == "/DCTDecode" and "/SMask" not in stored


def _largest(page, images: dict, colour_pixels: int = 75_000_000 // 4) -> tuple:
    """The largest of these images, as a file and as a Pillow image, its pixels, and those left out for their size: plain JPEGs
    over pypdf's limit and PNGs with more than `colour_pixels` in colour."""
    best, size, over = None, 0, {}
    for key, stored in images.items():
        png = stored if isinstance(stored, bytes) else stored_png(stored, IMAGE_MAX_PIXELS)
        try:
            if png:
                from PIL import Image
                data, pil = png, Image.open(io.BytesIO(png))
            else:
                img = page.images[key]
                data, pil = img.data, img.image
        except Exception as e:  # noqa: BLE001  over the limit, or an image filter pypdf cannot decode
            if type(e).__name__ == "LimitReachedError" and _plain_jpeg(stored):
                over[key] = stored
            continue
        if pil is None:
            continue
        pixels = pil.width * pil.height
        if png and pixels > colour_pixels and png[25] != 0:        # 0: a PNG in grey
            over[key] = png
        elif pixels > size:
            best, size = (data, pil), pixels
    return best, size, over


def _png(pil) -> bytes:
    out = io.BytesIO()
    pil.save(out, format="PNG")
    return out.getvalue()


def _scan_of(page, min_pixels: int) -> str | None:
    """The largest image a page draws as a data: URL, or None when it has fewer than `min_pixels`. A plain JPEG or PNG over
    pypdf's limit, as a colour photo of 24 megapixels is, counts only where no image within it has MIN_PICTURE_PIXELS: beside
    one it may be no more than the background. An image the encoder would refuse for its size is halved until it fits."""
    try:
        images = _drawn_images(page)
    except Exception:  # noqa: BLE001  content or resources pypdf cannot read
        return None
    best, size, over = _largest(page, images)
    if over and size < MIN_PICTURE_PIXELS:
        with contextlib.suppress(ImportError):         # the pypdf of an externally managed Python may lack the setting
            from pypdf import apply_configuration
            with apply_configuration(image_maximum_buffer_size=4 * IMAGE_MAX_PIXELS):    # 4 bytes for a colour pixel
                large, pixels, _ = _largest(page, over, IMAGE_MAX_PIXELS)
            if pixels > size:
                best, size = large, pixels
    if best is None or size < min_pixels:
        return None
    data, pil = best
    if (pil.format or "").upper() == "JPEG" and data[:2] == b"\xff\xd8":
        raw, media = data, "image/jpeg"               # the scan's own bytes, not a second encoding
    elif data[:4] == b"\x89PNG" and size <= IMAGE_MAX_PIXELS and len(data) <= IMAGE_MAX_BYTES:
        raw, media = data, "image/png"                # written by stored_png or by pypdf already
    else:
        if pil.mode == "I;16":
            pil = pil.point(lambda v: v / 256).convert("L")            # convert() alone makes white of all over 255
        if pil.mode not in ("RGB", "L", "RGBA", "LA"):
            pil = pil.convert("RGB")
        raw, media = _png(pil) if size <= IMAGE_MAX_PIXELS else b"", "image/png"
    while size > 1 and (size > IMAGE_MAX_PIXELS or len(raw) > IMAGE_MAX_BYTES):
        pil = (pil.convert("RGB") if pil.mode == "CMYK" else pil).reduce(2)
        size, raw, media = pil.width * pil.height, _png(pil), "image/png"
    return f"data:{media};base64,{base64.b64encode(raw).decode()}"


# ------------------------------------------------------------------------------------------------ Office files
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
# Match CDATA as a whole so examples of Strict Open XML inside it stay literal. Only group 1 is a tag to rewrite.
_STRICT_TAG = re.compile(rb"<!\[CDATA\[.*?\]\]>|(<[^<>]*http://purl\.oclc\.org/ooxml/[^<>]*>)", re.DOTALL)
_STRICT = re.compile(rb"""(xmlns(?::[\w.-]+)?\s*=\s*["'])http://purl\.oclc\.org/ooxml/(\w+)/""")


def _archive(data: bytes) -> zipfile.ZipFile:
    """The zip archive of `data`, refused before its central directory is read when it lists too many entries:
    reading it allocates an object for every record, and the count in the end record is only a claim. Every record
    starts with its signature, so the signatures are an upper bound on the entries."""
    if data.count(b"PK\x01\x02") > MAX_OFFICE_ENTRIES:
        raise ValueError(f"an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})")
    return zipfile.ZipFile(io.BytesIO(data))


def _names(z: zipfile.ZipFile) -> dict[str, str]:
    """The parts of an archive by their names in lower case: names that differ in case alone mean one part, as xl/SharedStrings.xml."""
    return {name.lower(): name for name in z.namelist()}


def _office_kind(data: bytes) -> tuple[str, str] | None:
    """An Office file's kind and its main part: the one its list of parts names, word/document2.xml in some files of Word for the web,
    or else the one with the usual name."""
    if not data.startswith(b"PK\x03\x04"):
        return None
    try:
        with _archive(data) as z:
            names, main = _names(z), ["word/document.xml", "ppt/presentation.xml", "xl/workbook.xml"]
            with contextlib.suppress(Exception):                       # the list is missing, damaged or larger than 1 MiB
                main[:0] = [_resolve_ooxml_target("", link.get("Target", ""))
                            for link in _xml(z, names["_rels/.rels"], [MAX_OFFICE_BYTES - (1 << 20), 0])
                            if link.get("Type", "").endswith("/officeDocument")]
    except (zipfile.BadZipFile, ValueError) as e:
        if isinstance(e, ValueError) and "too many entries" in str(e):
            raise
        return None
    for part in main:
        kind = {"word": "docx", "ppt": "pptx", "xl": "xlsx"}.get(part.lower().partition("/")[0])
        if kind and part.lower().endswith(".xml") and part.lower() in names:
            return kind, part
    return None


def _read_office(data: bytes, name: str, kind: str, main: str) -> tuple[str, str]:
    """(text, the frame's count attribute) of a Word, PowerPoint or Excel file."""
    try:
        with _archive(data) as z:
            names, state = _names(z), [0, 0]   # [cumulative unpacked bytes read, XML parts read]
            part = lambda path: _xml(z, names.get(path.lower(), path), state)   # noqa: E731
            folder, _, file = main.rpartition("/")
            base, rels = f"{folder}/", f"{folder}/_rels/{file}.rels"   # where the targets start, and their list
            if kind == "docx":
                return _docx(part(main)), ""
            if kind == "pptx":
                slides = _targets(part(main), part(rels), base, "sldIdLst")
                body = "\n\n".join(f"[slide {k}]\n" + _pptx(part(path))
                                    for k, (_, path) in enumerate(slides, 1))
                return body, f'slides="{len(slides)}"'
            workbook, links = part(main), part(rels)
            sheets = _targets(workbook, links, base, "sheets")
            listed = {link.get("Type", "").rpartition("/")[2]: _resolve_ooxml_target(base, link.get("Target", "")).lower()
                      for link in links.iter(f"{_PR}Relationship")}
            strings, styles = (listed[k] if listed.get(k) in names else f"{base}{k}.xml".lower() for k in ("sharedStrings", "styles"))
            dates = _dates(workbook, part(styles) if styles in names else None)
            del workbook
            shared = [_text_of_node(si, f"{_S}t") for si in part(strings).iter(f"{_S}si")] if strings in names else []
            room, texts = [MAX_OFFICE_BYTES], []   # characters of cell text still allowed, over all sheets
            for title, path in sheets:
                texts.append(f"[sheet {title}]\n" + _sheet(part(path), shared, dates, room))
            return "\n\n".join(texts), f'sheets="{len(sheets)}"'
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001  a damaged archive or XML part
        raise ValueError(f"document {name!r} could not be read as a {kind} file: {e}") from None


def _xml(z: zipfile.ZipFile, path: str, state: list[int] | None = None):
    if state is not None:
        state[1] += 1
        if state[1] > MAX_OFFICE_PARTS:
            raise ValueError(f"an Office file has more than {MAX_OFFICE_PARTS} XML parts")
    info = z.getinfo(path)
    if info.file_size > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    remaining = MAX_OFFICE_BYTES - state[0] if state is not None else MAX_PART_BYTES
    if info.file_size > remaining:
        raise ValueError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    cap = min(MAX_PART_BYTES, remaining)
    with z.open(info) as f:
        raw = f.read(cap + 1)
    if len(raw) > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    if len(raw) > remaining:
        raise ValueError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    if state is not None:
        state[0] += len(raw)
    if b"http://purl.oclc.org/ooxml/" in raw:
        raw = _STRICT_TAG.sub(lambda m: _STRICT.sub(rb"\1http://schemas.openxmlformats.org/\2/2006/", m[1]) if m[1] else m[0], raw)
    return ElementTree.fromstring(raw)


def _resolve_ooxml_target(base: str, target: str) -> str:
    """Resolve an OOXML relationship Target against `base` (handling ./, ../, leading /, and backslashes)."""
    target = target.replace("\\", "/")
    raw = target.lstrip("/") if target.startswith("/") else base + target
    norm = posixpath.normpath(raw).lstrip("/")
    if norm in ("", ".", "..") or norm.startswith("../"):
        return ""
    return norm


def _targets(main, rels, base: str, list_tag: str) -> list[tuple[str, str]]:
    """(name, part path) of the slides or sheets `main` lists, in its order, through its relationships."""
    links = {r.get("Id"): r.get("Target", "") for r in rels.iter(f"{_PR}Relationship")
             if (r.get("TargetMode") or "").lower() != "external"}
    out = []
    for node in next((n for n in main.iter() if n.tag.endswith("}" + list_tag)), ElementTree.Element("x")):
        target = links.get(node.get(f"{_R}id"), "")
        if target:
            resolved = _resolve_ooxml_target(base, target)
            if resolved:
                out.append((node.get("name") or "", resolved))
    return out


def _text_of_node(node, tag: str) -> str:
    """The text below `node`, without the phonetic readings Excel keeps beside words, such as the kana of a Japanese name."""
    readings = {t for reading in node.iter(f"{_S}rPh") for t in reading.iter(tag)}
    return "".join([t.text or "" for t in node.iter(tag) if t not in readings])


def _pptx(root) -> str:
    """A slide's paragraphs in order, keeping soft line breaks between text runs, and a line for each table row. A row stores a cell
    for every column, also for those a merged cell covers."""
    # Choose once, even inside a paragraph or cell. Table separators would make a form without readable text look nonempty.
    def has_text(form) -> bool:
        return any((t.text or "").strip() for t in form.iter(f"{_A}t"))

    def within(one, other) -> bool:
        """Whether `other` has every word of `one`, in order."""
        some, more = (" ".join(t.text or "" for t in form.iter(f"{_A}t")).split() for form in (one, other))
        rest = iter(more)
        return all(word in rest for word in some)

    for forms in reversed(list(root.iter(f"{_MC}AlternateContent"))):           # one inside another first
        readable = list(filter(has_text, forms))
        forms[:] = readable[:1]
        if len(readable) > 1 and readable[0].find(f".//{_M}t") is not None:
            # An equation is not read. The copy for old readers may spell it out, or have a picture there, as PowerPoint's own.
            first, copy = readable[0], readable[-1]
            if not within(copy, first):
                forms[:] = [copy] if within(first, copy) else [first, copy]

    def words(p) -> str:
        return "".join("\n" if n.tag == f"{_A}br" else n.text or "" for n in p.iter() if n.tag in (f"{_A}t", f"{_A}br"))

    def cell(tc) -> str:
        return " ".join(" ".join(map(words, tc.iter(f"{_A}p"))).split())

    def lines():
        pending = [root]
        while pending:
            node = pending.pop()
            if node.tag == f"{_A}p":
                yield words(node)
            elif node.tag == f"{_A}tbl":
                for row in node.iter(f"{_A}tr"):
                    yield " | ".join(map(cell, row.iter(f"{_A}tc"))).rstrip()
            else:
                pending.extend(reversed(node))
    return "\n".join(line for line in lines() if line.strip())


def _docx(root) -> str:
    """The body's paragraphs and tables in order, a content control's in its place."""
    around = (f"{_W}sdt", f"{_W}sdtContent", f"{_W}customXml")          # what may stand around blocks, rows and cells
    # A text box again for old readers, what a change took away, and a pronunciation above a word (keep the ruby base).
    unread = (f"{_MC}Fallback", f"{_W}del", f"{_W}moveFrom", f"{_W}rt")

    def inside(node, tag: str):
        """The children of `node` named `tag`, those in content controls included."""
        for child in node:
            if child.tag == tag:
                yield child
            elif child.tag in around:
                yield from inside(child, tag)

    def words(node, out: list[str]) -> None:
        for child in node:
            if child.tag == f"{_W}t":
                out.append(child.text or "")
            elif child.tag == f"{_W}tab":
                out.append("\t")
            elif child.tag == f"{_W}noBreakHyphen":
                out.append("-")
            elif child.tag in (f"{_W}br", f"{_W}cr"):
                out.append("\n")
            elif child.tag == f"{_W}p":              # a text box's, anchored in the paragraph: lines of their own
                if out and not out[-1].endswith("\n"):
                    out.append("\n")
                words(child, out)
                out.append("\n")
            elif child.tag not in unread:
                words(child, out)

    def lines(node, in_cell: bool = False) -> list[str]:
        """A line for each paragraph and table row. A table in a cell is one line without ` | `: its cells are not the row's."""
        found = []
        for child in node:
            if child.tag == f"{_W}p":
                out = []
                words(child, out)
                found.append("".join(out))
            elif child.tag == f"{_W}tbl":
                rows = [[" ".join(lines(cell, True)).strip() for cell in inside(row, f"{_W}tc")] for row in inside(child, f"{_W}tr")]
                found += ["; ".join(" ".join(row) for row in rows)] if in_cell else [" | ".join(row) for row in rows]
            elif child.tag in around:
                found += lines(child, in_cell)
        return found

    body = root.find(f"{_W}body")
    return _clean("\n".join(lines(body) if body is not None else []))


def _column(ref: str | None) -> int:
    """The column a cell reference names, counted from 0 ("C7" is 2); -1 when it names none a sheet has."""
    m = re.match(r"([A-Z]{1,3})[0-9]", ref or "")
    n = 0
    for letter in m.group(1) if m else "":
        n = n * 26 + ord(letter) - 64
    return n - 1 if n <= 16384 else -1


# The number formats a workbook names by an id alone: d shows a date, t a time, e a time that runs past 24 hours, and a dot parts
# of a second. The ids from 27 on are East Asian; those marked dt show a date in one language and a time in another.
_NAMED_FORMATS = {str(i): shows for shows, ids in (
    ("d", (14, 15, 16, 17, 27, 28, 29, 30, 31, 36, 50, 51, 54, 57, 58)), ("t", (18, 19, 20, 21, 32, 33, 45)), ("t.", (47,)),
    ("e", (46,)), ("dt", (22, 34, 35, 52, 53, 55, 56))) for i in ids}


_TESTS = {"=": operator.eq, "<>": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def _shows(code: str) -> list[tuple]:
    """What a number format's code shows numbers as: for each of its sections a test, the test's limit and letters of _NAMED_FORMATS,
    "" for a number. The first section whose test a number passes shows it. [] where all stay numbers."""
    def letters(section: str) -> str:
        parts = "." * bool(re.search(r"s\]?\.0", section))
        if re.search(r"\[(h+|m+|s+)\]", section):
            return "e" + parts
        section = re.sub(r"\[[^][]*\]", "", section)                   # a colour, a condition, a currency, a language
        clock = bool(re.search(r"[hs]|am/pm", section))                # an m beside a clock's letters is a minute
        return "d" * bool(re.search(r"[yd]|mmm|aaa" if clock else r"[ydm]|aaa", section)) + "t" * clock + parts

    code = re.sub(r'"[^"]*"|[\\_*].', "", code).lower()                # without literal text
    sections = [s for s in code.split(";")[:3] if "@" not in s]        # without the one for text
    own = [re.search(r"\[(<=|>=|<>|[<>=])(-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\]", s) for s in sections]
    last = len(sections) - 1                                           # it takes what the others leave: they are for > 0 and < 0
    usual = [(">=" if last == 1 and not own[1] else ">", 0), ("<", 0)][:last] + [(">=", "-inf")]
    tests = [test.groups() if test else default for test, default in zip(own, usual)]
    found = [(_TESTS[sign], float(limit), letters(s)) for (sign, limit), s in zip(tests, sections)]
    return found if any(shows for *_, shows in found) else []


def _days(moment: str, start: datetime, leap_1900: bool) -> float:
    """The number a sheet that counts its days from `start` has for a moment its cell writes out: 2026-12-31T14:30:00, its date or its
    time alone, or PT36H0M0S for a time past 24 hours. `leap_1900`: the sheet has a 29 February 1900, so the days of that year before
    it count one less."""
    length = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?", moment)
    if length:
        hours, minutes, seconds = (float(n or 0) for n in length.groups())
        at = datetime(1899, 12, 30) + timedelta(hours=hours, minutes=minutes, seconds=seconds)      # from this day in every sheet
    else:
        dated = moment[4:5] == "-"                                     # a minus further on is a time's offset: 14:30:00-05:00
        at = datetime.fromisoformat(moment if dated else f"{start.date()}T{moment}").replace(tzinfo=None)
        if leap_1900 and dated and datetime(1900, 1, 1) <= at < datetime(1900, 3, 1):
            at -= timedelta(1)
    return (at - start) / timedelta(days=1)


def _dates(workbook, styles):
    """A function of a cell's style and number: a date as 2026-12-31, a time as 14:30, both as 2026-12-31 14:30, any other number
    as it is. A sheet stores all of them as a number, a date as days, and only the cell's style tells which it is. `written` says
    that the cell has the moment itself."""
    formats, shown = {k: [(operator.ge, -math.inf, shows)] for k, shows in _NAMED_FORMATS.items()}, {}
    if styles is not None:
        formats.update((f.get("numFmtId"), _shows(f.get("formatCode") or "")) for f in styles.iter(f"{_S}numFmt"))
        cells = styles.find(f"{_S}cellXfs")
        shown = {str(k): formats.get(xf.get("numFmtId")) for k, xf in enumerate(cells if cells is not None else ())}
    settings = workbook.find(f"{_S}workbookPr")
    settings = settings.attrib if settings is not None else {}
    from_1904, start = settings.get("date1904") in ("1", "true"), datetime(1899, 12, 30)
    if from_1904:
        start = datetime(1904, 1, 1)
    leap_1900 = settings.get("dateCompatibility") not in ("0", "false")

    def write(style: str, number: str, written: bool = False) -> str:
        sections = shown.get(style)
        if not sections:
            return number
        try:
            value = _days(number, start, leap_1900) if written else float(number)
            shows = next((shows for test, limit, shows in sections if test(value, limit)), "")
            if not shows:
                return number
            unit = 1000 if "." in shows else 1
            seconds, rest = divmod(round(value * 86400 * unit), unit)
        except (ValueError, OverflowError):                            # no number after all
            return number
        days, seconds = divmod(seconds, 86400)
        if days < 0:
            return number
        hours, minutes = seconds // 3600 + (24 * days if "e" in shows else 0), seconds // 60 % 60
        clock = f"{hours:02}:{minutes:02}" + (f":{seconds % 60:02}" if seconds % 60 or rest else "")
        clock += f".{rest:03}".rstrip("0") if rest else ""
        days += 1462 if from_1904 else 0
        if "d" not in shows or (days == 0 and "t" in shows):
            return clock
        if not 0 < days <= 2958465:                                    # from 1900 to 9999
            return number
        day = date(1899, 12, 31) + timedelta(days - (days > 59))       # a sheet counts a 29 February 1900
        return f"{day} {clock}" if "t" in shows and (seconds or rest) else str(day)
    return write


def _sheet(root, shared: list[str], dates, room: list[int]) -> str:
    """A sheet's rows as text, each value in its column: a sheet stores no blank cell, so a value is put where its cell
    says, with empty places before it and none after the row's last one. `dates` writes the numbers that are
    dates or times. `room[0]` is the characters of cell text still allowed in the whole file: a cell that names a shared
    string is as long as the string, so the size of the file does not bound it."""
    rows = []
    for row in root.iter(f"{_S}row"):
        cells, at = [], -1
        for c in row.iter(f"{_S}c"):
            at = max(at + 1, _column(c.get("r")))
            kind, v = c.get("t"), c.find(f"{_S}v")
            if kind == "s" and v is not None and (v.text or "").isdigit() and int(v.text) < len(shared):
                cell = shared[int(v.text)]
            elif kind == "inlineStr":
                cell = _text_of_node(c, f"{_S}t")
            elif kind == "b" and v is not None:
                cell = "TRUE" if v.text == "1" else "FALSE"
            else:
                cell = (v.text or "") if v is not None else ""
                if kind in (None, "n", "d"):
                    cell = dates(c.get("s", "0"), cell, kind == "d")
            if not cell:
                continue
            blank = at - len(cells)
            room[0] -= len(cell) + 3 * (blank + 1)
            if room[0] < 0:
                raise ValueError(f"the text of an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB")
            cells += [""] * blank + [cell]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------------ text
def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _quoted(name: str) -> str:
    """A client-given name as one quoted line."""
    return '"' + re.sub(r"[\x00-\x1f\x7f]+", " ", name).replace('"', "'") + '"'


def _header(name: str, pages: int | None, context: str | None, read: str | None = None) -> str:
    head = (f"<document name={_quoted(name)}" + (f" pages=\"{pages}\"" if pages is not None else "") +
            (f" read=\"{read}\"" if read else "") + ">\n")
    return head + (f"<context>{context}</context>\n" if context else "")


def _wrap(name: str, pages: int | None, context: str | None, body: str, count: str = "") -> str:
    head = _header(name, pages, context)
    if count:
        head = head.replace(">\n", f" {count}>\n", 1)
    return f"{head}{body}\n</document>"


def _framed(name: str, pages: int, read: str | None, context: str | None, items: tuple) -> tuple:
    """A PDF's cached page items inside its document frame."""
    items = [dict(i) for i in items]
    head = _header(name, pages, context, read)
    if items and items[0]["type"] == "text":
        items[0]["text"] = head + items[0]["text"]
    else:
        items.insert(0, _text_item(head))
    if items[-1]["type"] == "text":
        items[-1]["text"] = items[-1]["text"].rstrip("\n") + "\n</document>"
    else:
        items.append(_text_item("</document>"))
    return tuple(items)


def _text_item(text: str) -> dict:
    return {"type": "text", "text": text}
