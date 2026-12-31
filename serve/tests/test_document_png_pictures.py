"""Pictures that a PDF holds as the rows of a PNG, as img2pdf, LaTeX and PyMuPDF put them there."""
from __future__ import annotations

import io
import random
import struct
import unittest
import zlib
from unittest import mock

from serve.api import documents
from serve.tests.test_document_pictures import FULL_PAGE, read, shape
from serve.tests.test_documents import make_scans

GREY, RGB, PALETTE = 0, 2, 3                            # a PNG's numbers for them
SIZE = WIDTH, HEIGHT = 101, 67


def chunk(name: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def png(kind: int, bits: int, rows: bytes, palette: bytes = b"", size: tuple = SIZE) -> bytes:
    """A PNG with these compressed rows."""
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", *size, bits, kind, 0, 0, 0)) +
            (chunk(b"PLTE", palette) if palette else b"") + chunk(b"IDAT", rows) + chunk(b"IEND", b""))


def some_rows(kind: int, bits: int) -> bytes:
    """Random samples as rows, each with the next of PNG's five filters, compressed."""
    noise = random.Random(bits)
    row = (WIDTH * bits * (3 if kind == RGB else 1) + 7) // 8
    return zlib.compress(b"".join(bytes([y % 5]) + noise.randbytes(row) for y in range(HEIGHT)))


def stream(data: bytes, entries: str = "") -> bytes:
    return f"<< {entries} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"


def picture(kind: int, bits: int, rows: bytes, space: str, more: str = "", size: tuple = SIZE, filters: str = "") -> bytes:
    """The same rows as a PDF holds them."""
    filters = filters or (f"/Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors {3 if kind == RGB else 1} "
                          f"/BitsPerComponent {bits} /Columns {size[0]} >>")
    return stream(rows, f"/Type /XObject /Subtype /Image /Width {size[0]} /Height {size[1]} /ColorSpace {space} "
                        f"/BitsPerComponent {bits} {filters} {more}")


def pdf(image: bytes, **objects) -> bytes:
    """A page with this picture. The first of `objects`, by name, is object 5."""
    return make_scans([FULL_PAGE % b"Im0"], {"Im0": image, **objects})


class StoredPngs(unittest.TestCase):
    def check(self, file: bytes, want: bytes):
        """The page's picture is `want`. A failure does not print them: a list of what differs in two noises takes minutes."""
        text, pictures = read(file)
        self.assertIn("[page 1: scanned, as an image]\n", text)
        self.assertTrue(pictures == [want], "another picture")

    def test_the_png_comes_out_as_it_went_in(self):
        """pypdf gives other pixels for 2, 4 and 16 bits, and for 1 bit where a filter looks to the left."""
        for bits in (1, 2, 4, 8, 16):
            table = random.Random(bits).randbytes(3 << bits) if bits <= 8 else b""
            spaces = {GREY: "/DeviceGray", RGB: "/DeviceRGB", PALETTE: f"[/Indexed /DeviceRGB {(1 << bits) - 1} <{table.hex()}>]"}
            for kind in {1: (GREY, PALETTE), 2: (GREY, PALETTE), 4: (GREY, PALETTE), 8: (GREY, PALETTE, RGB), 16: (GREY, RGB)}[bits]:
                with self.subTest(bits=bits, kind=kind):
                    rows = some_rows(kind, bits)
                    self.check(pdf(picture(kind, bits, rows, spaces[kind])), png(kind, bits, rows, table if kind == PALETTE else b""))

    def test_other_ways_to_write_the_same(self):
        table, rows = random.Random(0).randbytes(768), some_rows(PALETTE, 8)
        for space, objects in ((f"[/Indexed /DeviceRGB 255 <{table.hex()}>]", {}), ("[/Indexed /DeviceRGB 255 5 0 R]", {"Table": stream(table)}),
                               (f"[/Indexed [/ICCBased 5 0 R] 255 <{table.hex()}>]", {"Profile": stream(b"", "/N 3")})):
            for filters in ("", f"/Filter [/FlateDecode] /DecodeParms [<< /Predictor 10 /Columns {WIDTH} >>]"):
                with self.subTest(space=space[:30], filters=filters):
                    self.check(pdf(picture(PALETTE, 8, rows, space, filters=filters), **objects), png(PALETTE, 8, rows, table))
        for kind, colors in ((GREY, 1), (RGB, 3)):
            rows = some_rows(kind, 8)
            self.check(pdf(picture(kind, 8, rows, "[/ICCBased 5 0 R]"), Profile=stream(b"", f"/N {colors}")), png(kind, 8, rows))

    def test_a_sample_past_the_palettes_end_has_its_last_colour(self):
        rows = some_rows(PALETTE, 4)
        self.check(pdf(picture(PALETTE, 4, rows, "[/Indexed /DeviceRGB 1 <000000F0F1F2>]")),
                   png(PALETTE, 4, rows, bytes(3) + b"\xf0\xf1\xf2" * 15))

    def test_any_other_picture_is_left_to_pypdf(self):
        rows, plain = some_rows(GREY, 8), zlib.compress(random.Random(0).randbytes(WIDTH * HEIGHT))
        unpacked, grey, flate = zlib.decompress(rows), "/DeviceGray", "/Filter /FlateDecode"
        others = {
            "inverted": pdf(picture(GREY, 8, rows, grey, "/Decode [1 0]")),
            "with a soft mask": pdf(picture(GREY, 8, rows, grey, "/SMask 5 0 R"), Mask=picture(GREY, 8, rows, grey)),
            "with a clear colour": pdf(picture(GREY, 8, rows, grey, "/Mask [0 9]")),
            "a stencil": pdf(picture(GREY, 1, some_rows(GREY, 1), grey, "/ImageMask true")),
            "no rows of a PNG": pdf(picture(GREY, 8, plain, grey, filters=flate)),
            "TIFF's filter": pdf(picture(GREY, 8, plain, grey, filters=f"{flate} /DecodeParms << /Predictor 2 /Columns {WIDTH} >>")),
            "rows of another width": pdf(picture(GREY, 8, rows, grey, filters=f"{flate} /DecodeParms << /Predictor 15 /Columns {WIDTH + 1} >>")),
            "an ink": pdf(picture(GREY, 8, rows, "[/Separation /Black /DeviceGray 5 0 R]"),
                          Tint=b"<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>"),
            "a sixth filter": pdf(picture(GREY, 8, zlib.compress(b"\x05" + unpacked[1:]), grey)),
            "a row missing": pdf(picture(GREY, 8, zlib.compress(unpacked[:-1 - WIDTH]), grey)),
            "cut off": pdf(picture(GREY, 8, rows[:len(rows) // 2], grey)),
        }
        for name, file in others.items():
            with self.subTest(name):
                found = read(file)
                with mock.patch.object(documents, "stored_png", return_value=None):
                    self.assertTrue(found == read(file))

    def test_one_over_the_encoders_limits_is_halved(self):
        for kind, space in ((GREY, "/DeviceGray"), (PALETTE, f"[/Indexed /DeviceRGB 255 <{random.Random(0).randbytes(768).hex()}>]")):
            file = pdf(picture(kind, 8, some_rows(kind, 8), space))
            for limit in ({"IMAGE_MAX_PIXELS": 5000}, {"IMAGE_MAX_BYTES": 6000}):
                with self.subTest(kind=kind, **limit), mock.patch.multiple(documents, **limit):
                    self.assertEqual([shape(p) for p in read(file)[1]], [("PNG", 51, 34)])

    def test_a_colour_page_at_600_dpi_is_read(self):
        """It has more samples than pypdf unpacks."""
        size = 4960, 7016
        rows = zlib.compress(bytes((1 + 3 * size[0]) * size[1]), 1)
        self.check(pdf(picture(RGB, 8, rows, "/DeviceRGB", size=size)), png(RGB, 8, rows, size=size))


class OtherPictures(unittest.TestCase):
    def test_a_png_that_pypdf_wrote_is_not_written_again(self):
        from PIL import Image
        samples = random.Random(1).randbytes(WIDTH * HEIGHT * 3)
        with mock.patch.object(documents, "_png", side_effect=AssertionError):
            [found] = read(pdf(picture(RGB, 8, zlib.compress(samples), "/DeviceRGB", filters="/Filter /FlateDecode")))[1]
        self.assertTrue(Image.open(io.BytesIO(found)).tobytes() == samples)


if __name__ == "__main__":
    unittest.main()
