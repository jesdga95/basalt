"""Pictures that a PDF holds as samples: as the rows of a PNG, as img2pdf and pdfTeX put them there, or plain."""
from __future__ import annotations

import base64
import io
import random
import struct
import unittest
import zlib
from unittest import mock

from serve.api import documents
from serve.tests.test_document_pictures import FULL_PAGE, read, shape
from serve.tests.test_documents import jpeg, jpeg_xobject, make_scans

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


def every_kind():
    """What a PNG can be without transparency: its kind, bits and palette, and how a PDF names its colours."""
    for bits in (1, 2, 4, 8, 16):
        yield GREY, bits, b"", "/DeviceGray"
        if bits >= 8:
            yield RGB, bits, b"", "/DeviceRGB"
        if bits <= 8:
            table = random.Random(bits).randbytes(3 << bits)
            yield PALETTE, bits, table, f"[/Indexed /DeviceRGB {(1 << bits) - 1} <{table.hex()}>]"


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
        for kind, bits, table, space in every_kind():
            with self.subTest(bits=bits, kind=kind):
                rows = some_rows(kind, bits)
                self.check(pdf(picture(kind, bits, rows, space)), png(kind, bits, rows, table))

    def test_plain_samples_become_the_rows_of_a_png(self):
        """As Pillow stores a picture with a palette, and programs that make a PDF smaller store any. pypdf gives other pixels for grey
        of 2 and 4 bits and for 16 bits, and a black picture for a palette in hex or without a filter."""
        ways = {" ": bytes, "/Filter /FlateDecode": zlib.compress, "/Filter /ASCIIHexDecode": lambda samples: samples.hex().encode() + b">",
                "/Filter [/ASCII85Decode /FlateDecode]": lambda samples: base64.a85encode(zlib.compress(samples)) + b"~>",
                "/Filter [/FlateDecode] /DecodeParms [<< /Predictor 1 >>]": lambda samples: zlib.compress(samples + b"\n")}
        for kind, bits, table, space in every_kind():
            row = (WIDTH * bits * (3 if kind == RGB else 1) + 7) // 8
            samples, step = random.Random(bits).randbytes(row * HEIGHT), 2 if bits == 16 else 1       # the engine reads 8 of 16 bits
            rows = b"".join(b"\0" + samples[y * row:(y + 1) * row:step] for y in range(HEIGHT))
            want = png(kind, min(bits, 8), zlib.compress(rows, 1), table)
            for filters, pack in ways.items():
                with self.subTest(bits=bits, kind=kind, filters=filters):
                    self.check(pdf(picture(kind, bits, pack(samples), space, filters=filters)), want)

    def test_other_ways_to_write_the_same(self):
        table, rows = random.Random(0).randbytes(768), some_rows(PALETTE, 8)
        for space, objects in ((f"[/Indexed /DeviceRGB 255 <{table.hex()}>]", {}), ("[/Indexed /DeviceRGB 255 5 0 R]", {"Table": stream(table)}),
                               (f"[/Indexed [/ICCBased 5 0 R] 255 <{table.hex()}>]", {"Profile": stream(b"", "/N 3")})):
            for filters in ("", f"/Filter [/FlateDecode] /DecodeParms [<< /Predictor 10 /Columns {WIDTH} >>]"):
                with self.subTest(space=space[:30], filters=filters):
                    self.check(pdf(picture(PALETTE, 8, rows, space, filters=filters), **objects), png(PALETTE, 8, rows, table))
        for kind, colors in ((GREY, 1), (RGB, 3)):
            rows = some_rows(kind, 8)
            self.check(pdf(picture(kind, 8, rows, "[/ICCBased 5 0 R]", "/ImageMask false"), Profile=stream(b"", f"/N {colors}")),
                       png(kind, 8, rows))

    def test_a_palette_of_another_length(self):
        """Its last colour is the one that the PDF names, also for samples past it. A colour that is missing is black."""
        rows, light = some_rows(PALETTE, 4), b"\xf0\xf1\xf2"
        for last, table, colours in ((-1, light, light * 16), (1, bytes(3) + light + b"abc", bytes(3) + light * 15),
                                     (3, light * 2, light * 2 + bytes(42)), (1, light[:2], light[:2] + bytes(46))):
            with self.subTest(last=last, table=table):
                self.check(pdf(picture(PALETTE, 4, rows, f"[/Indexed /DeviceRGB {last} <{table.hex()}>]")), png(PALETTE, 4, rows, colours))

    def test_any_other_picture_is_left_to_pypdf(self):
        rows, grey, never = some_rows(GREY, 8), "/DeviceGray", zlib.compressobj()
        unpacked = zlib.decompress(rows)

        def parms(entries: str) -> bytes:
            return pdf(picture(GREY, 8, rows, grey, filters=f"/Filter /FlateDecode /DecodeParms << {entries} >>"))
        others = {
            "inverted": pdf(picture(GREY, 8, rows, grey, "/Decode [1 0]")),
            "with a soft mask": pdf(picture(GREY, 8, rows, grey, "/SMask 5 0 R"), Mask=picture(GREY, 8, rows, grey)),
            "with a clear colour": pdf(picture(GREY, 8, rows, grey, "/Mask [0 9]")),
            "a stencil": pdf(picture(GREY, 1, some_rows(GREY, 1), "/None", "/ImageMask true").replace(b"/ColorSpace /None", b"")),
            "samples missing": pdf(picture(GREY, 8, zlib.compress(unpacked[:WIDTH * HEIGHT - 1]), grey, filters="/Filter /FlateDecode")),
            "TIFF's filter": parms(f"/Predictor 2 /Columns {WIDTH}"),
            "rows of another width": parms(f"/Predictor 15 /Columns {WIDTH + 1}"),
            "rows in colour": parms(f"/Predictor 15 /Columns {WIDTH} /Colors 3"),
            "rows of 4 bits": parms(f"/Predictor 15 /Columns {WIDTH} /BitsPerComponent 4"),
            "colour of 4 bits": pdf(picture(RGB, 4, some_rows(RGB, 4), "/DeviceRGB")),
            "an ink": pdf(picture(GREY, 8, rows, "[/Separation /Black /DeviceGray 5 0 R]"),
                          Tint=b"<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>"),
            "a sixth filter": pdf(picture(GREY, 8, zlib.compress(b"\x05" + unpacked[1:]), grey)),
            "a row missing": pdf(picture(GREY, 8, zlib.compress(unpacked[:-1 - WIDTH]), grey)),
            "a row too many": pdf(picture(GREY, 8, zlib.compress(unpacked + unpacked[:1 + WIDTH]), grey)),
            "cut off": pdf(picture(GREY, 8, rows[:len(rows) // 2], grey)),
            "cut off after the last row": pdf(picture(GREY, 8, rows[:-6], grey)),
            "never finished": pdf(picture(GREY, 8, never.compress(unpacked) + never.flush(zlib.Z_SYNC_FLUSH), grey)),
            "a sixth filter after 4 MB": pdf(picture(GREY, 8, zlib.compress(bytes(2101 * 2099) + b"\x05" + bytes(2100), 1), grey, size=(2100, 2100))),
        }
        for name, file in others.items():
            with self.subTest(name):
                found = read(file)
                with mock.patch.object(documents, "stored_png", return_value=None):
                    self.assertTrue(found == read(file))

    def test_one_over_the_encoders_limits_is_halved(self):
        for kind, space in ((GREY, "/DeviceGray"), (PALETTE, f"[/Indexed /DeviceRGB 255 <{random.Random(0).randbytes(768).hex()}>]")):
            for filters in ("", "/Filter /FlateDecode"):
                file = pdf(picture(kind, 8, some_rows(kind, 8), space, filters=filters))
                for limit in ({"IMAGE_MAX_PIXELS": 5000}, {"IMAGE_MAX_BYTES": 6000}):
                    with self.subTest(kind=kind, filters=filters, **limit), mock.patch.multiple(documents, **limit):
                        self.assertEqual([shape(p) for p in read(file)[1]], [("PNG", 51, 34)])

    def test_16_bits_over_the_encoders_limit_are_not_halved_where_8_fit(self):
        from PIL import Image
        for kind, space in ((GREY, "/DeviceGray"), (RGB, "/DeviceRGB")):
            rows = some_rows(kind, 16)
            stored = png(kind, 16, rows)
            with self.subTest(kind=kind), mock.patch.object(documents, "IMAGE_MAX_BYTES", len(stored) - 1):
                [found] = read(pdf(picture(kind, 16, rows, space)))[1]
                was, now = Image.open(io.BytesIO(stored)), Image.open(io.BytesIO(found))
                upper = was.tobytes()[1::2] if kind == GREY else was.tobytes()                # Pillow has read colour in 8 bits
                self.assertTrue(now.convert("L" if kind == GREY else "RGB").tobytes() == upper, "other pixels")

    def test_which_of_two_pictures_is_the_page(self):
        """The larger one. One over pypdf's limit, which grey reaches later, may be only the background of a smaller one."""
        def flat(kind, space, *size):
            return picture(kind, 8, zlib.compress(bytes((1 + (3 if kind == RGB else 1) * size[0]) * size[1]), 1), space, size=size)
        both = FULL_PAGE + b"q 200 0 0 200 20 580 cm /%s Do Q"
        pairs = {(b"Chart", b"Logo"): ("JPEG", 640, 512), (b"Logo", b"Chart"): ("JPEG", 640, 512), (b"Large", b"Logo"): ("PNG", 4400, 4300),
                 (b"Large", b"Chart"): ("JPEG", 640, 512), (b"Palette", b"Logo"): ("PNG", 4400, 4300),
                 (b"Palette", b"Chart"): ("JPEG", 640, 512), (b"Grey", b"Chart"): ("PNG", 4400, 4300)}
        file = make_scans([both % pair for pair in pairs],
                          {"Logo": flat(RGB, "/DeviceRGB", 512, 511), "Chart": jpeg_xobject(jpeg(640, 512)),
                           "Large": flat(RGB, "/DeviceRGB", 4400, 4300), "Grey": flat(GREY, "/DeviceGray", 4400, 4300),
                           "Palette": flat(PALETTE, "[/Indexed /DeviceRGB 0 <ffffff>]", 4400, 4300)})
        self.assertEqual([shape(p) for p in read(file)[1]], list(pairs.values()))

    def test_a_colour_page_at_600_dpi_is_read(self):
        """It has more samples than pypdf unpacks."""
        size = 4960, 7016
        rows = zlib.compress(bytes((1 + 3 * size[0]) * size[1]), 1)
        self.check(pdf(picture(RGB, 8, rows, "/DeviceRGB", size=size)), png(RGB, 8, rows, size=size))

    def test_a_large_colour_png_is_read_without_apply_configuration(self):
        """An already-decoded PNG needs no pypdf setting, and a missing one keeps only large JPEGs out."""
        import pypdf
        size = 4400, 4300
        rows = zlib.compress(bytes((1 + 3 * size[0]) * size[1]), 1)
        colour = picture(RGB, 8, rows, "/DeviceRGB", size=size)
        want = png(RGB, 8, rows, size=size)
        with mock.patch("pypdf.apply_configuration", wraps=pypdf.apply_configuration) as more:
            self.check(pdf(colour), want)
        self.assertEqual(more.call_count, 0)
        mixed = make_scans([FULL_PAGE % b"Im0" + b"q 200 0 0 200 20 580 cm /Photo Do Q"],
                           {"Im0": colour, "Photo": jpeg_xobject(jpeg(4000, 6000))})
        with mock.patch("pypdf.apply_configuration", wraps=pypdf.apply_configuration) as more:
            self.assertEqual([shape(p) for p in read(mixed)[1]], [("JPEG", 4000, 6000)])
        self.assertEqual(more.call_count, 1)
        tie = {"Im0": colour, "Photo": jpeg_xobject(jpeg(*size))}
        jpeg_first = make_scans([FULL_PAGE % b"Photo" + b"q 200 0 0 200 20 580 cm /Im0 Do Q"], tie)
        png_first = make_scans([FULL_PAGE % b"Im0" + b"q 200 0 0 200 20 580 cm /Photo Do Q"], tie)
        with mock.patch("pypdf.apply_configuration", wraps=pypdf.apply_configuration) as more:
            self.assertEqual([shape(p) for p in read(jpeg_first)[1]], [("JPEG", *size)])
            self.assertEqual([shape(p) for p in read(png_first)[1]], [("PNG", *size)])
        self.assertEqual(more.call_count, 2)
        with mock.patch("pypdf.apply_configuration"):
            del pypdf.apply_configuration             # an older pypdf has none, and keeps only its JPEG limit
            self.check(pdf(colour), want)
            self.check(mixed, want)
            self.check(jpeg_first, want)
            self.check(png_first, want)


class OtherPictures(unittest.TestCase):
    def test_a_png_that_pypdf_wrote_is_not_written_again(self):
        from PIL import Image
        for mode, bits, kind, space, decode in (("RGB", 8, RGB, "/DeviceRGB", "0 1 0 1 0 1"), ("1", 1, GREY, "/DeviceGray", "0 1")):
            image = Image.effect_noise(SIZE, 80).convert(mode)
            stored = picture(kind, bits, zlib.compress(image.tobytes()), space, f"/Decode [{decode}]", filters="/Filter /FlateDecode")
            with self.subTest(mode=mode), mock.patch.object(documents, "_png", side_effect=AssertionError):
                [found] = read(pdf(stored))[1]
                self.assertTrue(Image.open(io.BytesIO(found)).tobytes() == image.tobytes())


if __name__ == "__main__":
    unittest.main()
