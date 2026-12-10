"""The per-image debug line: the encoder reply's grid and time, the cache's answer, and what --debug prints."""
import contextlib
import io
import struct
import unittest

from serve import service
from serve.engine.image_source import source_kind
from serve.engine.vision import EngineVision, ImageInfo, image_format, parse_ok, stored_size


def png(w, h):
    return b"\x89PNG\r\n\x1a\n" + bytes(4) + b"IHDR" + struct.pack(">II", w, h) + bytes(4)


def jpeg(w, h):
    return b"\xff\xd8\xff\xc0" + struct.pack(">H", 11) + b"\x08" + struct.pack(">HH", h, w) + b"\x03"


def sve(n, nx, ny):
    """What an encoder writes: the header, then n rows of 8 floats (only the header is read here)."""
    return b"SVE1" + struct.pack("<4i", n, nx, ny, 8) + bytes(n * 8 * 4)


class Parsing(unittest.TestCase):
    def test_an_ok_line_carries_the_grid_and_the_time(self):
        ok = parse_ok("OK 432 24 18 118")
        self.assertEqual((ok.tokens, ok.nx, ok.ny, ok.ms), (432, 24, 18, 118.0))
        self.assertEqual(parse_ok("OK 64 8 8 12 media=epoch:1").fields, {"media": "epoch:1"})

    def test_a_line_that_is_not_an_ok_reply(self):
        self.assertIsNone(parse_ok("ERR cannot read the image /x"))
        self.assertIsNone(parse_ok("OK 64 8 8"))

    def test_the_format_and_the_stored_size(self):
        self.assertEqual((image_format(png(800, 600)), stored_size(png(800, 600))), ("PNG", (800, 600)))
        self.assertEqual((image_format(b"GIF89a" + struct.pack("<HH", 64, 32)),
                          stored_size(b"GIF89a" + struct.pack("<HH", 64, 32))), ("GIF", (64, 32)))
        bmp = b"BM" + bytes(16) + struct.pack("<ii", 40, -30)
        self.assertEqual((image_format(bmp), stored_size(bmp)), ("BMP", (40, 30)))
        self.assertEqual((image_format(jpeg(800, 600)), stored_size(jpeg(800, 600))), ("JPEG", (800, 600)))
        self.assertEqual(image_format(b"RIFF" + bytes(4) + b"WEBP" + bytes(8)), "WEBP")
        self.assertEqual(image_format(b"\x00\x00\x00\x18ftypheic" + bytes(8)), "HEIF")
        self.assertEqual(stored_size(b"nonsense"), None)
        self.assertEqual(image_format(b"nonsense"), "other")

    def test_a_source_kind_never_names_the_source(self):
        self.assertEqual(source_kind("data:image/png;base64,AAAA"), "data")
        self.assertEqual(source_kind("file:///tmp/a.png"), "file")
        self.assertEqual(source_kind("https://example.com/a.png"), "url")
        self.assertEqual(source_kind("/tmp/a.png"), "path")
        self.assertEqual(source_kind(None), "other")


class Eng:
    """The in-engine encoder: writes a header and answers one OK line per image."""

    def __init__(self):
        self.calls = 0

    def encode_images(self, jobs):
        self.calls += 1
        for _, out in jobs:
            out.write_bytes(sve(4, 2, 2))
        return ["OK 4 2 2 12"] * len(jobs)


class Report(unittest.TestCase):
    def vision(self):
        v = EngineVision({})
        self.addCleanup(v.close)
        v.attach(Eng())
        return v

    def test_each_image_of_a_request_is_noted_in_prompt_order(self):
        v = self.vision()
        v.encode([b"a", b"bb"])
        self.assertEqual([(i.tokens, i.nx, i.ny, i.ms, i.hit) for i in v.report()],
                         [(4, 2, 2, 12.0, False)] * 2)

    def test_a_cached_image_is_a_hit_with_the_grid_from_its_file(self):
        v = self.vision()
        v.encode([b"a"])
        v.encode([b"a"])
        self.assertEqual([(i.nx, i.ny, i.ms, i.hit) for i in v.report()], [(2, 2, 0.0, True)])

    def test_a_new_request_starts_a_new_report(self):
        v = self.vision()
        v.encode([b"a", b"b"])
        v.encode([b"c"])
        self.assertEqual(len(v.report()), 1)


class Line(unittest.TestCase):
    def test_a_line_names_what_the_encoder_was_given(self):
        class Svc:
            vision = type("V", (), {"report": staticmethod(lambda: [
                ImageInfo(432, 24, 18, 118.4, False), ImageInfo(475, 25, 19, 0.0, True)])})()

        media = [{"type": "image", "source": "data:image/png;base64,AAAA"},
                 {"type": "video", "source": "/tmp/clip.mp4"},
                 {"type": "image", "source": "https://example.com/a.png"}]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            service.Service._debug_images(Svc(), media, [png(800, 600), b"video", png(801, 600)])
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"image 1 src=data bytes=\d+ format=PNG size=800x600 canvas=768x576 "
                                   r"tokens=432 cache=new ms=118\.4")
        self.assertRegex(lines[1], r"image 2 src=url bytes=\d+ format=PNG size=801x600 canvas=800x608 "
                                   r"tokens=475 cache=hit ms=0\.0")
        self.assertNotIn("example.com", out.getvalue())
        self.assertNotIn("clip.mp4", out.getvalue())

    def test_a_model_with_no_grid_says_seq_and_a_missing_figure_says_unknown(self):
        class Svc:
            vision = type("V", (), {"report": staticmethod(lambda: [ImageInfo(264, 0, 0, 63.0, False)])})()

        media = [{"type": "image", "source": "data:image/png;base64,AAAA"},
                 {"type": "image", "source": "data:image/png;base64,BBBB"}]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            service.Service._debug_images(Svc(), media, [png(800, 600), png(800, 600)])
        lines = out.getvalue().splitlines()
        self.assertRegex(lines[0], r"canvas=seq tokens=264")
        self.assertRegex(lines[1], r"canvas=\? tokens=\? cache=\?")   # no second figure: the line does not guess one


if __name__ == "__main__":
    unittest.main()
