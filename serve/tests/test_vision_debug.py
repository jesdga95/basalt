"""The per-image debug line: the encoder reply's grid and time, the cache's answer, and what --debug prints."""
import contextlib
import io
import os
import struct
import tempfile
import unittest
from pathlib import Path

from serve import checkimage, service
from serve.engine.image_source import source_kind
from serve.engine.vision import (EngineVision, ImageInfo, VideoInfo, image_format, parse_ok, stored_size,
                                 video_info)
from serve.prometheus import PromStats, render_prometheus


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

    def test_a_video_reply_carries_its_records_and_frames(self):
        info = video_info("OK 12 16 16 812 0.04,0.08,0.48")
        self.assertEqual((info.groups, info.rows, info.tokens, info.seconds, info.ms), (12, 256, 3072, 0.48, 812.0))
        self.assertIsNone(video_info("ERR the video could not be read"))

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

    def test_a_hit_and_a_fresh_encode_carry_the_same_digest(self):
        v = self.vision()
        v.encode([b"a"])
        fresh = v.report()[0]
        v.encode([b"a"])
        hit = v.report()[0]
        self.assertTrue(fresh.digest)
        self.assertTrue(hit.hit)
        self.assertEqual(fresh.digest, hit.digest)


class Svc:
    """The service's view of one encoder report, without a model."""

    def __init__(self, infos, vinfos=()):
        self.vision = type("V", (), {"report": staticmethod(lambda: list(infos)),
                                    "videos_report": staticmethod(lambda: list(vinfos))})()


class Line(unittest.TestCase):
    def lines(self, svc, media, datas, read_ms=None, refused=False):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            service.Service._debug_images(svc, media, datas, read_ms, refused)
        return out.getvalue().splitlines()

    def images(self, *sources):
        return [{"type": "image", "source": s} for s in sources]

    def test_a_line_names_what_the_encoder_was_given(self):
        svc = Svc([ImageInfo(432, 24, 18, 118.4, False, "6f2c1a9b"),
                   ImageInfo(475, 25, 19, 0.0, True, "6f2c1a9b")])
        media = self.images("data:image/png;base64,AAAA", "https://example.com/a.png")
        lines = self.lines(svc, media, [png(800, 600), png(801, 600)], [12.4, 3.1])
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"image 1 src=data bytes=\d+ format=PNG size=800x600 canvas=768x576 "
                                   r"tokens=432 cache=new read_ms=12\.4 ms=118\.4 scaled=92% digest=6f2c1a9b")
        self.assertRegex(lines[1], r"image 2 src=url bytes=\d+ format=PNG size=801x600 canvas=800x608 "
                                   r"tokens=475 cache=hit read_ms=3\.1 ms=0\.0 digest=6f2c1a9b")
        self.assertNotIn("example.com", "\n".join(lines))

    def test_a_video_gets_its_own_line(self):
        svc = Svc([], [VideoInfo(12, 256, 3072, 0.48, 812.0, False, "8a1b2c3d")])
        media = [{"type": "video", "source": "/tmp/clip.mp4"}]
        lines = self.lines(svc, media, [b"mp4 bytes"])
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"video 1 src=path bytes=\d+ groups=12 rows=256 tokens=3072 seconds=0\.48 "
                                   r"cache=new ms=812\.0 digest=8a1b2c3d")
        self.assertNotIn("clip.mp4", lines[0])

    def test_a_picture_kept_at_a_few_percent_warns(self):
        svc = Svc([ImageInfo(432, 24, 18, 118.4, False)])
        lines = self.lines(svc, self.images("data:image/png;base64,AAAA"), [png(4032, 3024)])
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"canvas=768x576 tokens=432 cache=new ms=118\.4 scaled=4%")
        self.assertRegex(lines[1], r"warning: image 1 is 4032x3024 and the canvas keeps 4% of its pixels \(768x576\)")

    def test_a_model_with_no_grid_says_seq_and_a_missing_figure_says_unknown(self):
        svc = Svc([ImageInfo(264, 0, 0, 63.0, False)])
        lines = self.lines(svc, self.images("data:image/png;base64,AAAA", "data:image/png;base64,BBBB"),
                           [png(800, 600), png(800, 600)])
        self.assertRegex(lines[0], r"canvas=seq tokens=264")
        self.assertRegex(lines[1], r"canvas=\? tokens=\? cache=\?")   # no second figure: the line does not guess one

    def test_a_refused_request_marks_every_line_and_still_names_the_video(self):
        svc = Svc([], [])
        media = self.images("data:image/png;base64,AAAA") + [{"type": "video", "source": "/tmp/clip.mp4"}]
        lines = self.lines(svc, media, [png(800, 600), b"mp4"], refused=True)
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(line.endswith("status=refused") for line in lines), lines)
        self.assertRegex(lines[0], r"canvas=\? tokens=\? cache=\?")


class Dump(unittest.TestCase):
    def test_dump_writes_the_bytes_the_encoder_got(self):
        with tempfile.TemporaryDirectory() as d:
            service.DUMP_IMAGE = d
            self.addCleanup(setattr, service, "DUMP_IMAGE", None)
            media = [{"type": "image", "source": "data:image/png;base64,AAAA"},
                     {"type": "video", "source": "/tmp/clip.mp4"}]
            service.dump_images(media, [png(10, 10), b"mp4"])
            files = os.listdir(d)
            self.assertEqual(len(files), 1)                  # a video is not dumped
            self.assertTrue(files[0].startswith("image-1-") and files[0].endswith(".png"), files)
            self.assertEqual((Path(d) / files[0]).read_bytes(), png(10, 10))


class Check(unittest.TestCase):
    def test_dynamic_is_refused_because_it_runs_inside_the_engine(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(png(4, 4))
            name = f.name
        self.addCleanup(os.unlink, name)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = checkimage.main([name, "--model", "x.basalt", "--vision", "dynamic"])
        self.assertEqual(rc, 2)
        self.assertIn("dynamic encodes inside the engine", err.getvalue())

    def test_a_missing_picture_is_named(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = checkimage.main(["/tmp/no-such-picture-here.png", "--model", "x.basalt"])
        self.assertEqual(rc, 2)
        self.assertIn("is not a file", err.getvalue())


class Metrics(unittest.TestCase):
    def test_prometheus_counts_images(self):
        stats = PromStats()
        stats.record_image(images=3, hits=1, tokens=800, seconds=0.25)
        stats.record_image(images=0, hits=0, tokens=0, seconds=0.0, refusals=2)
        text = render_prometheus([({}, stats.snapshot())])
        self.assertIn('basalt_images_total{model_name="default"} 3', text)
        self.assertIn('basalt_image_cache_hits_total{model_name="default"} 1', text)
        self.assertIn('basalt_image_tokens_total{model_name="default"} 800', text)
        self.assertIn('basalt_image_refusals_total{model_name="default"} 2', text)
        self.assertIn('basalt_image_encode_seconds_count{model_name="default"} 1', text)


if __name__ == "__main__":
    unittest.main()
