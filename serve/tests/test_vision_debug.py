"""The per-image debug line: the encoder reply's grid and time, the cache's answer, and what --debug prints."""
import base64
import contextlib
import io
import os
import struct
import tempfile
import threading
import unittest
from unittest import mock

from serve import checkimage, service
from serve.engine.image_source import source_kind
from serve.engine.vision import (EngineVision, ImageInfo, VideoInfo, fitted_size, image_format, image_line, parse_ok,
                                 stored_size, video_info)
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

    def test_a_seq_reply_carries_the_canvas_it_read(self):
        ok = parse_ok("OK 300 0 0 118 fit=1024x768")
        self.assertEqual((ok.nx, ok.ny, fitted_size(ok.fields)), (0, 0, (1024, 768)))
        self.assertEqual(fitted_size(parse_ok("OK 4 0 0 12 fit=64x64 media=epoch:1").fields), (64, 64))
        self.assertIsNone(fitted_size({"fit": "nonsense"}))
        self.assertIsNone(fitted_size({"fit": "0x768"}))         # a size of 0 says nothing
        self.assertIsNone(fitted_size({}))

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

    def test_an_engine_refusal_loses_the_scratch_path(self):
        class Bad:
            def __init__(self, folder):
                self.dir = folder

            def encode_images(self, jobs, register=False):
                raise ValueError(f"the image could not be read: cannot read the image {self.dir}/a.img")

        v = self.vision()
        v.attach(Bad(v.dir))
        with self.assertRaises(ValueError) as caught:
            v.encode([b"a"])
        self.assertIn("cannot read the image", str(caught.exception))
        self.assertNotIn(str(v.dir), str(caught.exception))     # a client is not told where our files are

    def test_a_hit_and_a_fresh_encode_carry_the_same_digest(self):
        v = self.vision()
        v.encode([b"a"])
        fresh = v.report()[0]
        v.encode([b"a"])
        hit = v.report()[0]
        self.assertTrue(fresh.digest)
        self.assertTrue(hit.hit)
        self.assertEqual(fresh.digest, hit.digest)


class FitEng:
    """A model that places its rows as a sequence: the reply has no grid, and the canvas it read is its fit."""

    def encode_images(self, jobs):
        for _, out in jobs:
            out.write_bytes(sve(4, 0, 0))
        return ["OK 4 0 0 12 fit=64x64"] * len(jobs)


class SeqReport(unittest.TestCase):
    def test_a_seq_model_carries_its_canvas_into_a_hit(self):
        v = EngineVision({})
        self.addCleanup(v.close)
        v.attach(FitEng())
        v.encode([b"a"])
        fresh = v.report()[0]
        v.encode([b"a"])
        hit = v.report()[0]
        self.assertEqual((fresh.fit, hit.fit), ((64, 64), (64, 64)))   # the entry keeps it for the hit
        self.assertEqual((hit.nx, hit.ny, hit.hit), (0, 0, True))
        self.assertIn("canvas=64x64 tokens=4 cache=hit", image_line(1, "data", png(64, 64), hit)[0])


class Svc:
    """The service's view of one encoder report, without a model."""

    def __init__(self, infos, vinfos=()):
        self.vision = type("V", (), {"report": staticmethod(lambda: list(infos)),
                                    "videos_report": staticmethod(lambda: list(vinfos))})()


class Line(unittest.TestCase):
    def lines(self, svc, media, datas, read_ms=None, refused=False, video_read_ms=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            service.Service._debug_images(svc, media, datas, read_ms, refused, video_read_ms)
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
                                   r"tokens=475 cache=hit read_ms=3\.1 ms=0\.0 scaled=101% digest=6f2c1a9b")
        self.assertNotIn("example.com", "\n".join(lines))

    def test_a_video_gets_its_own_line_with_the_servers_read_time(self):
        svc = Svc([], [VideoInfo(12, 256, 3072, 0.48, 812.0, False, "8a1b2c3d")])
        media = [{"type": "video", "source": "/tmp/clip.mp4"}]
        lines = self.lines(svc, media, [b"mp4 bytes"], video_read_ms=[2.0])
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"video 1 src=path bytes=\d+ groups=12 rows=256 tokens=3072 seconds=0\.48 "
                                   r"cache=new read_ms=2\.0 ms=812\.0 digest=8a1b2c3d")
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

    def test_a_refused_request_marks_the_media_with_no_figure(self):
        svc = Svc([], [])
        media = self.images("data:image/png;base64,AAAA") + [{"type": "video", "source": "/tmp/clip.mp4"}]
        lines = self.lines(svc, media, [png(800, 600), b"mp4"], refused=True)
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(line.endswith("status=refused") for line in lines), lines)
        self.assertRegex(lines[0], r"canvas=\? tokens=\? cache=\?")   # nothing was encoded

    def test_a_refused_request_does_not_mark_a_picture_that_was_served(self):
        svc = Svc([ImageInfo(64, 8, 8, 0.0, True, "8096196e")])
        media = self.images("data:image/png;base64,AAAA", "data:image/png;base64,BBBB")
        lines = self.lines(svc, media, [png(256, 256), png(256, 256)], refused=True)
        self.assertEqual(len(lines), 2)
        self.assertNotIn("status=refused", lines[0])      # a hit: it worked, and cost nothing
        self.assertIn("status=refused", lines[1])         # the picture with no figure is the one that failed

    def test_a_picture_that_was_never_read_says_so(self):
        media = [{"type": "image", "source": "file:///tmp/a.png"},
                 {"type": "video", "source": "/tmp/clip.mp4"}]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            service.Service._debug_unread(Svc([], []), media, [])
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"image 1 src=file bytes=\? format=\? size=\? canvas=\? tokens=\? cache=\? "
                                   r"ms=0\.0 status=refused")
        self.assertRegex(lines[1], r"video 1 src=path bytes=\? groups=\? .* status=refused")
        self.assertNotIn("a.png", out.getvalue())

    def test_a_read_failure_marks_only_the_picture_that_failed(self):
        media = self.images("data:image/png;base64,AAAA", "data:image/png;base64,BBBB",
                            "data:image/png;base64,CCCC")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            service.Service._debug_unread(Svc([], []), media, [], 1)   # the reader named the second picture
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertNotIn("status=refused", lines[0])
        self.assertIn("status=refused", lines[1])
        self.assertNotIn("status=refused", lines[2])

    def test_a_seq_model_shows_the_canvas_its_encoder_read(self):
        svc = Svc([ImageInfo(300, 0, 0, 118.0, False, "6f2c1a9b", (1024, 768))])
        lines = self.lines(svc, self.images("data:image/png;base64,AAAA"), [png(4032, 3024)], read_ms=[12.4])
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"size=4032x3024 canvas=1024x768 tokens=300 cache=new read_ms=12\.4 ms=118\.0 "
                                   r"scaled=6% digest=6f2c1a9b")
        self.assertRegex(lines[1], r"warning: image 1 is 4032x3024 and the canvas keeps 6% of its pixels "
                                   r"\(1024x768\); fine detail in it may be lost")

    def test_a_merged_grid_is_the_canvas_when_the_reply_has_both(self):
        svc = Svc([ImageInfo(64, 8, 8, 5.0, False, "", (1024, 768))])   # a grid model: its cells are the canvas
        lines = self.lines(svc, self.images("data:image/png;base64,AAAA"), [png(256, 256)])
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"canvas=256x256 tokens=64 cache=new ms=5\.0")

    def test_a_seq_model_with_no_canvas_still_says_seq(self):
        lines = self.lines(Svc([ImageInfo(300, 0, 0, 5.0, False)]), self.images("data:image/png;base64,AAAA"),
                           [png(4032, 3024)])
        self.assertEqual(len(lines), 1)
        self.assertIn("canvas=seq tokens=300", lines[0])
        self.assertNotIn("scaled=", lines[0])

    def test_a_picture_much_smaller_than_the_canvas_warns(self):
        svc = Svc([ImageInfo(64, 8, 8, 9.0, False)])
        lines = self.lines(svc, self.images("data:image/png;base64,AAAA"), [png(16, 16)])
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"canvas=256x256 tokens=64 .* scaled=25600%")
        self.assertRegex(lines[1], r"warning: image 1 is 16x16 and the canvas is 256x256, 25600% of its pixels; "
                                   r"the extra tokens add no detail")

    def test_a_format_without_a_size_in_its_header(self):
        webp = b"RIFF" + bytes(4) + b"WEBP" + bytes(12)      # a header with no size this reads
        lines = self.lines(Svc([ImageInfo(64, 8, 8, 5.0, False)]), self.images("data:image/png;base64,AAAA"), [webp])
        self.assertEqual(len(lines), 1)                      # no share to print without a size
        self.assertRegex(lines[0], r"format=WEBP size=\? canvas=256x256 tokens=64 cache=new ms=5\.0")


class ReadTiming(unittest.TestCase):
    def test_the_read_time_is_noted_in_prompt_order(self):
        v = EngineVision({})
        self.addCleanup(v.close)
        tiny = "data:image/png;base64," + base64.b64encode(png(8, 8)).decode()
        v.read([tiny, tiny])
        times = v.read_report()
        self.assertEqual(len(times), 2)
        self.assertTrue(all(t >= 0.0 for t in times))
        self.assertEqual(v.read_report(), times)             # the report is a copy, not the live list

    def test_an_encode_clears_the_read_times_it_did_not_take(self):
        v = EngineVision({})
        self.addCleanup(v.close)
        v.read(["data:image/png;base64," + base64.b64encode(png(8, 8)).decode()])
        self.assertEqual(len(v.read_report()), 1)
        v.attach(Eng())
        v.encode([b"a"])
        self.assertEqual(v.read_report(), [])                # no stale time survives into the next request

    def test_a_read_failure_names_the_picture_that_failed(self):
        v = EngineVision({})
        self.addCleanup(v.close)
        good = "data:image/png;base64," + base64.b64encode(png(8, 8)).decode()
        with self.assertRaises(ValueError) as caught:
            v.read([good, "data:image/png;base64,!!!!not-base64", good])
        self.assertEqual(getattr(caught.exception, "source_index", None), 1)


class Counts(unittest.TestCase):
    def stub(self, infos=()):
        class Stub:
            status_lock = threading.Lock()
            prom = PromStats()
            media_stats = {"images": 0, "image_hits": 0, "image_tokens": 0, "image_refusals": 0, "last_ms": None,
                           "videos": 0, "video_tokens": 0}
            vision = type("V", (), {"report": staticmethod(lambda: list(infos))})()
        return Stub()

    def test_a_served_request_counts_images_videos_and_tokens(self):
        s = self.stub([ImageInfo(64, 8, 8, 20.0, False), ImageInfo(64, 8, 8, 0.0, True)])
        service.Service._count_media(s, 2, 128, 1, 160)
        self.assertEqual(s.media_stats, {"images": 2, "image_hits": 1, "image_tokens": 128, "image_refusals": 0,
                                         "last_ms": 20.0, "videos": 1, "video_tokens": 160})
        self.assertEqual((s.prom.images, s.prom.videos, s.prom.video_tokens), (2, 1, 160))

    def test_a_refused_request_counts_what_it_asked_and_what_failed(self):
        s = self.stub()
        service.Service._note_refusal(s, 2, 1)                # one hit, then the second picture failed
        self.assertEqual((s.media_stats["images"], s.media_stats["image_refusals"]), (2, 1))
        self.assertEqual((s.prom.images, s.prom.image_refusals), (2, 1))

    def test_a_read_failure_counts_every_picture_it_asked_for(self):
        s = self.stub()
        service.Service._note_refusal(s, 3)
        self.assertEqual((s.media_stats["images"], s.media_stats["image_refusals"]), (3, 3))


class Check(unittest.TestCase):
    def test_it_prints_the_line_and_pins_the_sidecars_card(self):
        seen = {}

        class FakeVision:
            def __init__(self, cfg, env=None, start=True):
                seen["env"], seen["start"] = env, start

            def read(self, sources, allowed=None):
                return [png(256, 256)]

            def read_report(self):
                return [1.5]

            def encode(self, data):
                seen["encoded"] = list(data)

            def report(self):
                return [ImageInfo(64, 8, 8, 3.0, False, "abcd1234")]

            def close(self):
                seen["closed"] = True

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(png(256, 256))
            name = f.name
        self.addCleanup(os.unlink, name)
        out = io.StringIO()
        with mock.patch.object(checkimage, "model_config", return_value={"vision": {"mode": "1"}}), \
                mock.patch.object(checkimage, "Vision", FakeVision), contextlib.redirect_stdout(out):
            rc = checkimage.main([name, "--model", "x.basalt", "--vision", "1"])
        self.assertEqual(rc, 0)
        self.assertTrue(seen["closed"])
        self.assertEqual(seen["env"]["CUDA_VISIBLE_DEVICES"], "1")   # the sidecar runs on the card asked for
        self.assertRegex(out.getvalue(), r"image 1 src=path bytes=\d+ format=PNG size=256x256 canvas=256x256 "
                                          r"tokens=64 cache=new read_ms=1\.5 ms=3\.0 digest=abcd1234")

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
        stats.record_image(images=3, hits=1, tokens=800, seconds=0.25, videos=1, video_tokens=160)
        stats.record_image(images=2, hits=0, tokens=0, seconds=0.0, refusals=2)
        text = render_prometheus([({}, stats.snapshot())])
        self.assertIn('basalt_images_total{model_name="default"} 5', text)      # asked for, refused ones included
        self.assertIn('basalt_image_cache_hits_total{model_name="default"} 1', text)
        self.assertIn('basalt_image_tokens_total{model_name="default"} 800', text)
        self.assertIn('basalt_image_refusals_total{model_name="default"} 2', text)
        self.assertIn('basalt_videos_total{model_name="default"} 1', text)
        self.assertIn('basalt_video_tokens_total{model_name="default"} 160', text)
        self.assertIn('basalt_image_encode_seconds_count{model_name="default"} 1', text)


if __name__ == "__main__":
    unittest.main()
