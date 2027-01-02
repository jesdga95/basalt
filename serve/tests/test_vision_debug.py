"""Per-image debug output uses the encoder canvas and tracks only attempted images."""
import contextlib
import io
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from serve import service
from serve.engine import vision_debug as debug
from serve.engine.image_source import ImageRefused
from serve.engine.media_file import Media, VideoRows
from serve.tests.test_vision_cache import dynamic, handed, sidecar


def picture(w, h, rotate=False):
    buf = io.BytesIO()
    im = Image.new("RGB", (w, h))
    if rotate:
        exif = im.getexif()
        exif[274] = 6
        im.save(buf, format="JPEG", exif=exif)
    else:
        im.save(buf, format="PNG")
    return buf.getvalue()


class VisionDebugTests(unittest.TestCase):
    def test_canvas(self):
        with debug.reporting(0):
            img = picture(1920, 1080)
            line = "OK 1296 48 27 5.0"
            self.assertIn("canvas=?", debug.image_debug_lines(1, img, debug.encoded(line))[0])
            info = debug.encoded(line + " fit=1920x1080 media=42")
            self.assertEqual(debug.image_debug_lines(1, img, info),
                             ["[server] image 1 size=1920x1080 canvas=1920x1080 tokens=1296 ms=5.0"])
            small = debug.encoded(line + " fit=320x240")
            self.assertIn("warning: image 1", debug.image_debug_lines(1, img, small)[1])
            self.assertIn("size=64x32", debug.image_debug_lines(1, picture(32, 64, True), info)[0])

    def test_repeated_images_charge_only_the_first_encode(self):
        for make in (dynamic, sidecar):
            with self.subTest(encoder=make.__name__):
                v = make()
                self.addCleanup(v._close_workdir)
                seen = handed(v)
                info = debug.ImageInfo(7, 5.0, False, (64, 48))
                with mock.patch.object(debug, "encoded", return_value=info), \
                        contextlib.redirect_stdout(io.StringIO()) as out, debug.reporting(5):
                    file, _ = v.encode([b"a", b"b", b"a", b"b", b"a"])
                file.read()
                self.assertEqual(seen, [b"a", b"b"])
                self.assertEqual(out.getvalue().splitlines(), [
                    f"[server] image {i} size=? canvas=64x48 tokens=7 " +
                    ("ms=5.0" if i <= 2 else "cache=hit ms=0.0") for i in range(1, 6)])

    def test_named_repeat_does_not_consume_an_encode_or_mask_a_refusal(self):
        hit = debug.ImageInfo(7, 0.0, True, (64, 48))
        encoded = hit._replace(ms=5.0, hit=False)
        media = SimpleNamespace(rows=7, fit=hit.fit)
        with debug.reporting(0):
            debug.record_batch(["a", "bad", "a", "a", "bad"], {0: media}, {"a": media}, {"a": encoded})
            self.assertEqual(debug.current.get().infos, [hit, None, encoded, hit, None])

    def test_engine_hits_survive_batch_refusal(self):
        v = dynamic()
        self.addCleanup(v.close)
        v.encode([b"a"])
        with contextlib.redirect_stdout(io.StringIO()) as out, mock.patch.object(v.engine, "encode_images", side_effect=ValueError):
            with self.assertRaises(ValueError), debug.reporting(2):
                v.encode([b"a", b"b"])
            with mock.patch.object(v, "_ensure_workdir", side_effect=AssertionError), debug.reporting(1):
                v._encode_pinned([b"a"], [])
        lines = out.getvalue().splitlines()
        self.assertIn("cache=hit", lines[0])
        self.assertNotIn("refused", lines[0])
        self.assertIn("status=refused", lines[1])
        self.assertIn("cache=hit", lines[2])

    def test_named_hits_keep_canvas_and_tokens_after_file_eviction(self):
        for make in (sidecar, dynamic):
            with self.subTest(encoder=make.__name__):
                v = make()
                self.addCleanup(v._close_workdir)
                info = debug.ImageInfo(7, 5.0, False, (64, 48))
                with mock.patch.object(debug, "encoded", return_value=info):
                    file, _ = v.encode([b"a"])
                file.read()
                v._forget(file.media[0].key)
                with contextlib.redirect_stdout(io.StringIO()) as out, debug.reporting(2):
                    again, _ = v.encode([b"a", b"a"])
                self.assertFalse(again.with_rows)
                self.assertEqual(out.getvalue().splitlines(), [
                    f"[server] image {i} size=? canvas=64x48 tokens=7 cache=hit ms=0.0" for i in (1, 2)])

    def test_sidecar_and_mixed_media(self):
        v = sidecar()
        self.addCleanup(v._close_workdir)
        svc = service.Service.__new__(service.Service)
        svc.fifo, svc.images_lock, svc.images_waiting = contextlib.nullcontext(), threading.Lock(), 0
        svc.vision, svc.embeddings, svc.video_max_tokens = v, SimpleNamespace(), 100
        svc.engine = SimpleNamespace(max_context=4096)
        svc._vision_down = lambda: False
        img = picture(64, 64)
        v.read_video = lambda *_: b"clip"
        v._encode_video = lambda *_, **__: Media("clip", "abcd", VideoRows(1, 1, [0.0]), b"video")

        def encode(src, out):
            if src.read_bytes() != img:
                return "ERR bad"
            out.write_bytes(b"sve")
            return "OK 4 2 2 5 fit=64x64"

        v._enc = encode
        media = [{"type": "video", "source": "clip"}, {"type": "image", "source": "a"}]
        for enabled in (True, False, True):
            with mock.patch.object(service, "DEBUG", enabled), contextlib.redirect_stdout(io.StringIO()) as out, \
                    mock.patch("serve.engine.vision.load_image", return_value=img):
                svc._encode_media(media, ["a"], ["clip"], None)
            if enabled:
                self.assertIn("image 1 size=64x64 canvas=64x64 tokens=4", out.getvalue())
            else:
                self.assertEqual(out.getvalue(), "")
        self.assertIn("cache=hit", out.getvalue())
        for bad in (ImageRefused("blocked", "blocked"), picture(16, 16)):
            with mock.patch.object(service, "DEBUG", True), contextlib.redirect_stdout(io.StringIO()) as out, \
                    mock.patch("serve.engine.vision.load_image", side_effect=[img, bad, img]), self.assertRaises(ValueError):
                svc._encode_media([media[1]] * 3, ["a", "b", "c"], [], None)
            self.assertEqual([s.split()[2] for s in out.getvalue().splitlines() if "refused" in s], ["2"])
