"""Tests for per-image --debug lines, fit=WxH canvas reporting, and refusal/cache-hit edge cases."""
from __future__ import annotations

import contextlib
import io
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import serve.service as service_mod
from serve.engine import vision
from serve.engine.image_source import ImageRefused
from serve.engine.vision import EngineVision, ImageInfo, Vision, image_debug_lines


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _sve(nx: int, ny: int) -> bytes:
    return struct.pack("<4sIIII", b"SVE1", 1, nx, ny, 0) + b"\x00" * 16


def _bare_vision(cls, directory: Path):
    v = cls.__new__(cls)
    v.dir = directory
    v._workdir_lock = threading.Lock()
    v._workdir_exe = None
    v._workdir_closed = False
    v.lock = threading.Lock()
    v.cache = {}
    v.cache_bytes = 0
    v.media_cache = False
    v._verified_blobs = {}
    v._media_handles = {}
    v.pinned = {}
    v.videos = {}
    v.raw_keys = {}
    return v


class VisionDebugTests(unittest.TestCase):
    def test_image_debug_lines_formats_and_warns(self):
        png = _png(100, 100)
        lines = image_debug_lines(1, png, ImageInfo(12, 4, 3, 15.2, False))
        self.assertEqual(lines, ["[server] image 1 size=100x100 canvas=128x96 tokens=12 ms=15.2 scaled=123%"])

        hit = image_debug_lines(1, png, ImageInfo(12, 4, 3, 0.0, True))
        self.assertIn("cache=hit", hit[0])

        big = _png(1000, 1000)
        low = image_debug_lines(2, big, ImageInfo(64, 0, 0, 22.0, False, fit=(320, 240)))
        self.assertEqual(len(low), 2)
        self.assertIn("canvas=320x240", low[0])
        self.assertIn("scaled=8%", low[0])
        self.assertIn("warning: image 2 is 1000x1000", low[1])

        unread = image_debug_lines(1, None, None, refused=True)
        self.assertEqual(unread, ["[server] image 1 size=? canvas=? tokens=? ms=0.0 status=refused"])

    def test_sidecar_fit_preserved_on_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = _bare_vision(Vision, Path(tmp))
            img = _png(800, 600)
            sve = _sve(0, 0)

            def fake_enc(_src, part):
                Path(part).write_bytes(sve)
                return "OK 256 0 0 18.4 fit=640x480"

            v._enc = fake_enc
            v.encode([img])
            first = v.report()
            self.assertEqual(first, [ImageInfo(256, 0, 0, 18.4, False, (640, 480))])

            v.encode([img])
            second = v.report()
            self.assertEqual(second, [ImageInfo(256, 0, 0, 0.0, True, (640, 480))])

    def test_engine_vision_all_hit_skips_workdir_and_partial_refusal_keeps_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = _bare_vision(EngineVision, Path(tmp))
            good = _png(64, 64)
            bad = _png(32, 32)
            sve = _sve(2, 2)

            class FakeEngine:
                info = {}

                def encode_images(self, jobs, register=False):
                    if len(jobs) == 1 and jobs[0][0].read_bytes() == good:
                        Path(jobs[0][1]).write_bytes(sve)
                        return ["OK 4 2 2 9.5"]
                    raise ValueError("ERR bad image")

            v.attach(FakeEngine())
            v.media_cache = True
            v.encode([good])

            # Encode refusal on [good (hit), bad (todo)] keeps hit and marks only bad as None
            with self.assertRaises(ValueError):
                v.encode([good, bad])
            self.assertEqual(v.report(), [ImageInfo(4, 2, 2, 0.0, True, None), None])

            # All-hit _encode_pinned must not touch _ensure_workdir
            v._reset_report()
            with mock.patch.object(v, "_ensure_workdir", side_effect=AssertionError("unexpected _ensure_workdir")):
                v._encode_pinned([good], [])
            self.assertEqual(v.report(), [ImageInfo(4, 2, 2, 0.0, True, None)])

    def test_service_encode_media_debug_output(self):
        svc = service_mod.Service.__new__(service_mod.Service)
        svc.fifo = contextlib.nullcontext()
        svc.images_lock = threading.Lock()
        svc.images_waiting = 0
        svc.embeddings = type("Emb", (), {"path": None})()
        svc.ensure_loaded = lambda: None
        svc._vision_down = lambda: False

        img = _png(64, 64)
        v = _bare_vision(Vision, Path(tempfile.gettempdir()))
        v.mode = "cpu"
        v.read = lambda srcs, _acc: [img for _ in srcs]
        v.encode = lambda datas: (v._reset_report() or v._note(ImageInfo(4, 2, 2, 5.0, False)) or Path("x.sve"), [4])
        svc.vision = v

        buf = io.StringIO()
        with mock.patch.object(service_mod, "DEBUG", True), contextlib.redirect_stdout(buf):
            svc._encode_media([{"type": "image", "source": "a.png"}], ["a.png"], [], None)
        self.assertIn("[server] image 1 size=64x64 canvas=64x64 tokens=4 ms=5.0", buf.getvalue())

        buf = io.StringIO()
        v.read = mock.MagicMock(side_effect=ImageRefused("blocked", "blocked"))
        with mock.patch.object(service_mod, "DEBUG", True), contextlib.redirect_stdout(buf):
            with self.assertRaises(ImageRefused):
                svc._encode_media([{"type": "image", "source": "a.png"}], ["a.png"], [], None)
        self.assertIn("[server] image 1 size=? canvas=? tokens=? ms=0.0 status=refused", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
