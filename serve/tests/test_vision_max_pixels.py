"""--vision-max-pixels: proportional downscaling above the cap, passthrough below it, decoder limit and cache keys."""
import builtins
import hashlib
import io
import shutil
import struct
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.config import build_parser, load_config_file, model_settings, parse_settings, vision_max_pixels
from serve.engine import vision
from serve.engine.vision import IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS, EngineVision, Vision

try:
    from PIL import Image
except ImportError:
    Image = None

SVE = b"sve"


def make_image(size, fmt="PNG", mode="RGB", color=(40, 120, 200), orientation=None) -> bytes:
    im = Image.new(mode, size, color)
    out = io.BytesIO()
    kw = {}
    if fmt == "JPEG" and orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kw["exif"] = exif
    im.save(out, format=fmt, **kw)
    return out.getvalue()


def make_png_bomb(width: int, height: int) -> bytes:
    """Minimal PNG claiming width x height pixels (refused before pixel decoding)."""
    import zlib
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


class CapturingEng:
    def __init__(self):
        self.encoded_bytes: list[bytes] = []

    def encode_images(self, jobs):
        for img, out in jobs:
            self.encoded_bytes.append(img.read_bytes())
            out.write_bytes(SVE)
        return ["OK 7 2 2 5"] * len(jobs)


def make_sidecar(max_pixels: int | None):
    v = Vision.__new__(Vision)
    v._init_workdir("basalt-vision")
    v.lock, v.cache, v.cache_bytes, v.pinned, v.videos = threading.Lock(), {}, 0, {}, {}
    v.raw_keys = {}
    v.max_pixels = max_pixels
    v.encoded_bytes = []

    def enc(img, out):
        v.encoded_bytes.append(img.read_bytes())
        out.write_bytes(SVE)
        return "OK 7 2 2 5"
    v._enc = enc
    return v


def make_dynamic(max_pixels: int | None):
    v = EngineVision({"max_pixels": max_pixels})
    eng = CapturingEng()
    v.attach(eng)
    v.encoded_bytes = eng.encoded_bytes
    return v


@unittest.skipIf(Image is None, "Pillow is not installed")
class VisionMaxPixelsNormalize(unittest.TestCase):
    def test_default_off_leaves_images_untouched(self):
        big = make_image((1600, 1200), "JPEG")
        self.assertIs(Vision.normalize(big), big)
        self.assertIs(Vision.normalize(big, None), big)
        self.assertIs(Vision.normalize(big, 0), big)

    def test_below_and_at_cap_pass_through_unchanged_without_decode_slot(self):
        # 100 x 100 = 10,000 px: at cap and below cap must pass through byte-for-byte without taking _decodes
        for fmt in ("JPEG", "PNG", "BMP", "GIF"):
            data = make_image((100, 100), fmt)
            with mock.patch.object(vision, "_decodes", threading.Semaphore(0)):
                self.assertIs(Vision.normalize(data, 10_000), data, f"at cap ({fmt})")
                self.assertIs(Vision.normalize(data, 20_000), data, f"below cap ({fmt})")

    def test_non_native_and_rotated_below_cap_keep_original_dimensions(self):
        turned = make_image((80, 40), "JPEG", orientation=6)
        out_off = Vision.normalize(turned)
        out_cap = Vision.normalize(turned, 10_000)
        self.assertEqual(Image.open(io.BytesIO(out_off)).size, (40, 80))
        self.assertEqual(Image.open(io.BytesIO(out_cap)).size, (40, 80))
        self.assertEqual(out_cap, out_off)

    def test_above_cap_scales_down_proportionally_within_budget(self):
        cap = 100_000
        for size, fmt in (((1920, 1080), "JPEG"), ((1000, 500), "PNG"), ((800, 600), "BMP")):
            raw = make_image(size, fmt)
            out = Vision.normalize(raw, cap)
            self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
            w, h = Image.open(io.BytesIO(out)).size
            self.assertLessEqual(w * h, cap)
            self.assertGreater(w * h, cap * 0.95)
            self.assertAlmostEqual(w / h, size[0] / size[1], places=2)

    def test_exif_rotated_image_is_transposed_before_downscaling(self):
        # Stored 800x400 with orientation 6 -> upright 400x800 (portrait), scaled to <= 80,000 px
        raw = make_image((800, 400), "JPEG", orientation=6)
        out = Vision.normalize(raw, 80_000)
        w, h = Image.open(io.BytesIO(out)).size
        self.assertLess(w, h)
        self.assertLessEqual(w * h, 80_000)
        self.assertAlmostEqual(w / h, 0.5, places=2)

    def test_rgba_above_cap_flattens_transparency_and_downscales(self):
        raw = make_image((600, 400), "PNG", mode="RGBA", color=(10, 20, 30, 128))
        out = Vision.normalize(raw, 60_000)
        im = Image.open(io.BytesIO(out))
        self.assertEqual(im.mode, "RGB")
        self.assertLessEqual(im.width * im.height, 60_000)

    def test_extreme_aspect_ratio_stays_within_cap_without_upscaling(self):
        # 4000 x 4 = 16,000 px capped at 2,000 px: never upscales the short side or exceeds max_pixels
        nw, nh = Vision._scaled_size(4000, 4, 2000)
        self.assertLessEqual(nw * nh, 2000)
        self.assertLessEqual(nh, 4)
        self.assertGreaterEqual(nw, 1)
        self.assertGreaterEqual(nh, 1)

    def test_pixel_cap_check_opens_only_the_matching_passthrough_format(self):
        seen = []
        real_open = Image.open

        def spying(fp, *a, **kw):
            seen.append(kw.get("formats"))
            return real_open(fp, *a, **kw)

        png = make_image((40, 40), "PNG")
        with mock.patch.object(Image, "open", spying):
            self.assertIs(Vision.normalize(png, 10_000), png)
        self.assertEqual(seen, [["PNG"]])

    def test_corrupt_native_header_passes_through_to_decoder(self):
        broken = b"\xff\xd8\xff" + b"not a jpeg"
        self.assertIs(Vision.normalize(broken, 10_000), broken)

    def test_decoder_64mp_limit_still_refuses_bombs_before_loading_pixels(self):
        # 10000 x 10000 = 100 MP > IMAGE_MAX_PIXELS (64 MP): refused before pixel decoding even with a low cap
        bomb = make_png_bomb(10000, 10000)
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("decoded bomb pixels")):
            with self.assertRaisesRegex(ValueError, "megapixels"):
                Vision.normalize(bomb, 1_150_000)

        # 9000 x 9000 = 81 MP (between 64 MP IMAGE_MAX_PIXELS and Pillow's ~89.5 MP default bomb threshold)
        bomb81 = make_png_bomb(9000, 9000)
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("decoded bomb pixels")):
            with self.assertRaisesRegex(ValueError, "megapixels"):
                Vision.normalize(bomb81, 1_150_000)

        # Non-native TIFF bomb (40000 x 40000) is still refused before pixel decoding
        tags = [(256, 4, 1, 40000), (257, 4, 1, 40000), (258, 3, 1, 8), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 8),
                (277, 3, 1, 1), (278, 4, 1, 40000), (279, 4, 1, 16)]
        tiff = b"II*\x00\x08\x00\x00\x00" + struct.pack("<H", len(tags))
        tiff += b"".join(struct.pack("<HHII", *t) for t in tags) + b"\x00\x00\x00\x00"
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("decoded bomb pixels")):
            with self.assertRaisesRegex(ValueError, "megapixels"):
                Vision.normalize(tiff, 1_150_000)

    def test_missing_pillow_with_cap_raises_clear_error(self):
        png = make_image((40, 40), "PNG")
        real_import = builtins.__import__

        def no_pil(name, *a, **kw):
            if name == "PIL" or name.startswith("PIL."):
                raise ImportError("No module named 'PIL'")
            return real_import(name, *a, **kw)

        with mock.patch.object(builtins, "__import__", no_pil):
            with self.assertRaisesRegex(ValueError, "--vision-max-pixels.*Pillow"):
                Vision.normalize(png, 10_000)


@unittest.skipIf(Image is None, "Pillow is not installed")
class VisionMaxPixelsCache(unittest.TestCase):
    def each_path(self, max_pixels):
        for name, make in (("sidecar", make_sidecar), ("dynamic", make_dynamic)):
            with self.subTest(path=name):
                v = make(max_pixels)
                try:
                    yield v
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_below_cap_uses_raw_key_without_raw_keys_mapping(self):
        small = make_image((60, 40), "PNG")
        rkey = hashlib.sha256(small).hexdigest()[:32]
        for v in self.each_path(10_000):
            with mock.patch.object(vision, "load_image", return_value=small):
                imgs = v.read(["small"], allowed=True)
            self.assertIs(imgs[0], small)
            self.assertEqual(v.raw_keys, {})
            v.encode(imgs)
            self.assertEqual(list(v.cache), [rkey])
            self.assertEqual(v.encoded_bytes, [small])

    def test_above_cap_caches_by_downscaled_bytes_and_skips_repeat_resize(self):
        big = make_image((400, 300), "JPEG")   # 120,000 px > 20,000 cap
        rkey = hashlib.sha256(big).hexdigest()[:32]
        expected_norm = Vision.normalize(big, 20_000)
        expected_nkey = hashlib.sha256(expected_norm).hexdigest()[:32]
        self.assertNotEqual(rkey, expected_nkey)

        for v in self.each_path(20_000):
            calls = []
            real_norm = Vision.normalize

            def spy(data, mp=None):
                calls.append(mp)
                return real_norm(data, mp)

            with mock.patch.object(vision, "load_image", return_value=big), \
                    mock.patch.object(Vision, "normalize", staticmethod(spy)):
                # Turn 1: downscaled once, encoded as resized PNG, cached under nkey
                imgs1 = v.read(["big"], allowed=True)
                self.assertEqual(calls, [20_000])
                self.assertEqual(imgs1[0], expected_norm)
                self.assertEqual(v.raw_keys.get(rkey), expected_nkey)
                v.encode(imgs1)
                self.assertEqual(list(v.cache), [expected_nkey])
                self.assertEqual(len(v.encoded_bytes), 1)
                self.assertEqual(v.encoded_bytes[0], expected_norm)

                # Turn 2: same raw image hits raw_keys + cache without re-running Pillow or the encoder
                imgs2 = v.read(["big"], allowed=True)
                self.assertEqual(calls, [20_000])
                self.assertIs(imgs2[0], big)
                v.encode(imgs2)
                self.assertEqual(len(v.encoded_bytes), 1)

                # Turn 3: cache eviction while raw_keys still maps rkey -> nkey re-downscales before encoding
                v.cache.clear()
                v.cache_bytes = 0
                v.encode(imgs2)
                self.assertEqual(calls, [20_000, 20_000])
                self.assertEqual(len(v.encoded_bytes), 2)
                self.assertEqual(v.encoded_bytes[1], expected_norm)

                # Turn 4: tampered cached .sve on disk is rejected and re-encoded from the downscaled PNG, not raw
                (v.dir / f"{expected_nkey}.sve").write_bytes(b"evil")
                imgs4 = v.read(["big"], allowed=True)
                v.encode(imgs4)
                self.assertEqual(len(v.encoded_bytes), 3)
                self.assertEqual(v.encoded_bytes[2], expected_norm)

    def test_different_caps_produce_distinct_cache_keys(self):
        big = make_image((400, 300), "JPEG")
        n_small = Vision.normalize(big, 10_000)
        n_large = Vision.normalize(big, 40_000)
        self.assertNotEqual(hashlib.sha256(n_small).hexdigest()[:32], hashlib.sha256(n_large).hexdigest()[:32])


class VisionMaxPixelsConfig(unittest.TestCase):
    def test_validator_bounds(self):
        self.assertEqual(vision_max_pixels("0"), 0)
        self.assertEqual(vision_max_pixels(str(IMAGE_MIN_PIXELS)), IMAGE_MIN_PIXELS)
        self.assertEqual(vision_max_pixels("1150000"), 1_150_000)
        self.assertEqual(vision_max_pixels(str(IMAGE_MAX_PIXELS)), IMAGE_MAX_PIXELS)
        for bad in ("-1", "1", "1023", str(IMAGE_MAX_PIXELS + 1), "abc", "1.5"):
            with self.assertRaises(Exception, msg=bad):
                vision_max_pixels(bad)

    def test_cli_and_v2_config_inheritance_and_override(self):
        ap = build_parser()
        a, _, _, _ = parse_settings(ap, ["--model", "m.basalt"])
        self.assertEqual(a.vision_max_pixels, 0)

        a, _, _, _ = parse_settings(ap, ["--model", "m.basalt", "--vision-max-pixels", "1150000"])
        self.assertEqual(a.vision_max_pixels, 1_150_000)

        import json
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps({
                "version": 2,
                "engine": {"vision-max-pixels": 1_150_000},
                "models": [
                    {"model": "a.basalt", "alias": "a"},
                    {"model": "b.basalt", "alias": "b", "vision-max-pixels": 0},
                    {"model": "c.basalt", "alias": "c", "vision-max-pixels": 2_000_000},
                ],
            }), encoding="utf-8")
            got = model_settings(ap, ["--config", str(p)])
            self.assertEqual([s[0].vision_max_pixels for s in got], [1_150_000, 0, 2_000_000])

            # CLI overrides every entry
            got_cli = model_settings(ap, ["--config", str(p), "--vision-max-pixels", "500000"])
            self.assertEqual([s[0].vision_max_pixels for s in got_cli], [500_000, 500_000, 500_000])

            # Refused under "server" (it is a model/engine option)
            bad = Path(td) / "bad.json"
            bad.write_text(json.dumps({
                "version": 2,
                "server": {"vision-max-pixels": 1_150_000},
                "models": [{"model": "a.basalt"}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model setting"):
                load_config_file(str(bad), ap)

    def test_vision_and_engine_vision_store_max_pixels_from_cfg(self):
        with mock.patch.object(Vision, "_start"):
            v_off = Vision({"vision_bin": "x", "model": "t", "max_pixels": None})
            v_on = Vision({"vision_bin": "x", "model": "t", "max_pixels": 1_150_000})
        e_off = EngineVision({"max_pixels": None})
        e_on = EngineVision({"max_pixels": 1_150_000})
        try:
            self.assertIsNone(v_off.max_pixels)
            self.assertEqual(v_on.max_pixels, 1_150_000)
            self.assertIsNone(e_off.max_pixels)
            self.assertEqual(e_on.max_pixels, 1_150_000)
        finally:
            for obj in (v_off, v_on, e_off, e_on):
                shutil.rmtree(obj.dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
