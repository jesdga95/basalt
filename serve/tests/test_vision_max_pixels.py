import io
import unittest

from PIL import Image

from serve.engine.vision import IMAGE_MAX_PIXELS, Vision


def png(width, height):
    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="PNG")
    return out.getvalue()


def jpeg(width, height):
    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="JPEG")
    return out.getvalue()


class VisionMaxPixels(unittest.TestCase):
    def test_below_cap_passes_through_unchanged(self):
        data = jpeg(100, 50)
        self.assertIs(Vision.normalize(data, 10_000), data)

    def test_above_cap_scales_down_proportionally(self):
        data = jpeg(1000, 500)
        out = Vision.normalize(data, 50_000)
        self.assertNotEqual(out, data)
        with Image.open(io.BytesIO(out)) as im:
            self.assertLessEqual(im.width * im.height, 50_000)
            self.assertAlmostEqual(im.width / im.height, 2.0, delta=0.05)

    def test_no_cap_keeps_existing_behaviour(self):
        data = jpeg(1000, 500)
        self.assertIs(Vision.normalize(data), data)

    def test_past_the_pre_decode_limit_is_refused_before_loading(self):
        # A header claiming more than IMAGE_MAX_PIXELS: refused, not decoded.
        header = bytearray(png(10, 10))
        with Image.open(io.BytesIO(png(10, 10))) as im:
            pass
        # Build a PNG whose IHDR says it is huge but whose body is empty: Pillow reports the size from the header.
        import struct
        import zlib
        ihdr = struct.pack(">IIBBBBB", 70000, 70000, 8, 2, 0, 0, 0)
        fake = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr
                + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xffffffff)
                + struct.pack(">I", 0) + b"IEND" + struct.pack(">I", zlib.crc32(b"IEND") & 0xffffffff))
        self.assertGreater(70000 * 70000, IMAGE_MAX_PIXELS)
        with self.assertRaises(ValueError):
            Vision.normalize(fake, 1_000_000)


if __name__ == "__main__":
    unittest.main()
