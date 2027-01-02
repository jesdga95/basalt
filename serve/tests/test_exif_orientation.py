"""A phone JPEG stored turned (EXIF Orientation 2 to 8) reaches the vision encoder with that tag as its first segment."""
import io
import unittest

from serve.engine.vision import Vision
from serve.engine.vision_debug import image_debug_lines

try:
    from PIL import Image
except ImportError:                 # Pillow is optional: the image then goes through as it was
    Image = None


def jpeg(size, orientation=None, **options) -> bytes:
    im = Image.new("RGB", size, (200, 30, 30))
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
        exif[0x010F] = "a camera"
    out = io.BytesIO()
    im.save(out, format="JPEG", exif=exif, **options)
    return out.getvalue()


@unittest.skipIf(Image is None, "Pillow is not installed")
class ExifOrientation(unittest.TestCase):
    def check_tagged(self, data, turn):
        out = Vision.normalize(data)
        self.assertEqual(out[:2] + out[38:], data)          # the photo's own bytes, 36 more in front
        self.assertEqual((out[2:4], out[6:12], out[31]), (b"\xff\xe1", b"Exif\0\0", turn))
        self.assertEqual(Image.open(io.BytesIO(out[:38] + data[2:])).getexif()[0x0112], turn)
        self.assertIs(Vision.normalize(out), out)           # a picture kept under an id comes by twice

    def test_a_turned_jpeg_keeps_its_bytes_and_gets_the_tag_in_front(self):
        for tag in range(2, 9):
            with self.subTest(tag):
                self.check_tagged(jpeg((40, 20), tag), tag)

    def test_a_turn_that_only_the_xmp_data_names(self):
        xmp = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:Description tiff:Orientation="6"/></x:xmpmeta>'
        self.check_tagged(jpeg((40, 20), xmp=xmp), 6)

    def test_a_jpeg_without_the_tag_or_with_tag_1_passes_through_unchanged(self):
        for tag in (None, 0, 1, 9):
            data = jpeg((40, 20), tag)
            self.assertIs(Vision.normalize(data), data)

    def test_the_debug_line_has_the_upright_size(self):
        """Also for a photo that holds a second picture, such as a phone's preview or depth map."""
        exif, out = Image.Exif(), io.BytesIO()
        exif[0x0112] = 6
        Image.new("RGB", (40, 20)).save(out, format="MPO", exif=exif, save_all=True, append_images=[Image.new("RGB", (8, 4))])
        for photo in (jpeg((40, 20), 6), out.getvalue()):
            self.assertIn(" size=20x40 ", image_debug_lines(1, Vision.normalize(photo), None)[0])

    def test_png_passes_through(self):
        out = io.BytesIO()
        Image.new("RGB", (4, 4)).save(out, format="PNG")
        self.assertEqual(Vision.normalize(out.getvalue()), out.getvalue())

    def test_a_broken_jpeg_is_left_as_it_was_sent(self):
        data = b"\xff\xd8\xff" + b"not a jpeg"
        self.assertEqual(Vision.normalize(data), data)


if __name__ == "__main__":
    unittest.main()
