"""Large pictures in PDF pages: past what pypdf decodes by itself, or past what the encoder takes. They are flat, so the
files are small and quick to make."""
from __future__ import annotations

import base64
import io
import unittest
import zlib
from unittest import mock

from serve.api import documents
from serve.tests.test_documents import anthropic_doc, jpeg, jpeg_xobject, make_pdf, make_scans

FULL_PAGE = b"q 612 0 0 792 0 0 cm /%s Do Q "


def read(pdf: bytes) -> tuple[str, list[bytes]]:
    """The text a PDF is read as, and its pictures."""
    items = documents.expand_documents([anthropic_doc(pdf, "scan.pdf")])
    return ("".join(i.get("text", "") for i in items),
            [base64.b64decode(i["image_url"].split(",", 1)[1]) for i in items if i["type"] == "image_url"])


def shape(picture: bytes) -> tuple:
    from PIL import Image
    image = Image.open(io.BytesIO(picture))
    return image.format, *image.size


def page_of(image, space: str) -> bytes:
    """A page that is one JPEG of a Pillow image."""
    out = io.BytesIO()
    image.save(out, format="JPEG")
    drawn = jpeg_xobject(out.getvalue()).replace(b"/DeviceRGB", space.encode())
    return make_scans([FULL_PAGE % b"Im0"], {"Im0": drawn})


class LargePictures(unittest.TestCase):
    def setUp(self):
        documents._cache.clear()

    def test_a_24_megapixel_photo_and_a_600_dpi_page_are_read(self):
        photo, page = jpeg(4000, 6000), jpeg(4960, 7016)
        text, pictures = read(make_pdf([("The harbour", photo), page]))
        self.assertIn("[page 1, with its image]\nThe harbour\n", text)
        self.assertIn("[page 2: scanned, as an image]\n", text)
        self.assertEqual([shape(p) for p in pictures], [("JPEG", 4000, 6000), ("JPEG", 4960, 7016)])

    def test_a_photo_wrapped_in_text_is_read(self):
        """As writers that keep a PDF free of binary data store it."""
        photo = jpeg(4000, 6000)
        data = base64.a85encode(photo) + b"~>"
        wrapped = (jpeg_xobject(photo).split(b"/Filter")[0]
                   + b"/Filter [/ASCII85Decode /DCTDecode] /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
        self.assertEqual([shape(p) for p in read(make_scans([FULL_PAGE % b"Im0"], {"Im0": wrapped}))[1]], [("JPEG", 4000, 6000)])

    def test_the_photo_replaces_a_logo_but_not_a_chart(self):
        """Beside a small picture the photo is the page; behind a larger one it may be only the background."""
        photo, both = jpeg(4000, 6000), FULL_PAGE + b"q 200 0 0 200 20 580 cm /%s Do Q"
        pdf = make_scans([both % (b"Photo", b"Logo"), both % (b"Photo", b"Chart"), both % (b"Cut", b"Logo")], {
            "Photo": jpeg_xobject(photo), "Cut": jpeg_xobject(photo[:len(photo) // 2]),
            "Logo": jpeg_xobject(jpeg(512, 511)), "Chart": jpeg_xobject(jpeg(512, 512))})
        self.assertEqual([shape(p) for p in read(pdf)[1]], [("JPEG", 4000, 6000), ("JPEG", 512, 512), ("JPEG", 512, 511)])

    def test_more_room_is_for_plain_jpegs_over_the_limit(self):
        """pypdf blends a soft mask in and writes the picture again, which takes many times a plain JPEG's time and memory.
        One that is cut off fails again with any room."""
        import pypdf
        photo, mask, small = jpeg_xobject(jpeg(4000, 6000)), zlib.compress(b"\xff" * 64), jpeg(640, 480)
        pdf = make_scans([FULL_PAGE % b"Masked", FULL_PAGE % b"Cut", FULL_PAGE % b"Photo"], {
            "Cut": jpeg_xobject(small[:len(small) // 2]), "Photo": photo,
            "Mask": b"<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8 "
                    b"/Filter /FlateDecode /Length %d >>\nstream\n" % len(mask) + mask + b"\nendstream",
            "Masked": photo.replace(b"/Filter", b"/SMask 5 0 R /Filter")})
        with mock.patch("pypdf.apply_configuration", wraps=pypdf.apply_configuration) as more:
            text, _ = read(pdf)
        self.assertIn("[page 1: no text]\n\n[page 2: no text]\n\n[page 3: scanned, as an image]\n", text)
        self.assertEqual(more.call_count, 1)
        with mock.patch("pypdf.apply_configuration"):
            del pypdf.apply_configuration             # an older pypdf has none, and keeps its limit
            documents._cache.clear()
            self.assertIn("[page 3: no text]\n", read(pdf)[0])

    def test_a_picture_over_the_encoders_pixels_is_halved(self):
        """A grey A3 scan at 600 dpi: the encoder refuses it, and with it the whole request."""
        from PIL import Image
        self.assertEqual([shape(p) for p in read(page_of(Image.new("L", (7016, 9921), 200), "/DeviceGray"))[1]],
                         [("PNG", 3508, 4961)])

    def test_halving_ends_when_the_picture_fits_or_is_one_pixel(self):
        from PIL import Image
        for mode, space in (("L", "/DeviceGray"), ("RGB", "/DeviceRGB"), ("CMYK", "/DeviceCMYK")):
            for size in ((160, 121), (1, 9000), (9000, 1)):
                pdf = page_of(Image.effect_noise(size, 80).convert(mode), space)
                for pixels, limit in ((5000, 1 << 25), (1 << 26, 2000), (0, 0)):
                    with self.subTest(mode=mode, size=size, pixels=pixels, limit=limit), \
                            mock.patch.multiple(documents, IMAGE_MAX_PIXELS=pixels, IMAGE_MAX_BYTES=limit):
                        documents._cache.clear()
                        [picture] = read(pdf)[1]
                        kind, w, h = shape(picture)
                        self.assertEqual(kind, "PNG")
                        self.assertTrue(w * h <= pixels and len(picture) <= limit if pixels else w * h == 1, (w, h, len(picture)))


if __name__ == "__main__":
    unittest.main()
