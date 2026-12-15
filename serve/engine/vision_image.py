"""Pure image preprocessing helpers for the vision encoder: format checks, pixel caps and Pillow conversion."""
from __future__ import annotations

import math

IMAGE_MIN_PIXELS = 1024                         # one 32x32 merged patch group (--vision-max-pixels lower bound)
IMAGE_MAX_PIXELS = 64 << 20                     # matches the decoder's kMaxImagePixels
# what Pillow decodes for a client: formats whose header gives the size that decoding will produce, and whose cost is
# in proportion. Out: EPS (runs Ghostscript), ICO (the size checked is not the size decoded), JPEG 2000 (seconds of
# work that stall the server).
PILLOW_FORMATS = ("JPEG", "PNG", "BMP", "GIF", "WEBP", "TIFF", "AVIF", "HEIF", "TGA", "PPM", "QOI")


def exif_rotated(data: bytes) -> bool:
    """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
    ignores the tag. False without Pillow, or when the tag is missing, 1 or unreadable."""
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as im:
            return im.getexif().get(0x0112, 1) not in (None, 0, 1)
    except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
        return False


def passthrough_format(data: bytes) -> str | None:
    """The decoder's native format matching `data`'s header, or None."""
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:2] == b"BM":
        return "BMP"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    return None


def exceeds_pixel_cap(data: bytes, fmt: str, max_pixels: int) -> bool:
    """Header-only check whether a native-format image exceeds `max_pixels` without decoding pixels.
    A decompression bomb returns True so converted() refuses it before loading pixels; a corrupt header returns
    False so the decoder reports its own error."""
    try:
        import io
        from PIL import Image
    except ImportError:
        raise ValueError("resizing images (--vision-max-pixels) needs Pillow (`uv sync` in the Basalt folder)") from None
    try:
        with Image.open(io.BytesIO(data), formats=[fmt]) as im:
            return im.width * im.height > max_pixels
    except Image.DecompressionBombError:
        return True
    except Exception:  # noqa: BLE001 - corrupt native header: leave to the decoder's own error
        return False


def scaled_size(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    """Aspect-preserving dimensions within `max_pixels` without upscaling."""
    scale = math.sqrt(max_pixels / (width * height))
    nw = max(1, min(width, int(width * scale)))
    nh = max(1, min(height, int(height * scale)))
    if nw * nh > max_pixels:
        if nw >= nh:
            nw = max(1, max_pixels // nh)
        else:
            nh = max(1, max_pixels // nw)
    return nw, nh


def converted(data: bytes, max_pixels: int | None = None) -> bytes:
    """The image through Pillow, as a PNG, optionally scaled down to `max_pixels`."""
    try:
        import io
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        raise ValueError("this image format needs Pillow (`uv sync` in the Basalt folder); JPEG, PNG, BMP and "
                         "GIF work without it") from None
    try:
        Image.init()                                 # plugin sets differ between builds
        im = Image.open(io.BytesIO(data), formats=[f for f in PILLOW_FORMATS if f in Image.OPEN])
        width, height = im.size
        if width * height > IMAGE_MAX_PIXELS:
            raise ValueError(f"the image is {width}x{height} pixels; the limit is "
                             f"{IMAGE_MAX_PIXELS >> 20} megapixels")
        im.load()
        from PIL import ImageOps
        im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied
        if max_pixels and im.width * im.height > max_pixels:
            im = im.resize(scaled_size(im.width, im.height, max_pixels), Image.Resampling.LANCZOS)
    except ValueError:
        raise                                        # the pixel budget's own message
    except Image.DecompressionBombError:
        raise ValueError(f"the image is larger than {IMAGE_MAX_PIXELS >> 20} megapixels") from None
    except UnidentifiedImageError:
        raise ValueError("the image could not be read: not a format this server decodes") from None
    except Exception as e:
        raise ValueError(f"the image could not be read ({e})") from None
    if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))   # transparency becomes white
        bg.paste(im, mask=im.split()[-1])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    out = io.BytesIO()
    im.save(out, format="PNG", compress_level=1)
    return out.getvalue()
