"""Scaling an image down to a pixel cap (--vision-max-pixels), before the encoder reads it."""

from __future__ import annotations

IMAGE_MAX_PIXELS = 64 << 20  # matches the decoder's kMaxImagePixels (serve.engine.vision)


def capped(data: bytes, max_pixels: int) -> bytes:
    """The image scaled down proportionally to max_pixels, or unchanged at or below it. The header's size
    is checked before pixels load, so the 64-megapixel pre-decode limit still applies."""
    try:
        import io
        from PIL import Image, UnidentifiedImageError
    except ImportError:  # Pillow is the only decoder the cap can use
        raise ValueError("--vision-max-pixels needs Pillow (`uv sync` in the Basalt folder)") from None
    try:
        Image.init()
        with Image.open(io.BytesIO(data)) as im:
            area = im.width * im.height
            if area > IMAGE_MAX_PIXELS:
                raise ValueError(f"the image is {im.width}x{im.height} pixels; the limit is "
                                 f"{IMAGE_MAX_PIXELS >> 20} megapixels")
            if area <= max_pixels:
                return data
            scale = (max_pixels / area) ** 0.5
            out = io.BytesIO()
            im.convert("RGB").resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                                     Image.Resampling.LANCZOS).save(out, format="PNG", compress_level=1)
            return out.getvalue()
    except ValueError:
        raise
    except UnidentifiedImageError:
        raise ValueError("the image could not be read: not a format this server decodes") from None
    except Exception as e:
        raise ValueError(f"the image could not be read ({e})") from None
