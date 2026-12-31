"""Request-local image dimensions and diagnostics. Only the encoder knows its pixel canvas."""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple


class ImageInfo(NamedTuple):
    tokens: int
    ms: float
    hit: bool
    fit: tuple[int, int] | None


class Report(NamedTuple):
    data: list[bytes]
    infos: list[ImageInfo | None]


current = ContextVar("image_report", default=None)


@contextmanager
def reporting(count, *, verbose=True):
    data, infos = [], []
    token = current.set(Report(data, infos))
    refused_source = None
    try:
        yield current.get()
    except ValueError:
        if not infos and len(data) < count:  # only the source being read failed
            refused_source = len(data)
        raise
    finally:
        current.reset(token)
        for i in range(count if verbose else 0):
            info = infos[i] if i < len(infos) else None
            refused = i == refused_source or (i < len(infos) and info is None)
            for line in image_debug_lines(i + 1, data[i] if i < len(data) else None, info, refused):
                print(line, flush=True)


def encoded(line):
    words = line.split()
    n = int(words[1])
    # A later request may need the canvas even when this first encode ran without --debug.
    try:
        ms = float(words[4])
    except (ValueError, IndexError):
        ms = 0.0
    match = re.search(r"(?:^| )fit=([1-9][0-9]{0,8})x([1-9][0-9]{0,8})(?: |$)", line)
    return ImageInfo(n, ms, False, (int(match[1]), int(match[2])) if match else None)


def hit(media):
    if (report := current.get()) is not None:
        report.infos.append(ImageInfo(media.rows, 0.0, True, media.fit))
    return media


def note(info):
    if (report := current.get()) is not None:
        report.infos.append(info)


def record_batch(keys, named, results, parsed):
    if current.get() is not None:
        # The engine encodes each missing key once, even if the prompt repeats the picture.
        pending = parsed.copy()
        for i, key in enumerate(keys):
            if i in named:
                hit(named[i])
            elif key in pending:
                note(pending.pop(key))
            elif key in results:
                hit(results[key])
            else:
                note(None)


def image_geometry(data: bytes, *, jpeg_only=False) -> tuple[tuple[int, int] | None, bool]:
    """The upright size and whether normalization must apply a JPEG orientation, without decoding pixels."""
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data), formats=["JPEG"] if jpeg_only else None) as im:
            orientation = im.getexif().get(274, 1) if im.format in ("JPEG", "MPO") else 1
            size = im.size[::-1] if orientation in (5, 6, 7, 8) else im.size
            return size, orientation not in (None, 0, 1)
    except Exception:  # noqa: BLE001 - a missing decoder or unreadable header leaves the size unknown
        return None, False


class ImageDetailError(ValueError):
    """A client explicitly required the original image to retain enough pixels."""


def minimum_area(req):
    if "min_image_area_percent" not in req:
        return 0
    value = req["min_image_area_percent"]
    if type(value) is not int or not 1 <= value <= 100:
        raise ValueError("min_image_area_percent must be an integer from 1 to 100")
    return value


def check_area(report, count, minimum):
    """Check each input separately, without rounding up a near miss or compensating with another image."""
    for i in range(count):
        size = image_geometry(report.data[i])[0] if i < len(report.data) else None
        info = report.infos[i] if i < len(report.infos) else None
        if not size or not info or not info.fit:
            raise ImageDetailError(f"image {i + 1}: cannot verify min_image_area_percent without source and canvas sizes")
        w, h = size
        cw, ch = info.fit
        if 100 * cw * ch < minimum * w * h:
            raise ImageDetailError(f"image {i + 1}: {w}x{h} fits {cw}x{ch}, below min_image_area_percent={minimum}. "
                                   "Send a smaller crop or lower the requested percentage.")


def image_debug_lines(n: int, data: bytes | None, info: ImageInfo | None, refused: bool = False) -> list[str]:
    """One image's --debug line (and low-detail warning when the canvas keeps under half its pixels)."""
    size = image_geometry(data)[0] if data is not None else None
    canvas = info.fit if info else None
    shown = f"{canvas[0]}x{canvas[1]}" if canvas else "?"
    tokens = str(info.tokens) if info is not None else "?"
    fields = [f"[server] image {n}", f"size={f'{size[0]}x{size[1]}' if size else '?'}",
              f"canvas={shown}", f"tokens={tokens}"]
    if info is not None and info.hit:
        fields.append("cache=hit")
    fields.append(f"ms={info.ms if info else 0.0:.1f}")
    kept = round(canvas[0] * canvas[1] * 100 / (size[0] * size[1])) if size and size[0] > 0 and size[1] > 0 and canvas else None
    if kept is not None and kept != 100:
        fields.append(f"scaled={kept}%")
    if refused:
        fields.append("status=refused")
    lines = [" ".join(fields)]
    if info is not None and kept is not None and kept < 50:
        lines.append(f"[server] warning: image {n} is {size[0]}x{size[1]} and the canvas keeps {kept}% of its pixels "
                     f"({canvas[0]}x{canvas[1]}); fine detail in it may be lost")
    return lines
