"""Request-local per-image --debug output. Only the encoder knows its pixel canvas."""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

from serve.prompt import ContextOverflow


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
def reporting(count):
    data, infos = [], []
    token = current.set(Report(data, infos))
    refused_source, full = None, False
    try:
        yield
    except ContextOverflow:                  # the pictures left over were not looked at
        full = True
        raise
    except ValueError:
        if not infos and len(data) < count:  # only the source being read failed
            refused_source = len(data)
        raise
    finally:
        current.reset(token)
        for i in range(count):
            info = infos[i] if i < len(infos) else None
            refused = i == refused_source or (i < len(infos) and info is None and not full)
            for line in image_debug_lines(i + 1, data[i] if i < len(data) else None, info, refused):
                print(line, flush=True)


def encoded(line):
    words = line.split()
    n = int(words[1])
    if current.get() is None:
        return ImageInfo(n, 0.0, False, None)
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


def image_size(data: bytes) -> tuple[int, int] | None:
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return im.size[::-1] if im.format in ("JPEG", "MPO") and im.getexif().get(274) in (5, 6, 7, 8) else im.size
    except Exception:  # noqa: BLE001
        return None


def image_debug_lines(n: int, data: bytes | None, info: ImageInfo | None, refused: bool = False) -> list[str]:
    """One image's --debug line (and low-detail warning when the canvas keeps under half its pixels)."""
    size = image_size(data) if data is not None else None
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
