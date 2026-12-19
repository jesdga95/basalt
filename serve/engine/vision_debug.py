"""Per-image --debug formatting and ENC reply parsing for vision."""
from __future__ import annotations

from typing import NamedTuple


class ImageInfo(NamedTuple):
    """One image's figures for --debug: tokens, grid, encode ms, cache hit, and fit=WxH for sequence models."""
    tokens: int
    nx: int
    ny: int
    ms: float
    hit: bool
    fit: tuple[int, int] | None = None


def parse_enc_ok(line: str) -> tuple[int, int, int, float, tuple[int, int] | None] | None:
    w = line.split()
    if len(w) < 5 or w[0] != "OK":
        return None
    try:
        n, nx, ny, ms = int(w[1]), int(w[2]), int(w[3]), float(w[4])
    except ValueError:
        return None
    fit = None
    for part in w[5:]:
        if part.startswith("fit="):
            a, sep, b = part[4:].partition("x")
            try:
                if sep and int(a) > 0 and int(b) > 0:
                    fit = (int(a), int(b))
            except ValueError:
                pass
    return n, nx, ny, ms, fit


def sve_grid(blob: bytes) -> tuple[int, int] | None:
    if len(blob) < 20 or blob[:4] != b"SVE1":
        return None
    return int.from_bytes(blob[8:12], "little"), int.from_bytes(blob[12:16], "little")


def hit_info(blob: bytes, n: int, fit: tuple[int, int] | None = None) -> ImageInfo:
    grid = sve_grid(blob)
    return ImageInfo(n, grid[0] if grid else 0, grid[1] if grid else 0, 0.0, True, fit)


def ok_info(parsed: tuple[int, int, int, float, tuple[int, int] | None] | None, n: int) -> ImageInfo:
    if parsed is None:
        return ImageInfo(n, 0, 0, 0.0, False, None)
    return ImageInfo(n, parsed[1], parsed[2], parsed[3], False, parsed[4])


def reset_report(vision) -> None:
    import threading
    vision.local = getattr(vision, "local", None) or threading.local()
    vision.local.infos = []


def note_info(vision, info: ImageInfo | None) -> None:
    import threading
    vision.local = getattr(vision, "local", None) or threading.local()
    vision.local.infos = getattr(vision.local, "infos", [])
    vision.local.infos.append(info)


def get_report(vision) -> list[ImageInfo | None]:
    local = getattr(vision, "local", None)
    return list(getattr(local, "infos", ())) if local is not None else []


def record_batch(vision, keys: list[str], results: dict, parsed: dict) -> None:
    fits = getattr(vision, "_fits", {})
    for k in keys:
        if k not in results:
            note_info(vision, None)
        elif k in parsed:
            note_info(vision, ok_info(parsed[k], results[k][1]))
        else:
            note_info(vision, hit_info(*results[k], fits.get(k)))


def _image_size(data: bytes) -> tuple[int, int] | None:
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    except Exception:  # noqa: BLE001
        return None


def image_debug_lines(n: int, data: bytes | None, info: ImageInfo | None, refused: bool = False) -> list[str]:
    """One image's --debug line (and low-detail warning when the canvas keeps under half its pixels)."""
    size = _image_size(data) if data is not None else None
    canvas = (info.nx * 32, info.ny * 32) if info and info.nx and info.ny else (info.fit if info else None)
    shown = f"{canvas[0]}x{canvas[1]}" if canvas else ("seq" if info and info.tokens else "?")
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
