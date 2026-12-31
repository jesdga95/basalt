"""A picture that a PDF holds as samples, as a PNG. img2pdf and LaTeX copy a PNG's compressed rows into a PDF as they are: only
its header is missing there."""
from __future__ import annotations

import struct
import zlib

_BITS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8)}      # a PNG's kinds, grey, colour and palette, and their sample sizes
_PACKED = {"/FlateDecode", "/LZWDecode", "/RunLengthDecode", "/ASCIIHexDecode", "/ASCII85Decode"}     # filters that give the samples


def _whole(packed: bytes, row: int, height: int) -> bool:
    """Whether these are a PNG's compressed rows: all of them, each with a filter that PNG knows, and nothing behind them. The
    encoder would refuse a picture that is cut off."""
    unpack, left = zlib.decompressobj(), height
    while left > 0:
        n = min(left, max(1, (1 << 22) // row))
        rows = unpack.decompress(packed, n * row)
        if len(rows) < n * row or max(rows[::row]) > 4:
            return False
        packed, left = unpack.unconsumed_tail, left - n
    return not unpack.decompress(packed, 1) and unpack.eof


def stored_png(image, max_pixels: int, max_bytes: int) -> bytes | None:
    """The PNG of the samples that this PDF image holds, with the rows of a PNG as they are; None for an image stored in another
    way, a damaged one and one over these limits. pypdf undoes the rows' filters in Python, which takes seconds for a scanned page,
    and gives wrong pictures for many kinds of samples that are not bytes and for a palette without /FlateDecode."""
    def entry(key):
        value = image[key]
        return value[0].get_object() if isinstance(value, list) and len(value) == 1 else value    # an array of one is its entry
    try:
        if any(k in image for k in ("/SMask", "/Mask", "/Decode")):
            return None
        width, height, bits = image["/Width"], image["/Height"], image["/BitsPerComponent"]
        filters, parms = entry("/Filter") if "/Filter" in image else [], entry("/DecodeParms") if "/DecodeParms" in image else {}
        space, palette = entry("/ColorSpace"), None
        if space[0] == "/Indexed":
            space, last, table = (part.get_object() for part in space[1:])
            table = table.get_data() if hasattr(table, "get_data") else table.original_bytes
            palette = (bytes(table) + bytes(768))[:3 * max(last, 0) + 3]
        colors = space[1].get_object()["/N"] if space[0] == "/ICCBased" else {"/DeviceGray": 1, "/DeviceRGB": 3}[str(space)]
        kind = {1: 0, 3: 2}[colors] if palette is None else {3: 3}[colors]
        samples = 3 if kind == 2 else 1
        if bits not in _BITS[kind] or width * height > max_pixels:
            return None
        row = (width * samples * bits + 7) // 8
        if parms.get("/Predictor", 1) != 1:
            rows = image._data
            if filters != "/FlateDecode" or not 10 <= parms["/Predictor"] <= 15 or \
                    (parms.get("/Columns", 1), parms.get("/Colors", 1), parms.get("/BitsPerComponent", 8)) != (width, samples, bits) or \
                    len(rows) > max_bytes - 1024 or not _whole(rows, 1 + row, height):
                return None
        else:
            data = image.get_data() if _PACKED.issuperset(filters if isinstance(filters, list) else [filters]) else b""
            if len(data) < height * row:                           # another filter, or a damaged one: left to pypdf, which mends some
                return None
            rows = zlib.compress(b"".join(b"\0" + data[y:y + row] for y in range(0, height * row, row)), 1)
            if len(rows) > max_bytes - 1024:
                return None
        chunks = [(b"IHDR", struct.pack(">IIBBBBB", width, height, bits, kind, 0, 0, 0))]
        if palette is not None:
            chunks.append((b"PLTE", (palette + palette[-3:] * 256)[:3 << bits]))       # a sample past the last colour is the last
        chunks += [(b"IDAT", rows), (b"IEND", b"")]
    except Exception:  # noqa: BLE001  an entry that is missing or of another kind, a stream that does not unpack
        return None
    return b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(data, zlib.crc32(name))) for name, data in chunks)
