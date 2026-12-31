"""A picture that a PDF holds as the rows of a PNG, as that PNG. img2pdf and LaTeX copy a PNG's compressed rows into a PDF as
they are: only its header is missing there."""
from __future__ import annotations

import struct
import zlib

_BITS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8)}      # a PNG's kinds, grey, colour and palette, and their sample sizes


def stored_png(image, max_pixels: int, max_bytes: int) -> bytes | None:
    """The PNG whose rows this PDF image holds; None for an image stored in another way, a damaged one and one over these
    limits. pypdf undoes the rows' filters in Python: seconds for a scanned page, and often wrong where a sample is not a byte."""
    def entry(key):
        value = image[key]
        return value[0].get_object() if isinstance(value, list) and len(value) == 1 else value    # an array of one is its entry
    try:
        if entry("/Filter") != "/FlateDecode" or any(k in image for k in ("/SMask", "/Mask", "/Decode", "/ImageMask")):
            return None
        width, height, bits, parms = image["/Width"], image["/Height"], image["/BitsPerComponent"], entry("/DecodeParms")
        space, palette = entry("/ColorSpace"), None
        if space[0] == "/Indexed":
            space, last, table = space[1].get_object(), space[2], space[3].get_object()
            table = table.get_data() if hasattr(table, "get_data") else table.original_bytes
            palette = (bytes(table) + bytes(768))[:3 * last + 3]
        colors = space[1].get_object()["/N"] if space[0] == "/ICCBased" else {"/DeviceGray": 1, "/DeviceRGB": 3}[str(space)]
        kind = {1: 0, 3: 2}[colors] if palette is None else {3: 3}[colors]
        samples = 3 if kind == 2 else 1
        if bits not in _BITS[kind] or width * height > max_pixels or len(image._data) > max_bytes - 1024 or \
                not 10 <= parms["/Predictor"] <= 15 or \
                (parms.get("/Columns", 1), parms.get("/Colors", 1), parms.get("/BitsPerComponent", 8)) != (width, samples, bits):
            return None
        row = 1 + (width * samples * bits + 7) // 8                # the number of its filter, and the samples
        unpack, packed, left = zlib.decompressobj(), image._data, height
        while left > 0:
            n = min(left, max(1, (1 << 22) // row))
            rows = unpack.decompress(packed, n * row)
            if len(rows) < n * row or max(rows[::row]) > 4:        # damaged: left to pypdf, which mends some
                return None
            packed, left = unpack.unconsumed_tail, left - n
        if unpack.decompress(packed, 1) or not unpack.eof:         # more than the rows, or no end: the encoder would refuse it
            return None
        chunks = [(b"IHDR", struct.pack(">IIBBBBB", width, height, bits, kind, 0, 0, 0))]
        if palette is not None:
            chunks.append((b"PLTE", (palette + palette[-3:] * 256)[:3 << bits]))       # a sample past the last colour is the last
        chunks += [(b"IDAT", image._data), (b"IEND", b"")]
    except Exception:  # noqa: BLE001  an entry that is missing or of another kind, a stream that does not unpack
        return None
    return b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(data, zlib.crc32(name))) for name, data in chunks)
