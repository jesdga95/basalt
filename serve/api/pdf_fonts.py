"""What pypdf reads of a PDF's fonts. The codes of some are in an East Asian encoding older than Unicode: such a font names a
standard character map (KSCms-UHC-H, 90ms-RKSJ-H), and it can have a table of its own characters besides (/ToUnicode)."""
from __future__ import annotations

import contextlib
import functools

# Maps that pypdf up to 7.4.2 does not know, without the -H or -V of the writing direction, and the codecs of their codes. pypdf
# takes the codes of an unknown map for UTF-16, and other characters come out. A pypdf that has these names needs no list.
_CODECS = {"KSC-EUC": "cp949", "KSCms-UHC": "cp949", "KSCms-UHC-HW": "cp949", "90msp-RKSJ": "cp932", "EUC": "euc_jp",
           "GBKp-EUC": "gb18030", "B5pc": "cp950", "HKscs-B5": "big5hkscs"}
MAX_KEPT = 1 << 18              # characters in the tables kept of one file: three as large as Tesseract's, about 32 MB


def _table_by_character(known, font) -> tuple:
    """The codec and the table that pypdf's `known` reads of a font. pypdf looks a decoded character up in the table, which
    goes by the codes, and finds the entry of another one: the code of a kana is the Unicode value of a kanji. The table
    returned goes by what the codec makes of a code. This also goes for the maps pypdf knows."""
    codec, table = known(font)
    if not isinstance(codec, str) or codec.startswith("utf"):
        return codec, table
    decoded = {}
    for code, character in table.items():
        raw = code.encode("utf-16-be", "surrogatepass") if any(c > "\u00ff" for c in code) else code.encode("latin-1")
        with contextlib.suppress(UnicodeDecodeError):           # a code the codec does not have
            decoded[raw.decode(codec)] = character
    return codec, decoded


def _once(read, font) -> tuple:
    """What `read` makes of a font, kept with its file. pypdf up to 7.4.2 reads it again for every page, and the font of the text
    that Tesseract puts under a scan has a table of 65,536 characters."""
    at = getattr(font, "indirect_reference", None)
    if at is None:                                              # written out in the page, not shared
        return read(font)
    kept, key = vars(at.pdf).setdefault("font_tables", {}), (at.idnum, at.generation)
    if key not in kept:
        found = read(font)
        size = sum(map(len, found))                             # the encoding of a font with codes of one byte is a table, too
        if kept.get("size", 0) + size > MAX_KEPT:
            kept.clear()
        kept["size"], kept[key] = kept.get("size", 0) + size, found
    return kept[key]


def add_character_maps() -> None:
    """Have pypdf read these fonts, and each only once in a file. A second call changes nothing."""
    with contextlib.suppress(ImportError, AttributeError):      # another pypdf than the one Basalt installs
        from pypdf import _cmap
        from pypdf.generic import _font
        for name, codec in _CODECS.items():
            _cmap._predefined_cmap[f"/{name}-H"] = _cmap._predefined_cmap[f"/{name}-V"] = codec
        _font.get_encoding = functools.partial(_once, functools.partial(_table_by_character, _cmap.get_encoding))
