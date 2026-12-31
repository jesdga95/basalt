"""The fonts of a PDF whose codes are in an East Asian encoding older than Unicode. Such a font names a standard character map
(KSCms-UHC-H, 90ms-RKSJ-H), and it can have a table of its own characters besides (/ToUnicode)."""
from __future__ import annotations

import contextlib
import functools

# The maps that pypdf up to 7.4.2 does not know, without the -H or -V of the writing direction, and the codecs of their codes.
# pypdf takes the codes of an unknown map for UTF-16, and other characters come out.
_CODECS = {"KSC-EUC": "euc_kr", "KSCms-UHC": "cp949", "KSCms-UHC-HW": "cp949", "90msp-RKSJ": "cp932", "EUC": "euc_jp",
           "GBKp-EUC": "gb18030", "B5pc": "cp950", "HKscs-B5": "big5hkscs"}


def _table_by_character(known, font, *rest) -> tuple:
    """The codec and the table that pypdf's `known` reads of a font. pypdf looks a decoded character up in the table, which
    goes by the codes, and finds the entry of another one: the code of a kana is the Unicode value of a kanji. The table
    returned goes by what the codec makes of a code."""
    codec, table = known(font, *rest)
    if not isinstance(codec, str) or codec.startswith("utf"):
        return codec, table
    decoded = {}
    for code, character in table.items():
        raw = code.encode("utf-16-be", "surrogatepass") if any(c > "\u00ff" for c in code) else code.encode("latin-1")
        decoded[raw.decode(codec, "ignore")] = character
    return codec, decoded


def add_character_maps() -> None:
    """Have pypdf read these fonts. A second call changes nothing."""
    with contextlib.suppress(ImportError, AttributeError):      # another pypdf than the one Basalt installs
        from pypdf import _cmap
        from pypdf.generic import _font
        for name, codec in _CODECS.items():
            _cmap._predefined_cmap[f"/{name}-H"] = _cmap._predefined_cmap[f"/{name}-V"] = codec
        known = _font.get_encoding
        _font.get_encoding = functools.partial(_table_by_character, *getattr(known, "args", (known,)))
