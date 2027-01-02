"""tools/convert/_paths.py - the GGUF library the split-engine conversion tools use: the copy in this folder."""
from __future__ import annotations

import sys
from pathlib import Path


def gguf_lib():
    """The GGUF library these tools use (basalt_gguf: gguf-py's names for the reader, writer and quantizers)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import basalt_gguf
    return basalt_gguf
