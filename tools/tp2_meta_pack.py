"""Build the metadata/tokenizer .basalt pack that lets Basalt's Python server mount the TP2 engine.

The TP2 engine (bin/basalt-tp2) loads its own split-native GGUF, MTP runtime and expert profile; it has no .basalt
weights.  Basalt's server still reads the model's tokenizer, name, architecture and chat protocol from a .basalt
file.  This writes that file, with no language-model tensors (the vision projector can be included), for
`tools/tp2_engine.py` to serve behind the server.

    python3 tools/tp2_meta_pack.py --tokenizer DIR --name NAME --out meta.basalt

The engine log path the server will use is printed on stdout: its cache directory is named by the pack's meta
digest, so the caller can show or tail the engine log before the first request.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "convert"))
from model_file import ModelFile, ModelWriter  # noqa: E402
import pack_vision  # noqa: E402

TOKENIZER_FILES = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", required=True, help="the tokenizer directory (vocab.json, merges.txt, ...)")
    ap.add_argument("--out", required=True, help="the metadata/tokenizer .basalt pack to write")
    ap.add_argument("--name", default="Qwen4-35B-A3B", help="the model name stored in the pack")
    ap.add_argument("--arch", default="qwen4exp", help="the model architecture (default: qwen4exp)")
    ap.add_argument("--chat-protocol", default="qwen4", help="the chat protocol (default: qwen4)")
    ap.add_argument("--mmproj", help="the image projector GGUF stored as the pack's vision/mmproj section")
    a = ap.parse_args(argv)

    tok = Path(a.tokenizer)
    missing = [n for n in TOKENIZER_FILES if not (tok / n).is_file()]
    if missing:
        print(f"tp2_meta_pack: tokenizer files missing in {tok}: {', '.join(missing)}", file=sys.stderr)
        return 2
    mmproj = Path(a.mmproj) if a.mmproj else None
    if mmproj is not None and not mmproj.is_file():
        print(f"tp2_meta_pack: image projector missing: {mmproj}", file=sys.stderr)
        return 2
    mmproj_data = None
    if mmproj is not None:
        # llama.cpp writes the projector as F16; Basalt's vision encoder reads the matrices as BF16/F32.
        mmproj_data = pack_vision.rewrite_projector_types(mmproj) if pack_vision.projector_needs_fix(mmproj) else None

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": "basalt", "version": 2, "name": a.name,
        "gguf_kv": {
            "general.architecture": a.arch,
            "general.name": a.name,
            "tokenizer.chat_protocol": a.chat_protocol,
            "tokenizer.ggml.pre": a.chat_protocol,
            "general.sampling.temp": 1.0,
            "general.sampling.top_p": 0.95,
            "general.sampling.top_k": 20,
            "general.sampling.min_p": 0.0,
            "general.sampling.penalty_repeat": 1.0,
        },
        "sources": [],
    }
    if mmproj is not None:
        meta["vision"] = {"mmproj": "vision/mmproj",
                          "mmproj_bytes": len(mmproj_data) if mmproj_data is not None else mmproj.stat().st_size,
                          "extra": []}
    w = ModelWriter(str(out))
    try:
        w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
        for name in TOKENIZER_FILES:
            w.add_file("tokenizer/" + name, str(tok / name))
        if mmproj is not None:
            if mmproj_data is not None:
                w.add_bytes("vision/mmproj", mmproj_data)
            else:
                w.add_file("vision/mmproj", str(mmproj))
        w.close()
    except BaseException:
        w.close()
        out.unlink(missing_ok=True)
        raise

    mf = ModelFile(str(out))
    cache = Path.home() / ".cache" / "basalt" / mf.sections["meta"][2].hex()[:16]
    print(cache / "engine.log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
