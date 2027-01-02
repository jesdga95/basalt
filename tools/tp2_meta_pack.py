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
    ap.add_argument("--vision-source",
                    help="the model .basalt pack whose v.* tensors the sidecar reads (a vision/source section, no "
                         "projector copy)")
    ap.add_argument("--sampling-from",
                    help="a .basalt model file or a GGUF whose general.sampling.* keys override the built-in "
                         "sampling defaults (temperature, top_p, top_k, ...) — the release's own recommendation; "
                         "its <arch>.vision.* keys are carried into the built pack so serve's vision checks pass")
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
    sampling = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20,
                "general.sampling.min_p": 0.0, "general.sampling.penalty_repeat": 1.0}
    vision_kv = {}
    if a.sampling_from:
        src_pack = Path(a.sampling_from)
        if not src_pack.is_file():
            print(f"tp2_meta_pack: sampling source missing: {src_pack}", file=sys.stderr)
            return 2
        try:
            with src_pack.open("rb") as fh:
                magic = fh.read(8)
            if magic == b"BASALTMF":
                src_kv = (json.loads(ModelFile(str(src_pack)).read("meta")).get("gguf_kv") or {})
            elif magic[:4] == b"GGUF":
                from gguf_reader import GGUFFile
                src_kv = GGUFFile(src_pack).metadata or {}
            else:
                print(f"tp2_meta_pack: sampling source is neither a .basalt pack nor a GGUF: {src_pack}",
                      file=sys.stderr)
                return 2
        except Exception as e:
            print(f"tp2_meta_pack: cannot read sampling from {src_pack}: {e}", file=sys.stderr)
            return 2
        for key, value in src_kv.items():
            if key in sampling and isinstance(value, (int, float)) and not isinstance(value, bool):
                sampling[key] = value    # the release's own recommendation (Muse-Glimmer: top_k 64; qwen4: top_k 20)
        vision_kv = {k: v for k, v in src_kv.items() if k.startswith(a.arch + ".vision.")}
        # serve's checks read the built pack's kv (e.g. museglimmer.vision.block_count gates --vision dynamic),
        # so the source release's vision metadata has to ride along or dynamic vision is rejected as "no image encoder".
    vision_source = Path(a.vision_source).resolve() if a.vision_source else None
    if vision_source is not None and not vision_source.is_file():
        print(f"tp2_meta_pack: vision source pack missing: {vision_source}", file=sys.stderr)
        return 2
    if vision_source is not None and mmproj is not None:
        print("tp2_meta_pack: --mmproj and --vision-source are exclusive", file=sys.stderr)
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
            **sampling,
            **vision_kv,
        },
        "sources": [],
    }
    if mmproj is not None:
        meta["vision"] = {"mmproj": "vision/mmproj",
                          "mmproj_bytes": len(mmproj_data) if mmproj_data is not None else mmproj.stat().st_size,
                          "extra": []}
    elif vision_source is not None:
        meta["vision"] = {"source": "vision/source", "extra": []}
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
        elif vision_source is not None:
            w.add_bytes("vision/source", str(vision_source).encode("utf-8"))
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
