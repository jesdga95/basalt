"""Add an audio tower and CTC head to a Qwen4-Exp, Mistral 5 or Muse Glimmer pack.

Checkpoint directories and combined GGUFs are for Qwen4-Exp (Flash Next and Qwen4-35B-A3B).
For a pack in parts, supply part 1; the output is a single new file.

  patch_audio.py --tower ASR_DIR --head CTC_DIR --checkpoint FLASH_DIR --out PATCHED_DIR
  patch_audio.py --checkpoint PATCHED_DIR --out audio.gguf
  patch_audio.py --tower ASR_DIR --head CTC_DIR --out audio.gguf
  patch_audio.py --checkpoint GSQ.gguf --audio audio.gguf --out GSQ-audio.gguf
  patch_audio.py --checkpoint GSQ.gguf --audio PATCHED_DIR --out GSQ-audio.gguf
  patch_audio.py --checkpoint MODEL.basalt --audio audio.gguf --out WITH_AUDIO.basalt

Directory output has a new safetensors shard and a complete weight index. Treat both
directories as immutable: original weight shards are hard-linked when possible.
Use --copy to make a fully independent copy. No source files are rewritten.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import audio_pack as A  # noqa: E402
from audio_gguf import merge_audio  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from pack_audio import SHARD, ConvertError, Projector, check_checkpoint, read_safetensors_header  # noqa: E402

INDEX = "model.safetensors.index.json"
CHECKPOINT_FILES = {
    "config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
    "video_preprocessor_config.json", "quantization_config.json", "tokenizer_config.json",
    "chat_template.jinja", "chat_template.json", "tokenizer.json", "tokenizer.model",
    "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "tiktoken.model",
    "README.md", "LICENSE",
    "encoding_qwen4.py",  # checkpoint.tokenizer_kv checks its presence; never imported
}


def _copy(path: Path, dest: Path, copy: bool):
    if not copy:
        try:
            os.link(path.resolve(strict=True), dest)
            return
        except OSError:
            pass  # Different volumes or a file system without hard links.
    shutil.copyfile(path, dest)


def patch_checkpoint(src: Path, dst: Path, audio: Projector, copy: bool):
    check_checkpoint(src)
    if (src / SHARD).exists():
        raise ValueError(f"{src}: audio shard already exists")
    files = sorted(src.glob("*.safetensors")) + sorted(src.glob("tensors/*.safetensors"))
    shards = [p for p in files if re.fullmatch(r"model-\d+-of-\d+\.safetensors", p.name)]
    if (src / "model.safetensors").is_file():
        if shards:
            raise ValueError(f"{src}: ambiguous single-file and sharded language weights")
        shards = [src / "model.safetensors"]
    if not shards:
        raise ValueError(f"{src}: no model weights found")
    if shards[0].name != "model.safetensors":
        parts = {tuple(map(int, p.stem.split("-")[1::2])) for p in shards}
        if parts != {(i + 1, len(shards)) for i in range(len(shards))}:
            raise ValueError(f"{src}: incomplete model shard set")
    index = json.loads((src / INDEX).read_bytes()) if (src / INDEX).is_file() else {}
    existing = index.get("weight_map", {})
    original, names, total = {}, {}, 0
    outputs = {}
    for path in files:
        rel = path.relative_to(src).as_posix()
        # model.safetensors takes precedence over the index in HF loaders.
        outputs[path] = "model-00001-of-00002.safetensors" if rel == "model.safetensors" else rel
        if path not in shards and rel not in existing.values():
            continue  # unindexed, auxiliary checkpoint (e.g. n-gram table)
        head, off = read_safetensors_header(path)
        head.pop("__metadata__", None)
        total += path.stat().st_size - off
        for key in head:
            if key in original or key.startswith("basalt_audio."):
                raise ValueError(f"{src}: duplicate or pre-existing audio weight {key}")
            original[key] = rel
            names[key] = outputs[path]
    if not original or (index and existing != original):
        raise ValueError(f"{src}: language shards and {INDEX} disagree")
    dst.mkdir()
    for path, name in outputs.items():
        (dst / name).parent.mkdir(exist_ok=True)
        _copy(path, dst / name, copy)
    for name in CHECKPOINT_FILES:
        if (src / name).is_file():
            shutil.copyfile(src / name, dst / name)
    names.update(audio.write_shard(dst / SHARD))
    index["weight_map"] = names
    index.setdefault("metadata", {})["total_size"] = total + sum(t.size for t in audio.weights.values())
    (dst / INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def patch_model(src: Path, dst: Path, projector: Projector):
    model = ModelFile(str(src))
    if "gguf" not in model.sections or "meta" not in model.sections:
        raise ValueError(f"{src}: expected a Basalt language model")
    meta = json.loads(model.read("meta"))
    if not A.host_arch(meta):
        raise ValueError(f"{src}: expected a Qwen4-Exp, Mistral 5 or Muse Glimmer pack")
    writer = ModelWriter(str(dst), exclusive=True)
    try:
        for name in model.names():
            if name == A.SECTION:
                continue
            writer.add_file(name, *model.at(name))
            if writer.entries[-1][3] != model.sections[name][2]:
                raise ValueError(f"{src}: SHA-256 mismatch copying {name}")
        writer.add_chunks(A.SECTION, projector.chunks(projector.header()))
        writer.close()
    finally:
        writer.f.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tower", type=Path, help="Qwen/Qwen3-ASR-1.7B or zai-org/GLM-ASR-Nano-2512 directory")
    ap.add_argument("--head", type=Path, help="matching JazerJu/qwen3-asr-ctc or JazerJu/glm-asr-ctc directory")
    ap.add_argument("--checkpoint", type=Path, help="host .basalt, Qwen4-Exp checkpoint or GGUF, or patched directory")
    ap.add_argument("--audio", type=Path, help="audio projector GGUF or patched directory; alternative to --tower and --head")
    ap.add_argument("--out", type=Path, required=True, help="new checkpoint directory, audio .gguf or .basalt")
    ap.add_argument("--copy", action="store_true", help="copy language shards instead of hard-linking them")
    a = ap.parse_args(argv)
    src, out = a.checkpoint, a.out
    if out.exists() or out.is_symlink():
        ap.error(f"output already exists: {out}")
    if bool(a.tower) != bool(a.head):
        ap.error("use --tower and --head together")
    if a.audio and (a.tower or not src):
        ap.error("--audio needs a host --checkpoint and replaces --tower and --head")
    if src and not src.exists():
        ap.error(f"missing checkpoint: {src}")
    if src and src.is_file():
        if not (a.audio or a.tower) or src.suffix not in (".gguf", ".basalt") or out.suffix != src.suffix or a.copy:
            ap.error("a host file needs --audio or --tower and --head, and matching .gguf or .basalt output")
    elif src and (a.audio or a.tower):
        if out.suffix in (".gguf", ".basalt", ".safetensors") or out.resolve().is_relative_to(src.resolve()):
            ap.error("give a separate new checkpoint directory for --out")
    elif not (src or a.tower):
        ap.error("supply --tower and --head, or --checkpoint PATCHED_DIR")
    elif out.suffix != ".gguf" or a.copy:
        ap.error("projector output must be --out AUDIO.gguf")
    try:
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "output"
            if a.tower:
                p = Projector.from_donors(a.tower, a.head)
            elif a.audio:
                p = Projector.from_checkpoint(a.audio) if a.audio.is_dir() else Projector.from_gguf(a.audio)
            else:
                p = Projector.from_checkpoint(src)
            if src and src.is_file():
                if src.suffix == ".gguf":
                    merge_audio(src, p, stage)
                else:
                    patch_model(src, stage, p)
            elif src and (a.tower or a.audio):
                patch_checkpoint(src, stage, p, a.copy)
            else:
                with stage.open("xb") as f:
                    f.writelines(p.chunks(p.header()))
                A.read_projector(stage, 0, stage.stat().st_size)
            if stage.is_dir() or os.name == "nt":
                stage.rename(out)
            else:
                os.link(stage, out)
    except (ValueError, OSError, KeyError, TypeError, ConvertError, struct.error, OverflowError) as e:
        ap.error(str(e))
    print(f"{p.schema} -> {out}")


if __name__ == "__main__":
    main()
