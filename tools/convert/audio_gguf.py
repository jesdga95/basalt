"""Losslessly join a Flash Next GGUF with an audio projector and separate them at Basalt conversion."""
from __future__ import annotations

import struct
from pathlib import Path

import audio_pack as A
from gguf_reader import GGUFFile
from pack_audio import PREFIX, Projector, Tensor


def _validate(g: GGUFFile):
    if g.metadata.get("general.architecture") != "qwen4exp":
        raise ValueError(f"{g.path}: expected a Flash Next (qwen4exp) GGUF")
    if g.metadata.get("split.count", 1) != 1 or g.metadata.get("split.no", 0) != 0:
        raise ValueError(f"{g.path}: provide one complete GGUF, not a shard")
    if g.metadata.get("split.tensors.count", len(g.tensors)) != len(g.tensors):
        raise ValueError(f"{g.path}: inconsistent split.tensors.count")
    if g.alignment < 8 or g.alignment > 4096 or g.alignment & (g.alignment - 1):
        raise ValueError(f"{g.path}: invalid GGUF alignment")
    if not g.tensors or len({t.name for t in g.tensors}) != len(g.tensors):
        raise ValueError(f"{g.path}: empty or duplicate GGUF tensors")
    size = g.path.stat().st_size - g.data_start
    end = 0
    for t in sorted(g.tensors, key=lambda t: t.offset):
        n = t.expected_bytes()
        if not n or t.offset < end or t.offset % g.alignment or t.offset + n > size:
            raise ValueError(f"{g.path}: invalid tensor extent for {t.name}")
        end = t.offset + n
    if size > end + (-end % g.alignment):
        raise ValueError(f"{g.path}: unindexed data after the last tensor")
    return size


def _copy(src, dst, n):
    while n > 0:
        buf = src.read(min(n, 8 << 20))
        if not buf:
            raise ValueError(f"{src.name}: truncated GGUF")
        dst.write(buf)
        n -= len(buf)


def merge_audio(host: Path, audio: Projector, out: Path) -> None:
    """Retain every byte of the host metadata, tensor directory and payload except the updated counts."""
    g = GGUFFile(host)
    size = _validate(g)
    if any(k.startswith(PREFIX) for k in g.metadata) or any(t.name.startswith(PREFIX) for t in g.tensors):
        raise ValueError(f"{host}: already contains audio")
    pad = -size % g.alignment
    count, meta, directory = audio.layout(PREFIX, size + pad, g.alignment)
    with host.open("rb") as src, out.open("xb") as dst:
        magic, version, nt, nk = struct.unpack("<4sIQQ", src.read(24))
        if nk != len(g.metadata):
            raise ValueError(f"{host}: duplicate metadata key")
        nt += len(audio.weights)
        dst.write(struct.pack("<4sIQQ", magic, version, nt, nk + count))
        if "split.tensors.count" in g.metadata:
            lo, hi = g.meta_ranges["split.tensors.count"]
            _copy(src, dst, lo - src.tell())
            entry = src.read(hi - lo)
            if len(entry) != 8 + len("split.tensors.count") + 8 or struct.unpack_from("<I", entry, -8)[0] not in (4, 5):
                raise ValueError("split.tensors.count must be a 32-bit integer")
            dst.write(entry[:-4] + struct.pack("<I", nt))
        _copy(src, dst, g.directory_start - src.tell())
        dst.write(meta)
        _copy(src, dst, g.directory_end - g.directory_start)
        dst.write(directory)
        dst.write(bytes(-dst.tell() % g.alignment))
        src.seek(g.data_start)
        _copy(src, dst, size)
        dst.writelines(audio.chunks(bytes(pad), g.alignment))
    split_audio([GGUFFile(out)])


def split_audio(files: list[GGUFFile]) -> Projector:
    """Detach only the audio namespace before any language tensor selection or repacking."""
    if len(files) != 1:
        raise ValueError("embedded audio requires one complete Flash Next GGUF")
    g = files[0]
    _validate(g)
    keys = {k for k in g.metadata if k.startswith(PREFIX)}
    schema = A.check_metadata(g.metadata)
    weights = {t.name[len(PREFIX):]: Tensor(g.path, g.data_start + t.offset, t.expected_bytes(),
                                            t.type_name, tuple(t.shape[::-1]))
               for t in g.tensors if t.name.startswith(PREFIX)}
    audio = Projector(weights, g.metadata[PREFIX + "tokens"], schema)
    g.tensors = [t for t in g.tensors if not t.name.startswith(PREFIX)]
    if not g.tensors:
        raise ValueError(f"{g.path}: no language tensors")
    for k in keys:
        del g.metadata[k]
        del g.meta_ranges[k]
        g.meta_types.pop(k, None)
    if "split.tensors.count" in g.metadata:
        g.metadata["split.tensors.count"] = len(g.tensors)
    return audio
