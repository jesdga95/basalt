"""Read a single Qwen n-gram table without loading its rows into memory."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from gguf_reader import GGML_TYPES, GGUFFile, TensorInfo
from model_file import COPY_CHUNK, HEADER_BYTES, MAGIC, ModelFile
from model_sections import ConvertError

TABLE = "per_layer_token_embd.weight"
FORMATS = {"IQ4_NL", "Q5_0", "Q5_1", "Q8_0", "BF16"}


def pack_meta(pack: ModelFile) -> dict:
    for section in ("meta", "gguf"):
        path, offset, size = pack.at(section)
        if offset < HEADER_BYTES or offset + size > Path(path).stat().st_size:
            raise ConvertError(f"{path}: invalid extent for {section}")
    raw = pack.read("meta")
    if hashlib.sha256(raw).digest() != pack.sections["meta"][2]:
        raise ConvertError(f"{pack.path}: meta checksum mismatch")
    meta = json.loads(raw)
    if meta["gguf_kv"].get("general.architecture") != "qwen4exp":
        raise ConvertError(f"{pack.path} is no qwen4exp pack")
    tensors = meta["tensors"]
    if TABLE not in tensors:
        raise ConvertError(f"{pack.path} has no n-gram table")
    if any(n.startswith("per_layer_token_embd.") and n != TABLE for n in tensors):
        raise ConvertError(f"{pack.path}: expected one self-contained n-gram table")
    gguf_size = pack.section("gguf")[1]
    end = 0
    for name, t in sorted(tensors.items(), key=lambda item: item[1]["offset"]):
        off, length = t["offset"], t["bytes"]
        if type(off) is not int or type(length) is not int or off < end or length < 0 or off + length > gguf_size:
            raise ConvertError(f"{pack.path}: overlapping or out-of-bounds gguf tensor {name}")
        end = off + length
    return meta


def _table(t: TensorInfo, kv: dict) -> int:
    if kv.get("general.architecture", "qwen4exp") != "qwen4exp":
        raise ConvertError("expected a qwen4exp PLE")
    if t.type_name not in FORMATS or GGML_TYPES.get(t.type_id) != t.type_name:
        raise ConvertError(f"unsupported PLE type {t.type_name} ({t.type_id})")
    if len(t.shape) != 2 or any(type(n) is not int or n <= 0 for n in t.shape) or t.shape[0] % 32:
        raise ConvertError(f"invalid PLE shape {t.shape}")
    width, rows = t.shape
    if kv.get("qwen4exp.embedding_length_per_layer_input", width) != width:
        raise ConvertError("PLE width differs from metadata")
    if len(kv.get("qwen4exp.ple.layers", [1])) != 1 or "basalt.ple.scale" in kv:
        raise ConvertError("expected one self-contained PLE table")
    sizes = kv.get("qwen4exp.ple.head_vocab_sizes", [])
    offsets = kv.get("qwen4exp.ple.head_offsets", [])
    if len(offsets) != len(sizes) or any(o < 0 or n <= 0 or o + n > rows for o, n in zip(offsets, sizes)):
        raise ConvertError("PLE head ranges do not fit the table")
    size = t.expected_bytes()
    if not size:
        raise ConvertError(f"invalid PLE size for {t.type_name}")
    return size


def _packed_table(meta: dict) -> TensorInfo:
    row = meta["tensors"][TABLE]
    t = TensorInfo(TABLE, row["shape"], row["type_id"], row["type"], row["offset"])
    if _table(t, meta["gguf_kv"]) != row["bytes"]:
        raise ConvertError("PLE byte count differs from its shape and type")
    return t


@dataclass
class Donor:
    path: Path
    offset: int
    tensor: TensorInfo
    nbytes: int
    pack: ModelFile | None = None

    @property
    def conversion(self):
        fmt = self.tensor.type_name
        return {"src_type": fmt, "dst_type": fmt, "copied_from": self.path.name}

    def chunks(self):
        # Hash the containing section in the same pass that feeds the writer.
        if self.pack is None:
            src, start, length = self.path, self.offset, self.nbytes
        else:
            src, start, length = self.pack.at("gguf")
        digest = hashlib.sha256()
        with open(src, "rb") as f:
            f.seek(start)
            pos = start
            while pos < start + length:
                data = f.read(min(COPY_CHUNK, start + length - pos))
                if not data:
                    raise ConvertError(f"{src}: short read")
                if self.pack is not None:
                    digest.update(data)
                lo, hi = max(pos, self.offset), min(pos + len(data), self.offset + self.nbytes)
                if hi > lo:
                    yield data[lo - pos:hi - pos]
                pos += len(data)
        if self.pack is not None and digest.digest() != self.pack.sections["gguf"][2]:
            raise ConvertError(f"{src}: donor gguf checksum mismatch")


def read_donor(path: Path, base: ModelFile, meta: dict, out: Path) -> Donor:
    old = _packed_table(meta)
    with path.open("rb") as f:
        magic = f.read(len(MAGIC))
    inputs = [*base.parts, path]
    if magic == MAGIC:
        pack = ModelFile(str(path), versions=(1, 2, 3))
        other = pack_meta(pack)
        kv = other["gguf_kv"]
        t = _packed_table(other)
        data_start = pack.at("gguf")[1]
        inputs.extend(pack.parts[1:])
    else:
        pack = None
        g = GGUFFile(path)
        kv = g.metadata
        tables = [t for t in g.tensors if t.name.startswith("per_layer_token_embd.")]
        if len(tables) != 1 or tables[0].name != TABLE:
            raise ConvertError(f"{path}: expected one {TABLE} tensor")
        t = tables[0]
        while len(t.shape) > 2 and t.shape[-1] == 1:
            t.shape.pop()
        data_start = g.data_start
    if out.exists() and any(out.samefile(p) for p in inputs):
        raise ConvertError("--out must differ from both inputs and all their parts")
    size = _table(t, kv)
    if pack is None:
        if data_start + t.offset + size > path.stat().st_size:
            raise ConvertError(f"{path}: truncated {TABLE}")
        for other in g.tensors:
            if other is t:
                continue
            if other.offset < t.offset + size and other.offset + (other.expected_bytes() or 0) > t.offset:
                raise ConvertError(f"{path}: {other.name} overlaps {TABLE}")
    if old.shape != t.shape:
        raise ConvertError(f"PLE shape mismatch: {old.shape} vs {t.shape}")
    original = meta["gguf_kv"]
    for key in original.keys() & kv.keys():
        if key.startswith("qwen4exp.ple.") or key in ("qwen4exp.embedding_length", "tokenizer.ggml.tokens"):
            if original[key] != kv[key]:
                raise ConvertError(f"PLE lookup mismatch: {key}")
    print(f"PLE {old.type_name} -> {t.type_name}, {t.shape[0]} x {t.shape[1]}, "
          f"{size - old.expected_bytes():+d} bytes; use the same trained table", flush=True)
    return Donor(path, data_start + t.offset, t, size, pack)
