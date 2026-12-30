"""Admission checks for the current native AMD text worker, before starting a GPU process."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterator

import re
from tools.gguf_reader import GGUFFile

SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
MODEL = "Qwen4-35B-A3B"
VOCAB = 248320
CONTEXT = 2048


def _header(path: Path) -> GGUFFile:
    with path.open("rb") as f:
        magic = f.read(8)
    if magic == b"BASALTMF":
        raise ValueError("native AMD serving cannot load Basalt packs, expected a Qwen4 GGUF")
    try:
        return GGUFFile(path)
    except (struct.error, KeyError, OverflowError) as error:
        raise ValueError(f"invalid GGUF header in {path.name}") from error


def _geometry(md: dict) -> None:
    arch = md.get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"unsupported native AMD architecture {arch!r}, expected qwen4exp")
    # GGUF includes draft layers in block_count. Match geometry_from_meta in qwen4exp/meta.hpp.
    blocks = md.get("qwen4exp.block_count")
    draft = md.get("qwen4exp.nextn_predict_layers", 0)
    if type(blocks) is not int or type(draft) is not int or draft < 0 or blocks - draft != 40:
        raise ValueError(f"{MODEL} requires 40 base layers, got block_count={blocks}, nextn={draft}")
    for field, expected in (("embedding_length", 2048), ("expert_count", 256), ("expert_used_count", 8)):
        actual = md.get("qwen4exp." + field)
        if type(actual) is not int or actual != expected:
            raise ValueError(f"{MODEL} requires {field}={expected}, got {actual}")
    context = md.get("qwen4exp.context_length", CONTEXT)
    if type(context) is not int or context < CONTEXT:
        raise ValueError(f"{MODEL} requires at least {CONTEXT} context tokens")


def _parts(first: GGUFFile) -> Iterator[GGUFFile]:
    path = first.path
    match = SHARD.search(path.name)
    count = int(match[2]) if match else 1
    if not 1 <= count <= 1024:
        raise ValueError("invalid GGUF shard count")
    total = first.metadata.get("split.tensors.count")
    for i in range(count):
        part = first
        if i:
            name = path.name[:match.start()] + f"-{i + 1:05d}-of-{count:05d}.gguf"
            part = _header(path.with_name(name))
        md = part.metadata
        if (md.get("split.count", 1) != count or md.get("split.no", 0) != i or
                md.get("split.tensors.count") != total):
            raise ValueError(f"inconsistent GGUF split metadata in {part.path.name}")
        yield part


def native_metadata(shard: str | Path) -> dict:
    """Check the model signature across all shards. The worker checks each layer's full layout."""
    first = _header(Path(shard))
    md = first.metadata
    match = SHARD.search(first.path.name)
    if (match and int(match[1]) != 1) or md.get("split.no", 0) != 0:
        raise ValueError("native serving needs the first GGUF shard")
    _geometry(md)
    tensors = {}
    for part in _parts(first):
        payload = part.path.stat().st_size - part.data_start
        for tensor in part.tensors:
            if tensor.name in tensors:
                raise ValueError(f"duplicate GGUF tensor {tensor.name}")
            size = tensor.expected_bytes()
            if size is not None and tensor.offset + size > payload:
                raise ValueError(f"truncated GGUF tensor {tensor.name}")
            tensors[tensor.name] = tensor
    if md.get("split.tensors.count", len(tensors)) != len(tensors):
        raise ValueError("GGUF tensor count disagrees with the split headers")

    def require(name, shape, types):
        t = tensors.get(name)
        if t is None:
            raise ValueError(f"missing native tensor {name}")
        if t.type_name not in types or t.shape != shape:
            raise ValueError(f"unsupported native tensor {name} {t.type_name} {t.shape}")

    for name in ("token_embd.weight", "output.weight"):
        require(name, [2048, VOCAB], ("Q8_0",))
    ple = tensors.get("per_layer_token_embd.weight")
    if not ple or len(ple.shape) != 2 or ple.shape[0] != 128 or not 0 < ple.shape[1] <= 0xffffffff or ple.type_name != "Q4_0":
        raise ValueError("expected Q4_0 per_layer_token_embd.weight with 128 channels")
    expert_types = ("IQ3_S", "IQ4_XS", "Q4_K", "Q8_0")
    for i in range(40):
        for op, dims in (("gate", [2048, 512]), ("up", [2048, 512]), ("down", [512, 2048])):
            prefix = f"blk.{i}.ffn_{op}"
            require(prefix + "_exps.weight", dims + [256], expert_types)
            require(prefix + "_shexp.weight", dims, expert_types)
    vocab = md.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, list) or len(vocab) != VOCAB or md.get("tokenizer.ggml.model") != "gpt2":
        raise ValueError(f"expected Qwen4 byte BPE with {VOCAB} tokens")
    return md
